"""基于 Qwen2.5-VL 的融合分类和纯视觉分类。"""
from contextlib import contextmanager
from pathlib import Path

import torch
from accelerate import init_empty_weights
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from torch import nn
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLImageProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel


def pool_visual_features(features, video_grid_thw, spatial_merge_unit):
    # 与 Vision 一样先做空间分组平均。窗口重排只改变视频内的顺序，不影响视频均值。
    grouped = features.unflatten(0, (-1, spatial_merge_unit)).mean(dim=1)
    return pool_video_tokens(grouped, video_grid_thw, spatial_merge_unit)


def pool_video_tokens(grouped, video_grid_thw, spatial_merge_unit):
    lengths = video_grid_thw.prod(dim=1) // spatial_merge_unit
    clips = grouped.split(lengths.tolist())
    return torch.stack([clip.mean(dim=0) for clip in clips])


class FusionHead(nn.Module):
    def __init__(self, vision_size, hidden_size, num_classes):
        super().__init__()
        self.visual_norm = nn.LayerNorm(vision_size)
        self.language_norm = nn.LayerNorm(hidden_size)
        self.classifier = nn.Linear(vision_size + hidden_size, num_classes)

    def forward(self, hidden_states, visual_features):
        # 左填充下，最后一个提示 token 已能关注完整视频和分类指令。
        visual = self.visual_norm(visual_features)
        language = self.language_norm(hidden_states[:, -1, :])
        return self.classifier(torch.cat([visual, language], dim=-1))


class VisionHead(nn.Sequential):
    def __init__(self, vision_size, num_classes):
        super().__init__(nn.LayerNorm(vision_size), nn.Linear(vision_size, num_classes))


class SpatialMeanPool(nn.Module):
    def __init__(self, group_size):
        super().__init__()
        self.group_size = group_size

    def forward(self, features):
        # Qwen 随后按空间组还原窗口顺序，每组需返回一个 token。
        return features.unflatten(0, (-1, self.group_size)).mean(dim=1)


class VisionClassifier(nn.Module):
    def __init__(self, visual, classifier):
        super().__init__()
        self.visual = visual
        self.classifier = classifier

    def forward(self, pixel_values_videos, video_grid_thw):
        features = self.visual(pixel_values_videos.to(self.visual.dtype), grid_thw=video_grid_thw)
        pooled = pool_video_tokens(features, video_grid_thw, self.visual.spatial_merge_unit)
        return self.classifier(pooled)


def get_qwenvl_model(model):
    return model.get_base_model() if isinstance(model, PeftModel) else model


@contextmanager
def vision_only(model):
    # ⑤-B 训练期间的验证只借用视觉主干和分类头，保存权重前必须恢复原 merger。
    base = get_qwenvl_model(model)
    merger = base.visual.merger
    try:
        base.visual.merger = SpatialMeanPool(base.visual.spatial_merge_unit)
        yield VisionClassifier(base.visual, base.get_output_embeddings()).eval()
    finally:
        base.visual.merger = merger


def forward_fusion(model, inputs, *, return_features=False):
    base = get_qwenvl_model(model)
    visual_features = video_features = None

    def capture_visual(_module, args):
        nonlocal visual_features
        visual_features = pool_visual_features(args[0], inputs["video_grid_thw"], base.visual.spatial_merge_unit)

    def pass_to_head(head, args):
        nonlocal video_features
        # 动作对齐读取分类头归一化之前的末 token，不需要保留所有层的输出。
        if return_features:
            video_features = args[0][:, -1, :]
        if isinstance(head, VisionHead):
            return (visual_features,)
        return args[0], visual_features

    # 仅在本次前向中把 merger 输入的池化结果传给分类头，保留两条路径的梯度。
    with (
        base.visual.merger.register_forward_pre_hook(capture_visual),
        base.get_output_embeddings().register_forward_pre_hook(pass_to_head),
    ):
        logits = model(**inputs).logits
    return (logits, video_features) if return_features else logits


def encode_action_texts(model, inputs):
    # 与视频共用已注入 LoRA 的解码器，纯文本跳过视觉模块和情绪分类头。
    base = get_qwenvl_model(model)
    positions, _ = base.get_rope_index(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    output = base.get_decoder()(**inputs, position_ids=positions, use_cache=False, return_dict=True)
    return output.last_hidden_state[:, -1, :]


def compute_dtype(args):
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]


def load_vision_classifier(path, args, num_classes):
    # ⑤-B 独立复评直接从检查点恢复视觉主干，不加载语言基座、分词器或 LoRA。
    processor = Qwen2VLImageProcessor.from_pretrained(path)
    config = Qwen2_5_VLVisionConfig.from_dict(args.vision_config, attn_implementation="sdpa")
    with init_empty_weights(include_buffers=False):
        visual = Qwen2_5_VisionTransformerPretrainedModel(config)
    visual.merger = SpatialMeanPool(visual.spatial_merge_unit)
    state = torch.load(path / "visual.pt", map_location="cpu", weights_only=True, mmap=True)
    visual.load_state_dict({k: v for k, v in state.items() if not k.startswith("merger.")}, assign=True)
    classifier = VisionHead(config.hidden_size, num_classes)
    classifier.load_state_dict(torch.load(path / "classifier.pt", map_location="cpu", weights_only=True))
    model = VisionClassifier(visual, classifier).requires_grad_(False).eval()
    return model.to(args.device), processor


def build_model_and_processor(args, num_classes):
    path = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    if path and getattr(args, "clip_scheme", None) == "b":
        return load_vision_classifier(path, args, num_classes)
    processor = AutoProcessor.from_pretrained(path or args.model_name, revision=args.revision)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    kwargs = dict(revision=args.revision, torch_dtype=compute_dtype(args),
                  attn_implementation="sdpa", low_cpu_mem_usage=True)
    if args.load_in_4bit:
        if torch.device(args.device).type != "cuda":
            raise ValueError("4-bit 量化需要 CUDA。")
        kwargs.update(device_map={"": args.device}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype(args), llm_int8_skip_modules=["visual", "lm_head"]))
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_name, **kwargs)
    base.config.use_cache = False
    # 保留 Qwen 的视频嵌入和多模态位置编码，仅替换末端的词表投影。
    if getattr(args, "clip_scheme", None) == "b":
        classifier = VisionHead(base.visual.config.hidden_size, num_classes)
    else:
        classifier = FusionHead(base.visual.config.hidden_size, base.config.hidden_size, num_classes)
    base.set_output_embeddings(classifier.to(args.device))
    if args.load_in_4bit:
        if any("4bit" in type(m).__name__.lower() for m in base.visual.modules()):
            raise RuntimeError("视觉编码器不能参与 4-bit 量化。")
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)

    targets = []
    if args.language_tuning == "lora":
        targets.append(r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)")
    if args.vision_tuning == "lora":
        targets.append(r"visual\.blocks\.\d+\.attn\.(qkv|proj)")
    if not targets:
        # 不使用 PEFT 时手动冻结基座，保留损失到视觉侧的梯度路径。
        model = base.requires_grad_(False)
    elif path:
        model = PeftModel.from_pretrained(base, path, is_trainable=False)
    else:
        model = get_peft_model(base, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=args.lora_rank, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, bias="none", target_modules="|".join(targets)))

    visual = base.visual if args.vision_tuning == "full" else base.visual.merger
    if path:
        visual.float().load_state_dict(torch.load(path / "visual.pt", map_location="cpu", weights_only=True))
        classifier.load_state_dict(torch.load(path / "classifier.pt", map_location="cpu", weights_only=True))
        model.requires_grad_(False).eval()
    else:
        # 所有微调组合均训练 merger 和分类头。
        visual.requires_grad_(True)
        classifier.requires_grad_(True)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    if not args.load_in_4bit:
        model.to(args.device)
    if args.gradient_checkpointing and not args.eval_only:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if isinstance(model, PeftModel):
        model.print_trainable_parameters()
    else:
        print(f"trainable params: {model.num_parameters(only_trainable=True):,}")
    return model, processor
