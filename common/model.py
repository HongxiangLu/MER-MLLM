"""基于 Qwen2.5-VL 视觉编码器的微表情分类模型。"""
import json
from collections import defaultdict
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, cached_file


class SpatialMeanPool(nn.Module):
    """对相邻空间块分组取均值，使输出与 Qwen 的窗口还原索引对应。"""

    def __init__(self, group_size):
        super().__init__()
        self.group_size = group_size

    def forward(self, features):
        return features.unflatten(0, (-1, self.group_size)).mean(dim=1)


def load_vision_encoder(model_name, revision="main", visual_path=None):
    config = Qwen2_5_VLVisionConfig.from_pretrained(model_name, revision=revision, attn_implementation="sdpa")
    with init_empty_weights(include_buffers=False):
        visual = Qwen2_5_VisionTransformerPretrainedModel(config)
    visual.merger = SpatialMeanPool(visual.spatial_merge_unit)

    if visual_path is not None:
        # 全量检查点已包含完整的视觉主干，无需再读取预训练权重分片。
        state = torch.load(visual_path, map_location="cpu", weights_only=True, mmap=True)
        visual.load_state_dict(state, assign=True)
        return visual

    # 只读取当前视觉主干需要的权重，跳过同一分片中的其他参数。
    index = cached_file(model_name, SAFE_WEIGHTS_INDEX_NAME, revision=revision)
    weight_map = json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"]
    shards = defaultdict(list)
    for name in visual.state_dict():
        shards[weight_map[f"visual.{name}"]].append(name)

    state = {}
    for shard, names in shards.items():
        path = cached_file(model_name, shard, revision=revision)
        with safe_open(path, framework="pt") as weights:
            for name in names:
                state[name] = weights.get_tensor(f"visual.{name}").float()
    visual.load_state_dict(state, assign=True)
    return visual


class VisionClassifier(nn.Module):
    def __init__(self, model_name, num_classes, revision="main", visual_path=None):
        super().__init__()
        self.visual = load_vision_encoder(model_name, revision, visual_path)
        hidden_size = self.visual.config.hidden_size
        self.classifier = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, num_classes))

    def forward(self, pixel_values_videos, video_grid_thw):
        features = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
        # 同一批次的视频特征沿序列维拼接，按各自的网格大小拆分后分别池化。
        lengths = video_grid_thw.prod(dim=1) // self.visual.spatial_merge_unit
        clips = features.split(lengths.tolist())
        pooled = torch.stack([clip.mean(dim=0) for clip in clips])
        return self.classifier(pooled)


def build_model_and_processor(args, num_classes):
    processor = Qwen2VLImageProcessor.from_pretrained(args.model_name, revision=args.revision)
    path = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    visual_path = path / "visual.pt" if path and args.vision_tuning == "full" else None
    model = VisionClassifier(args.model_name, num_classes, args.revision, visual_path)

    if path:
        if args.vision_tuning == "lora":
            from peft import PeftModel

            model.visual = PeftModel.from_pretrained(model.visual, path)
        model.classifier.load_state_dict(torch.load(path / "classifier.pt", map_location="cpu", weights_only=True))
        model.requires_grad_(False).eval()
    elif args.vision_tuning == "frozen":
        model.visual.requires_grad_(False)
    elif args.vision_tuning == "lora":
        from peft import LoraConfig, get_peft_model

        # 只对视觉注意力层的 qkv 和 proj 应用 LoRA。
        config = LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            target_modules=r"blocks\.\d+\.attn\.(qkv|proj)",
        )
        model.visual = get_peft_model(model.visual, config)

    if args.gradient_checkpointing and not args.eval_only and args.vision_tuning != "frozen":
        model.visual.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"可训练参数 {trainable:,} / {total:,}（{trainable / total:.4%}）", flush=True)
    return model.to(args.device), processor
