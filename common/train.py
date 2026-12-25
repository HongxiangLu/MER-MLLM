"""微表情视频监督微调共用的模型、训练和评估函数。"""
import argparse
import contextlib
import gc
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from PIL import Image
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, confusion_matrix
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# 可通过 --au-description-json 替换内置的动作单元描述。
action_units_nouns = {
    1: "raised inner eyebrows",
    2: "raised outer eyebrows",
    4: "lowered eyebrows",
    5: "raised upper eyelids",
    6: "raised cheeks",
    7: "tightened eyelids",
    9: "wrinkled nose",
    10: "raised upper lip",
    12: "a smile",
    14: "tightened lip corners",
    15: "lowered lip corners",
    16: "lowered lower lip",
    17: "raised chin",
    18: "contracted lips",
    20: "stretched lips",
    23: "tightened lips",
    24: "pressed lips",
    25: "slightly opened mouth",
    26: "dropped jaw",
    28: "sucked-in lips",
    100: "raised eyebrows",
    43: "closed eyes",
    38: "dilated nostrils",
}


def add_training_arguments(p):
    p.add_argument("--model-name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--revision", default="main")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--num-frames", type=int, default=12)
    p.add_argument("--sampled-fps", type=float, default=2.0,
                   help="Virtual time scale of sampled frames, not the original camera FPS.")
    p.add_argument("--au-description-json", default=None)
    p.add_argument("--max-train-iters", type=int, default=6000,
                   help="Number of microbatches, as in the original script; <=0 means one data pass.")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr-lora", type=float, default=2e-5)
    p.add_argument("--lr-vision", type=float, default=1e-5)
    p.add_argument("--lr-merger", type=float, default=5e-5)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--vision-tuning", choices=("full", "frozen", "lora"), default="full",
                   help="视觉主干微调方式：全量、冻结或注意力 LoRA。三种模式均训练 merger。")
    p.add_argument("--load-in-4bit", action="store_true",
                   help="Quantize language layers only; requires CUDA and bitsandbytes.")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--best-metric", choices=["acc", "uf1", "uar"], default="acc")
    p.add_argument("--no-balanced-sampling", dest="balanced_sampling", action="store_false")
    p.set_defaults(balanced_sampling=True)
    p.add_argument("--class-loss-power", type=float, default=1.0)
    p.add_argument("--class-token-loss-weight", type=float, default=2.0)
    p.add_argument("--adam-eps", type=float, default=1e-6)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--skip-nonfinite-batches", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--nan-stop-patience", type=int, default=3)
    p.add_argument("--empty-cache-every", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every-iters", type=int, default=200)
    p.add_argument("--early-stop-patience", type=int, default=0)
    p.add_argument("--max-eval-batches", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--repetition-penalty", type=float, default=1.08)
    p.add_argument("--no-repeat-ngram-size", type=int, default=4)
    p.add_argument("--perfect-val-acc-stop", type=float, default=1.0)
    p.add_argument("--save-checkpoints", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--checkpoint-dir", default=None,
                   help="A NEW native-video checkpoint for --eval-only, not an old LAQ checkpoint.")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")


def parse_training_args(p):
    a = p.parse_args()
    if a.num_frames < 2 or a.num_frames % 2 or a.image_size < 28 or a.image_size % 28:
        p.error("num-frames must be even and >=2; image-size must be a positive multiple of 28.")
    if min(a.batch_size, a.grad_accum_steps, a.lora_rank, a.max_new_tokens) < 1:
        p.error("Batch size, accumulation steps, rank and max-new-tokens must be positive.")
    if a.eval_batch_size is None:
        a.eval_batch_size = a.batch_size
    if a.eval_batch_size < 1 or a.num_workers < 0 or a.sampled_fps <= 0:
        p.error("Invalid evaluation batch size, workers or FPS.")
    if a.class_token_loss_weight <= 0 or a.max_grad_norm <= 0:
        p.error("class-token-loss-weight and max-grad-norm must be positive.")
    if bool(a.checkpoint_dir) != bool(a.eval_only):
        p.error("Use --checkpoint-dir together with --eval-only.")
    return a


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint_config(args, emotions):
    metadata = json.loads((Path(args.checkpoint_dir) / "run_config.json").read_text(encoding="utf-8"))
    if metadata.get("model_type") != "MLLM-CLS":
        raise ValueError("请使用 MLLM-CLS 分支保存的多模态分类检查点。")
    if metadata["class_names"] != class_names_by_id(emotions):
        raise ValueError("检查点的类别或类别顺序与当前数据集不一致。")
    # 复评沿用模型和输入配置，数据与输出路径由本次命令指定。
    saved = metadata["args"]
    for key in ("model_name", "num_frames", "image_size", "sampled_fps", "vision_tuning", "load_in_4bit"):
        setattr(args, key, saved[key])
    args.revision = metadata.get("base_commit") or saved["revision"]
    if args.precision == "auto":
        args.precision = saved["precision"]
    return metadata


def prepare_training(args):
    metadata = None
    if args.checkpoint_dir:
        metadata = json.loads((Path(args.checkpoint_dir) / "run_config.json").read_text(encoding="utf-8"))
        # 从检查点恢复模型与输入设置，数据和输出路径取自本次命令。
        for key in ("model_name", "revision", "num_frames", "image_size", "sampled_fps", "vision_tuning"):
            setattr(args, key, metadata["args"][key])
        args.revision = metadata.get("base_commit") or args.revision
        action_units_nouns.clear()
        action_units_nouns.update({int(k): v for k, v in metadata["au_descriptions"].items()})
    elif args.au_description_json:
        mapping = json.loads(Path(args.au_description_json).read_text(encoding="utf-8"))
        action_units_nouns.clear()
        action_units_nouns.update({int(k): str(v) for k, v in mapping.items()})
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu for a small diagnostic run.")
        torch.cuda.set_device(device)
    if args.precision == "auto":
        args.precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "fp32"
    if device.type != "cuda" and args.precision == "fp16":
        raise ValueError("Use fp32 or bf16 on CPU.")
    set_seed(args.seed)
    runtime = {
        "python_executable": sys.executable,
        "working_directory": os.getcwd(),
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "effective_batch_size": args.batch_size * args.grad_accum_steps,
        "environment": {name: os.environ.get(name) for name in (
            "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "HF_HOME",
            "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
        )},
    }
    print("运行信息\n" + json.dumps(runtime, ensure_ascii=False, indent=2), flush=True)
    return metadata


def au_to_description(label_au):
    numbers = []
    for part in str(label_au).split("+"):
        match = re.search(r"\d+", part)
        if match:
            num = int(match.group())
            if num in action_units_nouns:
                numbers.append(num)

    numbers = sorted(set(numbers))
    descriptions = []
    if 1 in numbers and 2 in numbers:
        descriptions.append("brow raising")
        numbers = [n for n in numbers if n not in [1, 2]]
    if 25 in numbers and 26 in numbers:
        descriptions.append("mouth opening")
        numbers = [n for n in numbers if n not in [25, 26]]
    for num in numbers:
        descriptions.append(action_units_nouns[num])
    if not descriptions:
        descriptions.append("subtle facial muscle movements")
    return " and ".join(descriptions)


def parse_emotion_prediction(text, emotions):
    """优先解析明确结论，类别缺失或互相矛盾时返回 -1。"""
    text = text.lower().replace("’", "'")
    text = re.sub(r"[*_`]+", "", text)  # 兼容生成答案中的 Markdown 强调。
    categories = {word: index for name, (index, aliases) in emotions.items()
                  for word in (name, *aliases)}
    emotion_pattern = r"\b(?:" + "|".join(map(re.escape, categories)) + r")\b"
    # 同时覆盖三种训练模板及 category/label 等常见结论写法。
    conclusion_pattern = (
        r"\b(?:final\s+(?:answer|category|label|classification)|category|label|classification)\s*(?:is\b|:|=)"
        r"|\b(?:micro[- ]expression|emotion)\s+is\b"
        r"|\b(?:this\s+)?pattern\s+corresponds\s+to\b"
        r"|\b(?:these\s+)?facial\s+movements\s+indicate\b"
        r"|\bclassified\s+as\b"
    )
    # 合并结论标记后的换行，例如 “Final category:\nnegative”，保留其他行的边界。
    text = re.sub(rf"({conclusion_pattern})[^\S\n]*\n\s*", r"\1 ", text)
    sentences = re.split(r"[.!?\n]+", text)
    final_conclusions = []
    conclusions = []
    for sentence in sentences:
        for match in re.finditer(conclusion_pattern, sentence):
            # 保留紧邻结论动词前的否定，如 “not classified as negative”。
            negation = re.search(r"\b(?:not|never|\w+n't)\s*$", sentence[:match.start()])
            fragment = ("not " if negation else "") + sentence[match.end():]
            if match.group().startswith("final"):
                final_conclusions.append(fragment)
            else:
                conclusions.append(fragment)

    # 有明确结论时只分析结论；否则用全文的唯一类别兜底，兼容简短回答。
    affirmed, negated = set(), set()
    for fragment in final_conclusions or conclusions or sentences:
        # “not only”不表示排除某类，保守记为 unknown。
        if re.search(r"\bnot\s+only\b", fragment):
            return -1
        # 转折会结束前面的否定范围；逗号和 or 不结束否定范围。
        for clause in re.split(r"\b(?:but|however|yet)\b|;", fragment):
            for match in re.finditer(emotion_pattern, clause):
                prefix = clause[:match.start()]
                is_negated = re.search(
                    r"\b(?:not|no|never|neither|nor|without|unlikely)\b"
                    r"|\b(?:\w+)?n't\b|\brather\s+than\b|\binstead\s+of\b",
                    prefix,
                )
                target = negated if is_negated else affirmed
                target.add(categories[match.group()])

    # 多个候选类别或同类的肯定/否定冲突均不猜测，交由 unknown 计分。
    if len(affirmed) == 1 and not affirmed.intersection(negated):
        return affirmed.pop()
    return -1


def build_answer_from_template(au_text, emotion, randomize=True):
    templates = [
        f"The facial actions include {au_text}. Therefore, the micro-expression category is {emotion}.",
        f"Observed facial actions include {au_text}. This pattern corresponds to a {emotion} micro-expression.",
        f"The face shows {au_text}. These facial movements indicate a {emotion} micro-expression.",
    ]
    if randomize:
        return random.choice(templates)
    return templates[0]


def compute_metrics_from_confusion(cm):
    cm = np.asarray(cm, dtype=np.float64)
    # 最后一列是无法解析的预测，计入对应真实类别的漏判。
    class_cm = cm[:-1, :-1]
    total = cm[:-1, :].sum()
    correct = np.trace(class_cm)
    acc = correct / max(total, 1.0)

    recalls = []
    f1s = []
    for cls_idx in range(len(class_cm)):
        tp = class_cm[cls_idx, cls_idx]
        row_sum = cm[cls_idx, :].sum()
        col_sum = class_cm[:, cls_idx].sum()
        recall = tp / row_sum if row_sum > 0 else 0.0
        precision = tp / col_sum if col_sum > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        recalls.append(recall)
        f1s.append(f1)

    return {
        "acc": float(acc),
        "uf1": float(np.mean(f1s)),
        "uar": float(np.mean(recalls)),
        "per_class_f1": [float(x) for x in f1s],
        "per_class_recall": [float(x) for x in recalls],
        "total": int(total),
        "correct": int(correct),
    }


def save_eval_result(output_dir, run_name, checkpoint_label, result, emotions, *, split="best_validation"):
    result_dir = os.path.join(output_dir, run_name.replace("/", "_"), split)
    os.makedirs(result_dir, exist_ok=True)
    size = len(emotions) + 1
    np.save(os.path.join(result_dir, f"confusion_matrix_{size}x{size}.npy"), result["confusion_matrix"])
    np.savetxt(
        os.path.join(result_dir, f"confusion_matrix_{size}x{size}.csv"),
        result["confusion_matrix"],
        fmt="%d",
        delimiter=",",
    )
    with open(os.path.join(result_dir, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for item in result["samples"]:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    identity = (dict(loso=run_name, best_iter=checkpoint_label) if split == "best_validation"
                else dict(dataset=run_name, split=split, checkpoint=checkpoint_label))
    summary = {
        **identity,
        "metrics": result["metrics"],
        "unknown": result["unknown"],
        "num_samples": len(result["targets"]),
        "confusion_matrix_labels": [*class_names_by_id(emotions), "unknown_pred"],
    }
    with open(os.path.join(result_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def compute_class_weights(labels, num_classes, power=1.0):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    safe_counts = np.maximum(counts, 1.0)
    weights = safe_counts.sum() / (num_classes * safe_counts)
    weights = np.power(weights, power)
    weights = weights / max(weights.mean(), 1e-8)
    return counts.astype(np.int64), weights.astype(np.float32)


def build_train_sampler(dataset, args, class_weights):
    labels = dataset.get_labels()
    if args.max_train_iters > 0:
        num_samples = args.max_train_iters * args.batch_size
    else:
        num_samples = len(dataset)

    if args.balanced_sampling:
        sample_weights = torch.tensor([class_weights[label] for label in labels], dtype=torch.double)
        return data.WeightedRandomSampler(sample_weights, num_samples=num_samples, replacement=True)

    if args.max_train_iters > 0:
        return data.RandomSampler(dataset, replacement=True, num_samples=num_samples)

    return None


def move_to_device(inputs, device):
    moved = {}
    for key, value in inputs.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def find_subsequence_positions(sequence, pattern):
    if not pattern or len(pattern) > len(sequence):
        return []
    matches = []
    width = len(pattern)
    for start in range(0, len(sequence) - width + 1):
        if sequence[start:start + width] == pattern:
            matches.extend(range(start, start + width))
    return matches


def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_clip_frames(paths, image_size):
    frames = []
    for path in paths:
        with Image.open(path) as image:
            image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
            frames.append(np.array(image, dtype=np.uint8))
    return np.stack(frames)


def collate_fn(batch):
    return dict(videos=[item["video"] for item in batch],
                labels=torch.tensor([item["label"] for item in batch], dtype=torch.long),
                emotions=[item["emotion"] for item in batch],
                answers=[item["answer"] for item in batch],
                sample_ids=[item["sample_id"] for item in batch])


def class_names_by_id(emotions):
    return sorted(emotions, key=lambda name: emotions[name][0])


def build_instruction(emotions):
    names = list(emotions)
    choices = ", ".join([*names[:-1], "or " + names[-1]])
    return (
        "A complete facial micro-expression clip is provided as sampled video frames. "
        "Which micro-expression is shown in this clip? "
        f"Choose one category: {choices}. "
        "State only the final category."
    )


def make_messages(instruction, answer=None):
    messages = [{"role": "user", "content": [
        {"type": "video", "video": "already_sampled_clip"},
        {"type": "text", "text": instruction},
    ]}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


def build_classification_inputs(videos, processor, args, emotions):
    # 训练与推理共享同一段提示，序列在 assistant 的回答起点结束。
    messages = make_messages(build_instruction(emotions))
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt] * len(videos), videos=videos, fps=args.sampled_fps, padding=True,
                       return_tensors="pt", do_resize=False, input_data_format="channels_last")
    return move_to_device(inputs, args.device)


def get_qwenvl_model(model):
    return model.get_base_model() if isinstance(model, PeftModel) else model


def get_embedding_device(model):
    return get_qwenvl_model(model).get_input_embeddings().weight.device


def build_sft_batch(batch, processor, model, args, emotions, include_answers=True):
    instruction = build_instruction(emotions)
    prompt = processor.apply_chat_template(make_messages(instruction), tokenize=False, add_generation_prompt=True)
    prompts = [prompt] * len(batch["videos"])
    common = dict(videos=batch["videos"], fps=args.sampled_fps, padding=True,
                  return_tensors="pt", do_resize=False, input_data_format="channels_last")
    # 先展开视频占位符，再计算提示词长度。
    prompt_inputs = processor(text=prompts, **common)
    device = get_embedding_device(model)
    if not include_answers:
        return move_to_device(prompt_inputs, device), None, None
    texts = [processor.apply_chat_template(make_messages(instruction, answer), tokenize=False,
                                          add_generation_prompt=False) for answer in batch["answers"]]
    inputs = processor(text=texts, **common)
    ids, mask = inputs["input_ids"], inputs["attention_mask"]
    labels = torch.full_like(ids, -100)
    weights = torch.ones_like(ids, dtype=torch.float32)
    for b in range(len(texts)):
        prompt_ids = prompt_inputs["input_ids"][b][prompt_inputs["attention_mask"][b].bool()]
        positions = mask[b].nonzero(as_tuple=True)[0]
        sequence = ids[b, positions]
        length = len(prompt_ids)
        if length >= len(sequence) or not torch.equal(sequence[:length], prompt_ids):
            raise ValueError("Assistant boundary mismatch; check tokenizer/chat template versions.")
        answer_positions = positions[length:]
        labels[b, answer_positions] = ids[b, answer_positions]
        weight = float(args.runtime_class_loss_weights[int(batch["labels"][b])])
        weights[b, answer_positions] = weight
        # 类别词带前导空格时分词可能不同，两种形式都需匹配。
        answer_ids = sequence[length:].tolist()
        class_positions = set()
        for word in (batch["emotions"][b], " " + batch["emotions"][b]):
            pattern = processor.tokenizer.encode(word, add_special_tokens=False)
            class_positions.update(find_subsequence_positions(answer_ids, pattern))
        if not class_positions:
            raise ValueError("Emotion token not found in the target answer.")
        for relative in class_positions:
            weights[b, answer_positions[relative]] *= args.class_token_loss_weight
    return move_to_device(inputs, device), labels.to(device), weights.to(device)


def weighted_lm_loss(logits, labels, loss_weights):
    valid = labels[:, 1:].ne(-100)
    if not valid.any():
        raise ValueError("No supervised answer tokens.")
    # 兼容仅包含答案位置的 logits 和完整序列的 logits。
    selected = logits if logits.ndim == 2 else logits[:, :-1, :][valid]
    targets = labels[:, 1:][valid]
    weights = loss_weights[:, 1:][valid].float()
    losses = nn.functional.cross_entropy(selected.float(), targets, reduction="none")
    return (losses * weights).sum() / weights.sum().clamp_min(1e-6)


def forward_sft_loss(model, inputs, labels, weights):
    valid = labels[:, 1:].ne(-100)
    # 仅对预测答案的隐藏状态计算词表投影，节省显存。
    def select_answer_states(_module, values):
        return (values[0][:, :-1, :][valid],) + values[1:]
    handle = get_qwenvl_model(model).get_output_embeddings().register_forward_pre_hook(select_answer_states)
    try:
        output = model(**inputs, use_cache=False, return_dict=True)
        return weighted_lm_loss(output.logits, labels, weights)
    finally:
        # 生成前恢复原有语言模型输出层。
        handle.remove()


def compute_dtype(args):
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]


def amp_context(args):
    if args.precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(device_type=torch.device(args.device).type, dtype=compute_dtype(args))


def build_model_and_processor(args):
    source = args.checkpoint_dir or args.model_name
    processor = AutoProcessor.from_pretrained(source, revision=args.revision)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    kwargs = dict(revision=args.revision, torch_dtype=compute_dtype(args),
                  attn_implementation="sdpa", low_cpu_mem_usage=True)
    if args.load_in_4bit:
        if torch.device(args.device).type != "cuda":
            raise ValueError("4-bit loading requires CUDA in this script.")
        kwargs.update(device_map={"": args.device}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype(args), llm_int8_skip_modules=["visual", "lm_head"]))
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_name, **kwargs)
    base.config.use_cache = False
    if args.load_in_4bit:
        if any("4bit" in type(m).__name__.lower() for m in base.visual.modules()):
            raise RuntimeError("The native visual encoder must not be quantized for full fine-tuning.")
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    if args.checkpoint_dir:
        model = PeftModel.from_pretrained(base, args.checkpoint_dir, is_trainable=False)
    else:
        targets = r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
        if args.vision_tuning == "lora":
            targets += r"|visual\.blocks\.\d+\.attn\.(qkv|proj)"
        model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            bias="none", target_modules=targets))
    visual = get_qwenvl_model(model).visual
    # PEFT 已冻结原始权重，只需额外启用需要全量训练的部分。
    module = visual if args.vision_tuning == "full" else visual.merger
    module.requires_grad_(not args.eval_only)
    if args.checkpoint_dir:
        state = torch.load(Path(args.checkpoint_dir) / "visual.pt", map_location="cpu", weights_only=True)
        module.float().load_state_dict(state)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if not args.load_in_4bit:
        model.to(args.device)
    if args.gradient_checkpointing and not args.eval_only:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    return model, processor


def make_optimizer(model, args):
    visual = get_qwenvl_model(model).visual
    merger = [p for p in visual.merger.parameters() if p.requires_grad]
    merger_ids = {id(p) for p in merger}
    vision = [p for p in visual.parameters() if p.requires_grad and id(p) not in merger_ids]
    visual_ids = {id(p) for p in visual.parameters()}
    lora = [p for p in model.parameters() if p.requires_grad and id(p) not in visual_ids]
    groups = [{"params": lora, "lr": args.lr_lora}, {"params": merger, "lr": args.lr_merger}]
    if vision:
        groups.append({"params": vision, "lr": args.lr_vision})
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay, eps=args.adam_eps)


def save_classification_checkpoint(model, processor, args, run_name, checkpoint_label, emotions):
    path = Path(args.output_dir) / run_name.replace("/", "_") / str(checkpoint_label)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path, save_embedding_layers=False)
    processor.save_pretrained(path)
    base = model.get_base_model()
    # 视觉 LoRA 随 adapter 保存，非全量模式的 visual.pt 只需保存 merger。
    visual = base.visual if args.vision_tuning == "full" else base.visual.merger
    torch.save({k: v.detach().cpu() for k, v in visual.state_dict().items()}, path / "visual.pt")
    torch.save(base.get_output_embeddings().state_dict(), path / "classifier.pt")
    metadata = dict(model_type="MLLM-CLS", args=vars(args), loso=run_name, checkpoint_label=checkpoint_label,
                    class_names=class_names_by_id(emotions), instruction=build_instruction(emotions),
                    base_commit=getattr(base.config, "_commit_hash", None))
    (path / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def save_checkpoint(model, processor, args, run_name, checkpoint_label, emotions):
    path = Path(args.output_dir) / run_name.replace("/", "_") / str(checkpoint_label)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    processor.save_pretrained(path)
    visual = get_qwenvl_model(model).visual
    # 视觉 LoRA 随 PEFT adapter 保存，visual.pt 仅保存全量训练的权重。
    module = visual if args.vision_tuning == "full" else visual.merger
    torch.save({k: v.detach().cpu() for k, v in module.state_dict().items()}, path / "visual.pt")
    metadata = dict(args=vars(args), loso=run_name, checkpoint_label=checkpoint_label,
                    class_names=class_names_by_id(emotions), instruction=build_instruction(emotions), au_descriptions=action_units_nouns,
                    base_commit=getattr(get_qwenvl_model(model).config, "_commit_hash", None))
    (path / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def train_one_epoch(loader, model, processor, optimizer, args, emotions, eval_callback=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.device(args.device).type == "cuda" and args.precision == "fp16")
    params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
    total_iters = min(len(loader), args.max_train_iters) if args.max_train_iters > 0 else len(loader)
    total_loss, total_steps, skipped, failures, pending = 0.0, 0, 0, 0, 0
    reason, last_iter = "completed", 0
    next_eval = args.eval_every_iters if args.eval_every_iters > 0 else None
    for step, batch in enumerate(loader, 1):
        if step > total_iters:
            break
        last_iter = step
        loss = inputs = labels = weights = None
        try:
            inputs, labels, weights = build_sft_batch(batch, processor, model, args, emotions)
            with amp_context(args):
                loss = forward_sft_loss(model, inputs, labels, weights)
            if not torch.isfinite(loss.detach()):
                raise FloatingPointError("Nonfinite SFT loss")
            scaler.scale(loss / args.grad_accum_steps).backward()
            pending += 1
            value = loss.item()
            del loss, inputs, labels, weights
            loss = inputs = labels = weights = None
            did_step = pending == args.grad_accum_steps or step == total_iters
            if did_step:
                scaler.unscale_(optimizer)
                # 末组累积步数不足时，按实际步数取平均。
                if pending < args.grad_accum_steps:
                    for p in params:
                        if p.grad is not None:
                            p.grad.mul_(args.grad_accum_steps / pending)
                norm = nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                if not torch.isfinite(norm):
                    scaler.update()
                    raise FloatingPointError("Nonfinite gradient norm")
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
            failures = 0
            total_loss += value
            total_steps += 1
            if args.log_every > 0 and (step == 1 or step % args.log_every == 0):
                print(f"iter={step}/{total_iters} loss={total_loss/total_steps:.4f} sft={value:.4f} skipped={skipped}", flush=True)
            if args.empty_cache_every > 0 and step % args.empty_cache_every == 0:
                cleanup_cuda()
            if eval_callback and next_eval is not None and did_step and step >= next_eval:
                try:
                    stop = eval_callback(step, total_loss / total_steps)
                finally:
                    model.train()
                while next_eval <= step:
                    next_eval += args.eval_every_iters
                if stop:
                    reason = "metric_early_stop"
                    break
        except (FloatingPointError, torch.OutOfMemoryError) as exc:
            if not args.skip_nonfinite_batches:
                raise
            optimizer.zero_grad(set_to_none=True)
            pending = 0
            skipped += 1
            failures += 1
            loss = inputs = labels = weights = None
            print(f"iter={step} skipped: {type(exc).__name__}: {exc}", flush=True)
            cleanup_cuda()
            if args.nan_stop_patience > 0 and failures >= args.nan_stop_patience:
                reason = "unstable"
                break
    optimizer.zero_grad(set_to_none=True)
    if total_steps == 0:
        raise RuntimeError("No successful training batches; reduce memory usage or check the data.")
    return total_loss / total_steps, reason, last_iter


@torch.no_grad()
def evaluate(loader, model, processor, args, emotions, split_name="val"):
    model.eval()
    preds, targets, samples = [], [], []
    for step, batch in enumerate(loader):
        if args.max_eval_batches > 0 and step >= args.max_eval_batches:
            break
        inputs, _, _ = build_sft_batch(batch, processor, model, args, emotions, include_answers=False)
        with amp_context(args):
            generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                do_sample=False, use_cache=True, repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                pad_token_id=processor.tokenizer.pad_token_id)
        input_len = inputs["input_ids"].shape[1]
        texts = processor.tokenizer.batch_decode(generated_ids[:, input_len:], skip_special_tokens=True)
        batch_preds = [parse_emotion_prediction(text, emotions) for text in texts]
        batch_targets = batch["labels"].tolist()
        preds.extend(batch_preds)
        targets.extend(batch_targets)
        for sample_id, gt, pred, answer, text in zip(batch["sample_ids"], batch_targets, batch_preds, batch["answers"], texts):
            samples.append(dict(sample_id=sample_id, target=int(gt), prediction=int(pred), answer=answer, generated=text))
            if len(samples) <= 3:
                print(f"[{split_name}] GT={gt} PRED={pred}\nGT  : {answer}\nPRED: {text}\n", flush=True)
    if not targets:
        raise ValueError("Empty evaluation set.")
    size = len(emotions) + 1
    safe_preds = [pred if pred >= 0 else len(emotions) for pred in preds]
    cm = confusion_matrix(targets, safe_preds, labels=range(size))
    metrics = compute_metrics_from_confusion(cm)
    known_pairs = [(p, t) for p, t in zip(preds, targets) if p >= 0]
    known_acc = accuracy_score([t for _, t in known_pairs], [p for p, _ in known_pairs]) if known_pairs else 0.0
    unknown = sum(p < 0 for p in preds)
    print(f"{split_name}: acc={metrics['acc']*100:.3f}% known_acc={known_acc*100:.3f}% "
          f"UF1={metrics['uf1']*100:.3f}% UAR={metrics['uar']*100:.3f}% unknown={unknown}/{len(preds)}")
    display_labels = ",".join([*class_names_by_id(emotions), "unknown"])
    print(f"confusion_matrix_{size}x{size} [{display_labels}]:\n", cm)
    return dict(metrics=metrics, confusion_matrix=cm.astype(np.int64), preds=preds,
                targets=targets, samples=samples, unknown=int(unknown))


def seed_worker(_):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def run_split(args, run_name, train_ds, val_ds, emotions):
    counts, weights = compute_class_weights(train_ds.get_labels(), len(emotions), power=args.class_loss_power)
    args.runtime_class_loss_weights = weights.tolist()
    print("Train counts:", counts.tolist(), "class weights:", weights.tolist(), "balanced sampling:", args.balanced_sampling)
    common = dict(num_workers=args.num_workers, pin_memory=torch.device(args.device).type == "cuda",
                  collate_fn=collate_fn, worker_init_fn=seed_worker)
    val_loader = data.DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, **common)
    model, processor = build_model_and_processor(args)
    if args.eval_only:
        result = evaluate(val_loader, model, processor, args, emotions)
        save_eval_result(args.output_dir, run_name, "eval_only", result, emotions)
        del model, processor
        cleanup_cuda()
        return dict(loso=run_name, best_iter="eval_only", **result)
    sampler = build_train_sampler(train_ds, args, weights)
    train_loader = data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None,
                                   sampler=sampler, **common)
    optimizer = make_optimizer(model, args)
    best_result, best_step, bad_evals, last_eval = None, -1, 0, -1
    log_path = Path(args.output_dir) / run_name.replace("/", "_") / "evaluations.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")

    def run_eval_at_iter(global_iter, train_loss):
        nonlocal best_result, best_step, bad_evals, last_eval
        result = evaluate(val_loader, model, processor, args, emotions)
        last_eval = global_iter
        improved = best_result is None or result["metrics"][args.best_metric] > best_result["metrics"][args.best_metric]
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(iteration=global_iter, train_loss=train_loss,
                                         selected=improved, **result["metrics"])) + "\n")
        if improved:
            best_result, best_step, bad_evals = result, global_iter, 0
            label = f"iter_{global_iter}"
            if args.save_checkpoints:
                save_checkpoint(model, processor, args, run_name, label, emotions)
            save_eval_result(args.output_dir, run_name, label, result, emotions)
            print(f"new best: {run_name} iter={global_iter} {args.best_metric}={result['metrics'][args.best_metric]:.6f}")
            return args.perfect_val_acc_stop > 0 and result["metrics"]["acc"] >= args.perfect_val_acc_stop
        bad_evals += 1
        return args.early_stop_patience > 0 and bad_evals >= args.early_stop_patience

    train_loss, reason, last_iter = train_one_epoch(train_loader, model, processor, optimizer, args, emotions, run_eval_at_iter)
    if reason == "unstable" and best_result is None:
        raise RuntimeError(f"{run_name}: unstable training before any usable evaluation.")
    if reason == "completed" and last_eval != last_iter:
        run_eval_at_iter(last_iter, train_loss)
    print(f"Finished {run_name}: stop={reason} best_iter={best_step}")
    result = dict(loso=run_name, best_iter=best_step, metrics=best_result["metrics"],
                  confusion_matrix=best_result["confusion_matrix"], unknown=best_result["unknown"],
                  num_samples=len(best_result["targets"]))
    del model, processor, optimizer, train_loader, val_loader
    cleanup_cuda()
    return result
