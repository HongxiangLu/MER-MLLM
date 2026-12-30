"""多模态微表情分类共用的训练和评估函数。"""
import argparse
import contextlib
import gc
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from peft import PeftModel
from PIL import Image
from sklearn.metrics import confusion_matrix

from .model import (
    VisionClassifier, build_model_and_processor, compute_dtype, encode_action_texts, forward_fusion,
    get_qwenvl_model, vision_only,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
AU_TEMPERATURE = 0.02
MODEL_TYPES = {"none": "MLLM-Fusion", "a": "CLIP-A", "b": "CLIP-B"}


def add_training_arguments(p):
    p.add_argument("--model-name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--revision", default="main")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--num-frames", type=int, default=12)
    p.add_argument("--sampled-fps", type=float, default=2.0,
                   help="采样帧在模型中的虚拟帧率，与原始视频帧率无关")
    p.add_argument("--max-train-iters", type=int, default=6000,
                   help="最大训练微批次数，非正值时按训练集样本数采样")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=None, help="评估批量大小，默认与训练批量相同")
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr-lora", type=float, default=2e-5)
    p.add_argument("--lr-vision", type=float, default=1e-5)
    p.add_argument("--lr-merger", type=float, default=5e-5)
    p.add_argument("--lr-head", type=float, default=1e-3, help="分类头学习率")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--language-tuning", choices=("lora", "frozen"), default="lora",
                   help="语言模型微调方式：注意力 LoRA 或完全冻结。")
    p.add_argument("--vision-tuning", choices=("full", "frozen", "lora"), default="full",
                   help="视觉主干微调方式：全量、冻结或注意力 LoRA。三种模式均训练 merger 和分类头。")
    p.add_argument("--load-in-4bit", action="store_true",
                   help="仅量化语言模型，需要 CUDA 和 bitsandbytes。")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--best-metric", choices=["acc", "uf1", "uar"], default="acc")
    p.add_argument("--no-balanced-sampling", dest="balanced_sampling", action="store_false")
    p.set_defaults(balanced_sampling=True)
    p.add_argument("--class-loss-power", type=float, default=1.0,
                   help="仅用于均衡采样。设为 1 时各类别等概率，设为 0 时各样本等概率")
    p.add_argument("--adam-eps", type=float, default=1e-6)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--skip-nonfinite-batches", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--nan-stop-patience", type=int, default=3)
    p.add_argument("--empty-cache-every", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every-iters", type=int, default=200)
    p.add_argument("--early-stop-patience", type=int, default=0)
    p.add_argument("--max-eval-batches", type=int, default=0)
    p.add_argument("--perfect-val-acc-stop", type=float, default=1.0)
    p.add_argument("--save-checkpoints", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--checkpoint-dir", default=None, help="待评估的分类检查点目录")
    p.add_argument("--eval-only", action="store_true", help="加载检查点，仅执行评估")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")


def parse_training_args(p):
    a = p.parse_args()
    if a.num_frames < 2 or a.num_frames % 2 or a.image_size < 28 or a.image_size % 28:
        p.error("--num-frames 必须为正偶数，--image-size 必须为 28 的正整数倍。")
    if min(a.batch_size, a.grad_accum_steps, a.lora_rank) < 1:
        p.error("批量大小、梯度累积步数和 LoRA 秩必须为正数。")
    if a.eval_batch_size is None:
        a.eval_batch_size = a.batch_size
    if a.eval_batch_size < 1 or a.num_workers < 0:
        p.error("评估批量大小必须为正数，数据加载进程数不能为负数。")
    if a.sampled_fps <= 0:
        p.error("--sampled-fps 必须为正数。")
    if a.max_grad_norm <= 0:
        p.error("最大梯度范数必须为正数。")
    if bool(a.checkpoint_dir) != bool(a.eval_only):
        p.error("--checkpoint-dir 和 --eval-only 需要同时使用。")
    return a


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint_config(args, emotions):
    metadata = json.loads((Path(args.checkpoint_dir) / "run_config.json").read_text(encoding="utf-8"))
    saved = metadata["args"]
    scheme = saved.get("clip_scheme", saved.get("au_variant", "none"))
    if scheme not in MODEL_TYPES or metadata.get("model_type") != MODEL_TYPES[scheme]:
        raise ValueError("检查点的模型类型不支持或与动作监督方案不一致。")
    if getattr(args, "clip_scheme", "none") not in (None, scheme):
        raise ValueError(f"当前方案与检查点 {MODEL_TYPES[scheme]} 不一致。")
    if metadata["class_names"] != class_names_by_id(emotions):
        raise ValueError("检查点的类别或类别顺序与当前数据集不一致。")
    # 复评沿用模型和输入配置，数据与输出路径由本次命令指定。
    if hasattr(args, "clip_scheme"):
        args.clip_scheme = scheme
    args.instruction = metadata["instruction"]
    if scheme == "b":
        args.vision_config = metadata["vision_config"]
    for key in ("model_name", "num_frames", "image_size", "sampled_fps",
                "vision_tuning", "language_tuning", "load_in_4bit"):
        setattr(args, key, saved[key])
    args.revision = metadata.get("base_commit") or saved["revision"]
    if args.precision == "auto":
        args.precision = saved["precision"]
    return metadata


def prepare_training(args, emotions):
    metadata = load_checkpoint_config(args, emotions) if args.checkpoint_dir else None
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


def compute_metrics_from_confusion(cm):
    cm = np.asarray(cm, dtype=np.float64)
    total = cm.sum()
    correct = np.trace(cm)
    acc = correct / max(total, 1.0)

    recalls = []
    f1s = []
    # 行对应真实类别，列对应预测类别。
    for cls_idx in range(len(cm)):
        tp = cm[cls_idx, cls_idx]
        row_sum = cm[cls_idx, :].sum()
        col_sum = cm[:, cls_idx].sum()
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
    size = len(emotions)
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
        "num_samples": len(result["targets"]),
        "confusion_matrix_labels": class_names_by_id(emotions),
    }
    with open(os.path.join(result_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def build_train_sampler(dataset, args, num_classes):
    labels = dataset.get_labels()
    counts = np.bincount(labels, minlength=num_classes)
    num_samples = args.max_train_iters * args.batch_size if args.max_train_iters > 0 else len(dataset)
    print("训练样本数", counts.tolist(), "均衡采样", args.balanced_sampling)

    # 动作监督的采样顺序独立于分类头初始化和模板抽取。
    generator = None
    if getattr(dataset, "actions", None) is not None:
        generator = torch.Generator().manual_seed(args.seed)
    if args.balanced_sampling:
        # 类别权重只影响采样概率，分类损失仍按样本等权计算。
        safe_counts = np.maximum(counts, 1.0)
        weights = np.power(safe_counts.sum() / (num_classes * safe_counts), args.class_loss_power)
        weights = (weights / max(weights.mean(), 1e-8)).astype(np.float32)
        print("采样权重", weights.tolist())
        sample_weights = torch.tensor(weights[labels], dtype=torch.double)
        sampler = data.WeightedRandomSampler(sample_weights, num_samples=num_samples, replacement=True,
                                             generator=generator)
    elif args.max_train_iters > 0:
        sampler = data.RandomSampler(dataset, replacement=True, num_samples=num_samples, generator=generator)
    elif generator is not None:
        sampler = data.RandomSampler(dataset, generator=generator)
    else:
        return None

    # DataLoader 和候选窗口共用同一份索引，只提前采样索引，不预加载视频。
    return list(sampler) if generator is not None else sampler


def move_to_device(inputs, device):
    moved = {}
    for key, value in inputs.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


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
                sample_ids=[item["sample_id"] for item in batch])


def class_names_by_id(emotions):
    return sorted(emotions, key=emotions.get)


def build_instruction(emotions, args=None):
    if getattr(args, "instruction", None):
        return args.instruction
    scheme = getattr(args, "clip_scheme", None)
    if scheme == "b":
        return (
            "Describe the subtle facial movements occurring in this video.\n"
            "Identify which facial regions move and how they change."
        )
    names = list(emotions)
    choices = ", ".join([*names[:-1], "or " + names[-1]])
    if scheme == "a":
        return (
            "Identify the subtle facial movements in this video and use them to determine the expressed emotion.\n"
            f"Choose one category: {choices}."
        )
    return (
        "A complete facial micro-expression clip is provided as sampled video frames. "
        "Which micro-expression is shown in this clip? "
        f"Choose one category: {choices}. "
        "State only the final category."
    )


def make_messages(instruction):
    return [{"role": "user", "content": [
        {"type": "video", "video": "already_sampled_clip"},
        {"type": "text", "text": instruction},
    ]}]


def build_classification_inputs(videos, processor, args, emotions):
    # 视频侧只提供固定指令，序列在 assistant 的回答起点结束。
    messages = make_messages(build_instruction(emotions, args))
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt] * len(videos), videos=videos, fps=args.sampled_fps, padding=True,
                       return_tensors="pt", do_resize=False, input_data_format="channels_last")
    return move_to_device(inputs, args.device)


def build_action_inputs(texts, processor, device):
    # 与视频侧共用左填充，完整英文句子直接分词，以句末标点作为读出位置。
    inputs = processor.tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt")
    return move_to_device(inputs, device)


def amp_context(args):
    if args.precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(device_type=torch.device(args.device).type, dtype=compute_dtype(args))


def make_optimizer(model, args):
    base = get_qwenvl_model(model)
    merger = list(base.visual.merger.parameters())
    merger_ids = {id(p) for p in merger}
    vision = [p for p in base.visual.parameters() if p.requires_grad and id(p) not in merger_ids]
    lora = [p for p in base.model.parameters() if p.requires_grad]
    groups = [
        {"params": merger, "lr": args.lr_merger},
        {"params": base.get_output_embeddings().parameters(), "lr": args.lr_head},
    ]
    if lora:
        groups.insert(0, {"params": lora, "lr": args.lr_lora})
    if vision:
        groups.append({"params": vision, "lr": args.lr_vision})
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay, eps=args.adam_eps)


def save_checkpoint(model, processor, args, run_name, checkpoint_label, emotions):
    path = Path(args.output_dir) / run_name.replace("/", "_") / str(checkpoint_label)
    path.mkdir(parents=True, exist_ok=True)
    if isinstance(model, PeftModel):
        model.save_pretrained(path, save_embedding_layers=False)
    processor.save_pretrained(path)
    base = get_qwenvl_model(model)
    # 视觉 LoRA 随 adapter 保存，非全量模式的 visual.pt 只需保存 merger。
    visual = base.visual if args.vision_tuning == "full" else base.visual.merger
    torch.save({k: v.detach().cpu() for k, v in visual.state_dict().items()}, path / "visual.pt")
    torch.save(base.get_output_embeddings().state_dict(), path / "classifier.pt")
    scheme = getattr(args, "clip_scheme", "none")
    metadata = dict(model_type=MODEL_TYPES[scheme], args=vars(args), loso=run_name, checkpoint_label=checkpoint_label,
                    class_names=class_names_by_id(emotions), instruction=build_instruction(emotions, args),
                    base_commit=getattr(base.config, "_commit_hash", None))
    if scheme != "none":
        alignment = dict(
            temperature=AU_TEMPERATURE, direction="video_to_text", pooling="last_token", normalization="l2",
            text_input="plain_sentence_without_special_tokens", candidates="unique_action_sets_per_update",
            template_sampling="uniform_per_action_set_per_update", seed=args.seed,
        )
        if args.clip_weight is None:
            alignment.update(weighting="progressive", progress="completed_updates / planned_updates",
                             loss="p * CE + (2 - p) * AU")
        else:
            alignment.update(weighting="fixed", ce_weight=1.0, au_weight=args.clip_weight,
                             loss=f"CE + {args.clip_weight} * AU")
        metadata["au_alignment"] = alignment
    if scheme == "b":
        metadata["vision_config"] = base.visual.config.to_dict()
    (path / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def action_loss(video_features, text_features, targets):
    # 单向视频到文本。多段视频可以共享同一正列，两侧都保留梯度。
    video = F.normalize(video_features.float(), dim=-1)
    text = F.normalize(text_features.float(), dim=-1)
    return F.cross_entropy((video @ text.T) / AU_TEMPERATURE, targets)


def get_loss_weights(progress, clip_weight):
    if clip_weight is None:
        return progress, 2 - progress
    return 1.0, clip_weight


def joint_loss(model, inputs, labels, action_inputs, targets, w_ce, w_au, args):
    with amp_context(args):
        logits, video = forward_fusion(model, inputs, return_features=True)
        # 窗口内只共享分词结果，每个微批次重新编码，反传后即可释放计算图。
        text = encode_action_texts(model, action_inputs)
        ce = F.cross_entropy(logits, labels)
    au = action_loss(video, text, targets)
    loss = w_au * au
    # 分类权重为零时不连接分类头，避免 AdamW 对它施加权重衰减。
    if w_ce > 0:
        loss = loss + w_ce * ce
    return loss, ce.detach(), au.detach()


def train_one_epoch(loader, model, processor, optimizer, args, emotions, eval_callback=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16" and torch.device(args.device).type == "cuda")
    params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
    total_iters = min(len(loader), args.max_train_iters) if args.max_train_iters > 0 else len(loader)
    total_loss, total_steps, skipped, failures, pending = 0.0, 0, 0, 0, 0
    reason, last_iter = "completed", 0
    next_eval = args.eval_every_iters if args.eval_every_iters > 0 else None
    with_au = getattr(loader.dataset, "actions", None) is not None
    updates, skip_until = 0, 0
    if with_au:
        template_rng = random.Random(args.seed)
        total_updates = math.ceil(total_iters / args.grad_accum_steps)
        window_size = args.batch_size * args.grad_accum_steps
    for step, batch in enumerate(loader, 1):
        if step > total_iters:
            break
        if step <= skip_until:
            skipped += 1
            continue
        if with_au and pending == 0:
            window_loss_start, window_steps_start = total_loss, total_steps
        if not with_au:
            last_iter = step
        try:
            inputs = build_classification_inputs(batch["videos"], processor, args, emotions)
            labels = batch["labels"].to(args.device)
            if with_au:
                if pending == 0:
                    start = (step - 1) * args.batch_size
                    indices = loader.sampler[start:start + window_size]
                    texts, columns = loader.dataset.get_au_candidates(indices, template_rng)
                    action_inputs = build_action_inputs(texts, processor, args.device)
                    targets = torch.tensor(columns, device=args.device)
                    w_ce, w_au = get_loss_weights(updates / total_updates, args.clip_weight)
                offset = pending * args.batch_size
                loss, ce, au = joint_loss(model, inputs, labels, action_inputs,
                                          targets[offset:offset + len(labels)], w_ce, w_au, args)
            else:
                with amp_context(args):
                    loss = F.cross_entropy(forward_fusion(model, inputs), labels)
            if not torch.isfinite(loss.detach()):
                raise FloatingPointError("训练损失出现非有限值")
            scaler.scale(loss / args.grad_accum_steps).backward()
            pending += 1
            value = loss.item()
            del loss, inputs, labels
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
                    raise FloatingPointError("梯度范数出现非有限值")
                scaler.step(optimizer)
                scaler.update()
                updates += 1
                last_iter = step
                optimizer.zero_grad(set_to_none=True)
                pending = 0
            if did_step or not with_au:
                failures = 0
            total_loss += value
            total_steps += 1
            if args.log_every > 0 and (step == 1 or step % args.log_every == 0):
                details = f"ce={value:.4f}"
                if with_au:
                    # 固定权重保留用户指定的精度，避免小权重在日志中显示为零。
                    au_weight_text = f"{w_au:.6f}" if args.clip_weight is None else str(w_au)
                    details = (f"total={value:.4f} ce={ce.item():.4f} au={au.item():.4f} K={len(texts)} "
                               f"w_ce={w_ce:.6f} w_au={au_weight_text} updates={updates}")
                print(f"iter={step}/{total_iters} loss={total_loss/total_steps:.4f} {details} skipped={skipped}", flush=True)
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
            # 已完成参数更新后，验证或保存失败不能当作训练窗口被跳过。
            if not args.skip_nonfinite_batches or (with_au and last_iter == step):
                raise
            if with_au:
                # 梯度和损失统计一起回退，下个窗口再重新构造候选。
                skipped += total_steps - window_steps_start
                total_loss, total_steps = window_loss_start, window_steps_start
                skip_until = math.ceil(step / args.grad_accum_steps) * args.grad_accum_steps
            optimizer.zero_grad(set_to_none=True)
            pending = 0
            skipped += 1
            failures += 1
            loss = inputs = labels = None
            print(f"iter={step} skipped: {type(exc).__name__}: {exc}", flush=True)
            cleanup_cuda()
            if args.nan_stop_patience > 0 and failures >= args.nan_stop_patience:
                reason = "unstable"
                break
    optimizer.zero_grad(set_to_none=True)
    if total_steps == 0:
        raise RuntimeError("没有成功完成的训练批次，请检查显存占用和训练数据。")
    return total_loss / total_steps, reason, last_iter


@torch.no_grad()
def evaluate(loader, model, processor, args, emotions, split_name="val"):
    model.eval()
    if getattr(args, "clip_scheme", None) == "b" and not isinstance(model, VisionClassifier):
        with vision_only(model) as visual:
            return evaluate_batches(loader, visual, processor.image_processor, args, emotions, split_name)
    return evaluate_batches(loader, model, processor, args, emotions, split_name)


def evaluate_batches(loader, model, processor, args, emotions, split_name):
    preds, targets, samples = [], [], []
    for step, batch in enumerate(loader):
        if args.max_eval_batches > 0 and step >= args.max_eval_batches:
            break
        if isinstance(model, VisionClassifier):
            inputs = processor(images=None, videos=batch["videos"], return_tensors="pt",
                               do_resize=False, input_data_format="channels_last")
            inputs = move_to_device(inputs, args.device)
            with amp_context(args):
                logits = model(**inputs)
        else:
            inputs = build_classification_inputs(batch["videos"], processor, args, emotions)
            with amp_context(args):
                logits = forward_fusion(model, inputs)
        batch_preds = logits.argmax(dim=-1).tolist()
        batch_targets = batch["labels"].tolist()
        preds.extend(batch_preds)
        targets.extend(batch_targets)
        for sample_id, gt, pred in zip(batch["sample_ids"], batch_targets, batch_preds):
            samples.append(dict(sample_id=sample_id, target=int(gt), prediction=int(pred)))
            if len(samples) <= 3:
                print(f"[{split_name}] GT={gt} PRED={pred}", flush=True)
    if not targets:
        raise ValueError("评估集为空。")
    # 固定类别顺序，确保单折缺少某个类别时矩阵维度不变。
    size = len(emotions)
    cm = confusion_matrix(targets, preds, labels=range(size))
    metrics = compute_metrics_from_confusion(cm)
    print(f"{split_name}: acc={metrics['acc']*100:.3f}% "
          f"UF1={metrics['uf1']*100:.3f}% UAR={metrics['uar']*100:.3f}%")
    display_labels = ",".join(class_names_by_id(emotions))
    print(f"confusion_matrix_{size}x{size} [{display_labels}]:\n", cm)
    return dict(metrics=metrics, confusion_matrix=cm.astype(np.int64), preds=preds,
                targets=targets, samples=samples)


def seed_worker(_):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def run_split(args, run_name, train_ds, val_ds, emotions):
    common = dict(num_workers=args.num_workers, pin_memory=torch.device(args.device).type == "cuda",
                  collate_fn=collate_fn, worker_init_fn=seed_worker)
    val_loader = data.DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, **common)
    model, processor = build_model_and_processor(args, len(emotions))
    if args.eval_only:
        result = evaluate(val_loader, model, processor, args, emotions)
        save_eval_result(args.output_dir, run_name, "eval_only", result, emotions)
        del model, processor
        cleanup_cuda()
        return dict(loso=run_name, best_iter="eval_only", **result)
    sampler = build_train_sampler(train_ds, args, len(emotions))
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
                  confusion_matrix=best_result["confusion_matrix"],
                  num_samples=len(best_result["targets"]))
    del model, processor, optimizer, train_loader, val_loader
    cleanup_cuda()
    return result
