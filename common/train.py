"""微表情视频分类共用的训练和评估函数。"""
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
from sklearn.metrics import accuracy_score, confusion_matrix

from .model import build_model_and_processor


def add_training_arguments(p):
    p.add_argument("--model-name", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--revision", default="main")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--num-frames", type=int, default=12)
    p.add_argument("--max-train-iters", type=int, default=6000,
                   help="Number of microbatches, as in the original script; <=0 means one data pass.")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr-vision", type=float, default=1e-5)
    p.add_argument("--lr-head", type=float, default=1e-3, help="分类头学习率")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--vision-tuning", choices=("full", "frozen", "lora"), default="full",
                   help="视觉主干可全量训练、冻结或使用注意力 LoRA，三种模式均训练分类头。")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--best-metric", choices=["acc", "uf1", "uar"], default="acc")
    p.add_argument("--no-balanced-sampling", dest="balanced_sampling", action="store_false")
    p.set_defaults(balanced_sampling=True)
    p.add_argument("--class-loss-power", type=float, default=1.0, help="类别权重指数，仅用于均衡采样")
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
    p.add_argument("--checkpoint-dir", default=None,
                   help="A NEW native-video checkpoint for --eval-only, not an old LAQ checkpoint.")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")


def parse_training_args(p):
    a = p.parse_args()
    if a.num_frames < 2 or a.num_frames % 2 or a.image_size < 28 or a.image_size % 28:
        p.error("num-frames must be even and >=2; image-size must be a positive multiple of 28.")
    if min(a.batch_size, a.grad_accum_steps, a.lora_rank) < 1:
        p.error("批量大小、梯度累积步数和 LoRA 秩必须为正数。")
    if a.eval_batch_size is None:
        a.eval_batch_size = a.batch_size
    if a.eval_batch_size < 1 or a.num_workers < 0:
        p.error("评估批量大小必须为正数，数据加载进程数不能为负数。")
    if a.max_grad_norm <= 0:
        p.error("最大梯度范数必须为正数。")
    if bool(a.checkpoint_dir) != bool(a.eval_only):
        p.error("Use --checkpoint-dir together with --eval-only.")
    return a


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_training(args):
    metadata = None
    if args.checkpoint_dir:
        metadata = json.loads((Path(args.checkpoint_dir) / "run_config.json").read_text(encoding="utf-8"))
        # 从检查点恢复模型与输入设置，数据和输出路径取自本次命令。
        for key in ("model_name", "revision", "num_frames", "image_size", "vision_tuning"):
            setattr(args, key, metadata["args"][key])
        args.revision = metadata.get("base_commit") or args.revision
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


def parse_emotion_prediction(text, emotions):
    """优先解析明确结论，类别缺失或互相矛盾时返回 -1。"""
    text = text.lower().replace("’", "'")
    text = re.sub(r"[*_`]+", "", text)  # 兼容生成答案中的 Markdown 强调。
    categories = {name: index for index, name in enumerate(emotions)}
    emotion_pattern = r"\b(?:" + "|".join(map(re.escape, categories)) + r")\b"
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
        "confusion_matrix_labels": [*emotions, "unknown_pred"],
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


def build_video_inputs(videos, processor, device):
    # 视频帧在读取时已缩放，沿用 Qwen 的归一化和分块方式。
    return processor(images=None, videos=videos, do_resize=False, input_data_format="channels_last",
                     return_tensors="pt").to(device)


def compute_dtype(args):
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]


def amp_context(args):
    if args.precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(device_type=torch.device(args.device).type, dtype=compute_dtype(args))


def make_optimizer(model, args):
    groups = [{"params": model.classifier.parameters(), "lr": args.lr_head}]
    vision = [p for p in model.visual.parameters() if p.requires_grad]
    if vision:
        groups.append({"params": vision, "lr": args.lr_vision})
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay, eps=args.adam_eps)


def save_checkpoint(model, args, run_name, checkpoint_label, emotions):
    path = Path(args.output_dir) / run_name.replace("/", "_") / str(checkpoint_label)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.classifier.state_dict(), path / "classifier.pt")
    if args.vision_tuning == "full":
        torch.save({k: v.detach().cpu() for k, v in model.visual.state_dict().items()}, path / "visual.pt")
    elif args.vision_tuning == "lora":
        model.visual.save_pretrained(path, save_embedding_layers=False)
    metadata = dict(args=vars(args), loso=run_name, checkpoint_label=checkpoint_label,
                    class_names=emotions, base_commit=getattr(model.visual.config, "_commit_hash", None))
    (path / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def train_one_epoch(loader, model, processor, optimizer, args, eval_callback=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16" and torch.device(args.device).type == "cuda")
    params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
    total_iters = min(len(loader), args.max_train_iters) if args.max_train_iters > 0 else len(loader)
    total_loss, total_steps, skipped, failures, pending = 0.0, 0, 0, 0, 0
    reason, last_iter = "completed", 0
    next_eval = args.eval_every_iters if args.eval_every_iters > 0 else None
    for step, batch in enumerate(loader, 1):
        if step > total_iters:
            break
        last_iter = step
        try:
            inputs = build_video_inputs(batch["videos"], processor, args.device)
            labels = batch["labels"].to(args.device)
            with amp_context(args):
                loss = nn.functional.cross_entropy(model(**inputs), labels)
            if not torch.isfinite(loss.detach()):
                raise FloatingPointError("分类损失出现非有限值")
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
                    raise FloatingPointError("Nonfinite gradient norm")
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
            failures = 0
            total_loss += value
            total_steps += 1
            if args.log_every > 0 and (step == 1 or step % args.log_every == 0):
                print(f"iter={step}/{total_iters} loss={total_loss/total_steps:.4f} ce={value:.4f} skipped={skipped}", flush=True)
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
            loss = inputs = labels = None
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
        inputs = build_video_inputs(batch["videos"], processor, args.device)
        with amp_context(args):
            batch_preds = model(**inputs).argmax(dim=-1).tolist()
        batch_targets = batch["labels"].tolist()
        preds.extend(batch_preds)
        targets.extend(batch_targets)
        for sample_id, gt, pred in zip(batch["sample_ids"], batch_targets, batch_preds):
            samples.append(dict(sample_id=sample_id, target=int(gt), prediction=int(pred)))
            if len(samples) <= 3:
                print(f"[{split_name}] GT={gt} PRED={pred}", flush=True)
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
    display_labels = ",".join([*emotions, "unknown"])
    print(f"confusion_matrix_{size}x{size} [{display_labels}]:\n", cm)
    return dict(metrics=metrics, confusion_matrix=cm.astype(np.int64), preds=preds,
                targets=targets, samples=samples, unknown=int(unknown))


def seed_worker(_):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def run_split(args, run_name, train_ds, val_ds, emotions):
    counts, weights = compute_class_weights(train_ds.get_labels(), len(emotions), power=args.class_loss_power)
    print("训练样本数", counts.tolist(), "采样权重", weights.tolist(), "均衡采样", args.balanced_sampling)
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
                save_checkpoint(model, args, run_name, label, emotions)
            save_eval_result(args.output_dir, run_name, label, result, emotions)
            print(f"new best: {run_name} iter={global_iter} {args.best_metric}={result['metrics'][args.best_metric]:.6f}")
            return args.perfect_val_acc_stop > 0 and result["metrics"]["acc"] >= args.perfect_val_acc_stop
        bad_evals += 1
        return args.early_stop_patience > 0 and bad_evals >= args.early_stop_patience

    train_loss, reason, last_iter = train_one_epoch(train_loader, model, processor, optimizer, args, run_eval_at_iter)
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
