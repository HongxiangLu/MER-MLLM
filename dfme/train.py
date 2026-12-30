"""按 DFME 官方标注和 CCAC 固定划分训练七分类模型。"""
import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .annotations import read_annotations
from .au import AU_SOURCE, build_candidates, parse_actions
from common.model import build_model_and_processor
from common.train import (
    add_training_arguments, build_instruction, collate_fn, evaluate, parse_training_args,
    prepare_training, read_clip_frames, run_split, save_eval_result,
)


EMOTIONS = {
    "anger": 0, "contempt": 1, "disgust": 2, "fear": 3, "happiness": 4, "sadness": 5, "surprise": 6,
}


def read_split(args, split):
    return list(read_annotations(args.annotation_dir, split))


def split_train_subjects(rows, val_subjects=None):
    # 训练时用固定种子划分，独立评估时沿用检查点中的验证被试名单。
    if val_subjects is None:
        subjects = sorted({row.Subject for _, row in rows})
        if len(subjects) < 2:
            raise ValueError("按被试划分训练集与验证集至少需要两名被试。")
        val_subjects = random.Random(42).sample(subjects, max(1, round(len(subjects) * 0.1)))
    held_out = set(val_subjects)
    train = [(clip, row) for clip, row in rows if row.Subject not in held_out]
    val = [(clip, row) for clip, row in rows if row.Subject in held_out]
    return train, val, sorted(held_out)


def sample_frames(directory, count):
    # 对片段内已有的帧按自然顺序均匀采样，兼容补零和未补零的文件名。
    paths = sorted(
        (p for p in directory.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}),
        key=lambda p: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)],
    )
    if not paths:
        raise FileNotFoundError(f"片段目录没有图像帧：{directory}")
    return [paths[i] for i in np.linspace(0, len(paths) - 1, count).round().astype(int)]


class DFMEDataset(Dataset):
    def __init__(self, args, rows, *, with_au=False):
        self.image_size = args.image_size
        # 只为划分后的训练子集解析动作，按样本索引查标注时无需读取视频。
        self.actions = [parse_actions(row.AU) for _, row in rows] if with_au else None
        self.samples = []
        for clip, row in rows:
            paths = sample_frames(Path(args.data_root) / clip, args.num_frames)
            self.samples.append((clip, row.EmotionId, paths))

    def __len__(self):
        return len(self.samples)

    def get_labels(self):
        return [label for _, label, _ in self.samples]

    def get_au_candidates(self, indices, rng):
        return build_candidates((self.actions[i] for i in indices), rng)

    def __getitem__(self, index):
        clip, label, paths = self.samples[index]
        return dict(video=read_clip_frames(paths, self.image_size), label=label, sample_id=clip)


def train(args):
    train_rows, val_rows, args.val_subjects = split_train_subjects(read_split(args, "train"))
    with_au = args.clip_scheme in ("a", "b")
    if with_au:
        args.au_source = AU_SOURCE
    print(f"DFME 训练样本 {len(train_rows)}，验证样本 {len(val_rows)}")
    print(json.dumps(dict(arguments=vars(args), instruction=build_instruction(EMOTIONS, args)),
                     ensure_ascii=False, indent=2), flush=True)
    train_ds = DFMEDataset(args, train_rows, with_au=with_au)
    val_ds = DFMEDataset(args, val_rows)
    return run_split(args, "DFME", train_ds, val_ds, EMOTIONS)


def evaluate_splits(args, metadata, eval_split="test"):
    model, processor = build_model_and_processor(args, len(EMOTIONS))
    # 独立评估覆盖整个划分，不受训练期间验证批次上限的影响。
    args.max_eval_batches = 0
    splits = ("testA", "testB") if eval_split == "test" else (eval_split,)
    for split in splits:
        if split in ("train", "val"):
            train_rows, val_rows, _ = split_train_subjects(
                read_split(args, "train"), metadata["args"]["val_subjects"]
            )
            rows = train_rows if split == "train" else val_rows
        else:
            rows = read_split(args, split)
        dataset = DFMEDataset(args, rows)
        loader = DataLoader(dataset, batch_size=args.eval_batch_size, num_workers=args.num_workers,
                            pin_memory=torch.device(args.device).type == "cuda", collate_fn=collate_fn)
        result = evaluate(loader, model, processor, args, EMOTIONS, split_name=split)
        save_eval_result(args.output_dir, "DFME", str(Path(args.checkpoint_dir).resolve()),
                         result, EMOTIONS, split=split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="帧根目录，官方数据按 划分/片段/帧图像 存放")
    parser.add_argument("--annotation-dir", required=True, help="存放三份 DFME 官方 Excel 标注的目录")
    parser.add_argument("--output-dir")
    parser.add_argument("--clip-scheme", "--au-variant", choices=("none", "a", "b"),
                        help="默认 none 沿用 Fusion，a 为动作对齐融合分类，b 为动作对齐纯视觉分类")
    parser.add_argument("--clip-weight", type=float,
                        help="方案 a、b 训练时固定对比损失权重，分类权重为 1。省略时沿用渐进式权重")
    parser.add_argument("--test-after-training", action="store_true", help="训练结束后用最佳 checkpoint 评估 Test A 和 Test B")
    parser.add_argument("--eval-split", choices=("train", "val", "testA", "testB", "test"), default="test",
                        help="仅用于 --eval-only，默认 test 同时评估 Test A 和 Test B")
    add_training_arguments(parser)
    parser.set_defaults(best_metric="uf1")
    args = parse_training_args(parser)
    if args.test_after_training and not args.save_checkpoints:
        parser.error("--test-after-training 需要保存 checkpoint。")
    if args.clip_weight is not None:
        if args.eval_only or args.clip_scheme not in ("a", "b"):
            parser.error("--clip-weight 仅用于训练 --clip-scheme a 或 b。")
        if not math.isfinite(args.clip_weight) or args.clip_weight <= 0:
            parser.error("--clip-weight 必须为有限正数。")
    if not args.eval_only:
        args.clip_scheme = args.clip_scheme or "none"
        if args.clip_scheme == "b" and args.vision_tuning != "full":
            parser.error("方案⑤-B 的纯视觉复评需要完整视觉权重，请使用 --vision-tuning full。")
    metadata = prepare_training(args, EMOTIONS)
    if not args.output_dir:
        suffix = f"clip_{args.clip_scheme}" if args.clip_scheme in ("a", "b") else "fusion"
        args.output_dir = f"./checkpoints/dfme_qwen25vl_{suffix}"
    if args.eval_only:
        evaluate_splits(args, metadata, args.eval_split)
        return
    result = train(args)
    if args.save_checkpoints:
        checkpoint = Path(args.output_dir) / "DFME" / f"iter_{result['best_iter']}"
        print(f"验证集最佳 checkpoint：{checkpoint}")
        if args.test_after_training:
            args.checkpoint_dir = str(checkpoint)
            args.eval_only = True
            evaluate_splits(args, prepare_training(args, EMOTIONS))


if __name__ == "__main__":
    main()
