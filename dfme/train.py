"""按 DFME 官方标注和 CCAC 固定划分训练七分类模型。"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .annotations import read_annotations
from common.model import build_model_and_processor
from common.train import (
    add_training_arguments, collate_fn, evaluate, parse_training_args,
    prepare_training, read_clip_frames, run_split, save_eval_result,
)


CLASS_NAMES = ("anger", "contempt", "disgust", "fear", "happiness", "sadness", "surprise")


def read_split(args, split):
    return [(clip, row.Subject, row.EmotionId) for clip, row in read_annotations(args.annotation_dir, split)]


def split_train_subjects(rows):
    # 固定划分独立于训练随机种子，便于跨实验沿用同一组验证被试。
    subjects = sorted({subject for _, subject, _ in rows})
    if len(subjects) < 2:
        raise ValueError("按被试划分训练集与验证集至少需要两名被试。")
    held_out = set(random.Random(42).sample(subjects, max(1, round(len(subjects) * 0.1))))
    train = [row for row in rows if row[1] not in held_out]
    val = [row for row in rows if row[1] in held_out]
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
    def __init__(self, args, rows):
        self.image_size = args.image_size
        self.samples = []
        for clip, _, label in rows:
            paths = sample_frames(Path(args.data_root) / clip, args.num_frames)
            self.samples.append((clip, label, paths))

    def __len__(self):
        return len(self.samples)

    def get_labels(self):
        return [label for _, label, _ in self.samples]

    def __getitem__(self, index):
        clip, label, paths = self.samples[index]
        return dict(video=read_clip_frames(paths, self.image_size), label=label, sample_id=clip)


def train(args):
    train_rows, val_rows, args.val_subjects = split_train_subjects(read_split(args, "train"))
    print(f"DFME 训练样本 {len(train_rows)}，验证样本 {len(val_rows)}")
    print(json.dumps(dict(arguments=vars(args)), ensure_ascii=False, indent=2), flush=True)
    train_ds = DFMEDataset(args, train_rows)
    val_ds = DFMEDataset(args, val_rows)
    return run_split(args, "DFME", train_ds, val_ds, CLASS_NAMES)


def evaluate_tests(args, metadata):
    if metadata.get("class_names") != list(CLASS_NAMES):
        raise ValueError("测试需要使用 DFME 七分类 checkpoint。")
    model, processor = build_model_and_processor(args, len(CLASS_NAMES))
    # 验证时可限制批数，正式测试覆盖对应标注表中的全部样本。
    args.max_eval_batches = 0
    for split in ("testA", "testB"):
        dataset = DFMEDataset(args, read_split(args, split))
        loader = DataLoader(dataset, batch_size=args.eval_batch_size, num_workers=args.num_workers,
                            pin_memory=torch.device(args.device).type == "cuda", collate_fn=collate_fn)
        result = evaluate(loader, model, processor, args, CLASS_NAMES, split_name=split)
        save_eval_result(args.output_dir, "DFME", str(Path(args.checkpoint_dir).resolve()),
                         result, CLASS_NAMES, split=split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="帧根目录，官方数据按 划分/片段/帧图像 存放")
    parser.add_argument("--annotation-dir", required=True, help="存放三份 DFME 官方 Excel 标注的目录")
    parser.add_argument("--output-dir", default="./checkpoints/dfme_qwen25vl_au_sft")
    parser.add_argument("--test-after-training", action="store_true", help="训练结束后用最佳 checkpoint 评估 Test A 和 Test B")
    add_training_arguments(parser)
    parser.set_defaults(best_metric="uf1")
    args = parse_training_args(parser)
    if args.test_after_training and not args.save_checkpoints:
        parser.error("--test-after-training 需要保存 checkpoint。")
    metadata = prepare_training(args)
    if args.eval_only:
        evaluate_tests(args, metadata)
        return
    result = train(args)
    if args.save_checkpoints:
        checkpoint = Path(args.output_dir) / "DFME" / f"iter_{result['best_iter']}"
        print(f"验证集最佳 checkpoint：{checkpoint}")
        if args.test_after_training:
            args.checkpoint_dir = str(checkpoint)
            args.eval_only = True
            evaluate_tests(args, prepare_training(args))


if __name__ == "__main__":
    main()
