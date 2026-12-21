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
from common.train import (
    action_units_nouns, add_training_arguments, build_answer_from_template,
    build_instruction, build_model_and_processor, collate_fn, evaluate, parse_training_args,
    prepare_training, read_clip_frames, run_split, save_eval_result,
)


EMOTIONS = {
    "anger": (0, ("angry",)),
    "contempt": (1, ("contemptuous",)),
    "disgust": (2, ("disgusted",)),
    "fear": (3, ("fearful", "afraid")),
    "happiness": (4, ("happy",)),
    "sadness": (5, ("sad",)),
    "surprise": (6, ("surprised",)),
}
CLASS_NAMES = tuple(EMOTIONS)


def describe_aus(value):
    descriptions = []
    for token in value.split("+"):
        prefix, number = re.fullmatch(r"([A-Z]*)(\d+)", token).groups()
        description = action_units_nouns[int(number)]
        if prefix in ("L", "R"):
            side = "left" if prefix == "L" else "right"
            description = f"{description} on the {side}"
        descriptions.append(description)
    return " and ".join(descriptions)


def read_split(args, split):
    if split == "train" and not args.au_description_json:
        # 官方标注还包含动作描述符 AD31、AD38、AD39 和头部动作 M57、M58。
        action_units_nouns.update({31: "clenched jaw", 39: "compressed nostrils",
                                   57: "forward head movement", 58: "backward head movement"})
    return [(clip, row.Subject, row.EmotionId, describe_aus(row.AU) if split == "train" else None)
            for clip, row in read_annotations(args.annotation_dir, split)]


def split_train_subjects(rows, val_subjects=None):
    # 训练时用固定种子划分，独立评估时沿用检查点中的验证被试名单。
    if val_subjects is None:
        subjects = sorted({subject for _, subject, _, _ in rows})
        if len(subjects) < 2:
            raise ValueError("按被试划分训练集与验证集至少需要两名被试。")
        val_subjects = random.Random(42).sample(subjects, max(1, round(len(subjects) * 0.1)))
    held_out = set(val_subjects)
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
    def __init__(self, args, rows, training=False):
        self.image_size = args.image_size
        self.training = training
        self.samples = []
        for clip, _, label, au_text in rows:
            paths = sample_frames(Path(args.data_root) / clip, args.num_frames)
            self.samples.append((clip, label, paths, au_text))

    def __len__(self):
        return len(self.samples)

    def get_labels(self):
        return [label for _, label, _, _ in self.samples]

    def __getitem__(self, index):
        clip, label, paths, au_text = self.samples[index]
        emotion = CLASS_NAMES[label]
        answer = (build_answer_from_template(au_text, emotion, randomize=self.training)
                  if au_text is not None else emotion)
        return dict(video=read_clip_frames(paths, self.image_size), label=label, emotion=emotion,
                    sample_id=clip, answer=answer)


def train(args):
    train_rows, val_rows, args.val_subjects = split_train_subjects(read_split(args, "train"))
    print(f"DFME 训练样本 {len(train_rows)}，验证样本 {len(val_rows)}")
    print(json.dumps(dict(arguments=vars(args), instruction=build_instruction(EMOTIONS)),
                     ensure_ascii=False, indent=2), flush=True)
    train_ds = DFMEDataset(args, train_rows, training=True)
    val_ds = DFMEDataset(args, val_rows)
    return run_split(args, "DFME", train_ds, val_ds, EMOTIONS)


def evaluate_splits(args, metadata, eval_split="test"):
    if metadata.get("class_names") != list(CLASS_NAMES):
        raise ValueError("测试需要使用 DFME 七分类 checkpoint。")
    model, processor = build_model_and_processor(args)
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
    parser.add_argument("--output-dir", default="./checkpoints/dfme_qwen25vl_au_sft")
    parser.add_argument("--test-after-training", action="store_true", help="训练结束后用最佳 checkpoint 评估 Test A 和 Test B")
    parser.add_argument("--eval-split", choices=("train", "val", "testA", "testB", "test"), default="test",
                        help="仅用于 --eval-only，默认 test 同时评估 Test A 和 Test B")
    add_training_arguments(parser)
    parser.set_defaults(best_metric="uf1")
    args = parse_training_args(parser)
    if args.test_after_training and not args.save_checkpoints:
        parser.error("--test-after-training 需要保存 checkpoint。")
    metadata = prepare_training(args)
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
            evaluate_splits(args, prepare_training(args))


if __name__ == "__main__":
    main()
