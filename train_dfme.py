"""按 CCAC 固定划分训练 DFME 七分类模型，使用 MER-CLIP 的样本和 AU 清单。"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from train_common import (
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


def read_labels(path):
    labels = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        clip, label = line.rsplit(maxsplit=1)
        labels[clip] = int(label)
    return labels


def split_train_subjects(labels):
    # 固定划分独立于训练随机种子，便于跨实验沿用同一组验证被试。
    subjects = {clip: Path(clip).name.split("-", 1)[0] for clip in labels}
    unique = sorted(set(subjects.values()))
    if len(unique) < 2:
        raise ValueError("按被试划分训练集与验证集至少需要两名被试。")
    held_out = set(random.Random(42).sample(unique, max(1, round(len(unique) * 0.1))))
    train = {clip: label for clip, label in labels.items() if subjects[clip] not in held_out}
    val = {clip: label for clip, label in labels.items() if subjects[clip] in held_out}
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
    def __init__(self, args, labels, au_labels, training=False):
        self.image_size = args.image_size
        self.training = training
        self.samples = []
        for clip, label in labels.items():
            paths = sample_frames(Path(args.data_root) / clip, args.num_frames)
            au_text = action_units_nouns[au_labels[clip]] if au_labels is not None else None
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
    annotation_dir = Path(args.annotation_dir)
    labels = read_labels(annotation_dir / "train_dfme_ccac_7class_emolabel_list.txt")
    au_labels = read_labels(annotation_dir / "train_dfme_ccac_AUlabel_list.txt")
    if not args.au_description_json:
        # 每行是一组动作的文字描述，清单中的编号从 0 开始。
        descriptions = (annotation_dir / "AUlabel_map.txt").read_text(encoding="utf-8-sig").splitlines()
        action_units_nouns.clear()
        action_units_nouns.update(enumerate(descriptions))
    train_labels, val_labels, args.val_subjects = split_train_subjects(labels)
    print(f"DFME 训练样本 {len(train_labels)}，验证样本 {len(val_labels)}")
    print(json.dumps(dict(arguments=vars(args), instruction=build_instruction(EMOTIONS)),
                     ensure_ascii=False, indent=2), flush=True)
    train_ds = DFMEDataset(args, train_labels, au_labels, training=True)
    val_ds = DFMEDataset(args, val_labels, au_labels)
    return run_split(args, "DFME", train_ds, val_ds, EMOTIONS)


def evaluate_tests(args, metadata):
    if metadata.get("class_names") != list(CLASS_NAMES):
        raise ValueError("测试需要使用 DFME 七分类 checkpoint。")
    model, processor = build_model_and_processor(args)
    # 验证时可限制批数，正式测试始终覆盖清单中的全部样本。
    args.max_eval_batches = 0
    for split in ("testA", "testB"):
        labels = read_labels(Path(args.annotation_dir) / f"{split}_dfme_ccac_7class_emolabel_list.txt")
        dataset = DFMEDataset(args, labels, au_labels=None)
        loader = DataLoader(dataset, batch_size=args.eval_batch_size, num_workers=args.num_workers,
                            pin_memory=torch.device(args.device).type == "cuda", collate_fn=collate_fn)
        result = evaluate(loader, model, processor, args, EMOTIONS, split_name=split)
        save_eval_result(args.output_dir, "DFME", str(Path(args.checkpoint_dir).resolve()),
                         result, EMOTIONS, split=split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="帧目录，结构为 类别/片段/帧图像")
    parser.add_argument("--annotation-dir", required=True, help="MER-CLIP 的 data/dfme 清单目录")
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
