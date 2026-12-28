"""用 Qwen2.5-VL 按留一被试法对 CAS(ME)³ 微表情片段进行三分类。"""
import argparse
import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch.utils.data as data

from common.train import (
    add_training_arguments, build_instruction, class_names_by_id, compute_metrics_from_confusion,
    parse_training_args, prepare_training, read_clip_frames, run_split, set_seed,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="/home/yicheng/CASME3_ME_all/")
    p.add_argument("--label-file", default="cas(me)3_part_A_ME_label_JpgIndex_v1.xls")
    p.add_argument("--output-dir", default="./checkpoints/casme3_qwen25vl_fusion")
    p.add_argument("--loso", default="CASME3/spNO.1")
    p.add_argument("--run-all-loso", action="store_true")
    p.add_argument("--loso-shard-rank", type=int, default=int(os.environ.get("LOSO_SHARD_RANK", 0)))
    p.add_argument("--loso-shard-world-size", type=int, default=int(os.environ.get("LOSO_SHARD_WORLD_SIZE", 1)))
    p.add_argument("--gpu-ids", default="")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    add_training_arguments(p)
    a = parse_training_args(p)
    if a.eval_only and a.run_all_loso:
        p.error("Evaluate a checkpoint on its own --loso subject, not --run-all-loso.")
    return a


CASME3_LOSO = [
    "CASME3/spNO.1", "CASME3/spNO.10", "CASME3/spNO.11", "CASME3/spNO.12",
    "CASME3/spNO.13", "CASME3/spNO.138", "CASME3/spNO.139", "CASME3/spNO.14",
    "CASME3/spNO.142", "CASME3/spNO.143", "CASME3/spNO.144", "CASME3/spNO.145",
    "CASME3/spNO.146", "CASME3/spNO.147", "CASME3/spNO.148", "CASME3/spNO.149",
    "CASME3/spNO.15", "CASME3/spNO.150", "CASME3/spNO.151", "CASME3/spNO.152",
    "CASME3/spNO.153", "CASME3/spNO.154", "CASME3/spNO.155", "CASME3/spNO.156",
    "CASME3/spNO.157", "CASME3/spNO.158", "CASME3/spNO.159", "CASME3/spNO.160",
    "CASME3/spNO.161", "CASME3/spNO.162", "CASME3/spNO.163", "CASME3/spNO.165",
    "CASME3/spNO.166", "CASME3/spNO.167", "CASME3/spNO.168", "CASME3/spNO.169",
    "CASME3/spNO.17", "CASME3/spNO.170", "CASME3/spNO.171", "CASME3/spNO.172",
    "CASME3/spNO.173", "CASME3/spNO.174", "CASME3/spNO.175", "CASME3/spNO.176",
    "CASME3/spNO.177", "CASME3/spNO.178", "CASME3/spNO.179", "CASME3/spNO.180",
    "CASME3/spNO.181", "CASME3/spNO.182", "CASME3/spNO.183", "CASME3/spNO.184",
    "CASME3/spNO.185", "CASME3/spNO.186", "CASME3/spNO.187", "CASME3/spNO.188",
    "CASME3/spNO.189", "CASME3/spNO.190", "CASME3/spNO.192", "CASME3/spNO.193",
    "CASME3/spNO.194", "CASME3/spNO.195", "CASME3/spNO.196", "CASME3/spNO.197",
    "CASME3/spNO.198", "CASME3/spNO.2", "CASME3/spNO.200", "CASME3/spNO.201",
    "CASME3/spNO.202", "CASME3/spNO.203", "CASME3/spNO.204", "CASME3/spNO.206",
    "CASME3/spNO.207", "CASME3/spNO.208", "CASME3/spNO.209", "CASME3/spNO.210",
    "CASME3/spNO.211", "CASME3/spNO.212", "CASME3/spNO.213", "CASME3/spNO.214",
    "CASME3/spNO.215", "CASME3/spNO.216", "CASME3/spNO.217", "CASME3/spNO.3",
    "CASME3/spNO.39", "CASME3/spNO.4", "CASME3/spNO.40", "CASME3/spNO.41",
    "CASME3/spNO.42", "CASME3/spNO.5", "CASME3/spNO.6", "CASME3/spNO.7",
    "CASME3/spNO.77", "CASME3/spNO.8", "CASME3/spNO.9",
]


# 按提示词展示顺序排列，数值沿用原始类别编号。
EMOTIONS = {"positive": 0, "negative": 2, "surprise": 1}
LABELS = {"happy": 0, "surprise": 1, "disgust": 2, "anger": 2, "fear": 2, "sad": 2}


def aggregate_saved_results(output_dir):
    size = len(EMOTIONS)
    total_cm = np.zeros((size, size), dtype=np.int64)
    loso_results = []
    for name in sorted(os.listdir(output_dir)):
        result_dir = os.path.join(output_dir, name, "best_validation")
        cm_path = os.path.join(result_dir, f"confusion_matrix_{size}x{size}.npy")
        summary_path = os.path.join(result_dir, "summary.json")
        if not os.path.exists(cm_path):
            continue

        cm = np.load(cm_path).astype(np.int64)
        total_cm += cm
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            loso_results.append(summary)
        else:
            loso_results.append({
                "loso": name,
                "best_iter": None,
                "metrics": compute_metrics_from_confusion(cm),
                "num_samples": int(cm.sum()),
            })

    # 先合并各折的混淆矩阵，再计算总体指标。
    total_metrics = compute_metrics_from_confusion(total_cm)
    aggregate_dir = os.path.join(output_dir, "aggregate")
    os.makedirs(aggregate_dir, exist_ok=True)
    np.save(os.path.join(aggregate_dir, f"total_confusion_matrix_{size}x{size}.npy"), total_cm)
    np.savetxt(
        os.path.join(aggregate_dir, f"total_confusion_matrix_{size}x{size}.csv"),
        total_cm,
        fmt="%d",
        delimiter=",",
    )
    aggregate_summary = {
        "metrics_from_total_confusion_matrix": total_metrics,
        "confusion_matrix_labels": class_names_by_id(EMOTIONS),
        "total_confusion_matrix": total_cm.tolist(),
        "loso_results": loso_results,
    }
    with open(os.path.join(aggregate_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(aggregate_summary, f, indent=2, ensure_ascii=False)

    display_labels = ",".join(class_names_by_id(EMOTIONS))
    print(f"Total confusion_matrix_{size}x{size} rows=true cols=pred [{display_labels}]:")
    print(total_cm)
    print(
        f"Overall from saved best CMs: ACC={total_metrics['acc'] * 100:.3f}% "
        f"UF1={total_metrics['uf1'] * 100:.3f}% UAR={total_metrics['uar'] * 100:.3f}% "
        f"correct={total_metrics['correct']}/{total_metrics['total']}"
    )
    return aggregate_summary


def parse_gpu_ids(gpu_ids):
    if not gpu_ids:
        return []
    return [item.strip() for item in gpu_ids.split(",") if item.strip()]


def launch_gpu_workers(args):
    gpu_ids = parse_gpu_ids(args.gpu_ids)
    if len(gpu_ids) <= 1:
        return False
    if not args.run_all_loso:
        raise ValueError("--gpu-ids multi-worker launch is intended for --run-all-loso.")

    base_cmd = [sys.executable, "-m", "casme3.train"]
    skip_next = False
    passthrough = []
    skip_options = {
        "--gpu-ids",
        "--loso-shard-rank",
        "--loso-shard-world-size",
        "--device",
    }
    flag_options = {"--worker", "--aggregate-only"}
    for idx, arg in enumerate(sys.argv[1:]):
        if skip_next:
            skip_next = False
            continue
        if arg in skip_options:
            skip_next = True
            continue
        if any(arg.startswith(option + "=") for option in skip_options):
            continue
        if arg in flag_options:
            continue
        passthrough.append(arg)

    processes = []
    world_size = len(gpu_ids)
    for rank, gpu_id in enumerate(gpu_ids):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["LOSO_SHARD_RANK"] = str(rank)
        env["LOSO_SHARD_WORLD_SIZE"] = str(world_size)
        cmd = base_cmd + passthrough + [
            "--worker",
            "--device", "cuda:0",
            "--loso-shard-rank", str(rank),
            "--loso-shard-world-size", str(world_size),
        ]
        print(f"Launching worker {rank}/{world_size} on GPU {gpu_id}: {' '.join(cmd)}")
        processes.append(subprocess.Popen(cmd, env=env))

    failed = []
    for rank, process in enumerate(processes):
        return_code = process.wait()
        if return_code != 0:
            failed.append((rank, return_code))

    if failed:
        raise RuntimeError(f"GPU worker(s) failed: {failed}")

    aggregate_saved_results(args.output_dir)
    return True


def normalize_subject(value):
    text = str(value).strip()
    match = re.search(r"spNO\.(\d+)", text, flags=re.I)
    if match:
        return f"spNO.{int(match.group(1))}"
    number = float(text)
    if not np.isfinite(number) or not number.is_integer():
        raise ValueError(f"Invalid subject {value!r}")
    return f"spNO.{int(number)}"


@lru_cache(maxsize=8192)
def sample_clip_paths(directory, onset, offset, count):
    files = {}
    for path in Path(directory).iterdir():
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        numbers = re.findall(r"\d+", path.stem)
        if not numbers:
            continue
        index = int(numbers[-1])
        if onset <= index <= offset:
            if index in files:
                raise ValueError(f"Duplicate frame {index} in {directory}")
            files[index] = str(path)
    if not files:
        raise FileNotFoundError(f"No frames in [{onset},{offset}]: {directory}")
    indices = np.array(sorted(files))
    targets = np.linspace(onset, offset, count)
    right = np.searchsorted(indices, targets).clip(0, len(indices) - 1)
    left = (right - 1).clip(0, len(indices) - 1)
    nearest = np.where(abs(indices[left] - targets) <= abs(indices[right] - targets), left, right)
    return tuple(files[int(indices[i])] for i in nearest)


class CASME3Dataset(data.Dataset):
    def __init__(self, data_root, label_file, phase, num_loso, image_size, num_frames=16):
        self.image_size = image_size
        df = pd.read_csv(label_file) if str(label_file).lower().endswith(".csv") else pd.read_excel(label_file)
        if df.shape[1] < 8:
            raise ValueError("Expected at least 8 annotation columns and a header row.")
        held_out = normalize_subject(num_loso)
        self.samples = []
        for index, row in df.iterrows():
            if row.isna().all():
                continue
            try:
                subject = normalize_subject(row.iloc[0])
                if (subject != held_out) != (phase == "train"):
                    continue
                onset_raw, offset_raw = float(row.iloc[2]), float(row.iloc[4])
                if not onset_raw.is_integer() or not offset_raw.is_integer():
                    raise ValueError("Non-integer onset/offset")
                onset, offset = int(onset_raw), int(offset_raw)
                if onset == 0:
                    continue
                if onset < 0 or offset < onset:
                    raise ValueError("Invalid onset/offset")
                label_id = LABELS.get(str(row.iloc[7]).strip().lower())
                if label_id is None:
                    continue
                value = row.iloc[1]
                clip = str(int(value)) if isinstance(value, (float, np.floating)) and float(value).is_integer() else str(value).strip()
                clip = clip.replace("\\", "/")
                root = Path(data_root)
                candidates = [root / subject / clip, root / "CASME3" / subject / clip, root / clip]
                directory = next((p for p in candidates if p.is_dir()), None)
                if directory is None:
                    raise FileNotFoundError(f"Clip directory not found: {candidates}")
                paths = sample_clip_paths(str(directory.resolve()), onset, offset, num_frames)
                self.samples.append((f"{subject}/{clip}", label_id, paths))
            except Exception as exc:
                raise ValueError(f"Annotation row {index + 2}: {exc}") from exc

    def __len__(self):
        return len(self.samples)

    def get_labels(self):
        return [label for _, label, _ in self.samples]

    def __getitem__(self, index):
        sample_id, label, paths = self.samples[index]
        return dict(video=read_clip_frames(paths, self.image_size), label=label, sample_id=sample_id)


def run_one_loso(args, loso_name):
    set_seed(args.seed)
    train_ds = None
    if not args.eval_only:
        train_ds = CASME3Dataset(args.data_root, args.label_file, "train", loso_name, args.image_size, args.num_frames)
    val_ds = CASME3Dataset(args.data_root, args.label_file, "test", loso_name, args.image_size, args.num_frames)
    if not val_ds or (train_ds is not None and not train_ds):
        raise ValueError(f"被试 {loso_name} 的训练集或评估集为空。")
    train_info = f"train={len(train_ds)} " if train_ds is not None else ""
    print(f"Subject {loso_name}: {train_info}val={len(val_ds)}", flush=True)
    return run_split(args, loso_name, train_ds, val_ds, EMOTIONS)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if args.aggregate_only:
        aggregate_saved_results(args.output_dir)
        return
    if not args.worker and launch_gpu_workers(args):
        return
    gpu_ids = parse_gpu_ids(args.gpu_ids)
    if len(gpu_ids) == 1 and not args.worker:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]
        args.device = "cuda:0"
    metadata = prepare_training(args, EMOTIONS)
    if metadata is not None:
        args.loso = metadata["loso"]
    loso_list = CASME3_LOSO if args.run_all_loso else ["CASME3/" + normalize_subject(args.loso)]
    if args.loso_shard_world_size < 1 or not 0 <= args.loso_shard_rank < args.loso_shard_world_size:
        raise ValueError("Invalid LOSO shard configuration.")
    loso_list = loso_list[args.loso_shard_rank::args.loso_shard_world_size]
    config = dict(arguments=vars(args), loso_subjects=loso_list,
                  instruction=build_instruction(EMOTIONS))
    print("本次训练或评估配置\n" + json.dumps(config, ensure_ascii=False, indent=2), flush=True)
    all_results = [run_one_loso(args, name) for name in loso_list]
    if not args.worker:
        aggregate_saved_results(args.output_dir)
    if len(all_results) > 1:
        for name in ("acc", "uf1", "uar"):
            print(f"Mean fold {name}: {100*np.mean([r['metrics'][name] for r in all_results]):.3f}%")


if __name__ == "__main__":
    main()
