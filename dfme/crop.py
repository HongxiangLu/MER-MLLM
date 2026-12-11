"""按 DFME 标注在起始帧检测人脸，整段共用裁剪框并保留原始帧名。"""
import argparse
import re
from pathlib import Path

from facenet_pytorch import MTCNN
from PIL import Image

from common.crop import crop_safe
from .annotations import SPLITS, read_annotations


def crop_clip(detector, source, target, onset):
    paths = sorted(
        (p for p in source.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}),
        key=lambda p: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)],
    )
    if not paths:
        raise FileNotFoundError(f"片段目录没有图像帧：{source}")
    # 原始帧号可能补零，也可能带有文件名前缀。
    for path in paths:
        numbers = re.findall(r"\d+", path.stem)
        if numbers and int(numbers[-1]) == onset:
            reference = path
            break
    else:
        raise FileNotFoundError(f"{source} 缺少标注起始帧 {onset}")

    with Image.open(reference) as image, image.convert("RGB") as rgb:
        faces, _ = detector.detect(rgb)
    if faces is None:
        raise ValueError(f"起始帧未检测到人脸：{reference}")

    target.mkdir(parents=True, exist_ok=True)
    for path in paths:
        with Image.open(path) as image, crop_safe(image, faces[0]) as cropped:
            cropped.save(target / path.name)
    return len(paths)


def main():
    split_names = {"train": "train", "test_a": "testA", "test_b": "testB"}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", nargs="+", choices=tuple(split_names), default=list(split_names),
                        help="选择一个或多个划分，默认裁剪全部划分")
    parser.add_argument("--data-root", type=Path, required=True, help="原始帧根目录，官方数据包含 train_data、test_data_A 和 test_data_B")
    parser.add_argument("--annotation-dir", type=Path, required=True, help="存放所选划分官方 Excel 标注的目录")
    parser.add_argument("--output-dir", type=Path, required=True, help="独立的裁剪输出根目录")
    parser.add_argument("--device", default="cuda", help="MTCNN 运行设备，例如 cuda 或 cpu")
    args = parser.parse_args()
    source_root = args.data_root.resolve()
    output_root = args.output_dir.resolve()
    if output_root.is_relative_to(source_root) or source_root.is_relative_to(output_root):
        parser.error("输入与输出根目录须相互独立，以免覆盖原始帧。")

    detector = MTCNN(keep_all=False, device=args.device)
    for name in dict.fromkeys(args.split):
        split = split_names[name]
        _, filename = SPLITS[split]
        frames = count = 0
        for clip, row in read_annotations(args.annotation_dir, split):
            frames += crop_clip(detector, source_root / clip, output_root / clip, row.OnsetFrame)
            count += 1
        print(f"{filename}：已裁剪 {count} 个片段，共 {frames} 帧。", flush=True)


if __name__ == "__main__":
    main()
