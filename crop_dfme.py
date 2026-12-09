"""按 MER-CLIP 的 DFME 清单离线裁脸，保留片段路径与原始帧名。"""
import argparse
import re
from pathlib import Path

from facenet_pytorch import MTCNN
from PIL import Image

from crop_common import crop_safe


def read_onsets(label_file):
    import pandas as pd

    rows = pd.read_excel(label_file, usecols=["Filename", "OnsetFrame"])
    return {str(row.Filename).strip(): int(row.OnsetFrame) for row in rows.itertuples()}


def crop_clip(detector, source, target, onset):
    paths = sorted(
        (p for p in source.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}),
        key=lambda p: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)],
    )
    if not paths:
        raise FileNotFoundError(f"片段目录没有图像帧：{source}")
    reference = paths[0]
    if onset is not None:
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="原始帧根目录，包含片段目录或类别/片段目录")
    parser.add_argument("--clip-list", type=Path, nargs="+", required=True, help="一个或多个 MER-CLIP 情绪清单")
    parser.add_argument("--label-file", type=Path, help="含 Filename、OnsetFrame 的 coding.xlsx；省略时取片段首帧")
    parser.add_argument("--output-dir", type=Path, required=True, help="独立的裁剪输出根目录")
    parser.add_argument("--device", default="cuda", help="MTCNN 运行设备，例如 cuda 或 cpu")
    args = parser.parse_args()
    source_root = args.data_root.resolve()
    output_root = args.output_dir.resolve()
    if output_root.is_relative_to(source_root) or source_root.is_relative_to(output_root):
        parser.error("输入与输出根目录须相互独立，以免覆盖原始帧。")

    onsets = read_onsets(args.label_file) if args.label_file else None
    detector = MTCNN(keep_all=False, device=args.device)
    for manifest in args.clip_list:
        frames = clips = 0
        for line in manifest.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            clip = Path(line.rsplit(maxsplit=1)[0])
            if clip.is_absolute() or clip.anchor or ".." in clip.parts or len(clip.parts) != 2:
                raise ValueError(f"清单中的片段路径应为 类别/片段名：{clip}")
            source = source_root / clip
            if not source.is_dir():
                source = source_root / clip.name
            onset = onsets[clip.name] if onsets is not None else None
            frames += crop_clip(detector, source, output_root / clip, onset)
            clips += 1
        print(f"{manifest.name}：已裁剪 {clips} 个片段，共 {frames} 帧。", flush=True)


if __name__ == "__main__":
    main()
