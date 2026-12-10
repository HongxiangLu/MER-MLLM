"""读取 DFME 官方划分及其 Excel 标注。"""
from pathlib import Path


# 每个划分对应一个帧目录和一份标注表。
SPLITS = {
    "train": ("train_data", "training_full_with_AU.xlsx"),
    "testA": ("test_data_A", "testA_full_with_AU.xlsx"),
    "testB": ("test_data_B", "testB_full_with_AU.xlsx"),
}


def read_annotations(directory, split):
    import pandas as pd

    frame_dir, filename = SPLITS[split]
    rows = pd.read_excel(Path(directory) / filename, dtype={"AU": str})
    for row in rows.itertuples(index=False):
        if Path(row.Filename).name != row.Filename or row.Filename in (".", ".."):
            raise ValueError(f"标注中的 Filename 应为片段目录名：{row.Filename}")
        yield f"{frame_dir}/{row.Filename}", row
