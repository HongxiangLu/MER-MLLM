"""读取 DFME 官方划分及其 Excel 标注。"""
from collections import namedtuple
from contextlib import closing
from pathlib import Path


# 每个划分对应一个帧目录和一份标注表。
SPLITS = {
    "train": ("train_data", "training_full_with_AU.xlsx"),
    "testA": ("test_data_A", "testA_full_with_AU.xlsx"),
    "testB": ("test_data_B", "testB_full_with_AU.xlsx"),
}


def read_annotations(directory, split):
    from openpyxl import load_workbook

    frame_dir, filename = SPLITS[split]
    with closing(load_workbook(Path(directory) / filename, read_only=True, data_only=True)) as workbook:
        rows = workbook.worksheets[0].values
        Annotation = namedtuple("Annotation", next(rows), rename=True)
        for values in rows:
            if all(value is None for value in values):
                continue
            row = Annotation(*values)
            if Path(row.Filename).name != row.Filename or row.Filename in (".", ".."):
                raise ValueError(f"标注中的 Filename 应为片段目录名：{row.Filename}")
            # 单个 AU 可能存为数字，组合 AU 存为文本。
            yield f"{frame_dir}/{row.Filename}", row._replace(AU=str(row.AU))
