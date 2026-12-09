"""根据 CAS(ME)³ 的起止帧标注裁剪微表情片段中的人脸。"""
import argparse
import logging
import os
from datetime import datetime

import xlrd
from facenet_pytorch import MTCNN
from PIL import Image


def crop_safe(im, box):
    # 将检测框限制在图像边界内。
    w, h = im.size
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f'无效的人脸裁剪框 {box}')
    return im.crop((x1, y1, x2, y2))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='/home/yicheng/CASME3/part_A/data/CASME3/part_A/data/part_A',
                        help='原始帧根目录')
    parser.add_argument('--label-file', default='/home/yicheng/CASME3/part_A/annotation/cas(me)3_part_A_ME_label_JpgIndex_v1.xls',
                        help='CAS(ME)³ 帧号标注文件')
    parser.add_argument('--output-dir', default='/home/yicheng/CASME3_ME_all', help='裁剪结果目录')
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    log_name = f'crop_{datetime.now():%Y%m%d_%H%M%S_%f}.log'
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s %(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(args.output_dir, log_name), encoding='utf-8')],
    )
    saved_frames = missing_frames = skipped_clips = 0
    mtcnn = MTCNN(keep_all=False, device="cuda")

    workbook = xlrd.open_workbook(args.label_file)
    sheet = workbook.sheet_by_index(0)
    for row_idx in range(1, sheet.nrows):
        row = sheet.row_values(row_idx)
        subject_id = str(row[0])
        session_id = str(row[1])
        image_dir = os.path.join(args.data_root, subject_id, session_id.lower(), 'color')
        onset, offset = int(row[2]), int(row[4])
        if onset == 0:
            skipped_clips += 1
            logging.info('跳过 %s/%s，起始帧为 0', subject_id, session_id)
            continue

        # 整段复用起始帧的人脸框，保持裁剪区域一致。
        with Image.open(os.path.join(image_dir, f'{onset}.jpg')) as reference:
            image_mode = reference.mode
            faces, _ = mtcnn.detect(reference)
        if faces is None:
            skipped_clips += 1
            logging.warning('跳过 %s/%s，第 %d 帧未检测到人脸', subject_id, session_id, onset)
            continue

        output_dir = os.path.join(args.output_dir, subject_id, session_id)
        os.makedirs(output_dir, exist_ok=True)
        for frame_id in range(onset, offset + 1):
            frame_name = f'{frame_id}.jpg'
            frame_path = os.path.join(image_dir, frame_name)
            if not os.path.exists(frame_path):
                missing_frames += 1
                logging.warning('缺失帧 %s', frame_path)
                continue
            with Image.open(frame_path) as image, crop_safe(image, faces[0]) as cropped:
                with cropped.convert(image_mode) as converted:
                    converted.save(os.path.join(output_dir, frame_name))
            saved_frames += 1

    logging.info('标注片段 %d，跳过 %d，保存帧 %d，缺失帧 %d',
                 sheet.nrows - 1, skipped_clips, saved_frames, missing_frames)


if __name__ == '__main__':
    main()
