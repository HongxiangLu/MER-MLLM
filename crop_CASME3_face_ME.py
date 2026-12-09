"""根据 CAS(ME)³ 的起止帧标注裁剪微表情片段中的人脸。"""
import argparse
import os

import xlrd
from facenet_pytorch import MTCNN
from PIL import Image


def crop_safe(im, box):
    # 将检测框限制在图像边界内。
    w, h = im.size
    x1, y1, x2, y2 = map(int, box)
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(w, x2); y2 = min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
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
    mtcnn = MTCNN(keep_all=False, device="cuda")

    workbook = xlrd.open_workbook(args.label_file)
    sheet = workbook.sheet_by_index(0)
    num_rows = sheet.nrows
    for row_idx in range(1, num_rows):
        row = sheet.row_values(row_idx)

        subject_id = str(row[0])
        session_id = str(row[1])
        image_dir = os.path.join(args.data_root, subject_id, session_id.lower(), 'color')

        onset = int(row[2])
        apex = int(row[3])
        offset = int(row[4])
        if onset == 0:
            continue
        if onset == apex:
            apex = (onset + offset) // 2

        img_path = []
        for i in range(onset, offset+1):
            img_num = str(i) + '.jpg'
            img_path.append(os.path.join(image_dir, img_num))

        # 整段复用起始帧的人脸框，保持裁剪区域一致。
        img = Image.open(img_path[0])

        img_format = img.format
        img_mode = img.mode
        face1, _ = mtcnn.detect(img)
        next_imgs = []
        if face1 is not None:
            box = face1[0]
            cropped_img1 = crop_safe(img, box)
            cropped_img1 = cropped_img1.convert(img_mode)
            cropped_img1.format = img_format

            for next_img_path in img_path:
                if not os.path.exists(next_img_path):
                    continue
                next_img = Image.open(next_img_path)
                cropped_img2 = crop_safe(next_img, box)
                cropped_img2 = cropped_img2.convert(img_mode)
                cropped_img2.format = img_format
                next_imgs.append(cropped_img2)
        else:
            continue

        if not os.path.exists(os.path.join(args.output_dir, subject_id, session_id)):
            os.makedirs(os.path.join(args.output_dir, subject_id, session_id))

        num = onset

        for cropped_next_img in (next_imgs):
            save_path2 = os.path.join(args.output_dir, subject_id, session_id, str(num)+'.jpg')
            cropped_next_img.save(save_path2)
            num += 1


if __name__ == '__main__':
    main()
