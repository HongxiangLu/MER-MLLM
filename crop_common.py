"""人脸裁剪共用的图像操作。"""


def crop_safe(im, box):
    # 将检测框限制在图像边界内。
    w, h = im.size
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f'无效的人脸裁剪框 {box}')
    return im.crop((x1, y1, x2, y2))
