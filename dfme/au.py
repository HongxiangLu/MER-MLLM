"""DFME 训练用动作标注与英文描述。"""

# 动作短语和模板取自 Liusff/MER-CLIP 的 data/dfme/AUlabel_map.txt 和 data/templates_7.txt。
AU_SOURCE = "Liusff/MER-CLIP@31037e96c1864e5b328d5c30d5aaa37acd6ac9f5"
PHRASES = {
    "1": "raising the inner part of the brows",
    "2": "raising the outer part of the brows",
    "4": "lowering the brows",
    "5": "raising the upper lids",
    "6": "raising the cheeks",
    "7": "tightening the lids",
    "9": "wrinkling the nose",
    "10": "raising the upper lip",
    "12": "pulling the corners of the lips",
    "14": "creating the dimples",
    "15": "depressing the corners of the lips",
    "16": "depressing the lower lip",
    "17": "raising the chin",
    "18": "puckering the lips",
    "20": "stretching the lips",
    "23": "tightening the lips",
    "24": "pressing the lips",
    "25": "parting the lips",
    "28": "sucking the lips",
    "L1": "raising the inner part of the left brow",
    "L2": "raising the outer part of the left brow",
    "L4": "lowering the left brow",
    "L5": "raising the left upper lid",
    "L6": "raising the left cheek",
    "L7": "tightening the left lid",
    "L10": "raising the left upper lip",
    "L12": "pulling the left corner of the lips",
    "L14": "creating the left dimple",
    "L15": "depressing the left corner of the lips",
    "L20": "stretching the lips down and to the left",
    "R1": "raising the inner part of the right brow",
    "R2": "raising the outer part of the right brow",
    "R4": "lowering the right brow",
    "R5": "raising the right upper lid",
    "R6": "raising the right cheek",
    "R7": "tightening the right lid",
    "R10": "raising the right upper lip",
    "R12": "pulling the right corner of the lips",
    "R14": "creating the right dimple",
    "R15": "depressing the right corner of the lips",
    "R20": "stretching the lips down and to the right",
    "AD31": "clenching the jaw",
    "AD38": "dilating the nostrils",
    "AD39": "compressing the nostrils",
}
TEMPLATES = [
    "This micro-expression involves {}.",
    "Key features of this micro-expression are {}.",
    "This micro-expression is characterized by {}.",
    "One can identify this micro-expression by {}.",
    "This micro-expression typically manifests as {}.",
    "The hallmark of this micro-expression is {}.",
    "An identifiable trait of this micro-expression is {}.",
]


def parse_actions(value):
    # 单个 AU 可能由 Excel 读成整数。只去掉头动，保留左右侧、AD 和原始顺序。
    actions = tuple(part.strip() for part in str(value).split("+") if part.strip() not in ("M57", "M58"))
    if not actions or any(action not in PHRASES for action in actions):
        raise ValueError(f"无法构造 DFME 动作描述：{value!r}")
    return actions


def describe_actions(actions, template):
    phrases = [PHRASES[action] for action in actions]
    description = phrases[0] if len(phrases) == 1 else "a combination of " + ", ".join(phrases)
    return template.format(description)


def build_candidates(action_groups, rng):
    # 同一窗口只为每个动作集合抽一次模板，描述沿用首次出现时的标注顺序。
    columns = {}
    texts, targets = [], []
    for actions in action_groups:
        key = frozenset(actions)
        if key not in columns:
            columns[key] = len(texts)
            texts.append(describe_actions(actions, rng.choice(TEMPLATES)))
        targets.append(columns[key])
    return texts, targets
