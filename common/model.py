"""基于 Qwen2.5-VL 视觉编码器的微表情分类模型。"""
import json
from collections import defaultdict
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, cached_file


class SpatialMeanPool(nn.Module):
    """每组相邻的空间块取均值，保留 Qwen 还原窗口顺序所需的分组。"""

    def __init__(self, group_size):
        super().__init__()
        self.group_size = group_size

    def forward(self, features):
        return features.unflatten(0, (-1, self.group_size)).mean(dim=1)


def load_vision_encoder(model_name, revision="main"):
    config = Qwen2_5_VLVisionConfig.from_pretrained(model_name, revision=revision, attn_implementation="sdpa")
    with init_empty_weights(include_buffers=False):
        visual = Qwen2_5_VisionTransformerPretrainedModel(config)
    visual.merger = SpatialMeanPool(visual.spatial_merge_unit)

    # 按替换后的视觉主干查找权重，跳过语言模型和原有 Merger。
    index = cached_file(model_name, SAFE_WEIGHTS_INDEX_NAME, revision=revision)
    weight_map = json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"]
    shards = defaultdict(list)
    for name in visual.state_dict():
        shards[weight_map[f"visual.{name}"]].append(name)

    state = {}
    for shard, names in shards.items():
        path = cached_file(model_name, shard, revision=revision)
        with safe_open(path, framework="pt") as weights:
            for name in names:
                state[name] = weights.get_tensor(f"visual.{name}").float()
    visual.load_state_dict(state, assign=True)
    return visual


class VisionClassifier(nn.Module):
    def __init__(self, model_name, num_classes, revision="main"):
        super().__init__()
        self.visual = load_vision_encoder(model_name, revision)
        hidden_size = self.visual.config.hidden_size
        self.classifier = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, num_classes))

    def forward(self, pixel_values_videos, video_grid_thw):
        features = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
        # 同一批次的视频特征沿序列维拼接，按各自的网格大小拆分后分别池化。
        lengths = video_grid_thw.prod(dim=1) // self.visual.spatial_merge_unit
        clips = features.split(lengths.tolist())
        pooled = torch.stack([clip.mean(dim=0) for clip in clips])
        return self.classifier(pooled)
