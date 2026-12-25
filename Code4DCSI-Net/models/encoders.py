"""
编码器定义

PhaseEncoder    : Swin-Transformer 骨干（方案 2 默认主语义编码器）
AmplitudeEncoder: ResNet-50 骨干（用于 amp_only 骨干对照）

优化：将 AmplitudeEncoder 投影头中的 BatchNorm1d 替换为 LayerNorm，
减轻跨中心测试时的统计量漂移。
"""

import os
import warnings

import timm
import torch
import torch.nn as nn


def _resolve_local_checkpoint(env_name: str):
    """读取可选的本地预训练权重路径；未配置时返回 None。"""
    path = os.environ.get(env_name)
    if not path:
        return None
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{env_name} 指向的权重文件不存在：{path}"
        )
    return path


def _create_backbone(model_name: str, pretrained: bool, checkpoint_env: str):
    """创建骨干网络，并优先使用环境变量指定的本地权重。"""
    kwargs = dict(num_classes=0, global_pool="avg")
    checkpoint_path = _resolve_local_checkpoint(checkpoint_env)

    if checkpoint_path:
        return timm.create_model(
            model_name,
            pretrained=True,
            pretrained_cfg_overlay={"file": checkpoint_path},
            **kwargs,
        )

    if not pretrained:
        return timm.create_model(model_name, pretrained=False, **kwargs)

    try:
        return timm.create_model(model_name, pretrained=True, **kwargs)
    except Exception as e:
        # 修复 P1：预训练加载失败默认报错，不再静默随机初始化。
        # 随机初始化会让不同实验使用不同起点，破坏公平比较与可复现性。
        if os.environ.get("SDANET_ALLOW_RANDOM_INIT", "0") == "1":
            warnings.warn(
                f"无法加载预训练权重（{e}），且 SDANET_ALLOW_RANDOM_INIT=1，"
                "将使用随机初始化。正式实验请勿开启此开关。"
            )
            return timm.create_model(model_name, pretrained=False, **kwargs)
        raise RuntimeError(
            f"无法加载 {model_name} 的 ImageNet 预训练权重：{e}\n"
            f"请设置 {checkpoint_env} 为本地权重文件路径以离线加载；"
            f"若确实要用随机初始化（仅调试），请设置环境变量 SDANET_ALLOW_RANDOM_INIT=1。"
        ) from e


class PhaseEncoder(nn.Module):
    """
    以 Swin-Transformer 作为骨干，提取语义特征。
    """

    def __init__(
        self,
        model_name: str = "swin_tiny_patch4_window7_224",
        pretrained: bool = True,
        feature_dim: int = 512,
    ):
        super().__init__()
        self.backbone = _create_backbone(
            model_name, pretrained, "SDANET_SWIN_CHECKPOINT"
        )
        backbone_dim = self.backbone.num_features  # Swin-Tiny: 768

        self.projector = nn.Sequential(
            nn.LayerNorm(backbone_dim),
            nn.Linear(backbone_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self.projector(feat)


class AmplitudeEncoder(nn.Module):
    """
    以 ResNet-50 作为骨干（投影头改用 LayerNorm 缓解跨中心 BN 漂移）。
    """

    def __init__(
        self,
        model_name: str = "resnet50",
        pretrained: bool = True,
        feature_dim: int = 512,
    ):
        super().__init__()
        self.backbone = _create_backbone(
            model_name, pretrained, "SDANET_RESNET50_CHECKPOINT"
        )
        backbone_dim = self.backbone.num_features  # ResNet-50: 2048

        self.projector = nn.Sequential(
            nn.LayerNorm(backbone_dim),
            nn.Linear(backbone_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self.projector(feat)
