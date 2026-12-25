"""
项目全局配置
频域双流对抗域泛化网络 (Frequency Domain Dual-Stream Adversarial Domain Generalization)
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple


# 数据根目录的上一级（data1 所在目录）
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 项目目录（config.py 所在目录）；所有结果统一放在此目录下的 outputs
_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DATA_ROOT = os.path.join(_BASE_DIR, "data1")
_DATA_ROOT = os.path.abspath(os.path.expanduser(
    os.environ.get("SDANET_DATA_ROOT") or _DEFAULT_DATA_ROOT
))
_TEST_CENTER_PREFIX = "测试-"


def _is_valid_center_dir(name: str) -> bool:
    """判断 data1 下的目录是否为有效患者级中心。"""
    if name.startswith("."):
        return False
    center_dir = os.path.join(_DATA_ROOT, name)
    if not os.path.isdir(center_dir):
        return False
    class_dir_names = ("子宫内膜癌", "正常子宫", "正常")
    return any(
        os.path.isdir(os.path.join(center_dir, class_dir_name))
        for class_dir_name in class_dir_names
    )


def _discover_target_center_names() -> List[str]:
    """自动发现 data1 中所有以“测试-”开头的独立测试中心。"""
    if not os.path.isdir(_DATA_ROOT):
        return []
    return sorted(
        name for name in os.listdir(_DATA_ROOT)
        if name.startswith(_TEST_CENTER_PREFIX) and _is_valid_center_dir(name)
    )


def _discover_source_center_names() -> List[str]:
    """使用 data1 中所有非“测试-”开头的有效医院目录作为训练/验证中心。"""
    if not os.path.isdir(_DATA_ROOT):
        return []
    return sorted(
        name for name in os.listdir(_DATA_ROOT)
        if not name.startswith(_TEST_CENTER_PREFIX) and _is_valid_center_dir(name)
    )


_TARGET_CENTER_NAMES = _discover_target_center_names()


@dataclass
class Config:
    # ------------------------------------------------------------------ #
    # 患者级多中心数据路径
    # 训练/验证：自动发现 data1 中除测试中心外的全部现有中心。
    # 测试：所有以“测试-”开头的中心整中心留出，绝不参与训练或模型选择。
    # ------------------------------------------------------------------ #
    center_names: List[str] = field(default_factory=_discover_source_center_names)
    center_dirs: List[str] = field(default_factory=lambda: [
        os.path.join(_DATA_ROOT, name)
        for name in _discover_source_center_names()
    ])
    target_names: List[str] = field(
        default_factory=lambda: list(_TARGET_CENTER_NAMES)
    )
    target_dirs: List[str] = field(default_factory=lambda: [
        os.path.join(_DATA_ROOT, name) for name in _TARGET_CENTER_NAMES
    ])
    output_dir: str = os.path.join(_PROJECT_DIR, "outputs")

    # ------------------------------------------------------------------ #
    # 图像参数
    # ------------------------------------------------------------------ #
    image_size: Tuple[int, int] = (224, 224)
    num_classes: int = 2          # cancer=1, normal=0

    # ------------------------------------------------------------------ #
    # 模型架构
    # ------------------------------------------------------------------ #
    # 相位编码器：Swin-Transformer（主分类器骨干）
    phase_encoder_name: str = "swin_tiny_patch4_window7_224"
    # 幅度编码器：ResNet-50（域对抗特征提取器）
    amp_encoder_name: str = "resnet50"
    # 投影后的统一特征维度
    feature_dim: int = 512
    # 域判别器隐层维度
    disc_hidden_dim: int = 256

    # ------------------------------------------------------------------ #
    # 训练超参数
    # ------------------------------------------------------------------ #
    batch_size: int = 16
    num_epochs: int = 100
    lr_encoder: float = 1e-4      # 编码器学习率（较小，微调预训练权重）
    lr_head: float = 1e-3         # 分类头 / 判别器学习率
    weight_decay: float = 1e-4
    val_split: float = 0.2        # 各中心各类别内用于验证的患者比例
    warmup_epochs: int = 5

    # ------------------------------------------------------------------ #
    # 损失权重
    # ------------------------------------------------------------------ #
    lambda_adv: float = 1.0       # 域对抗损失权重
    lambda_cons: float = 0.5      # 一致性损失权重

    # ------------------------------------------------------------------ #
    # GRL（梯度反转层）调度
    # ------------------------------------------------------------------ #
    grl_gamma: float = 10.0       # GRL lambda 调度系数
    grl_max_iter: int = 1000      # 用于计算 p 的分母（按 iter 计）

    # ------------------------------------------------------------------ #
    # 其他
    # ------------------------------------------------------------------ #
    seed: int = 42
    num_workers: int = 4
    device: str = "cuda"
    pretrained: bool = True
    save_best_metric: str = "val_auc"   # 患者级验证 AUC（全部图片概率均值）

    # ------------------------------------------------------------------ #
    # 派生属性（向后兼容）
    # ------------------------------------------------------------------ #
    @property
    def num_domains(self) -> int:
        """域数量 = 训练源域中心数。"""
        return len(self.center_dirs)

    @property
    def source_dir(self) -> str:
        """向后兼容字段：返回首个中心目录。新代码请使用 center_dirs。"""
        return self.center_dirs[0] if self.center_dirs else ""

    def __post_init__(self):
        if not os.path.isdir(_DATA_ROOT):
            raise FileNotFoundError(
                f"患者级数据集根目录不存在：{_DATA_ROOT}\n"
                "请将 data1 放到 SDANet 的上一级目录，或通过环境变量 "
                "SDANET_DATA_ROOT 指定 data1 的绝对路径。"
            )
        if not self.center_dirs:
            raise ValueError(
                f"未在 {_DATA_ROOT} 发现可用于训练的医院目录。\n"
                "请确认路径指向 data1 本身，且其下直接包含医院文件夹；"
                "以“测试-”开头的中心仅用于测试，不会加入训练中心。"
            )
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "logs"), exist_ok=True)
