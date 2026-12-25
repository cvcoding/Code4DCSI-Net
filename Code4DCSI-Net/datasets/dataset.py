"""
患者级多中心医学图像数据集。

训练阶段以患者为基本样本，每位患者每个 epoch 随机读取一张图片，
因此模型输入仍为 [B, 3, H, W]，可直接使用 SDANet 的单图频域双流网络。
验证和测试阶段读取患者的全部图片，由上游按患者平均癌症概率。

目录约定：
    center_dir/
        子宫内膜癌/       -> label=1
            patient_1/
                image_1.jpg
                image_2.jpg
        正常子宫/ 或 正常/ -> label=0
            patient_2/

只扫描上述白名单类别目录，其他疾病目录和压缩包不会进入数据集。
"""

from __future__ import annotations

import os
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
PATIENT_CLASS_DIRS = {
    "子宫内膜癌": 1,
    "正常子宫": 0,
    "正常": 0,
}


@dataclass(frozen=True)
class PatientRecord:
    """一位患者的全部图像及其类别、中心标签。"""

    patient_id: str
    class_label: int
    domain_label: int
    center_name: str
    image_paths: Tuple[str, ...]

    @property
    def num_images(self) -> int:
        return len(self.image_paths)


def _load_image(path: str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def scan_patient_records(center_dirs: Sequence[str]) -> List[PatientRecord]:
    """扫描中心列表，返回患者记录；中心列表顺序决定 domain_label。"""
    if not center_dirs:
        raise ValueError("center_dirs 为空，至少需要一个中心目录。")

    records: List[PatientRecord] = []
    for domain_idx, center_dir in enumerate(center_dirs):
        if not os.path.isdir(center_dir):
            raise FileNotFoundError(f"中心目录不存在：{center_dir}")

        center_name = os.path.basename(os.path.normpath(center_dir))
        center_records: List[PatientRecord] = []
        seen_classes: Dict[str, int] = {}
        empty_patients = 0

        for class_dir_name, class_label in PATIENT_CLASS_DIRS.items():
            class_dir = os.path.join(center_dir, class_dir_name)
            if not os.path.isdir(class_dir):
                continue

            for patient_name in sorted(os.listdir(class_dir)):
                patient_dir = os.path.join(class_dir, patient_name)
                if not os.path.isdir(patient_dir):
                    continue

                image_paths: List[str] = []
                for base, dirs, files in os.walk(patient_dir):
                    dirs.sort()
                    for filename in sorted(files):
                        if os.path.splitext(filename)[1].lower() in SUPPORTED_EXTS:
                            image_paths.append(os.path.join(base, filename))

                if not image_paths:
                    empty_patients += 1
                    continue

                patient_id = f"{center_name}/{patient_name}"
                if patient_id in seen_classes:
                    raise RuntimeError(
                        f"中心 {center_name} 内发现重复或跨类别患者目录，"
                        "请先核对患者归属。"
                    )
                seen_classes[patient_id] = class_label
                center_records.append(
                    PatientRecord(
                        patient_id=patient_id,
                        class_label=class_label,
                        domain_label=domain_idx,
                        center_name=center_name,
                        image_paths=tuple(image_paths),
                    )
                )

        if not center_records:
            raise RuntimeError(f"中心 {center_name} 未找到任何患者级图片样本。")

        class_counts = defaultdict(int)
        for record in center_records:
            class_counts[record.class_label] += 1
        image_count = sum(record.num_images for record in center_records)
        print(
            f"[Dataset] {center_name}: 患者 {len(center_records)} "
            f"(normal={class_counts[0]}, cancer={class_counts[1]}), "
            f"图片 {image_count}, 空患者目录 {empty_patients}"
        )
        records.extend(center_records)

    return records


class PatientDataset(Dataset):
    """
    患者均衡训练集：每次取样本时，从该患者的图像列表中抽取一张。

    set_epoch(epoch) 后为每位患者构造独立随机序列，使抽图不受模型初始化、
    DataLoader worker 数量影响，并保证不同频率消融变体使用相同抽图序列。
    """

    def __init__(
        self,
        records: Sequence[PatientRecord],
        transform=None,
        seed: int = 42,
        random_image: bool = True,
    ):
        if not records:
            raise ValueError("患者记录为空。")
        self.records = list(records)
        self.transform = transform
        self.seed = seed
        self.random_image = random_image
        self.epoch = 0
        # 兼容 utils.compute_class_weights；这里的 samples 每位患者仅一条。
        self.samples = [
            (record.patient_id, record.class_label, record.domain_label)
            for record in self.records
        ]

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        record = self.records[idx]
        sample_seed = self.seed + self.epoch * 1_000_003 + idx
        if self.random_image:
            rng = random.Random(sample_seed)
            path = rng.choice(record.image_paths)
        else:
            path = record.image_paths[0]

        image = _load_image(path)
        if self.transform is not None:
            # 固定同一患者同一轮的增强随机序列，排除消融间的抽图/增强差异。
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(sample_seed)
                image = self.transform(image)
        return image, record.class_label, record.domain_label

    def class_counts(self) -> dict:
        counts = {0: 0, 1: 0}
        for record in self.records:
            counts[record.class_label] += 1
        return counts

    def domain_counts(self) -> dict:
        counts = defaultdict(int)
        for record in self.records:
            counts[record.domain_label] += 1
        return dict(counts)


class PatientAllImagesDataset(Dataset):
    """验证/测试集：展开全部图片，同时保留其患者索引用于概率聚合。"""

    def __init__(self, records: Sequence[PatientRecord], transform=None):
        if not records:
            raise ValueError("患者记录为空。")
        self.records = list(records)
        self.transform = transform
        self.image_samples: List[Tuple[str, int]] = [
            (path, patient_idx)
            for patient_idx, record in enumerate(self.records)
            for path in record.image_paths
        ]

    def __len__(self) -> int:
        return len(self.image_samples)

    def __getitem__(self, idx: int):
        path, patient_idx = self.image_samples[idx]
        record = self.records[patient_idx]
        image = _load_image(path)
        if self.transform is not None:
            image = self.transform(image)
        return image, record.class_label, record.domain_label, patient_idx

    def class_counts(self) -> dict:
        """返回患者数而非图片数。"""
        counts = {0: 0, 1: 0}
        for record in self.records:
            counts[record.class_label] += 1
        return counts


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(image_size: Tuple[int, int], train: bool = True):
    if train:
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_target_dataloaders(
    target_dirs: Sequence[str],
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    num_workers: int = 4,
) -> Dict[str, DataLoader]:
    """为每个独立测试中心构建全图片 DataLoader。"""
    loaders: Dict[str, DataLoader] = {}
    for target_dir in target_dirs:
        records = scan_patient_records([target_dir])
        dataset = PatientAllImagesDataset(
            records,
            transform=get_transforms(image_size, train=False),
        )
        center_name = os.path.basename(os.path.normpath(target_dir))
        loaders[center_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
    return loaders


def build_dataloaders(
    center_dirs: Sequence[str],
    target_dirs: Optional[Sequence[str]] = None,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    val_split: float = 0.2,
    num_workers: int = 4,
    seed: int = 42,
    target_dir: Optional[str] = None,
    **kwargs,
) -> Tuple[DataLoader, DataLoader, Dict[str, DataLoader]]:
    """
    构建患者级训练、验证和可选测试 DataLoader。

    训练集：__len__ 为患者数，每患者每 epoch 随机一张图。
    验证集：__len__ 为图片数，输出患者索引，全部图片推理后按患者平均概率。
    源域划分在每个 (中心, 类别) 内按患者独立分层进行，杜绝患者跨集合。
    """
    if not 0.0 < val_split < 1.0:
        raise ValueError("val_split 必须位于 (0, 1) 区间。")

    source_records = scan_patient_records(center_dirs)
    groups: Dict[Tuple[int, int], List[PatientRecord]] = defaultdict(list)
    for record in source_records:
        groups[(record.domain_label, record.class_label)].append(record)

    generator = torch.Generator().manual_seed(seed)
    train_records: List[PatientRecord] = []
    val_records: List[PatientRecord] = []

    for group_records in groups.values():
        permutation = torch.randperm(len(group_records), generator=generator).tolist()
        if len(group_records) <= 1:
            n_val = 0
        else:
            n_val = max(1, int(len(group_records) * val_split))
            n_val = min(n_val, len(group_records) - 1)
        val_records.extend(group_records[i] for i in permutation[:n_val])
        train_records.extend(group_records[i] for i in permutation[n_val:])

    train_patient_ids = {record.patient_id for record in train_records}
    val_patient_ids = {record.patient_id for record in val_records}
    overlap = train_patient_ids & val_patient_ids
    if overlap:
        raise RuntimeError(f"患者级划分失败，{len(overlap)} 位患者同时进入训练和验证集。")
    if not train_records or not val_records:
        raise RuntimeError("训练或验证患者集为空，请检查数据和 val_split。")

    train_dataset = PatientDataset(
        train_records,
        transform=get_transforms(image_size, train=True),
        seed=seed,
        random_image=True,
    )
    val_dataset = PatientAllImagesDataset(
        val_records,
        transform=get_transforms(image_size, train=False),
    )

    print(
        f"[DataLoader] 训练患者 {len(train_records)} / 验证患者 {len(val_records)} "
        f"/ 验证图片 {len(val_dataset)}"
    )
    print(f"[DataLoader] 训练患者类别分布: {train_dataset.class_counts()}")
    print(f"[DataLoader] 训练患者中心分布: {train_dataset.domain_counts()}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed + 1),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    resolved_target_dirs = list(target_dirs or [])
    if target_dir is not None:
        resolved_target_dirs.append(target_dir)
    target_loaders = build_target_dataloaders(
        resolved_target_dirs,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
    ) if resolved_target_dirs else {}

    return train_loader, val_loader, target_loaders


def build_loco_dataloaders(
    center_dirs: Sequence[str],
    holdout_center: str,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    val_split: float = 0.2,
    num_workers: int = 4,
    seed: int = 42,
) -> Dict[str, object]:
    """
    构建留一中心（Leave-One-Center-Out, LOCO）交叉验证的一折数据。

    对应《改进方案.docx》2.5：当前 build_dataloaders 只在每个源医院内部做患者级
    划分，训练与验证集仍来自同一批医院，无法回答"某家医院完全没参与训练时，
    模型还能否正确诊断"。本函数把指定中心整中心留出：

      * 训练集 / 内部验证集：来自其余中心，仍按 (中心, 类别) 分层做患者级划分；
      * 留出中心：整中心全图片，仅用于本折的模型选择与泛化评估。

    独立测试中心（以"测试-"开头）始终不参与任何一折，保持完全独立。

    Args:
        center_dirs    : 全部源中心目录（顺序即 domain 索引顺序）
        holdout_center : 本折留出的中心名（basename）

    Returns:
        dict:
            train               : 训练 DataLoader（其余中心）
            internal_val        : 其余中心内部的患者级验证 DataLoader
            holdout             : 留出中心全图片 DataLoader
            train_center_names  : 参与训练的中心名列表
            holdout_center_name : 留出中心名
    """
    center_names = [os.path.basename(os.path.normpath(d)) for d in center_dirs]
    if holdout_center not in center_names:
        raise ValueError(
            f"留出中心 {holdout_center} 不在中心列表中：{center_names}"
        )

    holdout_idx = center_names.index(holdout_center)
    train_dirs = [d for i, d in enumerate(center_dirs) if i != holdout_idx]
    train_names = [n for i, n in enumerate(center_names) if i != holdout_idx]
    if not train_dirs:
        raise ValueError("留出一家中心后没有剩余训练中心。")

    train_loader, internal_val_loader, _ = build_dataloaders(
        center_dirs=train_dirs,
        image_size=image_size,
        batch_size=batch_size,
        val_split=val_split,
        num_workers=num_workers,
        seed=seed,
    )

    holdout_records = scan_patient_records([center_dirs[holdout_idx]])
    holdout_dataset = PatientAllImagesDataset(
        holdout_records, transform=get_transforms(image_size, train=False)
    )
    holdout_loader = DataLoader(
        holdout_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    print(
        f"[LOCO] 留出中心 {holdout_center}: 患者 {len(holdout_records)}，"
        f"图片 {len(holdout_dataset)}"
    )

    return {
        "train": train_loader,
        "internal_val": internal_val_loader,
        "holdout": holdout_loader,
        "train_center_names": train_names,
        "holdout_center_name": holdout_center,
    }
