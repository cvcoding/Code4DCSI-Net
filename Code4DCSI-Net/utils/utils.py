"""
训练工具函数

新增增强：
  1. predict_patients 同步返回单图级预测（image_labels, image_probabilities），
     便于打破患者级均值聚合带来的天花板效应。
  2. compute_patient_metrics 新增 ECE（Expected Calibration Error）校准误差。
  3. 新增 find_optimal_threshold（基于源域验证集 Youden 指数），避免固定 0.5
     阈值掩盖跨中心排序增益。
"""

from __future__ import annotations

import os
import random
from collections import defaultdict
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)


# ----------------------------------------------------------------------- #
# 随机种子                                                                  #
# ----------------------------------------------------------------------- #

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------- #
# 类别权重（应对不平衡数据集）                                               #
# ----------------------------------------------------------------------- #

def compute_class_weights(
    dataset, num_classes: int = 2, device: str = "cuda"
) -> torch.Tensor:
    labels = []
    if hasattr(dataset, "samples"):
        labels = [s[1] for s in dataset.samples]
    elif hasattr(dataset, "dataset"):  # torch.utils.data.Subset
        indices = dataset.indices
        base = dataset.dataset
        if hasattr(base, "samples"):
            for i in indices:
                labels.append(base.samples[i][1])

    if not labels:
        return torch.ones(num_classes, device=device)

    labels = np.array(labels)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    n_total = counts.sum()
    n_present = (counts > 0).sum()

    if n_present == 0:
        weights = np.ones(num_classes, dtype=np.float32)
    elif n_present == num_classes:
        weights = n_total / (n_present * counts)
    else:
        weights = np.zeros(num_classes, dtype=np.float64)
        present_mask = counts > 0
        weights[present_mask] = n_total / (n_present * counts[present_mask])

    return torch.tensor(weights, dtype=torch.float32, device=device)


# ----------------------------------------------------------------------- #
# 校准误差与最优阈值                                                        #
# ----------------------------------------------------------------------- #

def compute_ece(labels, probabilities, n_bins: int = 10) -> float:
    """计算二分类 Expected Calibration Error (ECE)。"""
    labels = np.asarray(labels, dtype=np.float64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if len(labels) == 0:
        return float("nan")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if np.any(mask):
            acc_bin = labels[mask].mean()
            conf_bin = probs[mask].mean()
            ece += (mask.sum() / len(labels)) * abs(acc_bin - conf_bin)
    return float(ece)


def find_optimal_threshold(labels, probabilities) -> float:
    """基于 Youden 指数 (TPR - FPR) 寻找验证集最优分类阈值。"""
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if len(np.unique(labels)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(labels, probs)
    youden = tpr - fpr
    best_idx = int(np.argmax(youden))
    best_thr = float(thresholds[best_idx])
    if not np.isfinite(best_thr):
        return 0.5
    return best_thr


# ----------------------------------------------------------------------- #
# 患者级 & 单图级推理与指标                                                 #
# ----------------------------------------------------------------------- #

@torch.no_grad()
def predict_patients(model, loader, device: str, criterion=None) -> dict:
    """
    对 PatientAllImagesDataset 的全部图片推理，同时返回患者级平均概率与单图级概率。
    """
    model.eval()
    records = loader.dataset.records
    patient_count = len(records)
    probability_sums = np.zeros(patient_count, dtype=np.float64)
    image_counts = np.zeros(patient_count, dtype=np.int64)
    all_image_labels = []
    all_image_probs = []
    loss_sum = 0.0
    image_total = 0

    for images, labels, _, patient_indices in loader:
        images = images.to(device)
        logits = model.predict(images)
        if criterion is not None:
            batch_loss = criterion(logits, labels.to(device))
            loss_sum += batch_loss.item() * images.size(0)
            image_total += images.size(0)

        probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        indices = patient_indices.numpy()
        np.add.at(probability_sums, indices, probabilities)
        np.add.at(image_counts, indices, 1)

        all_image_labels.append(labels.numpy())
        all_image_probs.append(probabilities)

    if np.any(image_counts == 0):
        raise RuntimeError("部分患者没有任何推理结果，无法计算患者级指标。")

    probabilities = probability_sums / image_counts
    labels = np.asarray([record.class_label for record in records], dtype=np.int64)
    domains = np.asarray([record.domain_label for record in records], dtype=np.int64)
    result = {
        "labels": labels,
        "probabilities": probabilities,
        "patient_ids": [record.patient_id for record in records],
        "domains": domains,
        "image_counts": image_counts,
        "image_labels": np.concatenate(all_image_labels),
        "image_probabilities": np.concatenate(all_image_probs),
    }
    if criterion is not None:
        result["image_loss"] = loss_sum / max(image_total, 1)
    return result


def compute_patient_metrics(labels, probabilities, threshold: float = 0.5) -> dict:
    """由标签和概率计算二分类指标（含 ECE 校准误差）。"""
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.int64)

    try:
        auc = roc_auc_score(labels, probabilities)
    except ValueError:
        auc = float("nan")

    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(labels, predictions),
        "auc": auc,
        "f1": f1_score(labels, predictions, zero_division=0),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "ece": compute_ece(labels, probabilities),
        "n_total": int(len(labels)),
        "n_correct": int((labels == predictions).sum()),
    }


# ----------------------------------------------------------------------- #
# 训练指标跟踪                                                              #
# ----------------------------------------------------------------------- #

class AverageMeter:
    """跟踪单个标量值的滚动均值。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)


class MetricTracker:
    """按 epoch 收集并记录多个指标。"""

    def __init__(self):
        self.history: Dict[str, List[float]] = defaultdict(list)

    def update(self, metrics: Dict[str, float]):
        for k, v in metrics.items():
            self.history[k].append(v)

    def latest(self, key: str) -> float:
        vals = self.history.get(key, [])
        return vals[-1] if vals else 0.0

    def best(self, key: str, higher_is_better: bool = True) -> float:
        vals = self.history.get(key, [])
        if not vals:
            return 0.0
        return max(vals) if higher_is_better else min(vals)


# ----------------------------------------------------------------------- #
# 早停                                                                      #
# ----------------------------------------------------------------------- #

class EarlyStopping:
    def __init__(
        self,
        patience: int = 15,
        higher_is_better: bool = True,
        min_delta: float = 1e-4,
    ):
        self.patience = patience
        self.higher_is_better = higher_is_better
        self.min_delta = min_delta
        self.best_score: Optional[float] = None
        self.counter = 0
        self.should_stop = False

    def step(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        improved = (
            score > self.best_score + self.min_delta
            if self.higher_is_better
            else score < self.best_score - self.min_delta
        )

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


# ----------------------------------------------------------------------- #
# 检查点                                                                    #
# ----------------------------------------------------------------------- #

def save_checkpoint(
    model: nn.Module,
    optimizer,
    epoch: int,
    metrics: dict,
    filepath: str,
):
    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metrics": metrics,
    }
    torch.save(state, filepath)
    print(f"[Checkpoint] 保存至 {filepath}  (epoch={epoch})")


def load_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer=None,
    device: str = "cuda",
    strict: bool = True,
) -> dict:
    state = torch.load(filepath, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"], strict=strict)
    if not strict:
        print("[Checkpoint] 以非严格模式加载（仅限明确指定的兼容场景）")

    if optimizer is not None and "optimizer_state" in state:
        try:
            optimizer.load_state_dict(state["optimizer_state"])
        except Exception as e:
            print(f"[Warning] 优化器状态加载失败（版本不匹配），跳过: {type(e).__name__}")

    print(f"[Checkpoint] 加载自 {filepath}  (epoch={state.get('epoch', '?')})")
    return state.get("metrics", {})


# ----------------------------------------------------------------------- #
# 训练曲线可视化                                                             #
# ----------------------------------------------------------------------- #

def plot_training_curves(tracker: MetricTracker, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    history = tracker.history

    loss_keys = [k for k in history if "loss" in k]
    if loss_keys:
        fig, ax = plt.subplots(figsize=(10, 5))
        for k in loss_keys:
            ax.plot(history[k], label=k)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training Losses")
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, "loss_curves.png"), dpi=150)
        plt.close(fig)

    metric_keys = [k for k in history if any(m in k for m in ("acc", "auc", "f1"))]
    if metric_keys:
        fig, ax = plt.subplots(figsize=(10, 5))
        for k in metric_keys:
            ax.plot(history[k], label=k)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        ax.set_title("Classification Metrics")
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, "metric_curves.png"), dpi=150)
        plt.close(fig)

    print(f"[Plot] 训练曲线已保存至 {save_dir}")
