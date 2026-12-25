"""
在所有以“测试-”开头的独立中心进行患者级测试。

每位患者的全部图片分别推理，癌症概率取均值后计算患者级 Accuracy、AUC、
F1、敏感度和特异度。结果按中心分别保存，同时保存所有测试中心合并的微观指标。

用法：
    python test.py
    python test.py --ckpt outputs/checkpoints/best_model.pth
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, roc_curve
from tqdm import tqdm

from config import Config
from datasets import build_target_dataloaders
from models import FreqDANN
from torch.utils.data import DataLoader
from utils import (
    compute_patient_metrics,
    load_checkpoint,
    predict_patients,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(description="SDANet 患者级跨中心测试")
    parser.add_argument("--ckpt", type=str, default=None, help="完整模型检查点路径")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--efficiency_samples", type=int, default=100)
    return parser.parse_args()


def count_parameters(model: nn.Module) -> dict:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {"total": total, "trainable": trainable, "non_trainable": total - trainable}


def estimate_flops(model: FreqDANN, input_shape: tuple, device: str) -> dict:
    try:
        from fvcore.nn import FlopCounterMode
    except ImportError:
        return {"total_flops": "N/A", "note": "fvcore not installed"}

    model.eval()
    dummy_input = torch.randn(input_shape, device=device)
    try:
        with FlopCounterMode(model) as flops_counter:
            with torch.no_grad():
                model(dummy_input)
        return {"total_flops": int(flops_counter.total())}
    except Exception as error:
        return {"total_flops": "Error", "note": str(error)}


def get_hardware_info(device: torch.device) -> dict:
    info = {"device_type": device.type, "device_name": "CPU"}
    if device.type == "cuda":
        gpu_id = device.index if device.index is not None else 0
        info["device_name"] = torch.cuda.get_device_name(gpu_id)
        properties = torch.cuda.get_device_properties(gpu_id)
        info["gpu_memory_gb"] = properties.total_memory / (1024 ** 3)
        info["compute_capability"] = f"{properties.major}.{properties.minor}"
    info["cpu_count"] = psutil.cpu_count(logical=False)
    info["cpu_logical_count"] = psutil.cpu_count(logical=True)
    info["total_memory_gb"] = psutil.virtual_memory().total / (1024 ** 3)
    return info


@torch.no_grad()
def measure_inference_efficiency(
    model: FreqDANN,
    loader: DataLoader,
    device: torch.device,
    num_warmup_batches: int = 1,
) -> dict:
    """测量单图推理效率；吞吐量的样本数和时间均不包含预热批次。"""
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    batch_times = []
    memory_usages = []
    measured_images = 0
    with torch.no_grad():
        for batch_idx, (images, _, _, _) in enumerate(
            tqdm(loader, desc="效率测量", leave=False)
        ):
            images = images.to(device)
            if batch_idx < num_warmup_batches:
                model.predict(images)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                continue

            if device.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.time()
            model.predict(images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            batch_times.append((time.time() - start_time) * 1000)
            measured_images += images.size(0)
            if device.type == "cuda":
                memory_usages.append(
                    torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                )

    total_seconds = float(np.sum(batch_times) / 1000) if batch_times else 0.0
    return {
        "num_batches_processed": len(batch_times),
        "total_samples": measured_images,
        "avg_batch_time_ms": float(np.mean(batch_times)) if batch_times else 0.0,
        "std_batch_time_ms": float(np.std(batch_times)) if batch_times else 0.0,
        "min_batch_time_ms": float(np.min(batch_times)) if batch_times else 0.0,
        "max_batch_time_ms": float(np.max(batch_times)) if batch_times else 0.0,
        "total_inference_time_s": total_seconds,
        "throughput_samples_per_s": measured_images / max(total_seconds, 0.001),
        "peak_memory_mb": float(np.max(memory_usages)) if memory_usages else "N/A",
        "avg_memory_mb": float(np.mean(memory_usages)) if memory_usages else "N/A",
    }


def plot_confusion_matrix(labels, probabilities, save_path: str, title: str):
    import seaborn as sns

    predictions = (np.asarray(probabilities) >= 0.5).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Cancer"],
        yticklabels=["Normal", "Cancer"],
        ax=axis,
    )
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title(f"Patient-level confusion matrix: {title}")
    figure.tight_layout()
    figure.savefig(save_path, dpi=150)
    plt.close(figure)


def plot_roc_curve(labels, probabilities, save_path: str, title: str, auc: float):
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(false_positive_rate, true_positive_rate, lw=2, label=f"AUC = {auc:.4f}")
    axis.plot([0, 1], [0, 1], "k--", lw=1)
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title(f"Patient-level ROC: {title}")
    axis.legend(loc="lower right")
    axis.grid(True)
    figure.tight_layout()
    figure.savefig(save_path, dpi=150)
    plt.close(figure)


def _anonymous_patient_id(patient_id: str) -> str:
    return hashlib.sha256(patient_id.encode("utf-8")).hexdigest()[:16]


def save_patient_results(
    result_name: str,
    predictions: dict,
    metrics: dict,
    result_root: str,
):
    result_dir = os.path.join(result_root, result_name)
    os.makedirs(result_dir, exist_ok=True)
    labels = predictions["labels"]
    probabilities = predictions["probabilities"]
    predicted_labels = (probabilities >= 0.5).astype(int)

    result_frame = pd.DataFrame({
        "patient_uid": [
            _anonymous_patient_id(patient_id)
            for patient_id in predictions["patient_ids"]
        ],
        "true_label": labels,
        "pred_label": predicted_labels,
        "prob_cancer": probabilities,
        "num_images": predictions["image_counts"],
        "correct": labels == predicted_labels,
    })
    result_frame.to_csv(
        os.path.join(result_dir, "patient_predictions.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    plot_confusion_matrix(
        labels,
        probabilities,
        os.path.join(result_dir, "confusion_matrix.png"),
        result_name,
    )
    if not np.isnan(metrics["auc"]):
        plot_roc_curve(
            labels,
            probabilities,
            os.path.join(result_dir, "roc_curve.png"),
            result_name,
            metrics["auc"],
        )


def print_metrics(title: str, predictions: dict, metrics: dict):
    print("\n" + "=" * 64)
    print(f"患者级测试结果：{title}（{metrics['n_total']} 位患者）")
    print("=" * 64)
    for key, label in [
        ("accuracy", "Accuracy"),
        ("auc", "AUC"),
        ("f1", "F1 Score"),
        ("sensitivity", "Sensitivity"),
        ("specificity", "Specificity"),
    ]:
        print(f"  {label:<12}: {metrics[key]:.4f}")
    predicted_labels = (predictions["probabilities"] >= 0.5).astype(int)
    print(classification_report(
        predictions["labels"],
        predicted_labels,
        labels=[0, 1],
        target_names=["Normal", "Cancer"],
        digits=4,
        zero_division=0,
    ))


def main():
    args = parse_args()
    cfg = Config()
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size

    checkpoint_path = args.ckpt or os.path.join(
        cfg.output_dir, "checkpoints", "best_model.pth"
    )
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"未找到检查点文件：{checkpoint_path}")

    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")

    target_loaders = build_target_dataloaders(
        cfg.target_dirs,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    if set(target_loaders) != set(cfg.target_names):
        raise RuntimeError("实际测试中心与配置不一致。")

    model = FreqDANN(
        phase_encoder_name=cfg.phase_encoder_name,
        amp_encoder_name=cfg.amp_encoder_name,
        feature_dim=cfg.feature_dim,
        disc_hidden_dim=cfg.disc_hidden_dim,
        num_classes=cfg.num_classes,
        num_domains=cfg.num_domains,
        pretrained=False,
        use_frequency_decomp=True,
        stream_mode="dual",
    ).to(device)
    load_checkpoint(checkpoint_path, model, device=str(device), strict=True)

    parameter_stats = count_parameters(model)
    input_shape = (1, 3, cfg.image_size[0], cfg.image_size[1])
    flops_info = estimate_flops(model, input_shape, str(device))
    hardware_info = get_hardware_info(device)
    print(f"总参数量：{parameter_stats['total']:,}")
    if isinstance(flops_info.get("total_flops"), int):
        print(f"单图 FLOPs：{flops_info['total_flops'] / 1e9:.3f}G")
    else:
        print(f"FLOPs 未计算：{flops_info.get('note', 'N/A')}")

    first_loader = next(iter(target_loaders.values()))
    efficiency_dataset = first_loader.dataset
    efficiency_size = min(len(efficiency_dataset), args.efficiency_samples)
    efficiency_sampler = torch.utils.data.RandomSampler(
        efficiency_dataset, num_samples=efficiency_size, replacement=False
    )
    efficiency_loader = DataLoader(
        efficiency_dataset,
        batch_size=cfg.batch_size,
        sampler=efficiency_sampler,
        num_workers=0,
        pin_memory=True,
    )
    efficiency_stats = measure_inference_efficiency(
        model, efficiency_loader, device
    )
    print(
        f"单图吞吐量：{efficiency_stats['throughput_samples_per_s']:.2f} samples/s；"
        f"平均批次时间：{efficiency_stats['avg_batch_time_ms']:.3f} ms"
    )

    result_root = os.path.join(cfg.output_dir, "test_results")
    os.makedirs(result_root, exist_ok=True)
    summary_rows = []
    combined_labels = []
    combined_probabilities = []
    combined_predictions = {"patient_ids": [], "image_counts": []}

    for center_name, loader in target_loaders.items():
        predictions = predict_patients(model, loader, str(device))
        metrics = compute_patient_metrics(
            predictions["labels"], predictions["probabilities"]
        )
        print_metrics(center_name, predictions, metrics)
        save_patient_results(center_name, predictions, metrics, result_root)

        class_counts = loader.dataset.class_counts()
        summary_rows.append({
            "center": center_name,
            "n_patients": len(loader.dataset.records),
            "n_images": len(loader.dataset),
            "n_normal": class_counts[0],
            "n_cancer": class_counts[1],
            **metrics,
        })
        combined_labels.append(predictions["labels"])
        combined_probabilities.append(predictions["probabilities"])
        combined_predictions["patient_ids"].extend(predictions["patient_ids"])
        combined_predictions["image_counts"].append(predictions["image_counts"])

    overall_predictions = {
        "labels": np.concatenate(combined_labels),
        "probabilities": np.concatenate(combined_probabilities),
        "patient_ids": combined_predictions["patient_ids"],
        "image_counts": np.concatenate(combined_predictions["image_counts"]),
    }
    overall_metrics = compute_patient_metrics(
        overall_predictions["labels"], overall_predictions["probabilities"]
    )
    print_metrics("测试中心合并（微观）", overall_predictions, overall_metrics)
    save_patient_results("overall", overall_predictions, overall_metrics, result_root)
    summary_rows.append({
        "center": "overall",
        "n_patients": len(overall_predictions["labels"]),
        "n_images": int(overall_predictions["image_counts"].sum()),
        "n_normal": int((overall_predictions["labels"] == 0).sum()),
        "n_cancer": int((overall_predictions["labels"] == 1).sum()),
        **overall_metrics,
    })

    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(
        os.path.join(result_root, "summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    efficiency_frame = pd.DataFrame([{
        **parameter_stats,
        **hardware_info,
        **efficiency_stats,
        "flops": flops_info.get("total_flops", "N/A"),
    }])
    efficiency_frame.to_csv(
        os.path.join(result_root, "efficiency_report.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print(f"\n患者级汇总指标已保存至 {os.path.join(result_root, 'summary.csv')}")


if __name__ == "__main__":
    main()
