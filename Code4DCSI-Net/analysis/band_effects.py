"""
阶段一：多中心超声频谱的疾病效应 / 医院效应 / 交互效应统计分析

对应《改进方案.docx》3.2 与 5.1。在改网络之前先回答一个科学问题：

    超声频谱中，疾病信息与医院信息是否并非简单分离，而是存在
    频率依赖、类别依赖、医院依赖的条件耦合关系？

做法：
  1. 在**原始灰度强度空间**（未经 ImageNet 归一化）做正交归一化 FFT，
     按与模型完全一致的 16 条同心径向频带提取每张图的 log 幅值统计量；
  2. 以**患者**为独立统计单位（同一患者多张图先聚合），避免把图片当独立样本；
  3. 拟合两因素分解模型
         a_{i,k} = mu_k + s_{y_i,k} + d_{c_i,k} + r_{y_i,c_i,k} + eps_{i,k}
     得到每个频带的
         S_k = Var_y(s)   疾病主效应方差
         D_k = Var_c(d)   医院主效应方差
         I_k = Var_{y,c}(r) 疾病 x 医院交互效应方差
  4. 定义诊断安全干预指数
         Q_k = D_k / (P_k + lambda * I_k + eps),  P_k = S_k + eta * sigma^2_individual
     并归一化为条件频带门控的初始化先验 g0；
  5. 以医院（可选按中心 x 类别）为单位做患者级 Bootstrap，给出置信区间；
  6. 额外输出每个中心自己的 Q_{c,k}，用于检验频率角色是否具有医院依赖性（5.4）。

输出：
  outputs/band_analysis/band_effects.json   —— 供 `ablation_train.py train --prior_json` 读取
  outputs/band_analysis/band_effects.csv    —— 论文表格用
  outputs/band_analysis/band_effects.png    —— 频带角色分布图

重要提醒（改进方案 5.3 结尾）：如果统计结果并未发现明显的医院—疾病频谱交互，
或者该现象在独立中心无法复现，就不应硬造"条件耦合"理论，应按实际结果调整假说。
本脚本会输出交互项的 F 统计量与 p 值，供据此判断。
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------- #
# 直接按文件加载 spectral_intervention，避免触发 models/__init__（依赖 timm）   #
# --------------------------------------------------------------------------- #

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_HERE)
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

_SI_PATH = os.path.join(_PROJECT_DIR, "models", "spectral_intervention.py")
_spec = importlib.util.spec_from_file_location("_spectral_intervention", _SI_PATH)
_si = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_si)
radial_band_index = _si.radial_band_index

import torch  # noqa: E402  (FFT 与频带划分需要与模型完全一致)

from config import Config  # noqa: E402
from datasets import scan_patient_records  # noqa: E402

LOG_EPS = 1e-6


# --------------------------------------------------------------------------- #
# 频带特征提取                                                                  #
# --------------------------------------------------------------------------- #

def load_gray(path: str, image_size: Tuple[int, int]) -> np.ndarray:
    """读取图像并转为 [0, 1] 原始灰度强度（不做任何 ImageNet 归一化）。"""
    with Image.open(path) as img:
        gray = img.convert("L").resize((image_size[1], image_size[0]), Image.BILINEAR)
    return np.asarray(gray, dtype=np.float32) / 255.0


def band_features(
    gray: np.ndarray, num_bands: int, band_idx: np.ndarray
) -> np.ndarray:
    """返回单张图的频带特征 [num_bands, 3]：(mean(log A), std(log A), power(log A))。

    与模型一致：正交归一化 2D FFT + fftshift，频带按归一化半径等分。
    """
    t = torch.from_numpy(gray).view(1, 1, *gray.shape)
    fft = torch.fft.fft2(t, norm="ortho")
    shifted = torch.fft.fftshift(fft, dim=(-2, -1))
    log_amp = torch.log(torch.abs(shifted)[0, 0] + LOG_EPS)

    feats = np.zeros((num_bands, 3), dtype=np.float64)
    idx = torch.from_numpy(band_idx.reshape(-1)).long()
    flat = log_amp.reshape(-1)
    for k in range(num_bands):
        sel = flat[idx == k]
        if sel.numel() == 0:
            continue
        feats[k, 0] = float(sel.mean())
        feats[k, 1] = float(sel.std(unbiased=False))
        feats[k, 2] = float((sel ** 2).mean())
    return feats


def extract_patient_features(
    records,
    image_size: Tuple[int, int],
    num_bands: int,
    max_images_per_patient: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """返回 (a [N, K], labels [N], centers [N], patient_ids)。

    a[i, k] 为患者 i 在频带 k 的平均 log 幅值（患者级聚合）。
    """
    H, W = image_size
    band_idx_t, _ = radial_band_index(H, W, num_bands, torch.device("cpu"))
    band_idx = band_idx_t.numpy()

    rng = np.random.default_rng(seed)
    feats, labels, centers, ids = [], [], [], []

    for n, record in enumerate(records):
        paths = list(record.image_paths)
        if len(paths) > max_images_per_patient:
            sel = rng.choice(len(paths), size=max_images_per_patient, replace=False)
            paths = [paths[i] for i in sorted(sel)]

        per_image = []
        for path in paths:
            try:
                gray = load_gray(path, image_size)
            except Exception as e:  # 单张坏图不应中断整轮统计
                print(f"  [跳过] 读取失败 {path}: {type(e).__name__}")
                continue
            per_image.append(band_features(gray, num_bands, band_idx))

        if not per_image:
            print(f"  [跳过] 患者无有效图像：{record.patient_id}")
            continue

        mean_feat = np.mean(np.stack(per_image, axis=0), axis=0)  # [K, 3]
        feats.append(mean_feat[:, 0])                            # 取 mean(log A)
        labels.append(record.class_label)
        centers.append(record.domain_label)
        ids.append(record.patient_id)

        if (n + 1) % 50 == 0:
            print(f"  已处理患者 {n + 1}/{len(records)}")

    return (
        np.stack(feats, axis=0),
        np.asarray(labels, dtype=np.int64),
        np.asarray(centers, dtype=np.int64),
        ids,
    )


# --------------------------------------------------------------------------- #
# 两因素方差分解                                                                #
# --------------------------------------------------------------------------- #

def two_way_decomposition(
    a: np.ndarray, y: np.ndarray, c: np.ndarray
) -> Dict[str, np.ndarray]:
    """对每个频带做两因素（疾病 x 医院）方差分解。

    使用按单元样本量加权的函数型 ANOVA 分解（非平衡设计下的矩估计）：
        s_y   = m_{y.} - m
        d_c   = m_{.c} - m
        r_yc  = m_{yc} - m_{y.} - m_{.c} + m
        S = sum_y  (n_{y.}/N) s_y^2
        D = sum_c  (n_{.c}/N) d_c^2
        I = sum_yc (n_{yc}/N) r_yc^2
        resid = sum_i (a_i - m_{y_i c_i})^2 / (N - n_cells)

    Returns:
        dict，含 S / D / I / resid / S2（组内残差平方和）/ df_int / df_resid
    """
    N, K = a.shape
    ys = np.unique(y)
    cs = np.unique(c)

    n_yc = np.zeros((len(ys), len(cs)), dtype=np.float64)
    m_yc = np.zeros((len(ys), len(cs), K), dtype=np.float64)
    for i_y, yv in enumerate(ys):
        for i_c, cv in enumerate(cs):
            mask = (y == yv) & (c == cv)
            n = int(mask.sum())
            n_yc[i_y, i_c] = n
            if n > 0:
                m_yc[i_y, i_c] = a[mask].mean(axis=0)

    n_y = n_yc.sum(axis=1)                      # [Y]
    n_c = n_yc.sum(axis=0)                      # [C]
    with np.errstate(invalid="ignore", divide="ignore"):
        m_y = (n_yc[:, :, None] * m_yc).sum(axis=1) / np.maximum(n_y[:, None], 1)
        m_c = (n_yc[:, :, None] * m_yc).sum(axis=0) / np.maximum(n_c[:, None], 1)
    m = (n_yc[:, :, None] * m_yc).sum(axis=(0, 1)) / max(N, 1)

    s_y = m_y - m[None, :]                      # [Y, K]
    d_c = m_c - m[None, :]                      # [C, K]
    r_yc = m_yc - m_y[:, None, :] - m_c[None, :, :] + m[None, None, :]  # [Y, C, K]

    w_y = n_y / max(N, 1)
    w_c = n_c / max(N, 1)
    w_yc = n_yc / max(N, 1)

    S = (w_y[:, None] * s_y ** 2).sum(axis=0)
    D = (w_c[:, None] * d_c ** 2).sum(axis=0)
    I = (w_yc[:, :, None] * r_yc ** 2).sum(axis=(0, 1))

    # 组内残差（患者个体差异 + 噪声）
    cell_mean_per_sample = np.zeros_like(a)
    for i_y, yv in enumerate(ys):
        for i_c, cv in enumerate(cs):
            mask = (y == yv) & (c == cv)
            if mask.any():
                cell_mean_per_sample[mask] = m_yc[i_y, i_c]
    ss_resid = ((a - cell_mean_per_sample) ** 2).sum(axis=0)
    n_cells = int((n_yc > 0).sum())
    df_resid = max(N - n_cells, 1)
    resid = ss_resid / df_resid

    df_int = max((len(ys) - 1) * (len(cs) - 1), 0)
    ss_int = (n_yc[:, :, None] * r_yc ** 2).sum(axis=(0, 1))

    return {
        "S": S,
        "D": D,
        "I": I,
        "resid": resid,
        "ss_int": ss_int,
        "ss_resid": ss_resid,
        "df_int": df_int,
        "df_resid": df_resid,
        "n_cells": n_cells,
        "N": N,
    }


def interaction_f_test(dec: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """交互项 F 统计量与 p 值（每个频带一个）。

    注意（P1 统计告警）：本实现基于按单元样本量加权的边际均值矩估计，
    在非平衡设计（各中心/类别患者数不等）下，主效应与交互效应不严格正交，
    因此 F/p 仅作探索性参考，不应作为严格显著性证据。
    正式论文建议改用患者级线性模型的嵌套比较（疾病+中心 vs 疾病+中心+交互）
    并做 partial F-test；在改用之前，务必同时报告 I 占比与 Bootstrap CI。
    """
    df_int = dec["df_int"]
    df_resid = dec["df_resid"]
    if df_int <= 0 or df_resid <= 0:
        nan = np.full_like(dec["I"], np.nan)
        return nan, nan

    ms_int = dec["ss_int"] / df_int
    ms_resid = dec["ss_resid"] / df_resid
    with np.errstate(invalid="ignore", divide="ignore"):
        F = ms_int / np.maximum(ms_resid, 1e-12)

    try:
        from scipy.stats import f as f_dist
        p = f_dist.sf(F, df_int, df_resid)
    except Exception:
        p = np.full_like(F, np.nan)
    return F, p


def safe_index(
    D: np.ndarray, P: np.ndarray, I: np.ndarray, lambda_coupling: float, eps: float
) -> np.ndarray:
    return D / (P + lambda_coupling * I + eps)


# --------------------------------------------------------------------------- #
# Bootstrap                                                                     #
# --------------------------------------------------------------------------- #

def bootstrap_effects(
    a: np.ndarray,
    y: np.ndarray,
    c: np.ndarray,
    n_boot: int,
    eta: float,
    lambda_coupling: float,
    eps: float,
    unit: str,
    seed: int,
) -> Dict[str, np.ndarray]:
    """患者级 Bootstrap，返回各效应的 2.5% / 97.5% 分位数。"""
    rng = np.random.default_rng(seed)
    keys = ["S", "D", "I", "P", "Q"]
    samples = {k: [] for k in keys}

    groups: Dict[Tuple[int, int], np.ndarray] = defaultdict(list)
    if unit == "cell":
        for idx in range(len(a)):
            groups[(int(y[idx]), int(c[idx]))].append(idx)
    else:  # center
        for idx in range(len(a)):
            groups[(-1, int(c[idx]))].append(idx)
    group_indices = [np.asarray(v) for v in groups.values()]

    for _ in range(n_boot):
        picked = np.concatenate([
            rng.choice(g, size=len(g), replace=True) for g in group_indices
        ])
        a_b, y_b, c_b = a[picked], y[picked], c[picked]
        try:
            dec = two_way_decomposition(a_b, y_b, c_b)
        except Exception:
            continue
        P = dec["S"] + eta * dec["resid"]
        Q = safe_index(dec["D"], P, dec["I"], lambda_coupling, eps)
        samples["S"].append(dec["S"])
        samples["D"].append(dec["D"])
        samples["I"].append(dec["I"])
        samples["P"].append(P)
        samples["Q"].append(Q)

    out = {}
    for k, v in samples.items():
        if not v:
            out[f"{k}_ci_low"] = np.full(a.shape[1], np.nan)
            out[f"{k}_ci_high"] = np.full(a.shape[1], np.nan)
            continue
        arr = np.stack(v, axis=0)
        out[f"{k}_ci_low"] = np.percentile(arr, 2.5, axis=0)
        out[f"{k}_ci_high"] = np.percentile(arr, 97.5, axis=0)
    return out


# --------------------------------------------------------------------------- #
# 每中心频带角色（5.4）                                                         #
# --------------------------------------------------------------------------- #

def per_center_roles(
    a: np.ndarray, y: np.ndarray, c: np.ndarray,
    eta: float, lambda_coupling: float, eps: float,
) -> Dict[int, Dict[str, np.ndarray]]:
    """对每个中心单独计算 Q_{c,k}，检验频率角色是否具有医院依赖性。

    操作化定义：
        D_{c,k} = (m_{.c} - m)^2                    该中心相对总均值的偏移（医院差异）
        S_{c,k} = sum_y (n_{yc}/n_{.c}) (m_{yc} - m_{.c})^2   中心内部疾病差异
        I_{c,k} = sum_y (n_{yc}/n_{.c}) (m_{yc} - m_{y.} - m_{.c} + m)^2  中心内交互偏离
        P_{c,k} = S_{c,k} + eta * resid_c
    """
    N, K = a.shape
    ys = np.unique(y)
    cs = np.unique(c)
    grand = a.mean(axis=0)

    out: Dict[int, Dict[str, np.ndarray]] = {}
    for cv in cs:
        mask_c = c == cv
        a_c, y_c = a[mask_c], y[mask_c]
        m_c = a_c.mean(axis=0)
        D_c = (m_c - grand) ** 2

        S_c = np.zeros(K)
        I_c = np.zeros(K)
        cell_means = {}
        for yv in ys:
            m_cell = (y_c == yv)
            if m_cell.any():
                cell_means[yv] = a_c[m_cell].mean(axis=0)

        n_c = len(a_c)
        for yv in ys:
            mask_yc = y_c == yv
            n_yc = int(mask_yc.sum())
            if n_yc == 0:
                continue
            w = n_yc / max(n_c, 1)
            m_yc = cell_means[yv]
            m_y = a[y == yv].mean(axis=0)
            S_c += w * (m_yc - m_c) ** 2
            I_c += w * (m_yc - m_y - m_c + grand) ** 2

        resid_c = np.zeros(K)
        for yv in ys:
            mask_yc = y_c == yv
            if mask_yc.any():
                resid_c += ((a_c[mask_yc] - cell_means[yv]) ** 2).sum(axis=0)
        n_cells_c = len(cell_means)
        resid_c = resid_c / max(n_c - n_cells_c, 1)

        P_c = S_c + eta * resid_c
        Q_c = safe_index(D_c, P_c, I_c, lambda_coupling, eps)
        out[int(cv)] = {"D": D_c, "S": S_c, "I": I_c, "P": P_c, "Q": Q_c}
    return out


# --------------------------------------------------------------------------- #
# 主流程                                                                       #
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[Sequence[str]] = None):
    p = argparse.ArgumentParser(description="多中心超声频带效应统计分析（阶段一）")
    p.add_argument("--image_size", type=int, nargs=2, default=[224, 224])
    p.add_argument("--num_bands", type=int, default=16)
    p.add_argument("--max_images_per_patient", type=int, default=8)
    p.add_argument("--max_patients_per_cell", type=int, default=None,
                   help="每个 (中心, 类别) 单元只取前 N 位患者；仅用于快速冒烟测试，"
                        "正式分析不要设置")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_boot", type=int, default=500)
    p.add_argument("--bootstrap_unit", type=str, default="cell",
                   choices=["cell", "center"])
    p.add_argument("--lambda_coupling", type=float, default=1.0)
    p.add_argument("--eta_individual", type=float, default=0.5,
                   help="P_k = S_k + eta * sigma^2_individual 中的 eta")
    p.add_argument("--interaction_share_threshold", type=float, default=0.2,
                   help="判定交互效应量可观的 I/(S+D+I) 阈值；统计显著但占比低于此值不计入")
    p.add_argument("--eps", type=float, default=1e-6)
    p.add_argument("--gate_min", type=float, default=0.02)
    p.add_argument("--gate_max", type=float, default=0.98)
    p.add_argument("--include_targets", action="store_true",
                   help="把独立测试中心也纳入统计（默认排除，避免信息泄漏）")
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--cache", type=str, default=None, help="特征缓存 npz 路径")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None):
    args = parse_args(argv)
    cfg = Config()
    image_size = (args.image_size[0], args.image_size[1])
    out_dir = args.output_dir or os.path.join(cfg.output_dir, "band_analysis")
    os.makedirs(out_dir, exist_ok=True)

    center_dirs = list(cfg.center_dirs)
    center_names = list(cfg.center_names)
    if args.include_targets:
        center_dirs += list(cfg.target_dirs)
        center_names += list(cfg.target_names)

    print(f">>> 扫描中心：{center_names}")
    records = scan_patient_records(center_dirs)
    if args.max_patients_per_cell is not None:
        print(
            f"[冒烟模式] 每个 (中心, 类别) 单元只取前 {args.max_patients_per_cell} 位患者，"
            "结果不可用于论文。"
        )
        buckets: Dict[Tuple[int, int], List] = defaultdict(list)
        for r in records:
            buckets[(r.domain_label, r.class_label)].append(r)
        records = [
            r
            for key in sorted(buckets)
            for r in buckets[key][: args.max_patients_per_cell]
        ]
    print(f">>> 患者数：{len(records)}")

    # ---- 特征提取（可缓存）----
    if args.cache and os.path.isfile(args.cache):
        print(f">>> 读取特征缓存：{args.cache}")
        data = np.load(args.cache, allow_pickle=True)
        a, y, c, ids = data["a"], data["y"], data["c"], list(data["ids"])
    else:
        print(">>> 提取频带特征（在原始灰度强度空间做 FFT，不做 ImageNet 归一化）...")
        a, y, c, ids = extract_patient_features(
            records, image_size, args.num_bands,
            args.max_images_per_patient, args.seed,
        )
        if args.cache:
            np.savez_compressed(args.cache, a=a, y=y, c=c, ids=np.array(ids, dtype=object))
            print(f">>> 特征缓存已写入：{args.cache}")

    print(f">>> 统计单位：患者 {a.shape[0]} 人，频带 {a.shape[1]} 条")
    print(f"    疾病分布 normal={int((y == 0).sum())} cancer={int((y == 1).sum())}")
    print(f"    中心分布 {dict(zip(*np.unique(c, return_counts=True)))}")

    # 设计可识别性检查：两因素分解至少需要 2 个中心 x 2 个类别
    n_centers = int(np.unique(c).size)
    n_classes = int(np.unique(y).size)
    if n_centers < 2 or n_classes < 2:
        raise RuntimeError(
            f"实验设计退化：中心数={n_centers}、类别数={n_classes}。"
            "两因素方差分解至少需要 2 个中心与 2 个类别，"
            "请检查数据或是否误用了 --max_patients_per_cell。"
        )

    # ---- 两因素分解 ----
    dec = two_way_decomposition(a, y, c)
    S, D, I, resid = dec["S"], dec["D"], dec["I"], dec["resid"]
    P = S + args.eta_individual * resid
    Q = safe_index(D, P, I, args.lambda_coupling, args.eps)
    F, pval = interaction_f_test(dec)

    # 交互项的效应量占比：统计显著不等于效应量可观，两者必须一起看
    total_var = np.maximum(S + D + I, 1e-12)
    I_share = I / total_var

    # ---- Bootstrap ----
    print(f">>> 患者级 Bootstrap（{args.n_boot} 次，单位={args.bootstrap_unit}）...")
    ci = bootstrap_effects(
        a, y, c, args.n_boot, args.eta_individual,
        args.lambda_coupling, args.eps, args.bootstrap_unit, args.seed,
    )

    # ---- 门控先验 ----
    # 直接复用模型侧的 BandRolePrior，保证分析输出的 g0 与训练时实际使用的
    # 归一化方式完全一致（g0 = gate_min + (gate_max - gate_min) * Q / max(Q)）。
    prior = _si.BandRolePrior(
        D=torch.from_numpy(D).float(),
        P=torch.from_numpy(P).float(),
        I=torch.from_numpy(I).float(),
        lambda_coupling=args.lambda_coupling,
        eps=args.eps,
        gate_min=args.gate_min,
        gate_max=args.gate_max,
        source="band_effects.py",
    )
    g0 = prior.g0.numpy()
    if float(np.ptp(Q)) <= 0.0:
        print("[警告] 所有频带 Q_k 相同，门控先验退化为均匀值。")
    # 修复 P1：门控区分度诊断。min-max 归一化是相对排序，
    # 若最小门控仍 > 0.5，说明没有形成"保护/干预"的清晰分离。
    gate_diag = {
        "g0_min": float(g0.min()),
        "g0_max": float(g0.max()),
        "g0_span": float(np.ptp(g0)),
        "all_g0_above_half": bool((g0 > 0.5).all()),
        "n_bands_below_half": int((g0 <= 0.5).sum()),
    }
    if gate_diag["all_g0_above_half"]:
        print(
            f"[警告] 门控区分度不足：16 个频带 g0 全部 > 0.5 "
            f"(min={gate_diag['g0_min']:.3f}, span={gate_diag['g0_span']:.3f})。\n"
            "       min-max 归一化只反映相对排序，未形成'诊断安全保护 vs 风格干预'的分离；\n"
            "       full 与 full_no_intervention 差距偏小可能与此有关。\n"
            "       建议训练后检查 gate_profile.csv 的 g 是否已产生区分，"
            "必要时重设归一化（如以 Q 中位数为界）后重跑 bands。"
        )

    # ---- 每中心角色 ----
    per_center = per_center_roles(a, y, c, args.eta_individual, args.lambda_coupling, args.eps)

    band_centers = (np.arange(args.num_bands) + 0.5) / args.num_bands

    # ---- 写出 JSON ----
    bands = []
    for k in range(args.num_bands):
        bands.append({
            "band": k,
            "radius_center": float(band_centers[k]),
            "S": float(S[k]), "D": float(D[k]), "I": float(I[k]),
            "resid": float(resid[k]), "P": float(P[k]), "Q": float(Q[k]),
            "I_share": float(I_share[k]),
            "g0": float(g0[k]),
            "F_interaction": float(F[k]) if np.isfinite(F[k]) else None,
            "p_interaction": float(pval[k]) if np.isfinite(pval[k]) else None,
            "S_ci": [float(ci["S_ci_low"][k]), float(ci["S_ci_high"][k])],
            "D_ci": [float(ci["D_ci_low"][k]), float(ci["D_ci_high"][k])],
            "I_ci": [float(ci["I_ci_low"][k]), float(ci["I_ci_high"][k])],
            "Q_ci": [float(ci["Q_ci_low"][k]), float(ci["Q_ci_high"][k])],
        })

    payload = {
        "num_bands": args.num_bands,
        "image_size": list(image_size),
        "intensity_space": "raw_gray_0_1",
        "stat_unit": "patient",
        "centers": center_names,
        "n_patients": int(a.shape[0]),
        "lambda_coupling": args.lambda_coupling,
        "eta_individual": args.eta_individual,
        "eps": args.eps,
        "gate_min": args.gate_min,
        "gate_max": args.gate_max,
        "bootstrap": {"n_boot": args.n_boot, "unit": args.bootstrap_unit},
        "df_interaction": int(dec["df_int"]),
        "df_resid": int(dec["df_resid"]),
        "bands": bands,
        "g0": g0.tolist(),
        "gate_diagnostic": gate_diag,
        "f_test_caveat": (
            "非平衡设计下基于边际均值的 F/p 仅作探索性参考，"
            "主效应与交互效应不严格正交；正式结论请用嵌套模型 partial F-test。"
        ),
        "per_center": {
            center_names[c_idx] if c_idx < len(center_names) else str(c_idx): {
                k: v.tolist() for k, v in stats.items()
            }
            for c_idx, stats in per_center.items()
        },
    }
    json_path = os.path.join(out_dir, "band_effects.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # ---- 写出 CSV ----
    csv_path = os.path.join(out_dir, "band_effects.csv")
    fieldnames = [
        "band", "radius_center", "S", "S_ci_low", "S_ci_high",
        "D", "D_ci_low", "D_ci_high", "I", "I_ci_low", "I_ci_high",
        "I_share", "resid", "P", "Q", "Q_ci_low", "Q_ci_high",
        "F_interaction", "p_interaction", "g0",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for k, b in enumerate(bands):
            writer.writerow({
                "band": b["band"],
                "radius_center": f"{b['radius_center']:.4f}",
                "S": f"{b['S']:.6e}",
                "S_ci_low": f"{ci['S_ci_low'][k]:.6e}",
                "S_ci_high": f"{ci['S_ci_high'][k]:.6e}",
                "D": f"{b['D']:.6e}",
                "D_ci_low": f"{ci['D_ci_low'][k]:.6e}",
                "D_ci_high": f"{ci['D_ci_high'][k]:.6e}",
                "I": f"{b['I']:.6e}",
                "I_ci_low": f"{ci['I_ci_low'][k]:.6e}",
                "I_ci_high": f"{ci['I_ci_high'][k]:.6e}",
                "I_share": f"{b['I_share']:.4f}",
                "resid": f"{b['resid']:.6e}",
                "P": f"{b['P']:.6e}",
                "Q": f"{b['Q']:.6f}",
                "Q_ci_low": f"{ci['Q_ci_low'][k]:.6f}",
                "Q_ci_high": f"{ci['Q_ci_high'][k]:.6f}",
                "F_interaction": "" if b["F_interaction"] is None else f"{b['F_interaction']:.4f}",
                "p_interaction": "" if b["p_interaction"] is None else f"{b['p_interaction']:.4e}",
                "g0": f"{b['g0']:.4f}",
            })

    # ---- 图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        x = np.arange(args.num_bands)

        axes[0].bar(x - 0.25, S, width=0.25, label="S (disease)")
        axes[0].bar(x, D, width=0.25, label="D (center)")
        axes[0].bar(x + 0.25, I, width=0.25, label="I (interaction)")
        axes[0].set_ylabel("variance component")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(x, Q, marker="o", label="Q_k")
        axes[1].fill_between(x, ci["Q_ci_low"], ci["Q_ci_high"], alpha=0.2)
        axes[1].set_ylabel("Q_k = D / (P + λI + ε)")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        axes[2].plot(x, g0, marker="s", label="g0 (gate prior)")
        axes[2].set_xlabel("radial band index (0 = lowest frequency)")
        axes[2].set_ylabel("gate prior")
        axes[2].legend()
        axes[2].grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "band_effects.png"), dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"[警告] 绘图失败（不影响数值结果）: {e}")

    # ---- 控制台报告 ----
    print("\n" + "=" * 90)
    print("  频带效应分析结果（患者级，单位：log 幅值方差）")
    print("=" * 90)
    print(f"{'band':>5} {'S(疾病)':>12} {'D(医院)':>12} {'I(交互)':>12} "
          f"{'I占比':>8} {'Q':>10} {'p_int':>10} {'g0':>7}")
    for k, b in enumerate(bands):
        p_str = "" if b["p_interaction"] is None else f"{b['p_interaction']:.2e}"
        print(
            f"{b['band']:>5} {b['S']:>12.4e} {b['D']:>12.4e} {b['I']:>12.4e} "
            f"{b['I_share']:>8.3f} {b['Q']:>10.4f} {p_str:>10} {b['g0']:>7.3f}"
        )

    sig = np.isfinite(pval) & (pval < 0.05)
    substantial = sig & (I_share >= args.interaction_share_threshold)
    print(f"\n>>> 交互效应统计显著的频带数（p<0.05）：{int(sig.sum())}/{args.num_bands}")
    print(f">>> 其中效应量可观的频带数（I 占比 >= {args.interaction_share_threshold}）："
          f"{int(substantial.sum())}/{args.num_bands}")
    print("    注意：样本量大时极小的交互效应也可能统计显著，必须同时看 I 占比，")
    print("          只有『显著且占比可观』的频带才足以支撑条件耦合叙事。")

    if substantial.sum() == 0:
        print(
            "\n    [结论] 未发现效应量可观的医院—疾病频谱交互。\n"
            "    按改进方案 5.3 的提醒，此时不应硬造“条件耦合”理论，\n"
            "    应依据实际结果调整假说（例如退回到更简单的域风格干预叙事）。"
        )
    else:
        print("\n    [结论] 存在频率依赖的疾病—医院交互，可支撑条件频谱耦合假说，")
        print("           但仍需在独立中心复现后才能写入论文。")

    print(f"\n结果已保存：\n  {json_path}\n  {csv_path}")
    print(f"  {os.path.join(out_dir, 'band_effects.png')}")
    print("\n下一步：python ablation_train.py train --variant full --prior_json " + json_path)
