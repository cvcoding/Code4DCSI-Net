"""
统一训练引擎（纯库，无命令行入口）

唯一执行入口是 ablation_train.py；本模块只提供被它调用的函数。
合并自原先四个训练脚本：train.py / train_dcs.py / ablation_factorial.py / loco_train.py。

内容：
  * VARIANTS      —— 当前实验变体的统一定义（主模型 / 主消融 / 附加消融 / 对比 / L_role 对照）
  * build_*       —— 模型 / 损失 / 数据的统一构建
  * train_one_epoch / evaluate / test_on_targets —— 训练与评估
  * run_experiment —— 单个（变体, 种子, 折）的完整流程：训练 → 选模型 → 目标域评估
  * dump_gate_profile / report_gate_prior_correlation —— 改进方案 5.3 的门控机制验证

约定：
  1. 学习率调度统一为 CosineAnnealingLR 按 epoch 步进，warmup 只作用于 encoder 参数组；
  2. 模型选择一律用患者级 AUC，独立测试中心（"测试-" 前缀）绝不参与训练或选模型；
  3. 所有变体共用同一套数据划分、训练预算与评估口径，保证可比。
"""

from __future__ import annotations

import copy
import csv
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score

from config import Config
from datasets import (
    build_dataloaders,
    build_loco_dataloaders,
    build_target_dataloaders,
)
from losses import DCSITotalLoss
from models import FreqDANN
from models.grl import grl_lambda_schedule
from models.spectral_intervention import BandRolePrior
from utils import (
    AverageMeter,
    EarlyStopping,
    MetricTracker,
    compute_class_weights,
    compute_patient_metrics,
    find_optimal_threshold,
    load_checkpoint,
    plot_training_curves,
    predict_patients,
    save_checkpoint,
    set_seed,
)


# ======================================================================= #
# 变体定义                                                                   #
# ======================================================================= #
# 字段：
#   group        : 统一为 "main"（历史 legacy / factorial 分组已随旧变体一并移除）
#   loss         : "dcs" -> DCSITotalLoss（分类 / 对抗 / 一致性 / 角色先验 四项）
#   use_freq     : 是否启用训练期干预图（双流前向）
#   stream_mode  : dual（当前全部变体均使用）
#   intervention : dcs（条件频谱干预）| identity（第二路吃同一张原图，无任何干预）
#                  | none（不生成第二路输入）
#   lambda_*     : 各项损失权重
#   dcs          : 对 ConditionalSpectralIntervention 构造参数的覆盖项
#   use_lowrank  : 是否启用低秩设备子空间正交补投影（完整模型 full 为 True）
#   desc         : 中文说明
#
# 历史变体（旧版六变体、析因九变体、dcs 负对照等）已按要求移除；
# 需要复现旧结果时请使用 engine.py.bak-before-c2-trim。

VARIANTS: Dict[str, dict] = {
    # ---------------- 完整模型（真 full）：低秩 + DCSI ---------------- #
    "full": dict(
        group="main", loss="dcs",
        use_freq=True, stream_mode="dual", intervention="dcs",
        lambda_adv=0.0, lambda_cons=0.2, lambda_role=1.0,
        dcs={},
        use_lowrank=True,
        desc="完整模型（真 full）：低秩设备子空间正交补投影 + DCSI 频域分带幅值交换"
             " + 一致性 + 角色先验（无域对抗）；旧名 full_lowrank",
    ),
    # ---------------- 主消融：去掉低秩投影 ---------------- #
    "full_no_lowrank": dict(
        group="main", loss="dcs",
        use_freq=True, stream_mode="dual", intervention="dcs",
        lambda_adv=0.0, lambda_cons=0.2, lambda_role=1.0,
        dcs={},
        use_lowrank=False,
        desc="主消融：相对完整模型 full 去掉低秩设备子空间正交补投影；"
             "DCSI / 一致性 / 角色先验完全相同；旧名 full",
    ),
    # ---------------- 主消融：保留低秩、不做频域干预 ---------------- #
    "full_no_intervention": dict(
        group="main", loss="dcs",
        use_freq=True, stream_mode="dual", intervention="identity",
        lambda_adv=0.0, lambda_cons=0.2, lambda_role=1.0,
        dcs={},
        use_lowrank=True,
        desc="主消融：相对完整模型 full 去掉频域干预（保留低秩投影），"
             "第二路与第一路输入同一张原图；双流前向、L_cls(aug)、L_cons 全部保留"
             "（投影头含 Dropout，两路特征不同，L_cons 仍非零）。无频带即无门控，L_role 恒为 0",
    ),
    # ---------------- 对比 ---------------- #
    "model_adv": dict(
        group="main", loss="dcs",
        use_freq=False, stream_mode="dual", intervention="none",
        lambda_adv=3.0, lambda_cons=0.2, lambda_role=1.0,
        dcs={},
        # ---- 以下字段仅 model_adv 拥有，是对抗分支的修复开关 ---- #
        # adv_mode        : 类内（class-conditional）域对抗，只在同一类别内部要求
        #                   特征与中心无关，避免把"亮度=标签方向"一起抹掉。
        # adv_ramp_epochs : GRL λ 的 ramp 长度（按 epoch 计）。缺省时沿用旧的
        #                   num_epochs 口径，λ 要到第 50 轮才接近 1，
        #                   而实际训练在 30 轮左右就结束，对抗长期偏弱。
        # lambda_adv      : 由 1.0 提到 3.0。修复前的日志显示
        #                   train_dom_acc≈0.38（7 中心随机水平 0.14），
        #                   判别器始终能猜出中心，说明对抗压力不足以压掉亮度捷径。
        #                   可用 --adv_lambda 在不改代码的情况下扫这个值。
        adv_mode="class_conditional",
        adv_ramp_epochs=20,
        adv_min_class_count=2,
        desc="对比模型：对抗模型（不生成干预图，只保留域对抗；无干预图/门控时 "
             "L_cons 与 L_role 自动归零）。修复版：λ_adv=3.0、类内域对抗、"
             "全局域均衡权重、GRL ramp=20 轮；其 lambda_adv 与主模型不同，"
             "属对照而非严格留一",
    ),
    # 修改前的 model_adv（λ_adv=1.0、整 batch 类无关域对抗、batch 内逆频均衡、
    # GRL 按 num_epochs 规划）。保留用于复现历史结果，默认不运行。
    "model_adv_legacy": dict(
        group="main", loss="dcs",
        use_freq=False, stream_mode="dual", intervention="none",
        lambda_adv=1.0, lambda_cons=0.2, lambda_role=1.0,
        dcs={},
        desc="历史对照：修复前的 model_adv（λ_adv=1.0、类无关域对抗、"
             "batch 内逆频均衡），用于复现旧结果；默认 all 时一并运行",
    ),
    # ---------------- L_role 反事实对照（仅用于角色先验评估） ---------------- #
    # 与主模型 full 只差 lambda_role（1.0 -> 0.0），其余完全相同。
    "full_minus_role": dict(
        group="main", loss="dcs",
        use_freq=True, stream_mode="dual", intervention="dcs",
        lambda_adv=0.0, lambda_cons=0.2, lambda_role=0.0,
        dcs={},
        use_lowrank=True,
        desc="消融：相对完整模型 full 仅把 lambda_role 置 0"
             "（保留低秩投影、DCSI 与一致性，其余完全相同）",
    ),
}

MAIN_MODEL = "full"              # 真完整模型 = 低秩 + DCSI（旧名 full_lowrank）
COMPARISON_MODEL = "model_adv"
LOO_REFERENCE = MAIN_MODEL  # 兼容旧字段名：差值表以主模型为参照
LOO_ABLATIONS = [
    ("full_no_lowrank", "低秩投影",
     "主消融：相对完整模型 full 去掉低秩设备子空间正交补投影；其余完全相同"),
    ("full_no_intervention", "频域干预",
     "主消融：相对完整模型 full 去掉频域干预（保留低秩），第二路与第一路输入同一张原图"),
    ("full_minus_role", "角色先验",
     "消融：相对完整模型 full 仅把 lambda_role 置 0（保留低秩、DCSI 与一致性）"),
    ("model_adv", "频域干预（对比）",
     "对比模型：不生成干预图、只保留域对抗；其 lambda_adv 与主模型不同，非严格留一"),
]
LOO_VARIANTS = [name for name, _, _ in LOO_ABLATIONS]

# L_role 评估用的成对变体：唯一差别是 lambda_role（两者均含低秩）。
ROLE_EVAL_PAIR = (MAIN_MODEL, "full_minus_role")

# 核心集合 = 主模型 + 主消融 + 角色消融 + 对比。
CORE_VARIANTS = [LOO_REFERENCE] + LOO_VARIANTS

# 默认运行集合（`python ablation_train.py` 不带任何参数时）：全部实验，等价于 --variant all。
DEFAULT_VARIANTS = list(VARIANTS.keys())

GROUPS = {
    "all": list(VARIANTS.keys()),
    "main": list(VARIANTS.keys()),
    "core": list(CORE_VARIANTS),
    "loo": list(CORE_VARIANTS),
    "default": list(DEFAULT_VARIANTS),
    "role": list(ROLE_EVAL_PAIR),
    "lowrank": ["full"],
    "extended": [k for k in VARIANTS if k not in DEFAULT_VARIANTS],
}


def resolve_variant_names(request: str) -> List[str]:
    """把 --variant 的取值解析为变体名列表。

    支持组名 default（本目录默认：全部变体，等价 all）
    / core / loo（主模型 + 主消融 + 角色消融 + 对比）
    / role（L_role 评估对）/ extended / lowrank / main / all，
    也支持逗号分隔的变体名。
    """
    if request in GROUPS:
        return list(GROUPS[request])
    names = [n.strip() for n in request.split(",") if n.strip()]
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        raise ValueError(
            f"未知变体：{unknown}\n可选：{list(VARIANTS.keys())} 或组名 {list(GROUPS.keys())}"
        )
    return names


# ======================================================================= #
# 构建：数据 / 模型 / 损失                                                   #
# ======================================================================= #

def build_data(cfg: Config, holdout: Optional[str] = None,
               model_selection: str = "internal") -> dict:
    """构建训练 / 模型选择 / 留出中心数据。

    holdout=None 时为常规划分（各源中心内部患者级划分）；
    holdout 指定中心名时为留一中心（LOCO）的一折。
    """
    if holdout:
        loaders = build_loco_dataloaders(
            center_dirs=cfg.center_dirs,
            holdout_center=holdout,
            image_size=cfg.image_size,
            batch_size=cfg.batch_size,
            val_split=cfg.val_split,
            num_workers=cfg.num_workers,
            seed=cfg.seed,
        )
        selection = (
            loaders["holdout"] if model_selection == "holdout" else loaders["internal_val"]
        )
        return {
            "train": loaders["train"],
            "selection": selection,
            "holdout": loaders["holdout"],
            "train_center_names": list(loaders["train_center_names"]),
            "holdout_center_name": holdout,
        }

    train_loader, val_loader, _ = build_dataloaders(
        center_dirs=cfg.center_dirs,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        val_split=cfg.val_split,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )
    return {
        "train": train_loader,
        "selection": val_loader,
        "holdout": None,
        "train_center_names": list(cfg.center_names),
        "holdout_center_name": None,
    }


def build_dcs_kwargs(args, overrides: Optional[dict] = None, cfg=None) -> dict:
    """由命令行参数 + 变体覆盖项构造 ConditionalSpectralIntervention 的参数。

    先验解析优先级（修复 P0：不再静默退化为低频先验）：
      1. 显式 --prior_json；
      2. 自动发现 <cfg.output_dir>/band_analysis/band_effects.json；
      3. 均未找到：默认明确报错；只有显式 --allow_fallback_prior 才退化。
    这样 `python ablation_train.py train --variant full` 与 `... all` 使用同一先验。
    """
    prior_json = getattr(args, "prior_json", None)
    allow_fallback = bool(getattr(args, "allow_fallback_prior", False))

    default_dir = (
        os.path.join(cfg.output_dir, "band_analysis")
        if cfg is not None else None
    )
    candidate = os.path.join(default_dir, "band_effects.json") if default_dir else None

    # 显式给的先验路径若已失效（旧 checkpoint 记录了旧机器路径），
    # 也尝试用默认文件接管，避免 backfill/eval_only 因路径漂移失败。
    if prior_json and not os.path.isfile(prior_json):
        print(f"[先验] 记录的先验路径不存在：{prior_json}，尝试默认文件兜底。")
        prior_json = None

    if not prior_json:
        if candidate and os.path.isfile(candidate):
            prior_json = candidate
            print(f"[先验] 自动发现统计先验：{prior_json}")
        elif not allow_fallback:
            raise FileNotFoundError(
                "DCSI 变体需要真实频带统计先验，但既未传有效的 --prior_json，"
                f"也未找到默认文件：{candidate or '<无 cfg.output_dir>'}\n"
                "请先运行 `python ablation_train.py bands` 生成先验，或用 --prior_json 显式指定；"
                "若确实要复现旧版低频先验，请显式加 --allow_fallback_prior。"
            )

    if prior_json:
        prior = BandRolePrior.from_json(
            prior_json,
            lambda_coupling=args.lambda_coupling,
            gate_min=args.gate_min,
            gate_max=args.gate_max,
        )
    else:
        prior = BandRolePrior.low_frequency_fallback(
            args.num_bands, beta=args.reference_beta
        )
        print(
            "[警告] 使用 --allow_fallback_prior：门控退化为“低频=域风格”的旧先验，"
            "正式论文实验请勿使用。"
        )

    kwargs = {
        "num_bands": args.num_bands,
        "prior": prior,
        "learnable_gate": not args.freeze_gate,
        "pairing": args.pairing,
        "negative_control_ratio": args.negative_control_ratio,
        "allow_cross_class_fallback": getattr(args, "allow_cross_class_fallback", False),
        "rho_max": args.rho_max,
        "energy_budget_mode": args.energy_budget_mode,
        "energy_budget_ratio": args.energy_budget_ratio,
        "energy_budget": args.energy_budget,
        "reference_beta": args.reference_beta,
        "rho_sampling": args.rho_sampling,
        "pre_normalize": not args.no_pre_normalize,
        "intensity_mode": args.intensity_mode,
    }
    kwargs.update(overrides or {})
    return kwargs


def build_model(cfg: Config, spec: dict, num_domains: int, pretrained: bool,
                dcs_kwargs: Optional[dict], args=None) -> FreqDANN:
    use_lowrank = bool(
        spec.get("use_lowrank", False)
        or (args is not None and getattr(args, "use_lowrank", False))
    )
    lowrank_k = int(getattr(args, "lowrank_k", 8)) if args is not None else 8
    lowrank_ema = float(getattr(args, "lowrank_ema", 0.99)) if args is not None else 0.99
    lowrank_update_every = int(getattr(args, "lowrank_update_every", 20)) if args is not None else 20
    lowrank_position = str(getattr(args, "lowrank_position", "pre_logits")) if args is not None else "pre_logits"
    return FreqDANN(
        phase_encoder_name=cfg.phase_encoder_name,
        amp_encoder_name=cfg.amp_encoder_name,
        feature_dim=cfg.feature_dim,
        disc_hidden_dim=cfg.disc_hidden_dim,
        num_classes=cfg.num_classes,
        num_domains=num_domains,
        pretrained=pretrained,
        use_frequency_decomp=spec["use_freq"],
        stream_mode=spec["stream_mode"],
        intervention=spec["intervention"],
        dcs_kwargs=dcs_kwargs if spec["intervention"] == "dcs" else None,
        use_lowrank=use_lowrank,
        lowrank_k=lowrank_k,
        lowrank_ema=lowrank_ema,
        lowrank_update_every=lowrank_update_every,
        lowrank_position=lowrank_position,
    )


def build_criterion(spec: dict, class_weights, args, domain_counts=None) -> nn.Module:
    # 仅 model_adv（spec 里带 adv_mode）走对抗分支修复版损失；
    # 其余变体的构造路径与修改前完全相同。
    if spec.get("adv_mode"):
        from losses.adv_only import AdvOnlyTotalLoss

        return AdvOnlyTotalLoss(
            lambda_adv=spec["lambda_adv"],
            lambda_cons=spec["lambda_cons"],
            lambda_role=spec["lambda_role"],
            class_weights=class_weights,
            lambda_smooth=args.lambda_smooth,
            use_uncertainty_weight=not args.no_uncertainty_weight,
            balance_domains=not args.no_domain_balance,
            adv_mode=spec["adv_mode"],
            global_domain_counts=domain_counts,
            min_class_count=spec.get("adv_min_class_count", 2),
        )
    return DCSITotalLoss(
        lambda_adv=spec["lambda_adv"],
        lambda_cons=spec["lambda_cons"],
        lambda_role=spec["lambda_role"],
        class_weights=class_weights,
        lambda_smooth=args.lambda_smooth,
        use_uncertainty_weight=not args.no_uncertainty_weight,
        balance_domains=not args.no_domain_balance,
    )


def build_optimizer(model: FreqDANN, cfg: Config):
    encoder_params, other_params = [], []
    for name, p in model.named_parameters():
        if any(k in name for k in ("phase_encoder", "amp_encoder")):
            encoder_params.append(p)
        else:
            other_params.append(p)
    groups = []
    if encoder_params:
        groups.append({"params": encoder_params, "lr": cfg.lr_encoder})
    if other_params:
        groups.append({"params": other_params, "lr": cfg.lr_head})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.num_epochs - cfg.warmup_epochs, 1), eta_min=1e-6
    )
    return optimizer, scheduler


# ======================================================================= #
# 训练 / 评估                                                               #
# ======================================================================= #

def _criterion_inputs(criterion, *, cls_logits, labels, feat_orig, feat_aug,
                      cls_logits_aug, domain_logits, domain_labels, gate, gate_prior,
                      aux=None):
    # DCSITotalLoss 支持 aux（低秩正交补投影信息）；AdvOnlyTotalLoss 不接收 aux
    out = dict(
        cls_logits=cls_logits, labels=labels,
        feat_orig=feat_orig, feat_aug=feat_aug, cls_logits_aug=cls_logits_aug,
        domain_logits=domain_logits, domain_labels=domain_labels,
        gate=gate, gate_prior=gate_prior,
    )
    if aux is not None and not hasattr(criterion, "adv_mode"):
        out["aux"] = aux
    return out


def train_one_epoch(model, loader, criterion, optimizer, device: str,
                    global_iter: int, max_iter: int, cfg: Config):
    model.train()

    meter_keys = ["loss_total", "loss_cls", "loss_adv", "loss_cons", "loss_role"]
    meters = {k: AverageMeter() for k in meter_keys}
    stat_keys = [
        "rho_mean", "energy_mean", "budget_mean", "same_class_ratio",
        "valid_pair_ratio", "cross_center_ratio",
        "same_class_cross_center_ratio", "cross_class_ratio", "same_center_ratio",
    ]
    stats = {k: AverageMeter() for k in stat_keys}

    all_preds, all_labels, all_probs = [], [], []
    all_dom_preds, all_dom_labels = [], []
    lam = 0.0

    for batch in loader:
        if len(batch) == 3:
            imgs, cls_labels, dom_labels = batch
        else:
            imgs, cls_labels = batch
            dom_labels = torch.zeros(imgs.size(0), dtype=torch.long)

        imgs = imgs.to(device)
        cls_labels = cls_labels.to(device).long()
        dom_labels = dom_labels.to(device).long()

        lam = grl_lambda_schedule(global_iter, max_iter, cfg.grl_gamma)
        model.set_grl_alpha(lam)

        cls_logits, dom_logits, feat_aug, feat_orig, cls_logits_aug, aux = model(
            imgs,
            domain_labels=dom_labels,
            class_labels=cls_labels,
            return_aux=True,
        )
        gate, gate_prior = model.gate_and_prior()

        total_loss, details = criterion(
            **_criterion_inputs(
                criterion,
                cls_logits=cls_logits, labels=cls_labels,
                feat_orig=feat_orig, feat_aug=feat_aug, cls_logits_aug=cls_logits_aug,
                domain_logits=dom_logits, domain_labels=dom_labels,
                gate=gate, gate_prior=gate_prior,
                aux=aux,
            )
        )

        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        bsz = imgs.size(0)
        for k, v in details.items():
            if k in meters:
                meters[k].update(v, bsz)

        if aux is not None:
            # 频域干预诊断由 DCSI 模块写入；identity 干预 / 纯低秩变体
            # （如 full_no_intervention）没有这些键，缺失时跳过而非报错。
            if "rho" in aux:
                stats["rho_mean"].update(float(aux["rho"].mean().item()), bsz)
                stats["energy_mean"].update(float(aux["energy"].mean().item()), bsz)
                budget = aux["budget"]
                finite = budget[torch.isfinite(budget)]
                if finite.numel() > 0:
                    stats["budget_mean"].update(float(finite.mean().item()), bsz)
                stats["same_class_ratio"].update(
                    float(aux["same_class"].float().mean().item()), bsz
                )
            # 严格配对监控（修复 P0）：有效配对率 + 各类回退率
            if "valid_pair" in aux:
                stats["valid_pair_ratio"].update(
                    float(aux["valid_pair"].float().mean().item()), bsz
                )
            pair_stats = aux.get("pair_stats") or {}
            for _k, _m in (
                ("cross_center_ratio", "cross_center_ratio"),
                ("same_class_cross_center_ratio", "same_class_cross_center_ratio"),
                ("cross_class_ratio", "cross_class_ratio"),
                ("same_center_ratio", "same_center_ratio"),
            ):
                if _k in pair_stats:
                    stats[_m].update(float(pair_stats[_k]), bsz)

        probs = torch.softmax(cls_logits, dim=1)[:, 1].detach().cpu()
        preds = cls_logits.argmax(dim=1).detach().cpu()
        all_probs.extend(probs.numpy())
        all_preds.extend(preds.numpy())
        all_labels.extend(cls_labels.detach().cpu().numpy())

        if dom_logits is not None:
            all_dom_preds.extend(dom_logits.argmax(dim=1).detach().cpu().numpy())
            all_dom_labels.extend(dom_labels.detach().cpu().numpy())

        global_iter += 1

    metrics = {k: v.avg for k, v in meters.items()}
    metrics.update({k: v.avg for k, v in stats.items()})
    metrics["train_acc"] = accuracy_score(all_labels, all_preds)
    try:
        metrics["train_auc"] = roc_auc_score(all_labels, all_probs)
    except ValueError:
        metrics["train_auc"] = float("nan")
    try:
        metrics["train_dom_acc"] = (
            accuracy_score(all_dom_labels, all_dom_preds) if all_dom_labels else 0.0
        )
    except ValueError:
        metrics["train_dom_acc"] = 0.0
    metrics["grl_lambda"] = lam
    if getattr(model, "lowrank_proj", None) is not None:
        model.lowrank_proj.refresh_basis()
        metrics.update(model.lowrank_proj.diagnostics())
    return metrics, global_iter


@torch.no_grad()
def evaluate(model, loader, device: str) -> dict:
    """患者级评估（同时返回 Youden 最优阈值，用于目标域阈值迁移）。"""
    preds = predict_patients(
        model, loader, device=device, criterion=nn.CrossEntropyLoss()
    )
    metrics = compute_patient_metrics(preds["labels"], preds["probabilities"])
    return {
        "loss": preds["image_loss"],
        "acc": metrics["accuracy"],
        "auc": metrics["auc"],
        "f1": metrics["f1"],
        "ece": metrics["ece"],
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "opt_threshold": find_optimal_threshold(preds["labels"], preds["probabilities"]),
    }


@torch.no_grad()
def compute_lowrank_entanglement(model: FreqDANN, loader, device: str) -> float:
    """计算命题 4 疾病-设备纠缠指数 η = ||U^T Δμ||^2 / ||Δμ||^2。"""
    if getattr(model, "lowrank_proj", None) is None or not bool(model.lowrank_proj.basis_ready.item()):
        return float("nan")
    model.eval()
    feats_list, labels_list = [], []
    for batch in loader:
        imgs, cls_labels = batch[0].to(device), batch[1]
        h = model.extract_lowrank_space_features(imgs)
        feats_list.append(h.cpu())
        labels_list.append(cls_labels.cpu())
    if not feats_list:
        return float("nan")
    all_feats = torch.cat(feats_list, dim=0)
    all_labels = torch.cat(labels_list, dim=0)
    return model.lowrank_proj.compute_entanglement_index(all_feats, all_labels)


@torch.no_grad()
def _flat_metrics(preds: dict, threshold: float, prefix: str) -> dict:
    m05 = compute_patient_metrics(preds["labels"], preds["probabilities"], threshold=0.5)
    mopt = compute_patient_metrics(
        preds["labels"], preds["probabilities"], threshold=threshold
    )
    mimg = compute_patient_metrics(
        preds["image_labels"], preds["image_probabilities"], threshold=0.5
    )
    out = {
        f"{prefix}_auc": m05["auc"],
        f"{prefix}_accuracy": m05["accuracy"],
        f"{prefix}_f1": m05["f1"],
        f"{prefix}_sensitivity": m05["sensitivity"],
        f"{prefix}_specificity": m05["specificity"],
        f"{prefix}_ece": m05["ece"],
        f"{prefix}_opt_accuracy": mopt["accuracy"],
        f"{prefix}_opt_f1": mopt["f1"],
        f"{prefix}_img_auc": mimg["auc"],
        f"{prefix}_img_accuracy": mimg["accuracy"],
        f"{prefix}_img_f1": mimg["f1"],
    }
    out[f"{prefix}_n_patients"] = int(len(preds["labels"]))
    return out


@torch.no_grad()
def test_on_targets(model, cfg: Config, device: str, threshold: float) -> dict:
    """在全部独立测试中心上评估，返回扁平字典（含各中心与 overall）。"""
    loaders = build_target_dataloaders(
        cfg.target_dirs,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    record: dict = {}
    all_labels, all_probs, all_img_labels, all_img_probs = [], [], [], []
    for name, loader in loaders.items():
        preds = predict_patients(model, loader, device=device)
        record.update(_flat_metrics(preds, threshold, name))
        all_labels.append(preds["labels"])
        all_probs.append(preds["probabilities"])
        all_img_labels.append(preds["image_labels"])
        all_img_probs.append(preds["image_probabilities"])

    if all_labels:
        merged = {
            "labels": np.concatenate(all_labels),
            "probabilities": np.concatenate(all_probs),
            "image_labels": np.concatenate(all_img_labels),
            "image_probabilities": np.concatenate(all_img_probs),
        }
        record.update(_flat_metrics(merged, threshold, "overall"))
    return record


# ======================================================================= #
# 门控机制验证（改进方案 5.3）                                                #
# ======================================================================= #

def dump_gate_profile(model: FreqDANN, path: str, epoch: int):
    """导出当前门控与统计先验的对照表。"""
    if model.dcs is None:
        return
    prof = model.dcs.band_profile()
    rows = []
    for k in range(prof["g"].numel()):
        rows.append({
            "epoch": epoch,
            "band": int(prof["band"][k].item()),
            "g": float(prof["g"][k].item()),
            "g0": float(prof["g0"][k].item()),
            "D": float(prof["D"][k].item()),
            "P": float(prof["P"][k].item()),
            "I": float(prof["I"][k].item()),
            "Q": float(prof["Q"][k].item()),
        })
    write_header = not os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def report_gate_prior_correlation(model: FreqDANN) -> Dict[str, float]:
    """g_k 与 D_k（期望正相关）、P_k / I_k（期望负相关）、Q_k（期望正相关）的相关性检验。

    除原有的逐项相关系数外，额外给出一个合成标量，供 L_role 评估的第 1 层使用：

        role_score = corr(g,D) - corr(g,P) - corr(g,I) + corr(g,Q)

    四项符号全部符合期望时 role_score 达到最大值 4。
    """
    if model.dcs is None:
        return {}
    prof = model.dcs.band_profile()
    g = prof["g"].cpu().numpy()
    g0 = prof["g0"].cpu().numpy()

    def _pearson(a, b):
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    def _spearman(a, b):
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        return _pearson(ra, rb)

    out = {}
    sign_ok = 0
    score_terms: List[float] = []
    for name, expect, weight in (
        ("D", "正", +1.0), ("P", "负", -1.0), ("I", "负", -1.0), ("Q", "正", +1.0),
    ):
        prior = prof[name].cpu().numpy()
        r = _pearson(g, prior)
        out[f"pearson_g_vs_{name}"] = r
        out[f"spearman_g_vs_{name}"] = _spearman(g, prior)
        out[f"expect_{name}"] = expect
        if not np.isnan(r):
            score_terms.append(weight * r)
            if (expect == "正" and r > 0) or (expect == "负" and r < 0):
                sign_ok += 1

    out["gate_drift_l2"] = float(np.linalg.norm(g - g0))
    out["gate_drift_max"] = float(np.max(np.abs(g - g0)))
    out["gate_drift_mean"] = float(np.mean(np.abs(g - g0)))
    # 均方根偏离 = ||g-g0||2 / sqrt(K)，与频带数无关，可跨配置直接比较。
    # 它是 L_role 第一项的严格单调变换，故作为第 1 层机制尺的主指标。
    out["gate_drift_rms"] = float(np.sqrt(np.mean((g - g0) ** 2)))
    # 角色一致性得分：四项相关系数按期望符号加权求和，理论上限 4。
    out["role_score"] = float(np.sum(score_terms)) if score_terms else float("nan")
    out["role_score_terms"] = len(score_terms)
    out["role_sign_ok"] = sign_ok
    return out


def dump_final_gate(model: FreqDANN, path: str):
    """导出最终（被评估的那份）门控与先验剖面，供 L_role 评估逐频带分析。"""
    if model.dcs is None:
        return
    prof = model.dcs.band_profile()
    rows = []
    for k in range(prof["g"].numel()):
        rows.append({
            "band": int(prof["band"][k].item()),
            "g": float(prof["g"][k].item()),
            "g0": float(prof["g0"][k].item()),
            "D": float(prof["D"][k].item()),
            "P": float(prof["P"][k].item()),
            "I": float(prof["I"][k].item()),
            "Q": float(prof["Q"][k].item()),
        })
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ======================================================================= #
# 单次实验（变体 × 种子 × 折）                                               #
# ======================================================================= #

def infer_num_domains(state_dict, fallback: int) -> int:
    biases = [
        v for k, v in state_dict.items()
        if k.startswith("domain_disc.") and k.endswith("bias")
    ]
    if not biases:
        return fallback
    return int(min(b.shape[0] for b in biases))


def run_experiment(name: str, cfg: Config, args, seed: int, out_dir: str,
                   holdout: Optional[str] = None, eval_only: bool = False) -> dict:
    """训练（或仅评估）一个变体，返回扁平结果记录。"""
    spec = VARIANTS[name]
    if spec.get("adv_mode"):
        # 仅 model_adv：允许用 --adv_lambda / --adv_ramp_epochs 覆盖，
        # 便于扫对抗强度而不必改代码。其它变体的 spec 原样使用，不受影响。
        spec = dict(spec)
        if getattr(args, "adv_lambda", None) is not None:
            spec["lambda_adv"] = float(args.adv_lambda)
        if getattr(args, "adv_ramp_epochs", None) is not None:
            spec["adv_ramp_epochs"] = int(args.adv_ramp_epochs)
    cfg = copy.deepcopy(cfg)
    cfg.seed = seed
    if getattr(args, "epochs", None) is not None:
        cfg.num_epochs = args.epochs
    if getattr(args, "batch_size", None) is not None:
        cfg.batch_size = args.batch_size
    if getattr(args, "no_pretrain", False):
        cfg.pretrained = False
    if getattr(args, "lr", None) is not None:
        cfg.lr_encoder = args.lr

    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    ckpt_path = os.path.join(out_dir, "checkpoints", "best_model.pth")

    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    print(f"\n{'=' * 74}")
    print(f"  变体 {name} | seed={seed}" + (f" | 留出中心={holdout}" if holdout else ""))
    print(f"  {spec['desc']}")
    print(f"  loss={spec['loss']} use_freq={spec['use_freq']} "
          f"stream={spec['stream_mode']} intervention={spec['intervention']} "
          f"λ_adv={spec['lambda_adv']} λ_cons={spec['lambda_cons']} "
          f"λ_role={spec['lambda_role']} dcs={spec.get('dcs', {})}")
    if spec.get("adv_mode"):
        print(f"  对抗分支: adv_mode={spec['adv_mode']} "
              f"λ_adv={spec['lambda_adv']} "
              f"GRL_ramp={spec.get('adv_ramp_epochs', cfg.num_epochs)} 轮 "
              f"域均衡=训练集全局逆频")
    print(f"  设备={device}  输出={out_dir}")
    print(f"{'=' * 74}")

    data = build_data(cfg, holdout=holdout,
                      model_selection=getattr(args, "model_selection", "internal"))
    train_loader = data["train"]
    selection_loader = data["selection"]
    print(f"  训练中心: {data['train_center_names']}")
    print(f"  训练患者: {len(train_loader.dataset)} | "
          f"选择集图片: {len(selection_loader.dataset)}")

    dcs_kwargs = (
        build_dcs_kwargs(args, spec.get("dcs", {}), cfg=cfg)
        if spec["intervention"] == "dcs" else None
    )

    best_auc, best_thr = 0.0, 0.5
    if eval_only:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"--eval_only 需要已有检查点：{ckpt_path}")
        state = torch.load(ckpt_path, map_location=str(device), weights_only=False)
        num_domains = infer_num_domains(state["model_state"], cfg.num_domains)
        model = build_model(cfg, spec, num_domains, False, dcs_kwargs, args=args).to(device)
        model.load_state_dict(state["model_state"], strict=True)
        best_auc = float(state.get("metrics", {}).get("val_auc", 0.0) or 0.0)
        best_thr = float(state.get("metrics", {}).get("val_opt_threshold", 0.5) or 0.5)
        print(f"  [eval_only] 已加载 {ckpt_path} (epoch={state.get('epoch', '?')})")
    else:
        num_domains = len(train_loader.dataset.domain_counts())
        class_weights = compute_class_weights(
            train_loader.dataset, num_classes=cfg.num_classes, device=str(device)
        )
        print(f"  类别权重: {class_weights.tolist()}")

        model = build_model(
            cfg, spec, num_domains, cfg.pretrained, dcs_kwargs, args=args
        ).to(device)
        if model.dcs is not None:
            print(f"  DCSI: {model.dcs}")
            print(f"  门控先验来源: {model.dcs.gate.prior_source}")
            print(f"  g0 = {[round(v, 3) for v in model.dcs.gate.g0.tolist()]}")
        elif spec["intervention"] == "identity":
            print("  无频域干预：第二路与第一路输入同一张原图；"
                  "无频带即无门控，L_role 在本变体中恒为 0")
        if model.lowrank_proj is not None:
            lr_warmup = int(getattr(args, "lowrank_warmup_epochs", 5))
            print(
                f"  LowRank: rank_k={model.lowrank_proj.rank_k}, "
                f"ema={model.lowrank_proj.ema_decay}, "
                f"update_every={model.lowrank_proj.update_every}, "
                f"pos={model.lowrank_position}, warmup_epochs={lr_warmup}"
            )
        total_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  参数量: {total_params:.2f}M")

        criterion = build_criterion(
            spec, class_weights, args,
            # 仅 model_adv 需要：域均衡权重改用训练集全局逆频（固定不变）
            domain_counts=(
                train_loader.dataset.domain_counts() if spec.get("adv_mode") else None
            ),
        )
        optimizer, scheduler = build_optimizer(model, cfg)
        tracker = MetricTracker()
        early_stop = EarlyStopping(patience=15, higher_is_better=True)
        global_iter = 0
        max_iter = cfg.num_epochs * len(train_loader)
        if spec.get("adv_ramp_epochs"):
            # 仅 model_adv：GRL λ 的 ramp 长度显式指定，
            # 不再依赖"计划 100 轮但早停在第 19 轮"这种错配。
            max_iter = int(spec["adv_ramp_epochs"]) * len(train_loader)
        gate_csv = os.path.join(out_dir, "logs", "gate_profile.csv")

        start_epoch = 0
        resume = getattr(args, "resume", None)
        if resume:
            if not os.path.isfile(resume):
                raise FileNotFoundError(f"--resume 指定的检查点不存在：{resume}")
            state = torch.load(resume, map_location=str(device), weights_only=False)
            model.load_state_dict(state["model_state"], strict=True)
            if "optimizer_state" in state:
                try:
                    optimizer.load_state_dict(state["optimizer_state"])
                except Exception as e:
                    print(f"  [警告] 优化器状态加载失败，已跳过：{type(e).__name__}")
            start_epoch = int(state.get("epoch", -1)) + 1
            prev = state.get("metrics", {}) or {}
            best_auc = float(prev.get("val_auc", 0.0) or 0.0)
            best_thr = float(prev.get("val_opt_threshold", 0.5) or 0.5)
            print(f"  [resume] 自 {resume} 继续，起始 epoch={start_epoch + 1}，"
                  f"best_val_auc={best_auc:.4f}（学习率调度器不恢复，按当前轮重新开始）")

        print("\n>>> 开始训练...\n")
        for epoch in range(start_epoch, cfg.num_epochs):
            t0 = time.time()
            train_loader.dataset.set_epoch(epoch)

            if epoch < cfg.warmup_epochs:
                factor = (epoch + 1) / cfg.warmup_epochs
                for pg in optimizer.param_groups[:1]:
                    pg["lr"] = cfg.lr_encoder * factor

            if model.lowrank_proj is not None:
                lr_warmup = int(getattr(args, "lowrank_warmup_epochs", 5))
                should_active = epoch >= lr_warmup
                was_active = model.lowrank_proj.is_active
                model.set_lowrank_active(should_active, refresh=(should_active and not was_active))

            train_metrics, global_iter = train_one_epoch(
                model, train_loader, criterion, optimizer,
                str(device), global_iter, max_iter, cfg,
            )
            val_metrics = evaluate(model, selection_loader, str(device))

            if epoch >= cfg.warmup_epochs:
                scheduler.step()

            dump_gate_profile(model, gate_csv, epoch + 1)

            epoch_metrics = {
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
                "epoch": epoch + 1,
                "val_auc": val_metrics["auc"],
                "val_opt_threshold": val_metrics["opt_threshold"],
            }
            tracker.update(epoch_metrics)

            print(
                f"  Epoch [{epoch+1:3d}/{cfg.num_epochs}] ({time.time()-t0:.1f}s) | "
                f"L={train_metrics['loss_total']:.4f} "
                f"(cls={train_metrics['loss_cls']:.3f} adv={train_metrics['loss_adv']:.3f} "
                f"cons={train_metrics['loss_cons']:.3f} role={train_metrics['loss_role']:.3f}) | "
                f"rho={train_metrics['rho_mean']:.3f} "
                f"valid_pair={train_metrics.get('valid_pair_ratio', float('nan')):.2f} "
                f"same_cls={train_metrics['same_class_ratio']:.2f} | "
                f"val_auc={val_metrics['auc']:.4f} val_acc={val_metrics['acc']:.4f} "
                f"(best={best_auc:.4f})"
                + (
                    f" | LR(act={int(train_metrics.get('lowrank_active', 0))} "
                    f"rho_k={train_metrics.get('lowrank_rho_k', 0.0):.3f} "
                    f"gap={train_metrics.get('lowrank_eig_gap', 0.0):.4f})"
                    if model.lowrank_proj is not None else ""
                )
            )

            if val_metrics["auc"] > best_auc and not np.isnan(val_metrics["auc"]):
                best_auc = val_metrics["auc"]
                best_thr = val_metrics["opt_threshold"]
                save_checkpoint(model, optimizer, epoch, epoch_metrics, ckpt_path)

            if early_stop.step(val_metrics["auc"]):
                print(f"  [早停] 连续 {early_stop.patience} 轮无改善。")
                break

        stats = getattr(criterion, "adv_stats", None)
        if stats and stats.get("batches"):
            ratio = stats["grouped_batches"] / max(stats["batches"], 1)
            print(f"  [对抗分支统计] batch={stats['batches']} "
                  f"按类别分组={stats['grouped_batches']} ({ratio:.1%}) "
                  f"退化整 batch={stats['fallback_batches']} "
                  f"累计分组={stats['groups']}")

        try:
            plot_training_curves(tracker, os.path.join(out_dir, "logs"))
        except Exception as e:
            print(f"  [警告] 绘图失败（不影响结果）: {e}")

        if os.path.isfile(ckpt_path):
            load_checkpoint(ckpt_path, model, device=str(device))
        else:
            print("  [警告] 未找到最优检查点，使用最后一轮权重评估。")

    record = {
        "variant": name,
        "group": spec["group"],
        "seed": seed,
        "holdout_center": holdout or "",
        "lambda_adv": spec["lambda_adv"],
        "lambda_cons": spec["lambda_cons"],
        "lambda_role": spec["lambda_role"],
        "intervention": spec["intervention"],
        "adv_mode": spec.get("adv_mode", "vanilla"),
        "adv_ramp_epochs": spec.get("adv_ramp_epochs", ""),
        "best_val_auc": best_auc,
        "val_opt_threshold": best_thr,
    }
    record.update(report_gate_prior_correlation(model))
    if model.dcs is not None:
        record["prior_source"] = model.dcs.gate.prior_source
        dump_final_gate(model, os.path.join(out_dir, "logs", "gate_final.csv"))
    if model.lowrank_proj is not None:
        lr_diag = model.lowrank_proj.diagnostics()
        record.update(lr_diag)
        eta_val = compute_lowrank_entanglement(model, selection_loader, str(device))
        record["lowrank_eta"] = eta_val
        print(
            f"  [LowRank 诊断] rank_k={model.lowrank_proj.rank_k} "
            f"rho_k={lr_diag['lowrank_rho_k']:.4f} "
            f"eig_gap={lr_diag['lowrank_eig_gap']:.4f} "
            f"entanglement_eta={eta_val:.4f}"
        )

    # ---- 独立测试中心 ----
    record.update(test_on_targets(model, cfg, str(device), best_thr))
    print(f"\n  [独立测试中心 | val_Youden_thr={best_thr:.3f}]")
    for name_key in list(cfg.target_names) + ["overall"]:
        if f"{name_key}_auc" in record:
            print(
                f"    {name_key}: Pat_AUC={record[f'{name_key}_auc']:.4f} "
                f"Acc@0.5={record[f'{name_key}_accuracy']:.4f} "
                f"F1@0.5={record[f'{name_key}_f1']:.4f} "
                f"Acc@opt={record[f'{name_key}_opt_accuracy']:.4f} "
                f"Img_AUC={record[f'{name_key}_img_auc']:.4f}"
            )

    # ---- LOCO：留出中心整中心评估 ----
    if data["holdout"] is not None:
        preds = predict_patients(model, data["holdout"], device=str(device))
        record.update(_flat_metrics(preds, best_thr, "holdout"))
        record["n_train_centers"] = len(data["train_center_names"])
        print(
            f"    [留出中心 {holdout}] AUC={record['holdout_auc']:.4f} "
            f"Acc={record['holdout_accuracy']:.4f} "
            f"Sens={record['holdout_sensitivity']:.4f} "
            f"Spec={record['holdout_specificity']:.4f}"
        )

    summary = {
        "variant": name,
        "seed": seed,
        "holdout_center": holdout,
        "best_val_auc": best_auc,
        "best_val_threshold": best_thr,
        "gate_prior_correlation": {
            k: v for k, v in record.items()
            if k.startswith(("pearson_g_vs", "spearman_g_vs", "gate_drift",
                             "role_score", "role_sign_ok"))
        },
        "prior_source": model.dcs.gate.prior_source if model.dcs is not None else None,
        "args": {k: v for k, v in vars(args).items()},
    }
    with open(os.path.join(out_dir, "logs", "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    return record


# ======================================================================= #
# 结果汇总                                                                   #
# ======================================================================= #

def write_records_csv(records: List[dict], path: str):
    if not records:
        print("[提示] 没有可写入的结果。")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames: List[str] = []
    for r in records:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r)


def read_records_csv(path: str) -> List[dict]:
    """读回已写入的 results.csv，并把数值列还原成数字。

    CSV 里的值全是字符串，若不还原，write_loo_table 里
    `isinstance(r[k], (int, float))` 的指标发现会失效，
    差值表会退化成只剩 overall_auc 一列。
    """
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out: List[dict] = []
    for row in rows:
        rec: dict = {}
        for k, v in row.items():
            if k is None:
                continue
            if v is None or v == "":
                rec[k] = ""
                continue
            if k == "seed":
                try:
                    rec[k] = int(float(v))
                    continue
                except (TypeError, ValueError):
                    pass
            try:
                rec[k] = float(v)
            except (TypeError, ValueError):
                rec[k] = v
        if rec.get("variant"):
            out.append(rec)
    return out


def record_key(rec: dict) -> tuple:
    """一条记录的唯一标识 = (变体, 种子, 留出中心)。"""
    try:
        seed = int(float(rec.get("seed", -1)))
    except (TypeError, ValueError):
        seed = -1
    return (
        str(rec.get("variant", "")),
        seed,
        str(rec.get("holdout_center", "") or ""),
    )


def merge_records(existing: List[dict], new: List[dict]) -> tuple:
    """按 (变体, 种子, 留出中心) 合并两组记录，new 覆盖 existing。

    分批跑种子时（`--seeds 42` 再 `--seeds 43 44`），后一批若直接整体
    重写 results.csv 会把前一批冲掉。这里做累积合并，保证 CSV 始终
    是磁盘上所有已完成运行的并集。

    Returns:
        (merged, n_overridden, n_added)
    """
    merged: Dict[tuple, dict] = {}
    for r in existing:
        merged[record_key(r)] = r
    n_overridden = 0
    n_added = 0
    for r in new:
        k = record_key(r)
        if k in merged:
            n_overridden += 1
        else:
            n_added += 1
        merged[k] = r

    vorder = {n: i for i, n in enumerate(VARIANTS)}
    keys = sorted(merged, key=lambda k: (vorder.get(k[0], len(vorder)), k[0], k[1], k[2]))
    return [merged[k] for k in keys], n_overridden, n_added


def load_run_args(args, run_dir: str):
    """用某次运行落盘的 run_summary.json['args'] 覆盖当前 args。

    backfill 用 eval_only 补评估时，模型结构（频带数、先验、能量预算等）
    必须与当初训练时完全一致，否则 load_state_dict(strict=True) 会失败。
    直接复用该次运行自己记录下来的参数最稳妥。

    以当前 args 为底、用落盘参数覆盖：这样既保证与训练时一致，
    又不会因为旧运行缺某个后来新增的参数而抛 AttributeError。
    """
    from types import SimpleNamespace

    path = os.path.join(run_dir, "logs", "run_summary.json")
    merged = dict(vars(args)) if args is not None else {}
    if not os.path.isfile(path):
        return SimpleNamespace(**merged)
    try:
        with open(path, encoding="utf-8") as f:
            saved = json.load(f).get("args") or {}
    except (OSError, ValueError):
        return SimpleNamespace(**merged)
    if isinstance(saved, dict):
        merged.update(saved)
    return SimpleNamespace(**merged)


def scan_run_dirs(root: str) -> List[tuple]:
    """扫描结果根目录，返回 [(变体, 种子, 运行目录)]，仅含已知的变体名。"""
    if not os.path.isdir(root):
        return []
    import re as _re

    found = []
    for entry in sorted(os.listdir(root)):
        m = _re.fullmatch(r"(.+)_seed(\d+)", entry)
        if not m:
            continue
        name, seed = m.group(1), int(m.group(2))
        if name not in VARIANTS:
            continue
        found.append((name, seed, os.path.join(root, entry)))
    return found


def summarize_records(records: List[dict], metric: str = "overall_auc") -> dict:
    """按变体聚合多种子结果：均值 ± 标准差。"""
    summary = {}
    for name in dict.fromkeys(r["variant"] for r in records):
        rows = [r for r in records if r["variant"] == name]
        vals = np.array(
            [float(r.get(metric, float("nan"))) for r in rows], dtype=np.float64
        )
        summary[name] = {
            "n_runs": len(rows),
            f"{metric}_mean": float(np.nanmean(vals)) if vals.size else float("nan"),
            f"{metric}_std": float(np.nanstd(vals)) if vals.size else float("nan"),
        }
    return summary


def print_summary(summary: dict, metric: str = "overall_auc"):
    print("\n" + "=" * 74)
    print(f"  汇总（{metric}，均值 ± 标准差）")
    print("=" * 74)
    for name, s in summary.items():
        print(
            f"  {name:<20} {s[f'{metric}_mean']:.4f} ± {s[f'{metric}_std']:.4f} "
            f"(n={s['n_runs']})"
        )


# ======================================================================= #
# 留一法消融差值表                                                           #
# ======================================================================= #

def build_loo_table(records: List[dict], metric: str = "overall_auc") -> List[dict]:
    """以 LOO_REFERENCE（主模型）为共同参照，给出每个变体的 ΔAUC。

    每一行 = 一个变体在某个指标上的多种子均值，以及相对主模型的差值。
    消融行的差值 < 0 表示删掉该组件后性能下降，即该组件对主模型有正贡献；
    对比模型行仅作参照，其差值不构成单组件归因。
    """
    if not records:
        return []
    summary = summarize_records(records, metric)
    ref = float(summary.get(LOO_REFERENCE, {}).get(f"{metric}_mean", float("nan")))
    removed = {name: comp for name, comp, _ in LOO_ABLATIONS}
    order = {n: i for i, n in enumerate(DEFAULT_VARIANTS)}
    present = list(dict.fromkeys(r["variant"] for r in records))
    present.sort(key=lambda n: (order.get(n, len(order)), n))

    rows = []
    for name in present:
        s = summary[name]
        mean = float(s[f"{metric}_mean"])
        std = float(s[f"{metric}_std"])
        rows.append({
            "variant": name,
            "removed_component": (
                "主模型（参照）" if name == LOO_REFERENCE
                else removed.get(name, "其它对照")
            ),
            "metric": metric,
            "mean": round(mean, 6),
            "std": round(std, 6),
            "n_runs": s["n_runs"],
            "delta_vs_main": round(mean - ref, 6),
        })
    return rows


def print_loo_table(rows: List[dict], metric: str = "overall_auc"):
    if not rows:
        return
    print("\n" + "=" * 86)
    print(f"  主模型 / 消融 / 对比（参照 = 主模型 {LOO_REFERENCE}，指标 = {metric}）")
    print("=" * 86)
    print(f"  {'变体':<22} {'角色':<16} {'均值':>9} {'±标准差':>9} {'Δ vs 主模型':>12}")
    print("-" * 86)
    for r in rows:
        delta = r["delta_vs_main"]
        d_str = "  参照  " if r["variant"] == LOO_REFERENCE else f"{delta:+.4f}"
        print(f"  {r['variant']:<22} {r['removed_component']:<16} "
              f"{r['mean']:>9.4f} {r['std']:>9.4f} {d_str:>12}")
    print("-" * 86)
    print("  Δ < 0 表示删掉该组件后性能下降 → 该组件对主模型有正贡献。")
    print(f"  {COMPARISON_MODEL} 为对比模型（λ_adv={VARIANTS[COMPARISON_MODEL]['lambda_adv']}，"
          f"与主模型不同），其 Δ 不构成单组件归因。")


def write_loo_table(records: List[dict], path: str,
                    metrics: Optional[List[str]] = None):
    """把主模型/消融/对比差值表写成 CSV（主指标 + 各独立测试中心的 AUC）。"""
    if not records:
        return []
    if metrics is None:
        auc_keys = sorted({
            k for r in records for k in r
            if k.endswith("_auc") and isinstance(r[k], (int, float))
        })
        metrics = ["overall_auc"] + [k for k in auc_keys if k != "overall_auc"]
    rows = [row for m in metrics for row in build_loo_table(records, m)]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["variant", "removed_component", "metric", "mean",
                        "std", "n_runs", "delta_vs_main"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows
