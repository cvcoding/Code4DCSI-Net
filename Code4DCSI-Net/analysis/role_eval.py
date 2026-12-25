"""L_role（角色先验约束）的三层评估。

为什么不能用 AUC 评判 L_role
---------------------------
AUC 衡量的是"预测准不准"（性能尺）；L_role 是一个正则约束，它牺牲一点训练
拟合自由度，换"门控 g 不偏离统计角色先验 D/P/I/Q"（机制尺）。两把尺子不能混用。

每层只给一个主指标（其余明细进附录）
------------------------------------
  第 1 层｜机制尺   门控偏离度  drift = ||g - g0||2 / sqrt(K)      越小越好
      L_role = ||g-g0||^2 + λ_s·Σ(g_{k+1}-g_k)^2，drift 正是它第一项的严格单调
      变换，所以"门控守没守角色"直接量 L_role 约束的那个量，不另造指标。
  第 2 层｜反事实尺 Δdrift = drift(开) − drift(关)，按种子配对      负值 = L_role 起作用
      完整模型 full（含低秩，lambda_role=1）vs full_minus_role（含低秩，lambda_role=0），
      唯一差别就是 L_role；给出均值差、95% CI 与配对 t 检验 p 值。
  第 3 层｜泛化尺   最差测试中心 AUC                              越大越好
      安全约束的价值不在峰值 AUC，而在"最差中心不崩"。

判定规则：n<5 只说"方向一致"；Δdrift<0 且 p<0.05 且 n≥5 才写"L_role 有效"；
先验来源是 low_frequency_fallback 时，第 1、2 层不构成证据。

本模块只做统计与写表，不训练；训练/评估由 ablation_train.py 的
`role_eval` 子命令驱动（唯一入口）。
"""

from __future__ import annotations

import csv
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # 可选依赖：没有 scipy 时退化为正态近似，并在结果里标注方法
    from scipy import stats as _scipy_stats
except Exception:  # pragma: no cover
    _scipy_stats = None


# --------------------------------------------------------------------------- #
# 指标定义                                                                      #
# --------------------------------------------------------------------------- #
# (字段名, 中文说明, 期望方向)  期望方向：higher=越大越好，lower=越小越好
GATE_METRICS: List[Tuple[str, str, str]] = [
    ("gate_drift_rms", "门控偏离度 drift=||g-g0||2/√K（第1层主指标）", "lower"),
    ("gate_drift_l2", "门控偏离先验 ||g-g0||2", "lower"),
    ("gate_drift_max", "单频带最大偏离 |g-g0|max", "lower"),
    ("gate_drift_mean", "单频带平均偏离 |g-g0|mean", "lower"),
    ("role_score", "角色一致性得分 R（上限 4）", "higher"),
    ("role_sign_ok", "符号符合期望的项数（0-4）", "higher"),
    ("pearson_g_vs_D", "corr(g,D)（期望正）", "higher"),
    ("pearson_g_vs_P", "corr(g,P)（期望负）", "lower"),
    ("pearson_g_vs_I", "corr(g,I)（期望负）", "lower"),
    ("pearson_g_vs_Q", "corr(g,Q)（期望正）", "higher"),
]

GEN_METRICS: List[Tuple[str, str, str]] = [
    ("overall_auc", "overall 患者级 AUC", "higher"),
    ("min_center_auc", "最差测试中心 AUC", "higher"),
    ("cross_center_std", "跨中心 AUC 标准差", "lower"),
    ("overall_ece", "overall ECE（校准误差）", "lower"),
]

# 第 2 层配对比较用的指标顺序（机制 + 泛化）
PAIRED_METRICS: List[Tuple[str, str, str]] = GATE_METRICS + GEN_METRICS


# --------------------------------------------------------------------------- #
# 三层主指标：每层只给一个数                                                  #
# --------------------------------------------------------------------------- #
# 第 1 层｜机制尺  门控偏离度  drift = ||g - g0||2 / sqrt(K)      越小越好
#     L_role = ||g-g0||^2 + λ_s·Σ(g_{k+1}-g_k)^2，drift 正是它第一项的严格单调
#     变换。"门控守没守角色"不需要另造指标，直接量 L_role 约束的那个量即可。
# 第 2 层｜反事实尺 Δdrift = drift(开) − drift(关)，按种子配对      负值 = L_role 起作用
# 第 3 层｜泛化尺  最差测试中心 AUC                                 越大越好
#     安全约束的价值不在峰值 AUC，而在"最差中心不崩"。
HEADLINE_L1: Tuple[str, str, str] = (
    "gate_drift_rms", "门控偏离度 drift = ||g−g0||₂/√K", "lower")
HEADLINE_L3: Tuple[str, str, str] = (
    "min_center_auc", "最差测试中心 AUC", "higher")


# --------------------------------------------------------------------------- #
# 基础工具                                                                      #
# --------------------------------------------------------------------------- #

def _write_csv(path: str, fieldnames: Sequence[str], rows: Sequence[dict]) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    return path


def _to_float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _fmt(v, nd: int = 4) -> str:
    v = _to_float(v)
    return "NA" if math.isnan(v) else f"{v:.{nd}f}"


def _fmt_p(v) -> str:
    """p 值很小时用科学计数法，避免被四舍五入成 0.0000。"""
    v = _to_float(v)
    if math.isnan(v):
        return "NA"
    if v <= 0.0:
        return "<1e-300"
    if v < 1e-4:
        return f"{v:.2e}"
    return f"{v:.4f}"


def _md(s) -> str:
    """转义 Markdown 表格单元格里会破列的竖线。"""
    return str(s).replace("|", "\\|")


def _nanmean_std(vals: Sequence[float]) -> Tuple[float, float, int]:
    arr = np.array([_to_float(v) for v in vals], dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), 0
    return float(arr.mean()), float(arr.std(ddof=0)), int(arr.size)


def paired_stats(on: Sequence[float], off: Sequence[float],
                 direction: str = "higher") -> dict:
    """按种子配对比较 on（L_role 开）与 off（L_role 关）。

    direction 是该指标的期望方向：higher=越大越好，lower=越小越好。
    wins_on / wins_off 按这个方向计数（"开更好的种子数"）。
    n < 2 时不做检验，只报告差值；差值恒定时无法做检验，p 记为 NA。
    """
    a = np.array([_to_float(v) for v in on], dtype=np.float64)
    b = np.array([_to_float(v) for v in off], dtype=np.float64)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    n = int(a.size)
    if direction == "lower":
        better_on, better_off = np.sum(a < b), np.sum(a > b)
    else:
        better_on, better_off = np.sum(a > b), np.sum(a < b)
    out = {
        "n_pairs": n,
        "on_mean": float(a.mean()) if n else float("nan"),
        "off_mean": float(b.mean()) if n else float("nan"),
        "diff_mean": float((a - b).mean()) if n else float("nan"),
        "diff_std": float((a - b).std(ddof=0)) if n else float("nan"),
        "t_stat": float("nan"),
        "p_value": float("nan"),
        "p_method": "none",
        "wins_on": int(better_on) if n else 0,
        "wins_off": int(better_off) if n else 0,
    }
    if n < 2:
        out["p_method"] = "n<2，无法检验"
        return out

    diff = a - b
    sd = float(diff.std(ddof=1))
    if sd <= 1e-12:
        out["p_method"] = "差值恒定，无法检验"
        return out

    t = out["diff_mean"] / (sd / math.sqrt(n))
    out["t_stat"] = float(t)
    if _scipy_stats is not None:
        try:
            res = _scipy_stats.ttest_rel(a, b)
            out["p_value"] = float(res.pvalue)
            out["p_method"] = "paired t-test (scipy)"
            return out
        except Exception:  # pragma: no cover
            pass
    out["p_value"] = _t_two_sided_p(t, n - 1)
    out["p_method"] = "paired t-test (内置 t 分布)"
    return out


def _betacf(a: float, b: float, x: float, itmax: int = 200,
            eps: float = 3e-14, fpmin: float = 1e-300) -> float:
    """正则化不完全 beta 函数的连分式展开（Numerical Recipes）。"""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """正则化不完全 beta 函数 I_x(a, b)。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) + lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_two_sided_p(t: float, df: int) -> float:
    """t 分布双侧 p 值：p = I_{df/(df+t^2)}(df/2, 1/2)。"""
    if df <= 0 or math.isnan(t):
        return float("nan")
    if math.isinf(t):
        return 0.0
    x = df / (df + t * t)
    return float(_betainc(df / 2.0, 0.5, x))


def _t_crit(df: int, alpha: float = 0.05) -> float:
    """t 分布双侧临界值（对 _t_two_sided_p 二分求逆，不依赖 scipy）。"""
    if df <= 0:
        return float("nan")
    lo, hi = 0.0, 1.0
    while _t_two_sided_p(hi, df) > alpha and hi < 1e6:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mean_ci(vals: Sequence[float], alpha: float = 0.05) -> dict:
    """单组数值的均值、标准差与 (1-alpha) 置信区间（t 分布，n<2 时不给区间）。"""
    arr = np.array([_to_float(v) for v in vals], dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = int(arr.size)
    out = {
        "n": n,
        "mean": float(arr.mean()) if n else float("nan"),
        "std": float(arr.std(ddof=1)) if n > 1 else float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
    }
    if n >= 2:
        half = _t_crit(n - 1, alpha) * out["std"] / math.sqrt(n)
        out["ci_low"] = out["mean"] - half
        out["ci_high"] = out["mean"] + half
    return out


# --------------------------------------------------------------------------- #
# 派生指标                                                                      #
# --------------------------------------------------------------------------- #

def derive_rows(records: Sequence[dict], center_names: Sequence[str],
                num_bands: int = 16) -> List[dict]:
    """给每条运行记录补上派生量：第 1 层主指标 drift、第 3 层的最差中心与离散度。"""
    rows: List[dict] = []
    for r in records:
        row = dict(r)
        # 第 1 层主指标：优先用 engine 直接给出的 gate_drift_rms；
        # 旧检查点没有该字段时，用 gate_drift_l2 / sqrt(K) 还原（两者严格等价）。
        rms = _to_float(row.get("gate_drift_rms"))
        if math.isnan(rms):
            l2 = _to_float(row.get("gate_drift_l2"))
            if not math.isnan(l2) and num_bands > 0:
                rms = l2 / math.sqrt(num_bands)
        row["gate_drift_rms"] = rms
        aucs = {}
        for c in center_names:
            key = f"{c}_auc"
            if key in row:
                aucs[c] = _to_float(row[key])
        valid = {c: v for c, v in aucs.items() if not math.isnan(v)}
        if valid:
            worst = min(valid, key=lambda c: valid[c])
            row["min_center_auc"] = valid[worst]
            row["min_center_name"] = worst
            row["cross_center_std"] = float(np.std(list(valid.values()), ddof=0))
            row["cross_center_range"] = float(max(valid.values()) - min(valid.values()))
        else:
            row["min_center_auc"] = float("nan")
            row["min_center_name"] = ""
            row["cross_center_std"] = float("nan")
            row["cross_center_range"] = float("nan")
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# 第 1 层：机制尺                                                               #
# --------------------------------------------------------------------------- #

def build_layer1(rows: Sequence[dict]) -> List[dict]:
    """逐（变体, 种子）的门控机制指标明细。"""
    fields = ["variant", "seed", "lambda_role", "prior_source"] + \
             [m[0] for m in GATE_METRICS]
    out = []
    for r in rows:
        out.append({k: r.get(k, "") for k in fields})
    return out


def build_layer1_summary(rows: Sequence[dict]) -> List[dict]:
    """按变体聚合第 1 层指标：均值 ± 标准差。"""
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    out = []
    for v in variants:
        sub = [r for r in rows if r["variant"] == v]
        for field, desc, direction in GATE_METRICS:
            mean, std, n = _nanmean_std([r.get(field) for r in sub])
            out.append({
                "variant": v,
                "metric": field,
                "desc": desc,
                "expect": direction,
                "mean": round(mean, 6) if not math.isnan(mean) else "",
                "std": round(std, 6) if not math.isnan(std) else "",
                "n_seeds": n,
            })
    return out


def build_band_profile(run_dirs: Dict[Tuple[str, int], str]) -> List[dict]:
    """汇总各次运行 logs/gate_final.csv，给出逐频带 g 的多种子均值±标准差。"""
    bucket: Dict[Tuple[str, int], dict] = {}
    for (variant, seed), d in run_dirs.items():
        path = os.path.join(d, "logs", "gate_final.csv")
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                band = int(row["band"])
                key = (variant, band)
                b = bucket.setdefault(key, {
                    "variant": variant, "band": band,
                    "g0": _to_float(row["g0"]),
                    "D": _to_float(row["D"]), "P": _to_float(row["P"]),
                    "I": _to_float(row["I"]), "Q": _to_float(row["Q"]),
                    "_g": [], "_drift": [],
                })
                g = _to_float(row["g"])
                b["_g"].append(g)
                b["_drift"].append(abs(g - b["g0"]))

    out = []
    for (variant, band), b in sorted(bucket.items()):
        g_mean, g_std, n = _nanmean_std(b["_g"])
        d_mean, d_std, _ = _nanmean_std(b["_drift"])
        out.append({
            "variant": variant,
            "band": band,
            "g0": round(b["g0"], 6),
            "g_mean": round(g_mean, 6) if not math.isnan(g_mean) else "",
            "g_std": round(g_std, 6) if not math.isnan(g_std) else "",
            "drift_mean": round(d_mean, 6) if not math.isnan(d_mean) else "",
            "drift_std": round(d_std, 6) if not math.isnan(d_std) else "",
            "D": round(b["D"], 6), "P": round(b["P"], 6),
            "I": round(b["I"], 6), "Q": round(b["Q"], 6),
            "n_seeds": n,
        })
    return out


# --------------------------------------------------------------------------- #
# 三层主指标（每层一个数）                                                      #
# --------------------------------------------------------------------------- #

def infer_num_bands(run_dirs: Dict[Tuple[str, int], str], default: int = 16) -> int:
    """从任一次运行的 logs/gate_final.csv 读出频带数 K。"""
    for d in run_dirs.values():
        path = os.path.join(d, "logs", "gate_final.csv")
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                n = sum(1 for _ in csv.DictReader(f))
            if n > 0:
                return n
        except Exception:  # pragma: no cover
            continue
    return default


def build_headline(rows: Sequence[dict], on_name: str, off_name: str) -> List[dict]:
    """三层各一个主指标。返回 3 行，供报告顶部与 headline CSV 使用。

    第 1 层只报数值（开/关并列，不做检验——检验统一放在第 2 层）；
    第 2 层报"开 − 关"的配对差值、95% CI 与 p 值；
    第 3 层只报数值（最差中心 AUC，开/关并列）。
    """
    def by_seed(variant: str) -> Dict[int, dict]:
        return {int(r["seed"]): r for r in rows if r["variant"] == variant}

    on, off = by_seed(on_name), by_seed(off_name)
    seeds = sorted(set(on) & set(off))
    blank = {"diff_mean": "", "diff_ci_low": "", "diff_ci_high": "",
             "p_value": "", "p_method": ""}
    out: List[dict] = []

    # ---- 第 1 层：门控偏离度（越小越好）----
    f1, d1, dir1 = HEADLINE_L1
    on_vals = [on[s].get(f1) for s in sorted(on)]
    off_vals = [off[s].get(f1) for s in sorted(off)]
    on_ci, off_ci = mean_ci(on_vals), mean_ci(off_vals)
    if on_ci["n"] == 0:
        v1 = "无数据"
    else:
        v1 = (f"主模型 drift = {_fmt(on_ci['mean'])}"
              f"（95%CI {_fmt(on_ci['ci_low'])}~{_fmt(on_ci['ci_high'])}，越小越好）")
    out.append({
        "layer": "第1层 机制尺", "metric": f1, "desc": d1, "expect": dir1,
        "on_mean": on_ci["mean"], "on_ci_low": on_ci["ci_low"],
        "on_ci_high": on_ci["ci_high"], "on_n": on_ci["n"],
        "off_mean": off_ci["mean"], "off_ci_low": off_ci["ci_low"],
        "off_ci_high": off_ci["ci_high"], "off_n": off_ci["n"],
        **blank, "verdict": v1,
    })

    # ---- 第 2 层：Δdrift = 开 − 关（配对，负值 = L_role 起作用）----
    a = [_to_float(on[s].get(f1)) for s in seeds]
    b = [_to_float(off[s].get(f1)) for s in seeds]
    st = paired_stats(a, b, direction="lower")
    n = st["n_pairs"]
    ci_low = ci_high = float("nan")
    if n >= 2:
        diff = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
        sd = float(diff.std(ddof=1))
        if sd > 1e-12:
            half = _t_crit(n - 1) * sd / math.sqrt(n)
            ci_low, ci_high = st["diff_mean"] - half, st["diff_mean"] + half
    p = _to_float(st["p_value"])
    if n == 0 or math.isnan(st["diff_mean"]):
        v2 = "无配对数据"
    elif abs(st["diff_mean"]) < 1e-12:
        v2 = "无差异"
    elif st["diff_mean"] < 0:
        if n >= 5 and not math.isnan(p) and p < 0.05:
            v2 = "L_role 显著起作用（门控被约束得更紧）"
        elif n < 5:
            v2 = "方向支持 L_role，但种子数 <5，不足以定论"
        elif math.isnan(p):
            v2 = f"方向支持 L_role，但{st['p_method']}"
        else:
            v2 = "方向支持 L_role，但差异不显著（p≥0.05）"
    else:
        v2 = "方向与预期相反：关掉 L_role 门控反而更贴近先验"
    out.append({
        "layer": "第2层 反事实尺", "metric": f"delta_{f1}",
        "desc": f"Δdrift = drift(开) − drift(关)，按种子配对", "expect": "lower",
        "on_mean": st["on_mean"], "on_ci_low": float("nan"),
        "on_ci_high": float("nan"), "on_n": n,
        "off_mean": st["off_mean"], "off_ci_low": float("nan"),
        "off_ci_high": float("nan"), "off_n": n,
        "diff_mean": st["diff_mean"], "diff_ci_low": ci_low,
        "diff_ci_high": ci_high, "p_value": st["p_value"],
        "p_method": st["p_method"], "verdict": v2,
    })

    # ---- 第 3 层：最差测试中心 AUC（越大越好）----
    f3, d3, dir3 = HEADLINE_L3
    on3 = mean_ci([on[s].get(f3) for s in sorted(on)])
    off3 = mean_ci([off[s].get(f3) for s in sorted(off)])
    if on3["n"] == 0 or off3["n"] == 0:
        v3 = "无数据"
    elif abs(on3["mean"] - off3["mean"]) < 1e-12:
        v3 = "无差异"
    else:
        v3 = "开 L_role 更稳" if on3["mean"] > off3["mean"] else "关 L_role 更稳"
    out.append({
        "layer": "第3层 泛化尺", "metric": f3, "desc": d3, "expect": dir3,
        "on_mean": on3["mean"], "on_ci_low": on3["ci_low"],
        "on_ci_high": on3["ci_high"], "on_n": on3["n"],
        "off_mean": off3["mean"], "off_ci_low": off3["ci_low"],
        "off_ci_high": off3["ci_high"], "off_n": off3["n"],
        **blank, "verdict": v3,
    })
    return out


# --------------------------------------------------------------------------- #
# 第 2 层：反事实尺                                                             #
# --------------------------------------------------------------------------- #

def build_layer2(rows: Sequence[dict], on_name: str, off_name: str) -> List[dict]:
    """按种子配对比较 L_role 开 / 关。"""
    def by_seed(variant: str) -> Dict[int, dict]:
        return {int(r["seed"]): r for r in rows if r["variant"] == variant}

    on, off = by_seed(on_name), by_seed(off_name)
    seeds = sorted(set(on) & set(off))
    out = []
    for field, desc, direction in PAIRED_METRICS:
        a = [on[s].get(field) for s in seeds]
        b = [off[s].get(field) for s in seeds]
        st = paired_stats(a, b, direction=direction)
        # 方向判定：按"该指标期望方向"判断 on 是否优于 off
        if st["n_pairs"] == 0 or math.isnan(st["diff_mean"]):
            verdict = "无数据"
        elif abs(st["diff_mean"]) < 1e-12:
            verdict = "无差异"
        else:
            better = (st["diff_mean"] > 0) if direction == "higher" \
                else (st["diff_mean"] < 0)
            verdict = "开 L_role 更好" if better else "关 L_role 更好"
        out.append({
            "metric": field,
            "desc": desc,
            "expect": direction,
            "on_variant": on_name,
            "off_variant": off_name,
            "seeds": " ".join(str(s) for s in seeds),
            **{k: (round(v, 6) if isinstance(v, float) and not math.isnan(v)
                    and k not in ("p_value", "t_stat") else v)
               for k, v in st.items()},
            "verdict": verdict,
        })
    return out


# --------------------------------------------------------------------------- #
# 第 3 层：泛化尺                                                               #
# --------------------------------------------------------------------------- #

def build_layer3_centers(rows: Sequence[dict],
                         center_names: Sequence[str]) -> List[dict]:
    """逐（变体, 中心）的 AUC / ECE 多种子统计。"""
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    out = []
    for v in variants:
        sub = [r for r in rows if r["variant"] == v]
        for c in list(center_names) + ["overall"]:
            aucs = [r.get(f"{c}_auc") for r in sub]
            eces = [r.get(f"{c}_ece") for r in sub]
            a_mean, a_std, n = _nanmean_std(aucs)
            e_mean, e_std, _ = _nanmean_std(eces)
            valid = [_to_float(x) for x in aucs if not math.isnan(_to_float(x))]
            out.append({
                "variant": v,
                "center": c,
                "auc_mean": round(a_mean, 6) if not math.isnan(a_mean) else "",
                "auc_std": round(a_std, 6) if not math.isnan(a_std) else "",
                "auc_min": round(min(valid), 6) if valid else "",
                "auc_max": round(max(valid), 6) if valid else "",
                "ece_mean": round(e_mean, 6) if not math.isnan(e_mean) else "",
                "ece_std": round(e_std, 6) if not math.isnan(e_std) else "",
                "n_seeds": n,
            })
    return out


def build_layer3_robustness(rows: Sequence[dict]) -> List[dict]:
    """按变体给出稳健性汇总：最差中心、跨中心离散度、种子间波动。"""
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    out = []
    for v in variants:
        sub = [r for r in rows if r["variant"] == v]
        o_mean, o_std, n = _nanmean_std([r.get("overall_auc") for r in sub])
        m_mean, m_std, _ = _nanmean_std([r.get("min_center_auc") for r in sub])
        c_mean, c_std, _ = _nanmean_std([r.get("cross_center_std") for r in sub])
        e_mean, e_std, _ = _nanmean_std([r.get("overall_ece") for r in sub])
        overalls = [_to_float(r.get("overall_auc")) for r in sub]
        overalls = [x for x in overalls if not math.isnan(x)]
        out.append({
            "variant": v,
            "n_seeds": n,
            "overall_auc_mean": round(o_mean, 6) if not math.isnan(o_mean) else "",
            "overall_auc_seed_std": round(o_std, 6) if not math.isnan(o_std) else "",
            "overall_auc_worst_seed": round(min(overalls), 6) if overalls else "",
            "min_center_auc_mean": round(m_mean, 6) if not math.isnan(m_mean) else "",
            "min_center_auc_seed_std": round(m_std, 6) if not math.isnan(m_std) else "",
            "cross_center_std_mean": round(c_mean, 6) if not math.isnan(c_mean) else "",
            "cross_center_std_seed_std": round(c_std, 6) if not math.isnan(c_std) else "",
            "overall_ece_mean": round(e_mean, 6) if not math.isnan(e_mean) else "",
            "overall_ece_seed_std": round(e_std, 6) if not math.isnan(e_std) else "",
        })
    return out


# --------------------------------------------------------------------------- #
# 报告                                                                          #
# --------------------------------------------------------------------------- #

def _cell(mean, lo, hi) -> str:
    """均值 [95%CI]；没有区间时只给均值。"""
    m = _fmt(mean)
    lo_f, hi_f = _to_float(lo), _to_float(hi)
    if math.isnan(lo_f) or math.isnan(hi_f):
        return m
    return f"{m} [{_fmt(lo_f)}, {_fmt(hi_f)}]"


def build_report(rows: Sequence[dict], layer1_summary: Sequence[dict],
                 layer2: Sequence[dict], layer3_rob: Sequence[dict],
                 on_name: str, off_name: str, center_names: Sequence[str],
                 headline: Optional[Sequence[dict]] = None) -> str:
    lines: List[str] = []
    add = lines.append

    add("# L_role（角色先验约束）三层评估报告")
    add("")
    add(f"- 开 L_role：`{on_name}`（lambda_role=1.0）")
    add(f"- 关 L_role：`{off_name}`（lambda_role=0.0），其余配置与主模型完全相同")
    seeds = sorted({int(r["seed"]) for r in rows})
    add(f"- 种子：{seeds}（共 {len(seeds)} 个）；测试中心：{list(center_names)}")
    prior = next((r.get("prior_source") for r in rows if r.get("prior_source")), None)
    prior_is_fallback = bool(prior and "fallback" in str(prior))
    if prior:
        add(f"- 门控先验来源：`{prior}`")
        if prior_is_fallback:
            add("  - ⚠️ 先验是低频回退先验而非真实统计先验，D/P/I/Q 并非来自数据，"
                "第 1、2 层只反映回退形状，**不能作为 L_role 有效性的证据**。"
                "请先跑 `python ablation_train.py bands` 再传 "
                "`--prior_json outputs/band_analysis/band_effects.json` 重跑。")
    add("")
    add("> 口径提醒：AUC 是性能尺，L_role 是机制尺。第 1、2 层用机制尺评判 L_role "
        "是否守规矩，第 3 层看这份约束有没有换来稳健；**不拿 AUC 高低直接判定 L_role 好坏**。")
    add("")

    # ---------------- 一、三层主指标 ---------------- #
    add("## 一、三层主指标（每层只给一个数）")
    add("")
    if headline:
        add("| 层 | 主指标 | 方向 | 开 L_role | 关 L_role | 差值(开−关) | p | 判定 |")
        add("|---|---|---|---|---|---|---|---|")
        for h in headline:
            on_s = _cell(h["on_mean"], h["on_ci_low"], h["on_ci_high"])
            off_s = _cell(h["off_mean"], h["off_ci_low"], h["off_ci_high"])
            if h["diff_mean"] == "" or h["diff_mean"] is None:
                diff_s, p_s = "—", "—"
            else:
                diff_s = _cell(h["diff_mean"], h["diff_ci_low"], h["diff_ci_high"])
                p_s = _fmt_p(h["p_value"])
            direction = "越小越好" if h["expect"] == "lower" else "越大越好"
            add(f"| {h['layer']} | {_md(h['desc'])} | {direction} | {on_s} | "
                f"{off_s} | {diff_s} | {p_s} | {_md(h['verdict'])} |")
        add("")
        add("说明：第 1、3 层只报数值（开/关并列），统计检验统一放在第 2 层；"
            "第 2 层的差值按种子配对计算，负值表示开 L_role 后门控更贴近先验。")
    else:
        add("（缺少主指标数据。）")
    add("")

    # ---------------- 二、结论 ---------------- #
    add("## 二、结论")
    add("")
    if headline and len(headline) == 3:
        h1, h2, h3 = headline
        add(f"- **第 1 层（机制）**：主模型门控偏离度 drift = "
            f"{_cell(h1['on_mean'], h1['on_ci_low'], h1['on_ci_high'])}"
            f"（关 L_role 时为 {_fmt(h1['off_mean'])}），越小越好。")
        n_pairs = int(h2["on_n"] or 0)
        if h2["diff_mean"] == "" or math.isnan(_to_float(h2["diff_mean"])):
            add("- **第 2 层（反事实）**：缺少配对数据，无法判定。")
            final = "缺少配对数据，无法判定。"
        else:
            add(f"- **第 2 层（反事实）**：Δdrift = "
                f"{_cell(h2['diff_mean'], h2['diff_ci_low'], h2['diff_ci_high'])}"
                f"，p = {_fmt_p(h2['p_value'])}（n={n_pairs} 对种子）→ {h2['verdict']}。")
            d = _to_float(h2["diff_mean"])
            p = _to_float(h2["p_value"])
            if prior_is_fallback:
                final = ("先验为低频回退先验，第 1、2 层不构成证据；"
                         "请先跑 `bands` 并传 `--prior_json` 后重跑。")
            elif n_pairs < 5:
                final = (f"方向{'支持' if d < 0 else '不支持'} L_role，但配对种子数 "
                         f"n={n_pairs} < 5，不足以定论，请补足种子后重跑。")
            elif d < 0 and not math.isnan(p) and p < 0.05:
                final = "支持“L_role 确实在约束门控”（Δdrift<0 且 p<0.05，n≥5）。"
            elif d < 0:
                final = "方向支持 L_role，但差异未达显著（p≥0.05），只能报为“无显著作用”。"
            else:
                final = "当前数据不支持“L_role 有效”，应如实报告为无显著作用（negative result）。"
        add(f"- **第 3 层（泛化）**：最差测试中心 AUC 开 {_fmt(h3['on_mean'])} / "
            f"关 {_fmt(h3['off_mean'])} → {h3['verdict']}。")
        add(f"- **综合判定**：{final}")
    else:
        add("- 数据不足，无法判定。")
    add("")

    # ---------------- 附录：明细表 ---------------- #
    add("## 附录 A｜第 1 层明细：门控机制指标（逐变体均值±标准差）")
    add("")
    add("| 变体 | 指标 | 说明 | 期望 | 均值 | 标准差 | n |")
    add("|---|---|---|---|---|---|---|")
    for r in layer1_summary:
        add(f"| {r['variant']} | {r['metric']} | {_md(r['desc'])} | {r['expect']} | "
            f"{_fmt(r['mean'])} | {_fmt(r['std'])} | {r['n_seeds']} |")
    add("")

    add("## 附录 B｜第 2 层明细：全部配对指标")
    add("")
    if not layer2 or all(r["n_pairs"] == 0 for r in layer2):
        add("（缺少配对数据。）")
    else:
        add("| 指标 | 说明 | 开均值 | 关均值 | 差值(开−关) | 差值标准差 | t | p | 检验方法 | 开更好的种子数 | 判定 |")
        add("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in layer2:
            add(f"| {r['metric']} | {_md(r['desc'])} | {_fmt(r['on_mean'])} | "
                f"{_fmt(r['off_mean'])} | {_fmt(r['diff_mean'])} | "
                f"{_fmt(r['diff_std'])} | {_fmt(r['t_stat'], 3)} | "
                f"{_fmt_p(r['p_value'])} | {_md(r['p_method'])} | "
                f"{r['wins_on']}/{r['n_pairs']} | {r['verdict']} |")
        add("")
        add("⚠️ 单种子下这些差异没有统计意义；只有 n≥5 且 p 值稳定显著，"
            "才能说 L_role 起了作用。")
    add("")

    add("## 附录 C｜第 3 层明细：稳健性汇总")
    add("")
    add("| 变体 | overall AUC 均值 | 种子间标准差 | 最差种子 AUC | 最差中心 AUC 均值 | "
        "跨中心标准差 | overall ECE |")
    add("|---|---|---|---|---|---|---|")
    for r in layer3_rob:
        add(f"| {r['variant']} | {_fmt(r['overall_auc_mean'])} | "
            f"{_fmt(r['overall_auc_seed_std'])} | {_fmt(r['overall_auc_worst_seed'])} | "
            f"{_fmt(r['min_center_auc_mean'])} | {_fmt(r['cross_center_std_mean'])} | "
            f"{_fmt(r['overall_ece_mean'])} |")
    add("")
    add("读法：安全约束的价值体现在“最差中心不崩、种子间不飘、跨中心离散度小”，"
        "而不是峰值 AUC 更高。")
    add("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# 入口                                                                          #
# --------------------------------------------------------------------------- #

def evaluate(records: Sequence[dict], out_dir: str, run_dirs: Dict[Tuple[str, int], str],
             on_name: str, off_name: str, center_names: Sequence[str]) -> Dict[str, str]:
    """写出全部三层结果表与报告，返回 {名称: 路径}。"""
    os.makedirs(out_dir, exist_ok=True)
    num_bands = infer_num_bands(run_dirs)
    rows = derive_rows(records, center_names, num_bands=num_bands)

    paths: Dict[str, str] = {}

    headline = build_headline(rows, on_name, off_name)
    paths["headline"] = _write_csv(
        os.path.join(out_dir, "role_eval_headline.csv"),
        ["layer", "metric", "desc", "expect",
         "on_mean", "on_ci_low", "on_ci_high", "on_n",
         "off_mean", "off_ci_low", "off_ci_high", "off_n",
         "diff_mean", "diff_ci_low", "diff_ci_high", "p_value", "p_method",
         "verdict"],
        headline,
    )

    l1 = build_layer1(rows)
    paths["layer1"] = _write_csv(
        os.path.join(out_dir, "layer1_gate_mechanism.csv"),
        list(l1[0].keys()) if l1 else ["variant"], l1,
    )
    l1s = build_layer1_summary(rows)
    paths["layer1_summary"] = _write_csv(
        os.path.join(out_dir, "layer1_gate_summary.csv"),
        ["variant", "metric", "desc", "expect", "mean", "std", "n_seeds"], l1s,
    )
    band = build_band_profile(run_dirs)
    if band:
        paths["band_profile"] = _write_csv(
            os.path.join(out_dir, "layer1_band_profile.csv"),
            list(band[0].keys()), band,
        )

    l2 = build_layer2(rows, on_name, off_name)
    paths["layer2"] = _write_csv(
        os.path.join(out_dir, "layer2_counterfactual.csv"),
        ["metric", "desc", "expect", "on_variant", "off_variant", "seeds",
         "n_pairs", "on_mean", "off_mean", "diff_mean", "diff_std", "t_stat",
         "p_value", "p_method", "wins_on", "wins_off", "verdict"],
        l2,
    )

    l3c = build_layer3_centers(rows, center_names)
    paths["layer3_centers"] = _write_csv(
        os.path.join(out_dir, "layer3_center_auc.csv"),
        ["variant", "center", "auc_mean", "auc_std", "auc_min", "auc_max",
         "ece_mean", "ece_std", "n_seeds"], l3c,
    )
    l3r = build_layer3_robustness(rows)
    paths["layer3_robustness"] = _write_csv(
        os.path.join(out_dir, "layer3_robustness.csv"),
        ["variant", "n_seeds", "overall_auc_mean", "overall_auc_seed_std",
         "overall_auc_worst_seed", "min_center_auc_mean",
         "min_center_auc_seed_std", "cross_center_std_mean",
         "cross_center_std_seed_std", "overall_ece_mean",
         "overall_ece_seed_std"], l3r,
    )

    paths["records"] = _write_csv(
        os.path.join(out_dir, "role_eval_records.csv"),
        _record_fields(rows), rows,
    )

    report = build_report(rows, l1s, l2, l3r, on_name, off_name, center_names,
                          headline=headline)
    report_path = os.path.join(out_dir, "role_eval_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    paths["report"] = report_path

    print("\n" + "=" * 78)
    print("  L_role 三层主指标（每层一个数）")
    print("=" * 78)
    for h in headline:
        direction = "越小越好" if h["expect"] == "lower" else "越大越好"
        line = f"  {h['layer']:<12} {h['desc']:<34} {direction}"
        print(line)
        print(f"      开={_cell(h['on_mean'], h['on_ci_low'], h['on_ci_high'])}"
              f"  关={_cell(h['off_mean'], h['off_ci_low'], h['off_ci_high'])}")
        if h["diff_mean"] != "" and h["diff_mean"] is not None:
            print(f"      Δ(开−关)={_cell(h['diff_mean'], h['diff_ci_low'], h['diff_ci_high'])}"
                  f"  p={_fmt_p(h['p_value'])}")
        print(f"      → {h['verdict']}")
    print("=" * 78)
    print("\n  产出文件：")
    for k in ("headline", "layer1", "layer1_summary", "band_profile", "layer2",
              "layer3_centers", "layer3_robustness", "records", "report"):
        if k in paths:
            print(f"  {k:<18} {paths[k]}")
    print("=" * 78)
    print("\n" + report)
    return paths


def _record_fields(rows: Sequence[dict]) -> List[str]:
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    return fields
