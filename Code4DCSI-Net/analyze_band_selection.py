"""
分析 AmplitudeMixup 的"自动频带选择"结果。

从 checkpoint 的 model_state 中提取 amp_mixup.band_logits（16 条同心径向频带的
可学习 logit），还原训练结束后模型实际偏好哪些频段，并输出：

  outputs/test_results/band_selection.csv          16 条频带的完整数值
  outputs/test_results/band_selection.png         门控权重柱状图（低频 -> 高频）
  outputs/test_results/band_selection_report.txt   文字版解释（选中/抑制了哪些频带）

用法：
  python analyze_band_selection.py
  python analyze_band_selection.py --checkpoint outputs/checkpoints/epoch_060.pth
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import torch


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT = os.path.join(PROJECT_DIR, "outputs", "checkpoints", "best_model.pth")
DEFAULT_OUT = os.path.join(PROJECT_DIR, "outputs", "test_results")

# 与 models/frequency.py 中 AmplitudeMixup 的默认值保持一致
NUM_BANDS = 16
BETA = 0.25
ALPHA = 0.8
INIT_LOGIT = 3.0


def _numpy_allowlist():
    """收集 checkpoint metrics 中常见的 numpy 类型，供 weights_only=True 授权。"""
    import importlib

    classes = []
    # numpy.dtype 及 numpy.dtypes 下的具体 dtype 类
    for module_name, predicate in (
        ("numpy", lambda n, o: n == "dtype" and isinstance(o, type)),
        ("numpy.dtypes", lambda n, o: isinstance(o, type) and n.endswith("DType")),
        ("numpy._core.multiarray", lambda n, o: n == "scalar" and isinstance(o, type)),
    ):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        for name in dir(module):
            try:
                obj = getattr(module, name)
            except Exception:
                continue
            if predicate(name, obj):
                classes.append(obj)
    return classes


def load_model_state(path: str) -> dict:
    """安全加载 checkpoint，返回 model_state。

    PyTorch >= 2.6 默认 weights_only=True，而本项目的 checkpoint 中 metrics
    含 numpy scalar / dtype，故按需把对应类型加入 allowlist，避免使用
    weights_only=False（避免任意代码执行）。若仍有未授权类型，从报错里解析
    GLOBAL 名称后动态补入并重试。
    """
    torch.serialization.add_safe_globals(_numpy_allowlist())
    last_error = None
    for _ in range(8):
        try:
            return torch.load(path, map_location="cpu", weights_only=True)["model_state"]
        except Exception as error:
            last_error = error
            import re
            import importlib

            names = re.findall(r"GLOBAL\s+([\w.]+)\s+was not an allowed global", str(error))
            if not names:
                break
            added = False
            for full_name in names:
                parts = full_name.split(".")
                for cut in range(len(parts) - 1, 0, -1):
                    try:
                        module = importlib.import_module(".".join(parts[:cut]))
                        obj = getattr(module, parts[cut])
                        torch.serialization.add_safe_globals([obj])
                        added = True
                        break
                    except Exception:
                        continue
            if not added:
                break
    raise RuntimeError(f"无法安全加载 {path}: {last_error}")


def band_edges(num_bands: int):
    """返回每条频带的归一化半径区间 [k/K, (k+1)/K] 与中心。"""
    centers = (np.arange(num_bands, dtype=np.float64) + 0.5) / num_bands
    lo = np.arange(num_bands, dtype=np.float64) / num_bands
    hi = (np.arange(num_bands, dtype=np.float64) + 1.0) / num_bands
    return lo, centers, hi


def main() -> None:
    parser = argparse.ArgumentParser(description="解析自动频带选择结果")
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT)
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    args = parser.parse_args()

    ckpt = os.path.abspath(args.checkpoint)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    state = load_model_state(ckpt)
    band_keys = [k for k in state if k.endswith("band_logits")]
    print(f"checkpoint: {ckpt}")
    print(f"频带参数键: {band_keys}")

    if not band_keys:
        print("\n[结论] 该 checkpoint 不含 band_logits —— 训练时用的是旧版固定低频窗口，"
              "不存在'自动频带选择'，无需解释。")
        return

    key = band_keys[0]
    logits = state[key].detach().float().cpu().numpy().reshape(-1)
    num_bands = int(logits.size)
    beta = BETA
    alpha = ALPHA

    lo, centers, hi = band_edges(num_bands)
    init_high = centers <= beta                      # 初始化为高权重的频带

    # 直接复用修复后模块的 band_gate_profile，保证与 forward 的公式完全一致
    from models.frequency import AmplitudeMixup

    mix = AmplitudeMixup(beta=beta, alpha=alpha, num_bands=num_bands)
    with torch.no_grad():
        mix.band_logits.copy_(torch.from_numpy(logits.copy()).float())
    prof = mix.band_gate_profile(224, 224)
    prior = prof["prior"].numpy()
    probs = prof["effective_probs"].numpy()
    gate = prof["gate"].numpy()
    counts = prof["counts"].numpy()
    budget = float(prof["pixel_budget"])              # beta^2，频谱像素比例

    # 前向里 strength = clip(lam * beta^2 * gate, 0, 1)，lam~Uniform(0,alpha)
    lam_mean = alpha / 2.0
    strength_mean = np.clip(lam_mean * budget * gate, 0.0, 1.0)
    strength_peak = np.clip(alpha * budget * gate, 0.0, 1.0)

    rows = []
    for k in range(num_bands):
        rows.append({
            "band": k,
            "radius_lo": f"{lo[k]:.4f}",
            "radius_hi": f"{hi[k]:.4f}",
            "radius_center": f"{centers[k]:.4f}",
            "init_prior": "high(low-freq)" if init_high[k] else "low(high-freq)",
            "radial_prior": f"{prior[k]:.6f}",
            "n_freq_pixels": int(counts[k]),
            "band_logit": f"{logits[k]:.6f}",
            "effective_prob": f"{probs[k]:.6f}",
            "gate_normalized": f"{gate[k]:.6f}",
            "mean_mix_strength": f"{strength_mean[k]:.6f}",
            "peak_mix_strength": f"{strength_peak[k]:.6f}",
            "selected": "YES" if gate[k] > 1.0 else "no",
        })

    csv_path = os.path.join(out_dir, "band_selection.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # ---------------- 柱状图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
        colors = ["#c0392b" if g > 1.0 else "#7f8c8d" for g in gate]
        axes[0].bar(np.arange(num_bands), gate, color=colors)
        axes[0].axhline(1.0, color="#2c3e50", linestyle="--", linewidth=1.2,
                        label="gate = 1 (pixel-weighted mean)")
        axes[0].set_ylabel("Normalized gate  g_k = p_k / mean(p)")
        axes[0].set_title("Learned radial frequency-band gate (selected bands in red)")
        axes[0].legend(loc="upper right")

        axes[1].bar(np.arange(num_bands), strength_mean, color="#2980b9", label="mean lam")
        axes[1].bar(np.arange(num_bands), strength_peak - strength_mean,
                    bottom=strength_mean, color="#85c1e9", label="up to peak lam")
        axes[1].axvline(beta * num_bands - 0.5, color="#e67e22", linestyle=":",
                        linewidth=1.5, label=f"init prior beta={beta}")
        axes[1].set_ylabel("Amplitude-mix strength")
        axes[1].set_xlabel("Radial band k (0 = lowest freq / center, %d = highest freq)" % (num_bands - 1))
        axes[1].legend(loc="upper right")
        axes[1].set_xticks(np.arange(num_bands))
        axes[1].set_xticklabels([f"{k}\n[{lo[k]:.2f},{hi[k]:.2f}]" for k in range(num_bands)],
                               fontsize=7)
        fig.tight_layout()
        png_path = os.path.join(out_dir, "band_selection.png")
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        print(f"图已保存: {png_path}")
    except Exception as e:
        print(f"[Warning] 绘图失败: {type(e).__name__}: {e}")

    # ---------------- 文字报告 ----------------
    selected = np.where(gate > 1.0)[0]
    suppressed = np.where(gate <= 1.0)[0]
    top = np.argsort(-gate)[:5]
    lines = [
        "=" * 72,
        "自动频带选择解析 (AmplitudeMixup learnable radial band gate)",
        "=" * 72,
        f"checkpoint        : {ckpt}",
        f"state_dict key     : {key}",
        f"num_bands          : {num_bands}",
        f"init prior beta    : {beta}  -> 前 {int(init_high.sum())} 条频带初始化为高权重",
        f"init logit         : +/-{INIT_LOGIT}  (sigmoid(3)=0.953 / sigmoid(-3)=0.047)",
        f"pixel mix budget   : {budget:.4f}  (beta^2，与原版矩形窗口频谱面积一致)",
        f"decay_tau          : {mix.decay_tau}  (径向高频抑制)",
        f"alpha (lam 上限)   : {alpha}",
        f"effective p range  : [{probs.min():.6f}, {probs.max():.6f}] (含径向先验)",
        f"gate range         : [{gate.min():.4f}, {gate.max():.4f}] (频点加权归一化)",
        f"sum_k n_k*gate_k   : {float((counts*gate).sum()):.2f}  (应 = 224*224 = 50176)",
        f"total mix energy   : {float((counts*strength_mean).sum()):.1f}"
        f"  (原版固定窗口 = {lam_mean*budget*224*224:.1f})",
        f"high-freq energy   : {float((counts[4:]*strength_mean[4:]).sum())/max(float((counts*strength_mean).sum()),1)*100:.2f}%  (band 4-15)",
        "",
        "[程序自动选中的频带] gate > 1（相对于频点加权均值，混合被加强）",
    ]
    if len(selected):
        for k in selected:
            lines.append(
                f"  band {int(k):2d}  r=[{lo[k]:.3f}, {hi[k]:.3f}]  "
                f"logit={logits[k]:+.4f}  p={probs[k]:.4f}  gate={gate[k]:.4f}  "
                f"mean_mix={strength_mean[k]:.4f}  peak_mix={strength_peak[k]:.4f}  "
                f"init={'HIGH' if init_high[k] else 'low'}"
            )
    else:
        lines.append("  （无）")
    lines += ["", "[被抑制的频带] gate <= 1", "  " +
              ", ".join(f"{k}({gate[k]:.3f})" for k in suppressed)]
    lines += ["", "[门控最强的 5 条频带]"]
    for k in top:
        lines.append(f"  band {int(k):2d}: gate={gate[k]:.4f}, r=[{lo[k]:.3f}, {hi[k]:.3f}]")
    lines += [
        "",
        "[与初始化先验的差异]",
        f"  初始化为 HIGH 且训练后仍被加强: "
        f"{[int(k) for k in selected if init_high[k]]}",
        f"  初始化为 low  但被训练'翻转'为加强: "
        f"{[int(k) for k in selected if not init_high[k]]}",
        f"  初始化为 HIGH 但被训练抑制: "
        f"{[int(k) for k in suppressed if init_high[k]]}",
        "",
        "[一句话解释]",
        "  p_k = sigmoid(band_logits_k) * prior_k；prior 为固定径向衰减先验，",
        "  gate = p / sum_k(n_k/N * p_k) 按频点数加权归一化，",
        "  gate>1 的频带即程序'自动选择'用来做跨中心幅值混合的频段。",
        f"  混合强度 strength = clip(lam * beta^2({budget:.4f}) * gate, 0, 1)，lam~U(0,{alpha})；",
        "  因 sum_k(n_k*gate_k) == N，频谱总扰动能量恒等于原版固定矩形窗口。",
        "=" * 72,
    ]
    report = "\n".join(lines)
    report_path = os.path.join(out_dir, "band_selection_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")

    print()
    print(report)
    print(f"CSV 已保存: {csv_path}")
    print(f"报告已保存: {report_path}")


if __name__ == "__main__":
    main()
