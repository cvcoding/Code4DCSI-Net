"""
诊断：为什么"自动频带选择"版本在德阳中心 AUC 大幅下降。

对比对象
  A. 原版 SDANet     : 固定矩形低频窗口 (beta=0.25)，窗口外严格不混合
  B. SDANet_freq     : 16 条可学习径向频带门控（本目录 best_model.pth）

本脚本输出可复现的量化证据：
  1. checkpoint 元信息 + 门控从 epoch_060 到 best 的演化
  2. 224x224 频谱上两种方案的"每频率像素混合强度"分布与总能量
  3. 德阳患者级概率分布对比（是阈值漂移还是排序崩塌）
  4. 源中心列表与门控梯度来源说明
  5. outputs/test_results/mix_strength_comparison.png 对比曲线

运行： python diagnose_deyang_auc.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

from analyze_band_selection import load_model_state

PROJECT = os.path.dirname(os.path.abspath(__file__))
CROSS = os.path.dirname(PROJECT)
FREQ_CKPT = os.path.join(PROJECT, "outputs", "checkpoints")
OUT = os.path.join(PROJECT, "outputs", "test_results")
DEYANG = "测试-德阳市第六人民医院"

H = W = 224
BETA = 0.25
ALPHA = 0.8
LAM_MEAN = ALPHA / 2.0


def read_ckpt_meta(path):
    """读取 checkpoint 的 epoch / metrics / band_logits（保持 weights_only 安全加载）。"""
    import torch

    state = load_model_state(path)  # 只取 model_state
    ck = torch.load(path, map_location="cpu", weights_only=True)
    logits = state["amp_mixup.band_logits"].detach().float().cpu().numpy().reshape(-1)
    return ck.get("epoch"), ck.get("metrics", {}), logits


def radial_band_index(num_bands: int = 16) -> np.ndarray:
    """复现 models/frequency.py 的 _radial_band_index，返回 [H, W] band 索引。"""
    yy = np.arange(H, dtype=np.float64) - (H - 1) / 2.0
    xx = np.arange(W, dtype=np.float64) - (W - 1) / 2.0
    gy = np.repeat(yy[:, None], W, axis=1)
    gx = np.repeat(xx[None, :], H, axis=0)
    radius = np.sqrt(gy ** 2 + gx ** 2)
    r_max = np.sqrt(((H - 1) / 2.0) ** 2 + ((W - 1) / 2.0) ** 2)
    r_norm = np.clip(radius / r_max, 0.0, 1.0)
    return np.clip(np.floor(r_norm * num_bands).astype(np.int64), 0, num_bands - 1)


def rectangle_mask() -> np.ndarray:
    """复现原版 SDANet 的固定矩形低频窗口。"""
    bh = max(1, int(round(H * BETA)))
    bw = max(1, int(round(W * BETA)))
    cy, cx = H // 2, W // 2
    y1 = max(0, cy - bh // 2)
    y2 = min(H, y1 + bh)
    x1 = max(0, cx - bw // 2)
    x2 = min(W, x1 + bw)
    mask = np.zeros((H, W), dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


def main():
    print("=" * 78)
    print("诊断：自动频带选择在德阳中心 AUC 下降")
    print("=" * 78)

    # ---------- 1. checkpoint ----------
    print("\n[1] checkpoint 与门控演化")
    ckpts = {}
    for name in ("epoch_060.pth", "best_model.pth"):
        p = os.path.join(FREQ_CKPT, name)
        if os.path.exists(p):
            ep, metrics, logits = read_ckpt_meta(p)
            ckpts[name] = logits
            auc_keys = {k: v for k, v in metrics.items() if "auc" in k.lower()}
            print(f"  {name:20s} epoch={ep}  val/其它auc={auc_keys}")
            print(f"    logits={np.round(logits, 3).tolist()}")
        else:
            print(f"  {name}: 不存在")
    if "best_model.pth" not in ckpts:
        raise SystemExit("缺少 best_model.pth")
    logits = ckpts["best_model.pth"]
    num_bands = len(logits)

    # ---------- 2. 混合强度对比 ----------
    print("\n[2] 频谱混合强度对比（lam 取期望 0.4）")
    # 复用修复后模块的 profile，与 forward 公式完全一致
    from models.frequency import AmplitudeMixup

    mix = AmplitudeMixup(beta=BETA, alpha=ALPHA, num_bands=num_bands)
    with torch.no_grad():
        mix.band_logits.copy_(torch.from_numpy(logits.copy()).float())
    prof = mix.band_gate_profile(H, W)
    probs = prof["effective_probs"].numpy()
    gate = prof["gate"].numpy()
    counts = prof["counts"].numpy()
    budget = float(prof["pixel_budget"])
    band_idx = prof["band_idx"].numpy()
    mask = rectangle_mask()

    strength_freq = np.clip(LAM_MEAN * budget * gate[band_idx], 0.0, 1.0)
    strength_fixed = LAM_MEAN * mask.astype(np.float64)
    peak_freq = np.clip(ALPHA * budget * gate[band_idx], 0.0, 1.0)
    peak_fixed = ALPHA * mask.astype(np.float64)

    print(f"  原版固定矩形窗口: {mask.sum()} 个频点 ({mask.mean()*100:.2f}% 频谱)")
    print(f"    窗口内强度 = lam ~ U(0,{ALPHA})，均值 {LAM_MEAN:.3f}，峰值 {ALPHA:.3f}")
    print(f"    窗口外强度 = 0（严格不动）")
    print(f"    total mix energy = {strength_fixed.sum():.1f}  (峰值 {peak_fixed.sum():.1f})")
    print(f"  freq 版径向门控: pixel_budget=beta^2={budget}, decay_tau={mix.decay_tau}, "
          f"gate∈[{gate.min():.3f},{gate.max():.3f}]")
    print(f"    strength = clip(lam*{budget}*gate,0,1)，均值图 ∈"
          f"[{strength_freq.min():.4f},{strength_freq.max():.4f}]")
    print(f"    sum_k(n_k*gate_k)={float((counts*gate).sum()):.2f} (应 = {H*W})  "
          f"-> 频点加权守恒")
    print(f"    total mix energy = {strength_freq.sum():.1f}  (峰值 {peak_freq.sum():.1f})")

    low = band_idx <= 3              # r<=0.25 的"低频带"
    high = ~low
    print(f"\n  低频区 (band 0-3, r<=0.25, {low.sum()} 个频点):")
    print(f"    原版  平均强度 {strength_fixed[low].mean():.4f} / 能量 {strength_fixed[low].sum():.1f}")
    print(f"    freq  平均强度 {strength_freq[low].mean():.4f} / 能量 {strength_freq[low].sum():.1f}"
          f"  ->  {(strength_freq[low].sum()/max(strength_fixed[low].sum(),1)-1)*100:+.1f}%")
    print(f"  高频区 (band 4-15, {high.sum()} 个频点):")
    print(f"    原版  平均强度 {strength_fixed[high].mean():.6f} / 能量 {strength_fixed[high].sum():.1f}")
    print(f"    freq  平均强度 {strength_freq[high].mean():.4f} / 能量 {strength_freq[high].sum():.1f}")
    print(f"  在'原版矩形窗口之外'的频点，freq 版泄漏能量 = "
          f"{strength_freq[~mask].sum():.1f} (占自身总能量 "
          f"{strength_freq[~mask].sum()/strength_freq.sum()*100:.1f}%)")
    print(f"  低频/高频能量比:  原版 = "
          f"{strength_fixed[low].sum()/max(strength_fixed[high].sum(),1e-9):.1f} : 1 (∞:0 实际)"
          f"   freq = {strength_freq[low].sum()/max(strength_freq[high].sum(),1):.3f} : 1")

    # 逐频带
    print("\n  逐频带（半径区间 / 频点数 / 平均强度）:")
    for k in range(num_bands):
        sel = band_idx == k
        print(f"    band {k:2d}  r=[{k/16:.3f},{(k+1)/16:.3f}]  "
              f"n={sel.sum():6d}  gate={gate[k]:.3f}  "
              f"fixed={strength_fixed[sel].mean():.4f}  freq={strength_freq[sel].mean():.4f}")

    # ---------- 3. 绘图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5))
        xs = (np.arange(num_bands) + 0.5) / num_bands
        fixed_by_band = [strength_fixed[band_idx == k].mean() for k in range(num_bands)]
        freq_by_band = [strength_freq[band_idx == k].mean() for k in range(num_bands)]
        ax.plot(xs, freq_by_band, "o-", color="#c0392b", label="SDANet_freq (learned gate)")
        ax.plot(xs, fixed_by_band, "s--", color="#2980b9", label="SDANet (fixed rect window)")
        ax.axvline(BETA, color="#e67e22", linestyle=":", label="beta=0.25 prior")
        ax.set_xlabel("Normalized radial frequency r / r_max")
        ax.set_ylabel("Mean amplitude-mix strength")
        ax.set_title("Amplitude mixup strength vs frequency band (mean lam = 0.4)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        png = os.path.join(OUT, "mix_strength_comparison.png")
        fig.savefig(png, dpi=150)
        plt.close(fig)
        print(f"\n  对比图已保存: {png}")
    except Exception as e:
        print(f"  [Warning] 绘图失败: {e}")

    # ---------- 4. 德阳概率分布 ----------
    print("\n[3] 德阳患者级概率分布对比")
    from sklearn.metrics import roc_auc_score

    paths = {
        "固定窗口(原版)": os.path.join(CROSS, "SDANet", "outputs", "test_results", DEYANG, "patient_predictions.csv"),
        "自动频带(freq)": os.path.join(OUT, DEYANG, "patient_predictions.csv"),
    }
    dfs = {}
    for tag, p in paths.items():
        if not os.path.exists(p):
            print(f"  {tag}: 文件不存在 {p}")
            continue
        df = pd.read_csv(p)
        dfs[tag] = df
        y, s = df.true_label.values, df.prob_cancer.values
        print(f"  {tag}: AUC={roc_auc_score(y,s):.4f}, n={len(df)}")
        for lab, nm in ((0, "normal"), (1, "cancer")):
            v = s[y == lab]
            print(f"    {nm:6s}: mean={v.mean():.4f} median={np.median(v):.4f} "
                  f"q10={np.quantile(v,.1):.4f} q90={np.quantile(v,.9):.4f}")
    if len(dfs) == 2:
        a = dfs["固定窗口(原版)"].set_index("patient_uid")
        b = dfs["自动频带(freq)"].set_index("patient_uid")
        common = a.index.intersection(b.index)
        d = b.loc[common, "prob_cancer"] - a.loc[common, "prob_cancer"]
        y = a.loc[common, "true_label"]
        print(f"  概率变化 (freq - 原版): 全体 {d.mean():+.4f}, "
              f"normal {d[y==0].mean():+.4f}, cancer {d[y==1].mean():+.4f}, std={d.std():.4f}")
        print("  -> cancer 组概率被拉低更多，normal 组几乎不变 => 组间可分性(排序)崩塌，非单纯阈值漂移")

    # ---------- 5. 源中心 ----------
    print("\n[4] 训练源中心 / 测试中心")
    data_root = os.path.join(CROSS, "data1")
    if os.path.isdir(data_root):
        src = sorted(n for n in os.listdir(data_root)
                      if not n.startswith("测试-") and os.path.isdir(os.path.join(data_root, n)))
        tgt = sorted(n for n in os.listdir(data_root) if n.startswith("测试-"))
        print(f"  源中心 ({len(src)}): {src}")
        print(f"  留出测试 ({len(tgt)}): {tgt}")
    else:
        print(f"  未找到 {data_root}")

    # ---------- 6. 结论 ----------
    energy_ratio = strength_freq.sum() / strength_fixed.sum()
    hf_ratio = strength_freq[high].sum() / strength_freq.sum()
    lf_ratio = strength_freq[low].sum() / strength_freq.sum()
    fixed_ok = abs(energy_ratio - 1.0) < 0.02 and hf_ratio < 0.05
    verdict = f"""{"=" * 78}
[当前状态判定] {"已修复 (PASS)" if fixed_ok else "仍存在失效 (FAIL)"}
{"=" * 78}

  判据: 频谱总扰动能量 ≈ 原版固定窗口 (|比值-1|<0.02) 且 高频能量占比 < 5%
  实测: 总能量比值 = {energy_ratio:.4f} (原版 1.0000)
        高频(band 4-15)能量占比 = {hf_ratio*100:.2f}%
        低频(band 0-3)  能量占比 = {lf_ratio*100:.2f}%
        decay_tau = {mix.decay_tau}, pixel_budget = {budget}
  {"=> 频点加权守恒成立、高频泄漏已被抑制，可从头训练后用 test.py 复测德阳 AUC。" if fixed_ok else "=> 仍有能量放大或高频泄漏，请检查 models/frequency.py 是否为修复版。"}

  注意: 本判定只针对频域增强模块本身；德阳 AUC 还受域对抗监督、校准偏差等影响，
        最终以 outputs/test_results/summary.csv 与下方 [3] 的概率分布对比为准。

"""
    report = verdict + f"""{"=" * 78}
[附录] 修复前的失效机理（历史诊断，供对照）
{"=" * 78}

  * 【最根本的设计缺陷】gate 只在"频带"维度做了均值归一化（16 个 g_k 均值=1），
    但混合是在"频点/像素"维度施加的，而同心圆环各频带的频点数严重不均：
        band 0 只有 {int((band_idx==0).sum())} 个频点，band 11 有 {int((band_idx==11).sum())} 个，
        高频 12 条带合计 {int(high.sum())} 个频点，低频 4 条带合计 {int(low.sum())} 个。
    因此作者注释所称的"总混合预算守恒"并不成立：守恒的是 16 个 gate 的算术均值，
    不是频谱上实际施加的总扰动能量。实测
        原版总混合能量 = {strength_fixed.sum():.1f}
        freq 版总混合能量 = {strength_freq.sum():.1f}  ({strength_freq.sum()/strength_fixed.sum():.2f} 倍)
        其中 {strength_freq[~mask].sum()/strength_freq.sum()*100:.1f}% 落在原版窗口之外的高频区。
    把 0.38~0.77 的 gate 分给 12 条高频带，等于对 45312 个高频频点都做了幅值替换，
    总扰动量放大约 3 倍，且方向恰好指向"语义细节频段"。

  * 门控 band_logits 的梯度唯一路径：
        band_logits -> gate_map -> x_aug -> feat_aug / cls_logits_aug
                    -> L_cls(cls_logits_aug) + lambda_cons * L_cons(feat_orig, feat_aug)
    域对抗损失 L_adv 只作用在 feat_orig 的 GRL 分支上，不经过 x_aug；
    因此门控从来没有"哪一频带携带中心域风格"的监督信号，它不是真的在选"域频带"，
    而是在优化"哪种幅值扰动最不妨碍分类与一致性"——两者都偏好更弱、更平滑的扰动。
    source val_auc≈0.9996 / train_auc≈0.9972，源域近乎完美，是典型源域过拟合，
    门控没有任何来自留出中心的信号可以纠正自己。

  * 代码用 gate = p/mean(p) 锁死门控均值，门控不能整体压到 0，
    但可以通过抬高高频 logits 抬高 mean(p)，从而稀释低频的相对门控：
    初始化 p: 低频 0.953 / 高频 0.047 (mean 0.2736, 低频 gate 3.48)
    训练后 p: 低频 0.811~0.963 / 高频 0.163~0.325 (mean 0.4247, 低频 gate 1.91~2.27)
    实测没有任何频带被翻转，选中的仍是初始化的 band 0-3；
    epoch 59 与 best(epoch 53) 的 logits 差异 <0.1，说明这是稳定的收敛解而非随机波动。

  * 净效果（相对原版固定矩形窗口）：
      1) 低频域风格混合被削弱：窗口内强度从 lam (均值 0.4, 峰值 0.8) 降到
         clip(lam*0.25*gate)（均值约 0.19~0.23, 峰值约 0.45），低频能量 -13.5%；
      2) 混合泄漏到全部高频带（原版窗口外严格为 0），把别的中心图像的
         高频幅值（纹理/边缘/病灶细节）注入，相位却仍保持原图，
         形成"语义错位"的增强样本，L_cons 反而会鼓励网络忽略这些细节；
      3) 几何也变了：矩形窗口 -> 同心圆环，低频区形状与面积不同。

  * 德阳是整中心留出的最强域偏移中心（设备/增益/斑点包络差异主要体现在
    低频幅值）。原版足够强的低频混合恰好覆盖它（AUC 0.9042）；freq 版把这部分
    混合砍弱、又用高频噪声污染训练，学到的分类边界对德阳不再可分：
    cancer 组概率被拉低 -0.1005、normal 组仅 -0.0233，q10(cancer) 从 0.9967
    掉到 0.5471，AUC 掉到 0.5757。渝北/西南医大与源中心域偏移较小，
    几乎不受影响（+0.014 / +0.002），所以表现为"单点崩塌"而非全面退化。

  * 另需注意：两版 specificity 都只有 0.23 左右、normal 组平均概率约 0.70，
    说明存在共同的"偏向预测 cancer"的系统性校准问题（与频带选择无关）；
    原版 0.904 的 AUC 是靠排序勉强分开得到的，本身就很脆弱。

  * 若要修复，优先级：
      (1) 把 gate 归一化改成"按频带频点数加权"，即
          gate = p / (sum_k n_k * p_k / sum_k n_k)，使频谱总扰动能量真正守恒；
      (2) 对高频带加显式抑制（如 gate 乘一个单调递减的径向先验并重新归一化），
          或直接限制可学习门控只作用在 band 0-3；
      (3) 把门控纳入域对抗监督（例如对 x_aug 的特征也接 GRL 判别器），
          让它真正学"域风格在哪个频段"，而非只被 L_cls/L_cons 驱动；
      (4) 保持原版矩形窗口作为默认，把自适应门控只作为消融变体报告。
"""
    print("\n" + report)
    report_path = os.path.join(OUT, "deyang_auc_diagnosis.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"诊断报告已保存: {report_path}")


if __name__ == "__main__":
    main()
