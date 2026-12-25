"""
验证 models/frequency.py 的修复是否成立（只读，不训练、不写 checkpoint）。

检查项：
  1. state_dict 结构与旧版完全一致（无新增 buffer / 参数键）
  2. 旧 best_model.pth 能 strict=True 加载
  3. 频点加权守恒: sum_k n_k * gate_k == H*W
  4. 总扰动能量与原版固定矩形窗口一致；高频泄漏占比
  5. forward 输出 shape / 有限值 / 相位严格不变 / 梯度可达 band_logits
  6. 不同 (H,W) 缓存计数正确、band_gate_profile 可用
  7. decay_tau<=0 时退化为"仅守恒、无抑制"的对照配置

运行: python verify_frequency_fix.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze_band_selection import load_model_state  # noqa: E402
from models.frequency import AmplitudeMixup, FrequencyDecomposer  # noqa: E402
from models.dann import FreqDANN  # noqa: E402

BETA, ALPHA, H, W = 0.25, 0.8, 224, 224
LAM_MEAN = ALPHA / 2.0
CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "outputs", "checkpoints", "best_model.pth")

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")


def rect_mask(h=H, w=W, beta=BETA):
    bh, bw = max(1, round(h * beta)), max(1, round(w * beta))
    cy, cx = h // 2, w // 2
    y1, x1 = max(0, cy - bh // 2), max(0, cx - bw // 2)
    m = np.zeros((h, w), dtype=bool)
    m[y1:min(h, y1 + bh), x1:min(w, x1 + bw)] = True
    return m


print("=" * 76)
print("验证 frequency.py 修复")
print("=" * 76)

# ---- 1. state_dict 结构 ----
print("\n[1] state_dict 结构兼容性")
mix = AmplitudeMixup(beta=BETA, alpha=ALPHA)
keys = list(mix.state_dict().keys())
check("仅含 band_logits 一个键", keys == ["band_logits"], f"keys={keys}")
check("band_logits shape = [16]", tuple(mix.state_dict()["band_logits"].shape) == (16,))
check("pixel_budget = beta^2", abs(mix._pixel_budget - BETA ** 2) < 1e-12,
      f"={mix._pixel_budget}")

# ---- 2. 旧 checkpoint strict 加载 ----
print("\n[2] 旧 checkpoint strict=True 加载")
if os.path.isfile(CKPT):
    sd = load_model_state(CKPT)
    model = FreqDANN(
        phase_encoder_name="swin_tiny_patch4_window7_224",
        amp_encoder_name="resnet50",
        feature_dim=512, disc_hidden_dim=256,
        num_classes=2, num_domains=7,
        pretrained=False, use_frequency_decomp=True, stream_mode="dual",
    )
    missing, unexpected = [], []
    # 手动用 _recurse 兼容写法
    result = model.load_state_dict(sd, strict=True)
    check("strict=True 加载无报错", True, f"state_dict 键数={len(sd)}")
    check("加载后 band_logits 与 ckpt 一致",
          torch.allclose(model.amp_mixup.band_logits.detach(),
                         sd["amp_mixup.band_logits"].float()),
          f"logits={np.round(model.amp_mixup.band_logits.detach().numpy(), 2).tolist()}")
    trained_mix = model.amp_mixup
else:
    print("  (无 checkpoint，跳过) trained_mix = 初始化门控")
    trained_mix = mix

# ---- 3/4. 守恒与能量 ----
print("\n[3] 频点加权守恒与总扰动能量（用旧 checkpoint 的训练后 logits 做最坏情况检验）")
prof = trained_mix.band_gate_profile(H, W)
counts = prof["counts"].numpy()
gate = prof["gate"].numpy()
band_idx = prof["band_idx"].numpy()
N = H * W
weighted_sum = float((counts * gate).sum())
check("sum_k n_k * gate_k == H*W", abs(weighted_sum - N) < 1e-2,
      f"{weighted_sum:.2f} vs {N}")

strength = np.clip(LAM_MEAN * BETA ** 2 * gate[band_idx], 0, 1)
fixed = LAM_MEAN * rect_mask().astype(float)
e_new, e_fixed = strength.sum(), fixed.sum()
low, high = band_idx <= 3, band_idx > 3
mask = rect_mask()
print(f"  原版固定窗口 : 能量 {e_fixed:.1f}, 低频区 {fixed[low].sum():.1f}, 高频区 {fixed[high].sum():.1f}")
print(f"  修复后门控   : 能量 {e_new:.1f}, 低频区 {strength[low].sum():.1f}, 高频区 {strength[high].sum():.1f}")
print(f"  逐带 gate    : {np.round(gate, 3).tolist()}")
print(f"  逐带峰值强度 : {np.round(prof['peak_strength'].numpy(), 4).tolist()}")
check("总能量 ≈ 原版 (误差<2%，无 clamp 时应严格相等)",
      abs(e_new / e_fixed - 1.0) < 0.02, f"比值={e_new/e_fixed:.4f}")
check("高频能量占比 < 5%", strength[high].sum() / e_new < 0.05,
      f"={strength[high].sum()/e_new*100:.2f}%")
check("低频能量占比 > 90%", strength[low].sum() / e_new > 0.90,
      f"={strength[low].sum()/e_new*100:.2f}%")
# 径向圆环与矩形窗口几何不同（band 0-3 覆盖 4864 点 vs 矩形 3136 点），
# "矩形窗口外泄漏"不可能为 0，仅作记录，不作为判据。
print(f"  [几何差异] 矩形窗口外能量占比 = {strength[~mask].sum()/e_new*100:.2f}% "
      f"(径向圆 4864 点 vs 矩形 3136 点，形状不同所致，总能量仍守恒)")
check("门控最强频带仍是低频 (band<=3)", int(np.argmax(gate)) <= 3,
      f"argmax={int(np.argmax(gate))}")
check("强度不触发 clamp 饱和", strength.max() < 0.99, f"max={strength.max():.4f}")
print(f"  [参考] 修复前诊断值: 能量 3751.8 (3.0x), 高频占比 ~71%, 窗口外泄漏 81.5%")

# ---- 5. forward ----
print("\n[4] forward 数值检查")
x = torch.randn(4, 3, H, W)
dom = torch.tensor([0, 1, 2, 3])
trained_mix.train()
x_aug = trained_mix(x, domain_labels=dom)
check("输出 shape 一致", x_aug.shape == x.shape, f"{tuple(x_aug.shape)}")
check("输出全部有限", bool(torch.isfinite(x_aug).all()))
check("输出 dtype 一致", x_aug.dtype == x.dtype)
# 相位不变性：angle 在 (-pi, pi] 环绕，需要 wrap 后再比较，
# 且只在幅值显著的频点上比较（幅值≈0 处 angle 由数值噪声决定）。
f0 = torch.fft.fftshift(torch.fft.fft2(x.float(), norm="ortho"), (-2, -1))
f1 = torch.fft.fftshift(torch.fft.fft2(x_aug.float(), norm="ortho"), (-2, -1))
a0, a1 = torch.angle(f0), torch.angle(f1)
d = torch.angle(torch.polar(torch.ones_like(a0), a1 - a0))  # wrap 到 [-pi, pi]
amp0 = torch.abs(f0)
valid = amp0 > amp0.amax(dim=(-2, -1), keepdim=True) * 1e-4
phase_err = d[valid].abs().max().item()
# float32 下 224x224 FFT/IFFT 往返的典型相位精度约 1e-4 量级
check("相位谱不变 (wrap 后、幅值显著频点, 容差 1e-3)", phase_err < 1e-3,
      f"max_phase_err={phase_err:.2e} (float32 FFT 往返精度)")
loss = (x_aug ** 2).mean()
loss.backward()
g = trained_mix.band_logits.grad
check("梯度可达 band_logits", g is not None and float(g.abs().sum()) > 0,
      f"|grad|={float(g.abs().sum()) if g is not None else 0:.6f}")

# ---- 6. 多尺寸 / profile ----
print("\n[5] 多尺寸与 profile")
for h, w in ((224, 224), (112, 112), (256, 192)):
    p = trained_mix.band_gate_profile(h, w)
    c, gg = p["counts"].numpy(), p["gate"].numpy()
    check(f"({h},{w}) sum_k n_k*gate_k == h*w",
          abs(float((c * gg).sum()) - h * w) < 1e-2,
          f"{float((c*gg).sum()):.1f} vs {h*w}")
check("profile 键齐全",
      all(k in prof for k in ("band", "prior", "logits", "effective_probs",
                              "gate", "counts", "band_idx", "peak_strength")))
fd = FrequencyDecomposer(beta=BETA, alpha=ALPHA)
y_aug, y_orig = fd(x)
check("FrequencyDecomposer 接口不变",
      y_aug.shape == x.shape and y_orig is x)

# ---- 7. 对照配置 ----
print("\n[6] 对照配置 decay_tau<=0（仅守恒、不抑制）")
no_decay = AmplitudeMixup(beta=BETA, alpha=ALPHA, decay_tau=0.0)
p2 = no_decay.band_gate_profile(H, W)
g2, c2 = p2["gate"].numpy(), p2["counts"].numpy()
check("对照配置同样守恒", abs(float((c2 * g2).sum()) - N) < 1e-2)
check("对照配置 prior 全为 1", bool(torch.all(p2["prior"] == 1.0)))
print(f"  对照逐带 gate: {np.round(g2, 3).tolist()}")
print(f"  (可见仅做频点加权守恒、不加先验时，高频仍会被分到能量)")

print("\n" + "=" * 76)
print("总体结果: " + ("全部通过" if ok else "存在失败项"))
print("=" * 76)
sys.exit(0 if ok else 1)
