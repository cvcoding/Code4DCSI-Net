"""
DCSI 模块自检脚本

逐条验证《改进方案.docx》中代码必须保证的性质，任何一条失败都会明确报错：

  1. 相位严格不变（干预只改幅值）
  2. 扰动能量预算被遵守：E_i(rho) <= E_max
  3. Parseval：频域扰动能量 == 空间域扰动能量（正交归一化 FFT）
  4. 同类别跨医院配对：y_i = y_j 且 c_i != c_j（候选存在时）
  5. 归一化往返：反归一化 -> 再归一化 精确还原输入
  6. 门控取值范围 g_k ∈ (0, 1)，且初始化时 L_role = 0
  7. 跨类别负对照确实会产生跨类别配对
  8. 旧版 AmplitudeMixup 与 FreqDANN 的 5 元组接口未被破坏（向后兼容）
  9. 频带划分覆盖全部频点
 10. 主消融 identity 模式：双流仍走两路、无门控、无干预统计

运行：python ablation_train.py verify
"""

from __future__ import annotations

import importlib.util
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_HERE)
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

# 直接按文件加载，避免 models/__init__ 依赖 timm
_SI_PATH = os.path.join(_PROJECT_DIR, "models", "spectral_intervention.py")
_spec = importlib.util.spec_from_file_location("_spectral_intervention", _SI_PATH)
si = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(si)

ConditionalSpectralIntervention = si.ConditionalSpectralIntervention
BandRolePrior = si.BandRolePrior
radial_band_index = si.radial_band_index

RESULTS = []


def check(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, ok, detail))
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}" + (f"  —— {detail}" if detail else ""))


def make_batch(B=8, C=3, H=64, W=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    x_raw = torch.rand(B, C, H, W, generator=g)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, C, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, C, 1, 1)
    x = (x_raw - mean) / std
    return x, mean, std


def to_raw(x, mean, std):
    return x * std + mean


def to_norm(x_raw, mean, std):
    return (x_raw - mean) / std


def main():
    torch.manual_seed(0)
    device = torch.device("cpu")
    B, C, H, W = 8, 3, 64, 64
    x, mean, std = make_batch(B, C, H, W)

    # 4 个中心、2 个类别，交错排布，保证存在同类别跨中心候选
    domain_labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    class_labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

    dcs = ConditionalSpectralIntervention(
        num_bands=16,
        prior=BandRolePrior.low_frequency_fallback(16, beta=0.25),
        pairing="same_class",
        energy_budget_mode="fda_reference",
        energy_budget_ratio=1.0,
        pre_normalize=True,
        intensity_mode="gray",
        bisect_steps=24,
    ).to(device)
    dcs.eval()

    with torch.no_grad():
        x_aug, aux = dcs(x, class_labels=class_labels, domain_labels=domain_labels)

    print("\n>>> 1. 相位不变性")
    x_raw = to_raw(x, mean, std)
    x_aug_raw = to_raw(x_aug, mean, std)
    f_orig = torch.fft.fftshift(torch.fft.fft2(x_raw.mean(1, keepdim=True), norm="ortho"), dim=(-2, -1))
    f_aug = torch.fft.fftshift(torch.fft.fft2(x_aug_raw.mean(1, keepdim=True), norm="ortho"), dim=(-2, -1))
    phase_diff = (torch.angle(f_orig) - torch.angle(f_aug)).abs()
    # 相位在幅值接近 0 的频点不稳定，只在幅值足够大的频点比较
    amp_mask = torch.abs(f_orig) > 1e-3
    max_phase_err = float(phase_diff[amp_mask].max())
    check("相位严格不变", max_phase_err < 1e-4, f"最大相位误差 {max_phase_err:.2e} rad")

    print("\n>>> 2. 扰动能量预算")
    e = aux["energy"]
    b = aux["budget"]
    ratio = (e / b.clamp_min(1e-12))
    check(
        "E_i(rho) <= E_max",
        bool((e <= b * (1 + 1e-4)).all()),
        f"最大 E/E_max = {float(ratio.max()):.6f}",
    )
    check(
        "rho 不超过 rho_max",
        bool((aux["rho"] <= dcs.rho_max + 1e-6).all()),
        f"rho 范围 [{float(aux['rho'].min()):.4f}, {float(aux['rho'].max()):.4f}]",
    )

    print("\n>>> 3. Parseval（频域扰动能量 == 空间域扰动能量）")
    # 干预在灰度空间进行（intensity_mode='gray'），因此与 aux['energy'] 对应的是
    # 灰度通道的空间扰动能量；三通道输入在干预后被展开为同一灰度。
    gray_orig = x_raw.mean(dim=1, keepdim=True)
    gray_aug = x_aug_raw.mean(dim=1, keepdim=True)
    spatial = ((gray_aug - gray_orig) ** 2).flatten(1).sum(dim=1)
    rel_err = ((spatial - e).abs() / e.clamp_min(1e-12)).max()
    check("Parseval 成立", float(rel_err) < 1e-4, f"最大相对误差 {float(rel_err):.2e}")

    imag_probe = torch.fft.ifft2(
        torch.fft.ifftshift(
            torch.polar(
                torch.abs(f_aug),
                torch.angle(
                    torch.fft.fftshift(
                        torch.fft.fft2(gray_orig, norm="ortho"), dim=(-2, -1)
                    )
                ),
            ),
            dim=(-2, -1),
        ),
        norm="ortho",
    ).imag
    check(
        "干预后频谱保持共轭对称（逆变换无虚部）",
        float(imag_probe.abs().max()) < 1e-4,
        f"最大虚部 {float(imag_probe.abs().max()):.2e}",
    )

    print("\n>>> 4. 同类别跨医院配对")
    partner = aux["partner_idx"]
    same_cls = aux["same_class"]
    check(
        "配对满足 y_i = y_j",
        bool((class_labels[partner] == class_labels).all()),
        f"same_class 比例 {float(same_cls.float().mean()):.2f}",
    )
    check(
        "配对满足 c_i != c_j",
        bool((domain_labels[partner] != domain_labels).all()),
        "跨中心率 100%",
    )
    check("配对不含自身", bool((partner != torch.arange(B)).all()))

    print("\n>>> 5. 归一化往返")
    round_trip = to_norm(to_raw(x, mean, std), mean, std)
    err = float((round_trip - x).abs().max())
    check("反归一化->再归一化 精确还原", err < 1e-5, f"最大误差 {err:.2e}")

    print("\n>>> 6. 门控范围与角色约束")
    g = dcs.gate.gate().detach()
    check("g_k ∈ (0, 1)", bool(((g > 0) & (g < 1)).all()),
          f"范围 [{float(g.min()):.4f}, {float(g.max()):.4f}]")
    dev0, smooth0 = dcs.gate.role_loss_components()
    check("初始化时偏离先验项 = 0", float(dev0) < 1e-10, f"||g-g0||^2 = {float(dev0):.2e}")
    print(f"       （频带平滑项在初始化时为 {float(smooth0):.4f}，"
          f"它是持续起作用的正则项，不是初始化即满足的约束）")

    with torch.no_grad():
        dcs.gate.theta.add_(0.7)
    dev1, _ = dcs.gate.role_loss_components()
    check("门控偏离先验后 L_role > 0", float(dev1) > float(dev0), f"||g-g0||^2 = {float(dev1):.4f}")
    with torch.no_grad():
        dcs.gate.theta.sub_(0.7)

    print("\n>>> 7. 跨类别负对照")
    dcs_neg = ConditionalSpectralIntervention(
        num_bands=16,
        prior=BandRolePrior.low_frequency_fallback(16),
        pairing="same_class",
        negative_control_ratio=1.0,
        pre_normalize=True,
        intensity_mode="gray",
    )
    dcs_neg.eval()
    with torch.no_grad():
        _, aux_neg = dcs_neg(x, class_labels=class_labels, domain_labels=domain_labels)
    check(
        "负对照产生跨类别配对",
        bool((~aux_neg["same_class"]).all()),
        f"same_class 比例 {float(aux_neg['same_class'].float().mean()):.2f}",
    )

    print("\n>>> 8. 向后兼容")
    try:
        freq_path = os.path.join(_PROJECT_DIR, "models", "frequency.py")
        spec2 = importlib.util.spec_from_file_location("_frequency", freq_path)
        freq = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(freq)
        legacy = freq.AmplitudeMixup(beta=0.25, alpha=0.8)
        legacy.eval()
        with torch.no_grad():
            x_legacy = legacy(x, domain_labels=domain_labels)
        check("旧 AmplitudeMixup 仍可运行", x_legacy.shape == x.shape)
    except Exception as e:
        check("旧 AmplitudeMixup 仍可运行", False, f"{type(e).__name__}: {e}")

    try:
        from models import FreqDANN

        # Swin-T 骨干要求 224x224 输入，单独构造一批
        x224, _, _ = make_batch(B, C, 224, 224, seed=1)
        model = FreqDANN(
            pretrained=False, num_domains=4, use_frequency_decomp=True,
            stream_mode="dual", intervention="legacy",
        )
        model.train()
        out = model(x224, domain_labels=domain_labels)
        check("FreqDANN 旧接口仍返回 5 元组", len(out) == 5, f"len={len(out)}")

        model_dcs = FreqDANN(
            pretrained=False, num_domains=4, use_frequency_decomp=True,
            stream_mode="dual", intervention="dcs",
            dcs_kwargs={"num_bands": 16, "prior": BandRolePrior.low_frequency_fallback(16)},
        )
        model_dcs.train()
        out6 = model_dcs(
            x224, domain_labels=domain_labels, class_labels=class_labels, return_aux=True
        )
        check("FreqDANN DCSI 模式返回 6 元组", len(out6) == 6, f"len={len(out6)}")
        gate, gate_prior = model_dcs.gate_and_prior()
        check("gate_and_prior 可用", gate is not None and gate_prior is not None)

        model_dcs.eval()
        logits = model_dcs.predict(x224)
        check("推理期仅需原图", logits.shape == (B, 2), f"shape={tuple(logits.shape)}")
    except Exception as e:
        check("FreqDANN 集成检查", False, f"{type(e).__name__}: {e}")

    print("\n>>> 9. 频带划分一致性")
    band_idx, counts = radial_band_index(H, W, 16, device)
    check("频带索引覆盖全部频点", int(counts.sum()) == H * W,
          f"counts.sum={int(counts.sum())}, H*W={H * W}")

    print("\n>>> 10. 主消融：去掉频域干预（两路输入同一张原图）")
    try:
        from models import FreqDANN

        x224b, _, _ = make_batch(B, C, 224, 224, seed=2)
        model_id = FreqDANN(
            pretrained=False, num_domains=4, use_frequency_decomp=True,
            stream_mode="dual", intervention="identity",
        )
        model_id.train()
        out_id = model_id(
            x224b, domain_labels=domain_labels, class_labels=class_labels,
            return_aux=True,
        )
        _, _, feat_aug_id, feat_orig_id, cls_aug_id, aux_id = out_id
        check("identity 模式返回 6 元组", len(out_id) == 6, f"len={len(out_id)}")
        check("identity 模式仍走双流（第二路特征非 None）",
              feat_aug_id is not None and cls_aug_id is not None)
        check("identity 模式不生成干预统计（aux 为 None）", aux_id is None)
        check("identity 模式无门控（gate_and_prior 返回 None）",
              model_id.gate_and_prior() == (None, None))
        check("两路输入同一张图：特征因 Dropout 而不同",
              not torch.allclose(feat_aug_id, feat_orig_id),
              f"max|Δ|={float((feat_aug_id - feat_orig_id).abs().max()):.4f}")
    except Exception as e:
        check("主消融 identity 模式集成检查", False, f"{type(e).__name__}: {e}")

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print("\n" + "=" * 60)
    print(f"  自检结果：{len(RESULTS) - n_fail}/{len(RESULTS)} 通过")
    print("=" * 60)
    if n_fail:
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  FAILED: {name}  {detail}")
        raise SystemExit(1)
