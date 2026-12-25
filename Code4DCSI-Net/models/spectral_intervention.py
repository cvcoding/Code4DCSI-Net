"""
诊断保持型条件频谱干预（Diagnosis-preserving Conditional Spectral Intervention, DCSI）

对应《改进方案.docx》第四节的算法实现，是原有 AmplitudeMixup 的理论驱动升级。
AmplitudeMixup 保留在 frequency.py 中不做改动，用于 legacy 对照与消融。

核心改动（逐条对应改进方案）：

  [4.1] 条件频带门控 ConditionalBandGate
        旧版门控 p_k = sigmoid(a_k) * prior_k 只由"扰动哪不伤分类"驱动；
        新版门控 g_k = sigmoid(theta_k) 的初始化来自统计分析得到的
        诊断安全干预指数 Q_k = D_k / (P_k + lambda * I_k + eps)，
        并由 L_role / L_smooth 把训练中的门控拴在先验附近。

  [4.2] 同类别、跨医院的反事实幅值干预
        配对要求 y_i = y_j 且 c_i != c_j（疾病相同、医院不同），
        并在对数幅值空间插值：a_tilde = a_i + rho * G ⊙ (a_j - a_i)。
        跨类别配对只作为负对照（negative_control_ratio）。

  [4.3] 真正的频谱扰动预算约束
        旧版"能量守恒"守的是门控系数总和，与实际频谱变化无关；
        新版直接约束真实扰动能量 E_i(rho) = || A_tilde(rho) - A ||^2，
        用二分法求 rho_i = max{ rho : E_i(rho) <= E_max }。
        默认以经典低频 FDA 增强的能量作为参照预算，保证同等能量下公平比较。
        正交归一化 FFT 下由 Parseval 定理，E_i 即空间域扰动能量。

  [2.6] 频谱分析发生在归一化之前
        输入先反归一化回原始强度空间 [0, 1]（超声为灰度，可选灰度统一），
        在该空间做 FFT / 干预，再重新施加网络所需的 ImageNet 标准化。

  [2.2] 配对控制疾病类别
        见 [4.2]；同时返回 same_class 掩码，便于统计与负对照实验。
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# 径向频带划分（与 frequency.AmplitudeMixup 完全一致，保证可比性）              #
# --------------------------------------------------------------------------- #

def radial_band_index(
    H: int, W: int, num_bands: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """返回 (band_idx [H, W], counts [K])。

    band_idx：0 = 最低频（频谱中心），num_bands-1 = 最高频（角落）。
    counts[k]：第 k 条同心频带的实际频点数。

    注意与 frequency.AmplitudeMixup 的差别：旧版用 `i - (H-1)/2` 构造半径，
    对偶数尺寸会偏离真实 DFT 频率半个格点，导致频带图在 (u,v) -> (-u,-v) 下
    不严格对称，修改幅值后逆变换会残留虚部，取 .real 后实际扰动能量略小于
    计算值（实测约 3.5%）。本模块改用 fftshift 后的**真实频率索引**
    `i - H // 2`，使频带图严格满足共轭对称，从而：

        A_tilde 仍为 Hermitian 谱  =>  逆变换严格为实数
        =>  Parseval 等式精确成立，扰动能量预算与实际空间域扰动完全一致

    代价是本模块的频带计数与旧版略有不同；旧版保持不动以维持 checkpoint 兼容，
    分析脚本（analysis/band_effects.py）统一使用本函数，保证分析与模型一致。
    """
    fy = torch.arange(H, device=device, dtype=torch.float32) - (H // 2)
    fx = torch.arange(W, device=device, dtype=torch.float32) - (W // 2)
    grid_y = fy.view(H, 1).expand(H, W)
    grid_x = fx.view(1, W).expand(H, W)
    radius = torch.sqrt(grid_y * grid_y + grid_x * grid_x)
    r_max = torch.sqrt(
        fy.abs().max() ** 2 + fx.abs().max() ** 2
    ).clamp_min(1.0)
    r_norm = (radius / r_max).clamp(0.0, 1.0)
    band = torch.floor(r_norm * num_bands).long().clamp(0, num_bands - 1)
    counts = torch.bincount(band.reshape(-1), minlength=num_bands).to(torch.float32)
    return band, counts


def fda_reference_mask(
    H: int, W: int, beta: float, device: torch.device
) -> torch.Tensor:
    """经典低频 FDA 增强的矩形低频窗口掩码 [H, W]。

    按 |f| <= floor(beta*H/2) 构造，窗口在 (u,v) -> (-u,-v) 下严格对称，
    覆盖约 (beta*H) x (beta*W) 个频点。
    """
    fy = (torch.arange(H, device=device, dtype=torch.float32) - (H // 2)).abs()
    fx = (torch.arange(W, device=device, dtype=torch.float32) - (W // 2)).abs()
    hy = max(1, int(beta * H) // 2)
    hx = max(1, int(beta * W) // 2)
    mask_y = (fy <= hy).view(H, 1)
    mask_x = (fx <= hx).view(1, W)
    return (mask_y & mask_x).to(torch.float32)


# --------------------------------------------------------------------------- #
# 频带角色先验                                                                  #
# --------------------------------------------------------------------------- #

class BandRolePrior:
    """由 analysis/band_effects.py 产出的频带角色统计量。

    Attributes:
        D: 医院（域）主效应方差        —— 该频带的医院差异强度
        P: 疾病信息 + 个体异质性惩罚项 —— 该频带承载的诊断信息
        I: 疾病 x 医院交互效应方差     —— 强行干预的风险
        Q: 诊断安全干预指数 D / (P + lambda*I + eps)
        g0: 归一化到 (gate_min, gate_max) 的门控初始化
    """

    def __init__(
        self,
        D: torch.Tensor,
        P: torch.Tensor,
        I: torch.Tensor,
        lambda_coupling: float = 1.0,
        eps: float = 1e-6,
        gate_min: float = 0.02,
        gate_max: float = 0.98,
        source: str = "",
    ):
        self.D = D.float()
        self.P = P.float()
        self.I = I.float()
        self.lambda_coupling = float(lambda_coupling)
        self.eps = float(eps)
        self.gate_min = float(gate_min)
        self.gate_max = float(gate_max)
        self.source = source

        self.Q = self.D / (self.P + self.lambda_coupling * self.I + self.eps)
        self.g0 = self._normalize(self.Q)

    def _normalize(self, q: torch.Tensor) -> torch.Tensor:
        q = q.clamp_min(0.0)
        q_max = float(q.max())
        if q_max <= 0.0:
            # 统计量为零（退化）时退化为均匀门控，由调用方决定是否告警
            return torch.full_like(q, 0.5)
        scaled = q / q_max
        return self.gate_min + (self.gate_max - self.gate_min) * scaled

    @property
    def num_bands(self) -> int:
        return int(self.D.numel())

    def to_dict(self) -> Dict:
        return {
            "D": self.D.tolist(),
            "P": self.P.tolist(),
            "I": self.I.tolist(),
            "Q": self.Q.tolist(),
            "g0": self.g0.tolist(),
            "lambda_coupling": self.lambda_coupling,
            "gate_min": self.gate_min,
            "gate_max": self.gate_max,
            "source": self.source,
        }

    @classmethod
    def from_json(
        cls,
        path: str,
        lambda_coupling: Optional[float] = None,
        gate_min: float = 0.02,
        gate_max: float = 0.98,
    ) -> "BandRolePrior":
        """读取 band_effects.py 产出的 JSON。

        支持两种结构：
          1. 顶层含 "bands" 列表（band_effects.py 的标准输出）；
          2. 顶层直接含 D / P / I 列表。
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"频带先验文件不存在：{path}")
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if "bands" in payload:
            bands = sorted(payload["bands"], key=lambda b: b["band"])
            D = torch.tensor([b["D"] for b in bands], dtype=torch.float32)
            P = torch.tensor([b["P"] for b in bands], dtype=torch.float32)
            I = torch.tensor([b["I"] for b in bands], dtype=torch.float32)
        else:
            D = torch.tensor(payload["D"], dtype=torch.float32)
            P = torch.tensor(payload["P"], dtype=torch.float32)
            I = torch.tensor(payload["I"], dtype=torch.float32)

        lam = (
            lambda_coupling
            if lambda_coupling is not None
            else float(payload.get("lambda_coupling", 1.0))
        )
        return cls(
            D=D, P=P, I=I,
            lambda_coupling=lam,
            gate_min=gate_min,
            gate_max=gate_max,
            source=path,
        )

    @classmethod
    def low_frequency_fallback(
        cls, num_bands: int, beta: float = 0.25
    ) -> "BandRolePrior":
        """没有统计分析结果时的退化先验：沿用"低频=域风格"的旧假设。

        仅用于让代码在缺少 band_effects.py 输出时仍可运行；
        正式实验必须提供真实统计先验，否则论文中的条件耦合叙事没有依据。
        """
        centers = (torch.arange(num_bands, dtype=torch.float32) + 0.5) / num_bands
        D = (centers <= beta).float()
        P = (centers > beta).float()
        I = torch.zeros(num_bands)
        return cls(D=D, P=P, I=I, source="low_frequency_fallback")


# --------------------------------------------------------------------------- #
# 条件频带门控                                                                  #
# --------------------------------------------------------------------------- #

class ConditionalBandGate(nn.Module):
    """g_k = sigmoid(theta_k)，由诊断安全干预指数先验初始化。

    与旧版的区别：旧版把"高频抑制"写成固定径向衰减先验（低频=风格这一未验证假设）；
    新版把先验换成数据统计出来的 Q_k，并允许训练有限度调整，同时用
    L_role = ||g - g0||^2 与 L_smooth = sum (g_{k+1} - g_k)^2 约束。
    """

    def __init__(
        self,
        num_bands: int = 16,
        prior: Optional[BandRolePrior] = None,
        beta: float = 0.25,
        learnable: bool = True,
    ):
        super().__init__()
        if prior is None:
            prior = BandRolePrior.low_frequency_fallback(num_bands, beta=beta)
        if prior.num_bands != num_bands:
            raise ValueError(
                f"先验频带数 {prior.num_bands} 与 num_bands={num_bands} 不一致。"
            )

        g0 = prior.g0.clamp(1e-4, 1.0 - 1e-4)
        theta0 = torch.log(g0 / (1.0 - g0))

        # g0 为固定先验（buffer），theta 为可学习参数
        self.register_buffer("g0", g0)
        self.register_buffer("prior_D", prior.D)
        self.register_buffer("prior_P", prior.P)
        self.register_buffer("prior_I", prior.I)
        self.register_buffer("prior_Q", prior.Q)
        self.prior_source = prior.source

        if learnable:
            self.theta = nn.Parameter(theta0)
        else:
            self.register_buffer("theta", theta0)

    @property
    def num_bands(self) -> int:
        return int(self.g0.numel())

    def gate(self) -> torch.Tensor:
        """当前门控 g_k in (0, 1)，对 theta 可微。"""
        return torch.sigmoid(self.theta)

    @torch.no_grad()
    def gate_detached(self) -> torch.Tensor:
        return torch.sigmoid(self.theta.detach())

    def role_loss(self, lambda_smooth: float = 0.1) -> torch.Tensor:
        """L_role = ||g - g0||^2 + lambda_s * sum_k [(Δg_k) - (Δg0_k)]^2

        修复 P1：平滑项改为约束"相对统计先验的频带变化"，而不是直接压平 g 本身。
        旧式 sum(Δg_k)^2 与 ||g-g0||^2 冲突（先验 g0 本身有跳变），
        会把学到的门控往均匀方向拉，削弱统计先验；初始化时 g=g0 新式平滑项为 0。
        """
        deviation, smooth = self.role_loss_components()
        return deviation + lambda_smooth * smooth

    def role_loss_components(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (偏离先验项, 相对先验的频带平滑项)，便于日志中分别观察。"""
        g = self.gate()
        deviation = ((g - self.g0) ** 2).sum()
        if g.numel() > 1:
            dg = g[1:] - g[:-1]
            dg0 = self.g0[1:] - self.g0[:-1]
            smooth = ((dg - dg0) ** 2).sum()
        else:
            smooth = g.new_zeros(())
        return deviation, smooth

    def profile(self) -> Dict[str, torch.Tensor]:
        """可解释性 profile：训练后门控与统计先验的对照，供 5.3 实验使用。"""
        g = self.gate_detached()
        return {
            "band": torch.arange(self.num_bands, device=g.device),
            "g": g,
            "g0": self.g0.detach().clone(),
            "D": self.prior_D.detach().clone(),
            "P": self.prior_P.detach().clone(),
            "I": self.prior_I.detach().clone(),
            "Q": self.prior_Q.detach().clone(),
        }


# --------------------------------------------------------------------------- #
# 条件频谱干预                                                                  #
# --------------------------------------------------------------------------- #

class ConditionalSpectralIntervention(nn.Module):
    """诊断保持型条件频谱干预模块。

    训练期：输入 ImageNet 标准化的图像 x，输出相位严格不变、仅在"诊断安全频带"
    上发生幅值迁移的增强图 x_aug，并返回 aux 字典供损失与日志使用。
    推理期不调用本模块（与旧版一致，推理只需原图）。

    Args:
        num_bands           : 径向频带数量，默认 16
        prior               : BandRolePrior（含 lambda_coupling）；为 None 时退化为低频先验
        gate_min / gate_max : 归一化后门控的取值范围
        learnable_gate      : 门控 theta 是否参与训练
        pairing             : 'same_class'（同类别跨医院，论文主设置）
                              | 'any_class'（任意跨医院，旧版行为）
        negative_control_ratio: 以该概率故意选择"跨类别跨医院"配对（负对照）
        allow_cross_class_fallback: 同类别跨医院候选为空时是否允许退到跨类别
        rho_max             : 患者级干预强度上限
        energy_budget_mode  : 'fda_reference'（默认，以经典低频 FDA 能量为参照）
                              | 'absolute'（使用 energy_budget 绝对值）
                              | 'none'（不做预算约束，rho 直接取 rho_max）
        energy_budget_ratio : E_max = ratio * E_ref(FDA)
        energy_budget       : energy_budget_mode='absolute' 时的绝对上限
        reference_beta      : FDA 参照窗口比例，默认 0.25
        rho_sampling        : 'max'（取预算允许的最大 rho，改进方案 4.3）
                              | 'uniform'（在 [0, rho_max] 上均匀采样后再截断到预算）
        pre_normalize       : 是否先反归一化回原始强度空间再干预（改进方案 2.6）
        intensity_mode      : 'gray'（超声灰度统一，单通道 FFT）
                              | 'rgb'（逐通道干预）
        log_eps             : 对数幅值空间的稳定项 eps
        bisect_steps        : 二分求解 rho 的迭代次数
    """

    def __init__(
        self,
        num_bands: int = 16,
        prior: Optional[BandRolePrior] = None,
        gate_min: float = 0.02,
        gate_max: float = 0.98,
        learnable_gate: bool = True,
        pairing: str = "same_class",
        negative_control_ratio: float = 0.0,
        allow_cross_class_fallback: bool = False,
        rho_max: float = 1.0,
        energy_budget_mode: str = "fda_reference",
        energy_budget_ratio: float = 1.0,
        energy_budget: Optional[float] = None,
        reference_beta: float = 0.25,
        rho_sampling: str = "max",
        pre_normalize: bool = True,
        intensity_mode: str = "gray",
        log_eps: float = 1e-6,
        bisect_steps: int = 12,
        imagenet_mean: Tuple[float, ...] = IMAGENET_MEAN,
        imagenet_std: Tuple[float, ...] = IMAGENET_STD,
    ):
        super().__init__()
        if pairing not in ("same_class", "any_class"):
            raise ValueError(f"pairing 必须是 'same_class' 或 'any_class'，得到: {pairing}")
        if energy_budget_mode not in ("fda_reference", "absolute", "none"):
            raise ValueError(
                "energy_budget_mode 必须是 'fda_reference' / 'absolute' / 'none'，"
                f"得到: {energy_budget_mode}"
            )
        if energy_budget_mode == "absolute" and energy_budget is None:
            raise ValueError("energy_budget_mode='absolute' 时必须给出 energy_budget。")
        if rho_sampling not in ("max", "uniform"):
            raise ValueError(f"rho_sampling 必须是 'max' 或 'uniform'，得到: {rho_sampling}")
        if intensity_mode not in ("gray", "rgb"):
            raise ValueError(f"intensity_mode 必须是 'gray' 或 'rgb'，得到: {intensity_mode}")
        if not (0.0 <= negative_control_ratio <= 1.0):
            raise ValueError("negative_control_ratio 应在 [0, 1] 内。")
        if not (0.0 < rho_max <= 1.0):
            raise ValueError("rho_max 应在 (0, 1] 内。")

        self.num_bands = int(num_bands)
        self.pairing = pairing
        self.negative_control_ratio = float(negative_control_ratio)
        self.allow_cross_class_fallback = bool(allow_cross_class_fallback)
        self.rho_max = float(rho_max)
        self.energy_budget_mode = energy_budget_mode
        self.energy_budget_ratio = float(energy_budget_ratio)
        self.energy_budget = None if energy_budget is None else float(energy_budget)
        self.reference_beta = float(reference_beta)
        self.rho_sampling = rho_sampling
        self.pre_normalize = bool(pre_normalize)
        self.intensity_mode = intensity_mode
        self.log_eps = float(log_eps)
        self.bisect_steps = int(bisect_steps)

        self.gate = ConditionalBandGate(
            num_bands=num_bands,
            prior=prior,
            learnable=learnable_gate,
        )

        # 归一化参数存为 buffer，随 state_dict 保存，避免与 dataloader 配置漂移
        self.register_buffer("norm_mean", torch.tensor(imagenet_mean).view(1, -1, 1, 1))
        self.register_buffer("norm_std", torch.tensor(imagenet_std).view(1, -1, 1, 1))

        self._band_cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._mask_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}

    # ------------------------------------------------------------------ #
    # 缓存的频带索引与参照窗口                                            #
    # ------------------------------------------------------------------ #

    def _bands(self, H: int, W: int, device: torch.device):
        key = (H, W, str(device))
        cached = self._band_cache.get(key)
        if cached is None:
            cached = radial_band_index(H, W, self.num_bands, device)
            self._band_cache[key] = cached
        return cached

    def _reference_mask(self, H: int, W: int, device: torch.device):
        key = (H, W, str(device))
        cached = self._mask_cache.get(key)
        if cached is None:
            cached = fda_reference_mask(H, W, self.reference_beta, device)
            self._mask_cache[key] = cached
        return cached

    # ------------------------------------------------------------------ #
    # 配对：同类别、跨医院                                                 #
    # ------------------------------------------------------------------ #

    @staticmethod
    def sample_partner_indices(
        batch_size: int,
        class_labels: Optional[torch.Tensor],
        domain_labels: Optional[torch.Tensor],
        device: torch.device,
        pairing: str = "same_class",
        negative_control_ratio: float = 0.0,
        allow_cross_class_fallback: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        """为每个样本采样配对索引（修复 P0：严格同类别跨中心，无合法配对则跳过）。

        严格口径（默认 allow_cross_class_fallback=False）：
          - 主设置 same_class：只在 [同类别 & 跨中心] 候选中选；
          - 负对照：以 negative_control_ratio 概率故意选 [跨类别 & 跨中心]；
          - 找不到合法候选：valid=False，partner 指向自身（delta=0，该样本不干预），
            不再静默回退到跨类别或同中心样本。

        Returns:
            partner_idx : [B] 配对样本索引（valid=False 时为自身）
            same_class  : [B] bool，配对是否满足 y_i = y_j
            valid       : [B] bool，是否为严格合法配对（负对照也为 True）
            stats       : dict，各类配对率，供日志监控
        """
        zeros = torch.zeros(batch_size, dtype=torch.bool, device=device)
        if batch_size <= 1:
            return (
                torch.arange(batch_size, device=device), zeros.clone(), zeros.clone(),
                {"valid_ratio": 0.0, "cross_center_ratio": 0.0,
                 "same_class_cross_center_ratio": 0.0, "cross_class_ratio": 0.0,
                 "same_center_ratio": 0.0},
            )

        y = None if class_labels is None else class_labels.detach().view(-1)
        c = None if domain_labels is None else domain_labels.detach().view(-1)
        if y is not None and y.numel() != batch_size:
            y = None
        if c is not None and c.numel() != batch_size:
            c = None

        partner = torch.arange(batch_size, device=device)  # 默认指向自身 = 不干预
        same_class = torch.ones(batch_size, dtype=torch.bool, device=device)
        valid = torch.zeros(batch_size, dtype=torch.bool, device=device)
        arange = torch.arange(batch_size, device=device)

        n_valid = n_cross_center = n_scc = n_cross_class = n_same_center = 0

        for i in range(batch_size):
            not_self = arange != i
            # 无中心标签时无法保证跨中心，严格模式下视为非法
            cross_center = (not_self & (c != c[i])) if c is not None else zeros.clone()

            use_negative = (
                negative_control_ratio > 0.0
                and y is not None
                and float(torch.rand(1, device=device).item()) < negative_control_ratio
            )

            pool = None
            kind = "invalid"
            if use_negative:
                cand = cross_center & (y != y[i])
                if cand.any():
                    pool, kind = cand, "cross_class"
            elif pairing == "same_class" and y is not None:
                cand = cross_center & (y == y[i])
                if cand.any():
                    pool, kind = cand, "same_class_cross_center"
                elif allow_cross_class_fallback:
                    # 显式开启的旧行为：退到跨类别跨中心
                    cand2 = cross_center
                    if cand2.any():
                        pool, kind = cand2, "cross_class_fallback"
                    else:
                        cand3 = not_self & (y == y[i])
                        if cand3.any():
                            pool, kind = cand3, "same_center_fallback"
            else:
                # any_class：只要跨中心
                if cross_center.any():
                    pool, kind = cross_center, "cross_center"

            if pool is None:
                # 严格模式：无合法配对，保持 partner=i（delta=0，不干预）
                if y is not None:
                    same_class[i] = True  # 自身，标记同类别但不计为有效
                continue

            idx = torch.nonzero(pool, as_tuple=False).view(-1)
            pick = idx[torch.randint(0, idx.numel(), (1,), device=device)]
            partner[i] = pick
            valid[i] = True
            if y is not None:
                same_class[i] = bool((y[pick] == y[i]).item())
            if c is not None:
                n_cross_center += int((c[pick] != c[i]).item())
                n_same_center += int((c[pick] == c[i]).item())
            n_valid += 1
            if kind == "same_class_cross_center":
                n_scc += 1
            elif kind in ("cross_class", "cross_class_fallback"):
                n_cross_class += 1

        denom = float(batch_size)
        stats = {
            "valid_ratio": n_valid / denom,
            "cross_center_ratio": n_cross_center / denom,
            "same_class_cross_center_ratio": n_scc / denom,
            "cross_class_ratio": n_cross_class / denom,
            "same_center_ratio": n_same_center / denom,
        }
        return partner, same_class, valid, stats

    # ------------------------------------------------------------------ #
    # 扰动能量与 rho 求解                                                  #
    # ------------------------------------------------------------------ #

    def _amplitude(self, log_amp: torch.Tensor) -> torch.Tensor:
        return (torch.exp(log_amp) - self.log_eps).clamp_min(0.0)

    def perturbation_energy(
        self,
        log_amp: torch.Tensor,
        delta: torch.Tensor,
        gate_map: torch.Tensor,
        rho: torch.Tensor,
        amplitude: torch.Tensor,
    ) -> torch.Tensor:
        """E_i(rho) = sum |A_tilde(rho) - A|^2，返回 [B]。

        正交归一化 FFT 下由 Parseval 定理，该量等于空间域扰动能量 ||X_tilde - X||^2。
        """
        amp_tilde = self._amplitude(log_amp + rho * gate_map * delta)
        return ((amp_tilde - amplitude) ** 2).flatten(1).sum(dim=1)

    @torch.no_grad()
    def _solve_rho(
        self,
        log_amp: torch.Tensor,
        delta: torch.Tensor,
        gate_map: torch.Tensor,
        amplitude: torch.Tensor,
        budget: torch.Tensor,
    ) -> torch.Tensor:
        """二分求 rho_i = max{ rho in [0, rho_max] : E_i(rho) <= E_max }。

        对数幅值插值下 |A_tilde(rho) - A| 关于 rho 单调不减，因此二分有效。
        rho 不参与梯度：它是预算投影的结果，不是被学习的参数。
        """
        B = log_amp.shape[0]
        lo = torch.zeros(B, device=log_amp.device, dtype=log_amp.dtype)
        hi = torch.full((B,), self.rho_max, device=log_amp.device, dtype=log_amp.dtype)

        def _energy(rho_vec: torch.Tensor) -> torch.Tensor:
            return self.perturbation_energy(
                log_amp, delta, gate_map, rho_vec.view(B, 1, 1, 1), amplitude
            )

        for _ in range(self.bisect_steps):
            mid = 0.5 * (lo + hi)
            feasible = _energy(mid) <= budget
            lo = torch.where(feasible, mid, lo)
            hi = torch.where(feasible, hi, mid)

        rho = lo
        if self.rho_sampling == "uniform":
            scale = torch.rand(B, device=rho.device, dtype=rho.dtype)
            rho = rho * scale
        return rho.view(B, 1, 1, 1)

    # ------------------------------------------------------------------ #
    # 前向                                                                #
    # ------------------------------------------------------------------ #

    def forward(
        self,
        x: torch.Tensor,
        class_labels: Optional[torch.Tensor] = None,
        domain_labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Args:
            x             : [B, C, H, W]，ImageNet 标准化后的图像
            class_labels  : [B]，疾病标签（same_class 配对必需）
            domain_labels : [B]，医院标签（跨中心配对必需）

        Returns:
            x_aug : [B, C, H, W]，与 x 同分布的增强图
            aux   : dict，含 rho / energy / budget / same_class / partner_idx / gate
        """
        orig_dtype = x.dtype
        x32 = x.float()
        B, C, H, W = x32.shape

        # ---- 0. 回到原始强度空间（改进方案 2.6）----
        if self.pre_normalize:
            x_raw = x32 * self.norm_std + self.norm_mean
        else:
            x_raw = x32

        if self.intensity_mode == "gray":
            # 超声以灰度为主：三通道相同，取均值即精确还原灰度强度
            x_work = x_raw.mean(dim=1, keepdim=True)
        else:
            x_work = x_raw

        # ---- 1. FFT（正交归一化，Parseval 可用）----
        fft = torch.fft.fft2(x_work, norm="ortho")
        fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))
        amplitude = torch.abs(fft_shifted)
        phase = torch.angle(fft_shifted)
        log_amp = torch.log(amplitude + self.log_eps)

        # ---- 2. 配对（严格同类别跨中心；无合法配对则跳过干预）----
        partner_idx, same_class, valid_pair, pair_stats = self.sample_partner_indices(
            B, class_labels, domain_labels, x.device,
            pairing=self.pairing,
            negative_control_ratio=self.negative_control_ratio,
            allow_cross_class_fallback=self.allow_cross_class_fallback,
        )
        delta = log_amp[partner_idx] - log_amp
        # 无合法配对的样本：delta 置零 => 该样本不做任何幅值干预
        if not bool(valid_pair.all()):
            delta = delta * valid_pair.view(B, 1, 1, 1).to(delta.dtype)

        # ---- 3. 条件频带门控 ----
        band_idx, counts = self._bands(H, W, x.device)
        g = self.gate.gate()
        gate_map = g[band_idx].view(1, 1, H, W)

        # ---- 4. 真实频谱扰动预算 -> rho ----
        if self.energy_budget_mode == "none":
            if self.rho_sampling == "uniform":
                rho = (
                    torch.rand(B, 1, 1, 1, device=x.device) * self.rho_max
                )
            else:
                rho = torch.full((B, 1, 1, 1), self.rho_max, device=x.device)
            budget = torch.full((B,), float("inf"), device=x.device)
        else:
            if self.energy_budget_mode == "fda_reference":
                mask = self._reference_mask(H, W, x.device).view(1, 1, H, W)
                ref_amp = amplitude + mask * (amplitude[partner_idx] - amplitude)
                e_ref = ((ref_amp - amplitude) ** 2).flatten(1).sum(dim=1)
                budget = self.energy_budget_ratio * e_ref.clamp_min(1e-12)
            else:
                budget = torch.full(
                    (B,), self.energy_budget, device=x.device, dtype=amplitude.dtype
                )
            rho = self._solve_rho(log_amp, delta, gate_map, amplitude, budget)

        # ---- 5. 对数幅值空间插值 + 保留相位反变换 ----
        amp_tilde = self._amplitude(log_amp + rho * gate_map * delta)
        energy = ((amp_tilde - amplitude) ** 2).flatten(1).sum(dim=1)

        fft_mixed = torch.polar(amp_tilde, phase)
        x_work_aug = torch.fft.ifft2(
            torch.fft.ifftshift(fft_mixed, dim=(-2, -1)), norm="ortho"
        ).real

        # ---- 6. 回到网络输入空间 ----
        if self.intensity_mode == "gray":
            x_raw_aug = x_work_aug.expand(-1, C, -1, -1)
        else:
            x_raw_aug = x_work_aug
        if self.pre_normalize:
            x_aug = (x_raw_aug - self.norm_mean) / self.norm_std
        else:
            x_aug = x_raw_aug

        aux = {
            "rho": rho.detach().view(B),
            "energy": energy.detach(),
            "budget": budget.detach(),
            "same_class": same_class,
            "valid_pair": valid_pair,
            "partner_idx": partner_idx,
            "gate": g.detach(),
            "band_counts": counts,
            "pair_stats": pair_stats,
        }
        return x_aug.to(orig_dtype), aux

    # ------------------------------------------------------------------ #
    # 角色约束损失与可解释性                                              #
    # ------------------------------------------------------------------ #

    def role_loss(self, lambda_smooth: float = 0.1) -> torch.Tensor:
        """L_role：把训练中的门控拴在诊断安全先验上。"""
        return self.gate.role_loss(lambda_smooth=lambda_smooth)

    @torch.no_grad()
    def band_profile(self) -> Dict[str, torch.Tensor]:
        return self.gate.profile()

    def extra_repr(self) -> str:
        return (
            f"num_bands={self.num_bands}, pairing={self.pairing}, "
            f"budget={self.energy_budget_mode}, ratio={self.energy_budget_ratio}, "
            f"pre_norm={self.pre_normalize}, intensity={self.intensity_mode}"
        )


# --------------------------------------------------------------------------- #
# 便捷构造                                                                      #
# --------------------------------------------------------------------------- #

def build_dcs(
    prior_json: Optional[str] = None,
    **kwargs,
) -> ConditionalSpectralIntervention:
    """构造 DCSI；给定 prior_json 时加载真实统计先验，否则退化为低频先验。"""
    if prior_json:
        prior = BandRolePrior.from_json(
            prior_json,
            lambda_coupling=kwargs.get("lambda_coupling"),
            gate_min=kwargs.get("gate_min", 0.02),
            gate_max=kwargs.get("gate_max", 0.98),
        )
    else:
        prior = BandRolePrior.low_frequency_fallback(
            kwargs.get("num_bands", 16), beta=kwargs.get("reference_beta", 0.25)
        )
    kwargs.pop("lambda_coupling", None)
    kwargs.pop("gate_min", None)
    kwargs.pop("gate_max", None)
    return ConditionalSpectralIntervention(prior=prior, **kwargs)
