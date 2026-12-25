"""
频域增强与分解模块（方案 2b：自适应频带幅值混合）

在保持所有对外接口不变的前提下，将原先固定的低矩形窗口（beta=0.25）
升级为**可学习的径向频带门控 (learnable radial band gate)**：

  1. 频谱按到中心的归一化半径分成 num_bands 条同心频带；每条频带有一个
     可学习权重 g_k ∈ (0, 1)，由梯度自行判断该频段是"域风格"还是"语义细节"。
  2. 门控按**频点数加权**归一化，并乘以与原版矩形窗口面积一致的预算
     beta^2，保证频谱上的**总扰动能量守恒**：模型只能改变"混合发生在哪些频段"，
     不能通过把门控摊到面积更大的高频带而放大总扰动量。
  3. 叠加固定的径向衰减先验，显式抑制高频带，避免把别的中心图像的
     高频幅值（纹理/边缘/病灶细节）注入语义结构。
  4. 初始化仍以 beta 为先验：r<=beta 的频带初始化为高权重，其余为低权重，
     因此训练起步行为与原固定窗口基本一致，alpha 仍为混合强度上限。
  5. 相位谱全程严格不变，FFT/IFFT 全程 float32，不做 [0,1] 压缩，
     直接保持 ImageNet 标准化分布。

------------------------------------------------------------------------------
修复说明（相对上一版，对应 diagnose_deyang_auc.py 的诊断结论）
------------------------------------------------------------------------------
旧版 forward 用 `gate = probs / probs.mean()`，即只在**16 条频带**上做算术均值
归一化；但混合是按**频点**施加的，而同心圆环各带的频点数严重不均
（224x224 时 band 0 仅 308 点、band 11 有 5748 点，高频 12 条带共 45312 点、
低频 4 条带仅 4864 点）。因此旧注释所称的"总混合预算守恒"并不成立：
实测总扰动能量是原版固定窗口的 3.0 倍，其中 81.5% 泄漏到原版窗口之外的高频区，
而低频域风格混合反而被削弱 13.5%，导致留出中心德阳的 AUC 从 0.9042 掉到 0.5757。

本版修正：
  * 预算     : `_budget = 0.25`（频带比例） -> `_pixel_budget = beta**2`（频谱像素比例，
               与原版矩形窗口 (beta*H)x(beta*W) 完全一致）。
  * 归一化   : `gate = p / mean(p)` -> `gate = p / sum_k(n_k/N * p_k)`，
               其中 n_k 为 band k 的实际频点数（由 H,W 现算并缓存）。
               于是 `sum_k n_k * gate_k == N` 恒成立，
               `sum_pixels strength == lam * beta**2 * N`（无 clamp 时严格守恒），
               即与原版 `lam * 矩形窗口面积` 一致。
  * 高频抑制: `p_k = sigmoid(band_logits_k) * prior_k`，
               prior_k = 1 (r<=beta) 或 exp(-(r-beta)/decay_tau)，
               为固定先验而非可学习参数，且是普通属性不是 buffer，
               因此不改变 state_dict 结构、不破坏旧 checkpoint 的 strict 加载。
  * 可解释性: 新增 `band_gate_profile()`，直接返回每条频带的
               logit / prob / gate / 频点数 / 平均混合强度，供分析脚本调用。

兼容性：
  - 构造签名 (beta=0.25, alpha=0.8) 与 forward(x, domain_labels) 完全不变，
    dann.py / train.py / test.py / ablation_train.py / config.py / losses.py 均无需改动。
  - `band_logits` 参数名与 shape 不变，旧 checkpoint 可 strict=True 加载；
    旧 checkpoint 缺少 band_logits 时仍由 _load_from_state_dict 自动容忍并保留初始化门控。
    注意：已训练出的旧 logits 在新公式下数值含义不同，修复后应从头训练，不要 --resume。
  - FrequencyDecomposer 保留原类名与行为。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class AmplitudeMixup(nn.Module):
    """
    跨中心自适应频带幅值混合模块（Amplitude Perturbation / Mixup）。

    训练期输入 ImageNet 标准化图像 x [B, C, H, W]，输出语义不变、风格扰动的
    增强图像 x_aug [B, C, H, W]，与原图保持相同的数值分布。

    Args:
        beta      : 频带门控的初始化先验半径，默认 0.25（r<=beta 的低频带初始化为高权重）
        alpha     : 混合系数上限，lam ~ Uniform(0, alpha)，默认 0.8
        num_bands : 径向频带数量，默认 16
        init_logit: 初始化 logit 幅值，默认 3.0（sigmoid(3)≈0.95 / sigmoid(-3)≈0.05）
        decay_tau : 高频径向衰减的温度，默认 0.03（越小抑制越强）；<=0 表示关闭抑制，
                    仅保留"频点加权守恒"，可用于对照消融。
                    0.03 时即便加载旧 checkpoint 的最坏情况 logits，
                    高频带能量占比也只有约 4%，低频带占约 96%
    """

    def __init__(
        self,
        beta: float = 0.25,
        alpha: float = 0.8,
        num_bands: int = 16,
        init_logit: float = 3.0,
        decay_tau: float = 0.03,
    ):
        super().__init__()
        if not (0.0 < beta <= 1.0):
            raise ValueError(f"beta 应在 (0, 1] 内，得到: {beta}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha 应在 [0, 1] 内，得到: {alpha}")
        if num_bands < 2:
            raise ValueError(f"num_bands 应 >= 2，得到: {num_bands}")

        self.beta = beta
        self.alpha = alpha
        self.num_bands = int(num_bands)
        self.init_logit = float(init_logit)
        self.decay_tau = float(decay_tau)

        # 每条径向频带一个可学习 logit；band_weights = sigmoid(band_logits)
        band_centers = (torch.arange(self.num_bands, dtype=torch.float32) + 0.5) / self.num_bands
        init = torch.where(
            band_centers <= beta,
            torch.full_like(band_centers, init_logit),
            torch.full_like(band_centers, -init_logit),
        )
        self.band_logits = nn.Parameter(init)

        # 固定混合预算 = 参考低频窗口占频谱的"像素比例"。
        # 原版矩形窗口为 (beta*H) x (beta*W)，占 H*W 的 beta^2 = 0.0625。
        self._pixel_budget = float(beta) ** 2

        # 固定径向衰减先验：低频带不做抑制，高频带按 exp(-(r-beta)/tau) 衰减。
        # 刻意存为普通属性而非 register_buffer，避免进入 state_dict 破坏 checkpoint 兼容。
        if self.decay_tau > 0:
            prior = torch.where(
                band_centers <= beta,
                torch.ones_like(band_centers),
                torch.exp(-(band_centers - beta) / self.decay_tau),
            )
        else:
            prior = torch.ones_like(band_centers)
        self._band_prior = prior
        self._band_centers = band_centers

        # 频带索引表 + 频点计数缓存（非参数、非 buffer，不进入 state_dict）
        self._band_index_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def band_weights(self) -> torch.Tensor:
        """当前各频带的**有效**学习权重 sigmoid(band_logits)*prior（已 detach）。"""
        prior = self._band_prior.to(device=self.band_logits.device,
                                    dtype=self.band_logits.dtype)
        return (torch.sigmoid(self.band_logits) * prior).detach()

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        extra_state,
    ):
        """兼容旧 checkpoint：缺少 band_logits 时保留初始化门控，不视为缺失键。"""
        key = prefix + "band_logits"
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            extra_state,
        )
        # super() 之后 missing_keys 才被填充，此时再剔除旧 checkpoint 的缺失门控键
        if key not in state_dict and key in missing_keys:
            missing_keys.remove(key)

    def _band_index_and_counts(
        self, H: int, W: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (band_idx [H,W], counts [K])；counts[k] = band k 的实际频点数。"""
        key = (H, W, str(device))
        cached = self._band_index_cache.get(key)
        if cached is not None:
            return cached

        yy = torch.arange(H, device=device, dtype=torch.float32) - (H - 1) / 2.0
        xx = torch.arange(W, device=device, dtype=torch.float32) - (W - 1) / 2.0
        grid_y = yy.view(H, 1).expand(H, W)
        grid_x = xx.view(1, W).expand(H, W)
        radius = torch.sqrt(grid_y * grid_y + grid_x * grid_x)
        r_max = ((H - 1) / 2.0) ** 2 + ((W - 1) / 2.0) ** 2
        r_norm = (radius / (r_max ** 0.5)).clamp(0.0, 1.0)
        band = torch.floor(r_norm * self.num_bands).long().clamp(0, self.num_bands - 1)
        counts = torch.bincount(
            band.reshape(-1), minlength=self.num_bands
        ).to(torch.float32)

        self._band_index_cache[key] = (band, counts)
        return band, counts

    def _radial_band_index(
        self, H: int, W: int, device: torch.device
    ) -> torch.Tensor:
        """返回 [H, W] 的频带索引：0=最低频（中心），num_bands-1=最高频（角落）。"""
        return self._band_index_and_counts(H, W, device)[0]

    def _compute_gate(
        self, counts: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """按频点数加权归一化，返回 (effective_probs [K], gate [K])。

        令 p_k = sigmoid(logit_k) * prior_k, w_k = n_k / sum(n),
            gate_k = p_k / sum_k(w_k * p_k)。
        于是 sum_k(n_k * gate_k) == sum_k(n_k) == N 恒成立，
        配合 strength = lam * beta^2 * gate 后频谱总扰动能量与原版矩形窗口一致。
        """
        prior = self._band_prior.to(device=counts.device, dtype=dtype)
        p = torch.sigmoid(self.band_logits.to(dtype=dtype)) * prior
        weighted_mean = (p * counts).sum() / counts.sum().clamp_min(1.0)
        gate = p / weighted_mean.clamp_min(1e-6)
        return p, gate

    @torch.no_grad()
    def band_gate_profile(self, H: int = 224, W: int = 224) -> dict:
        """返回可解释性 profile，供 analyze_band_selection.py 等脚本直接读取。"""
        device = self.band_logits.device
        band_idx, counts = self._band_index_and_counts(H, W, device)
        p, gate = self._compute_gate(counts, torch.float32)
        strength = (self._pixel_budget * gate).clamp(0.0, 1.0)   # lam=1 时的峰值强度
        return {
            "band": torch.arange(self.num_bands, device=device),
            "radius_center": self._band_centers.to(device),
            "prior": self._band_prior.to(device),
            "logits": self.band_logits.detach().clone(),
            "effective_probs": p,
            "gate": gate,
            "counts": counts,
            "band_idx": band_idx,
            "peak_strength": strength,          # [K]，lam=1
            "pixel_budget": self._pixel_budget,
            "alpha": self.alpha,
        }

    @staticmethod
    def _sample_partner_indices(
        batch_size: int,
        domain_labels: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        """
        为 batch 内每个样本采样配对索引：
        优先选择不同中心（domain_labels 不同）的样本；若同批仅含单中心，则随机异样本配对。
        """
        if batch_size <= 1:
            return torch.arange(batch_size, device=device)

        if domain_labels is not None:
            dom = domain_labels.detach().view(-1)
            if dom.numel() == batch_size and torch.unique(dom).numel() > 1:
                partner_indices = torch.empty(batch_size, dtype=torch.long, device=device)
                for i in range(batch_size):
                    diff_idx = torch.nonzero(dom != dom[i], as_tuple=False).view(-1)
                    if diff_idx.numel() > 0:
                        pick = torch.randint(0, diff_idx.numel(), (1,), device=device)
                        partner_indices[i] = diff_idx[pick]
                    else:
                        partner_indices[i] = (i + 1) % batch_size
                return partner_indices

        # 回退：随机错位配对，避免样本与自身混合
        offsets = torch.randint(1, batch_size, (batch_size,), device=device)
        return (torch.arange(batch_size, device=device) + offsets) % batch_size

    def forward(
        self,
        x: torch.Tensor,
        domain_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x             : [B, C, H, W]，已经过标准化的图像
            domain_labels : [B]，可选，每个样本所属中心索引
        Returns:
            x_aug         : [B, C, H, W]，相位不变、自适应频带幅值混合后的图像
        """
        orig_dtype = x.dtype
        x_fp32 = x.float()
        B, C, H, W = x_fp32.shape

        # 1. 2D FFT 并将低频移至中心
        fft = torch.fft.fft2(x_fp32, norm="ortho")
        fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))
        amplitude = torch.abs(fft_shifted)
        phase = torch.angle(fft_shifted)

        # 2. 采样配对样本（优先跨中心）
        partner_idx = self._sample_partner_indices(B, domain_labels, x.device)
        amp_partner = amplitude[partner_idx]

        # 3. 自适应频带门控：按频点数加权归一化，保证频谱总扰动能量守恒
        band_idx, counts = self._band_index_and_counts(H, W, x.device)
        _, gate = self._compute_gate(counts, amplitude.dtype)
        gate_map = gate[band_idx].view(1, 1, H, W).to(amplitude.dtype)

        lam = torch.empty((B, 1, 1, 1), device=x.device, dtype=torch.float32).uniform_(
            0.0, self.alpha
        )
        strength = (lam * self._pixel_budget * gate_map).clamp(0.0, 1.0)  # [B, 1, H, W]

        amp_mixed = (1.0 - strength) * amplitude + strength * amp_partner

        # 4. 保留原始相位 + 混合幅值，反变换回空间域（保持原归一化尺度）
        fft_mixed = torch.polar(amp_mixed, phase)
        x_aug = torch.fft.ifft2(
            torch.fft.ifftshift(fft_mixed, dim=(-2, -1)),
            norm="ortho",
        ).real

        return x_aug.to(orig_dtype)


class FrequencyDecomposer(nn.Module):
    """
    保留原有类名以兼容旧导入路径；内部委托给 AmplitudeMixup。
    """

    def __init__(self, beta: float = 0.25, alpha: float = 0.8):
        super().__init__()
        self.mixup = AmplitudeMixup(beta=beta, alpha=alpha)

    def forward(
        self,
        x: torch.Tensor,
        domain_labels: Optional[torch.Tensor] = None,
    ):
        x_aug = self.mixup(x, domain_labels=domain_labels)
        return x_aug, x
