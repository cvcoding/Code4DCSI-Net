"""
低秩设备子空间隔离与正交补投影模块（取法 3：样本 × 特征 孪生差分低秩分解）

核心思想：
  1. 对同一张图像 x_i 及其诊断保持频谱干预图 x_tilde_i，在共享表征空间计算
     孪生反事实差分 d_i = f_aug - f_orig。由于两视图共享同一解剖与标签，
     加性诊断方向在差分中严格抵消，d_i 纯粹反映设备/扫描仪信道扰动。
  2. 在小 batch（如 B=16）下，使用指数滑动平均（EMA）跨批次累积差分二阶矩
     C_Delta = E[d d^T] ∈ R^{D×D}（对 d 做 detach，防止编码器作弊）。
  3. 周期性对对称矩阵 C_Delta 做特征分解，取前 k 个最大特征值对应的正交基
     U ∈ R^{D×k} 作为低秩设备子空间 S，构造正交补投影算子 Π_⊥ = I - U U^T。
  4. 前向投影 f_⊥ = f - (f U) U^T（O(BDk) 复杂度），分类头仅接收 f_⊥；
     一致性损失仅惩罚 ||Π_⊥ d||，允许编码器将设备信息隔离存放在 S 内，
     消除与交叉熵损失的梯度冲突。
  5. 推理阶段可将 Π_⊥ 直接折叠进最后一层线性分类权重 W' = W Π_⊥，实现零额外开销。
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class LowRankSubspaceProjector(nn.Module):
    """在线低秩设备子空间估计与正交补投影器。"""

    def __init__(
        self,
        feature_dim: int = 512,
        rank_k: int = 8,
        ema_decay: float = 0.99,
        update_every: int = 20,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not (1 <= rank_k < feature_dim):
            raise ValueError(
                f"rank_k 必须满足 1 <= rank_k < feature_dim，得到 rank_k={rank_k}, feature_dim={feature_dim}"
            )
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"ema_decay 必须在 [0, 1) 内，得到 {ema_decay}")

        self.feature_dim = int(feature_dim)
        self.rank_k = int(rank_k)
        self.ema_decay = float(ema_decay)
        self.update_every = max(int(update_every), 1)
        self.eps = float(eps)

        # 全部作为无梯度 buffer 保存，自动随模型 checkpoint 持久化
        self.register_buffer("cov_ema", torch.zeros(feature_dim, feature_dim))
        self.register_buffer("basis_u", torch.zeros(feature_dim, rank_k))
        self.register_buffer("eigvals", torch.zeros(feature_dim))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("active", torch.zeros((), dtype=torch.bool))
        self.register_buffer("basis_ready", torch.zeros((), dtype=torch.bool))

    @property
    def is_active(self) -> bool:
        return bool(self.active.item()) and bool(self.basis_ready.item())

    def set_active(self, active: bool, refresh: bool = True) -> None:
        """由训练循环在热身期结束后激活正交补投影。"""
        self.active.fill_(bool(active))
        if active and refresh and int(self.num_updates.item()) > 0:
            self.refresh_basis()

    @torch.no_grad()
    def update_subspace(
        self,
        diff: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """
        使用当前批次的孪生差分 d = f_aug - f_orig 更新 EMA 协方差矩阵。

        Args:
            diff       : [B, D] 孪生差分特征
            valid_mask : [B] 可选布尔掩码（例如仅纳入同类别跨中心有效配对）
        """
        d = diff.detach().float()
        if valid_mask is not None:
            mask = valid_mask.detach().to(device=d.device, dtype=torch.bool).view(-1)
            if mask.numel() == d.size(0):
                d = d[mask]
        if d.size(0) == 0:
            return

        batch_cov = (d.T @ d) / float(d.size(0))
        # 对称化以消除浮点误差
        batch_cov = 0.5 * (batch_cov + batch_cov.T)

        steps = int(self.num_updates.item())
        if steps == 0:
            self.cov_ema.copy_(batch_cov)
        else:
            # 早期冷启动修正：避免前几步被初始值稀释
            effective_decay = min(self.ema_decay, float(steps) / float(steps + 1))
            self.cov_ema.mul_(effective_decay).add_(batch_cov, alpha=1.0 - effective_decay)

        self.num_updates.add_(1)
        if int(self.num_updates.item()) % self.update_every == 0:
            self.refresh_basis()

    @torch.no_grad()
    def refresh_basis(self) -> None:
        """对对称协方差矩阵 C_Delta 做特征分解，更新前 k 个正交基 U。"""
        if int(self.num_updates.item()) == 0:
            return
        cov = self.cov_ema.float()
        cov = 0.5 * (cov + cov.T)
        # 加极小对角抖动保证数值稳定
        eye = torch.eye(self.feature_dim, device=cov.device, dtype=cov.dtype)
        evals, evecs = torch.linalg.eigh(cov + self.eps * eye)
        # eigh 返回升序特征值，反转为降序
        evals = evals.flip(0).clamp_min(0.0)
        evecs = evecs.flip(1)

        self.eigvals.copy_(evals.to(self.eigvals.dtype))
        self.basis_u.copy_(evecs[:, : self.rank_k].to(self.basis_u.dtype))
        self.basis_ready.fill_(True)

    def project(self, feat: torch.Tensor) -> torch.Tensor:
        """
        正交补投影：Π_⊥(f) = f - (f U) U^T。
        热身阶段（active=False 或尚未估计出基）返回原特征（恒等映射）。
        """
        if not self.is_active:
            return feat
        u = self.basis_u.to(device=feat.device, dtype=feat.dtype)
        # O(B * D * k) 实现，等价于 feat @ (I - U U^T)
        coeff = feat @ u
        return feat - coeff @ u.T

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.project(feat)

    @torch.no_grad()
    def projection_matrix(self) -> torch.Tensor:
        """返回显式投影矩阵 Π_⊥ = I - U U^T ∈ R^{D×D}。"""
        eye = torch.eye(self.feature_dim, device=self.basis_u.device, dtype=self.basis_u.dtype)
        if not self.is_active:
            return eye
        return eye - self.basis_u @ self.basis_u.T

    @torch.no_grad()
    def fold_into_linear(self, linear: nn.Linear) -> None:
        """
        推理零开销权重折叠：将 Π_⊥ 折叠进下游线性层权重 W' = W Π_⊥。
        折叠后关闭投影器，推理计算图与原始模型完全一致。
        """
        if not self.is_active:
            return
        proj = self.projection_matrix().to(device=linear.weight.device, dtype=linear.weight.dtype)
        linear.weight.copy_(linear.weight @ proj)
        self.active.fill_(False)

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, float]:
        """
        返回子空间诊断指标：
          - rho_k   : 前 k 个特征值能量占比（命题 3）
          - eig_gap : 特征间隙 λ_k - λ_{k+1}（Davis-Kahan 误差界分母）
          - eig_ratio : λ_k / (λ_{k+1} + eps)
        """
        if not bool(self.basis_ready.item()):
            return {
                "lowrank_rho_k": 0.0,
                "lowrank_eig_gap": 0.0,
                "lowrank_eig_ratio": 1.0,
                "lowrank_active": float(self.is_active),
            }
        evals = self.eigvals.float()
        total = evals.sum().clamp_min(1e-12)
        rho_k = float((evals[: self.rank_k].sum() / total).item())
        lam_k = float(evals[self.rank_k - 1].item())
        lam_next = float(evals[self.rank_k].item()) if self.rank_k < self.feature_dim else 0.0
        return {
            "lowrank_rho_k": rho_k,
            "lowrank_eig_gap": max(lam_k - lam_next, 0.0),
            "lowrank_eig_ratio": lam_k / max(lam_next, 1e-12),
            "lowrank_active": float(self.is_active),
        }

    @torch.no_grad()
    def compute_entanglement_index(
        self, feats: torch.Tensor, labels: torch.Tensor
    ) -> float:
        """
        计算命题 4 的疾病-设备纠缠指数：
            η = ||U^T Δμ||^2 / ||Δμ||^2
        其中 Δμ = μ_1 - μ_0 为两类特征均值之差。η 越接近 0，投影代价越小。
        """
        if not bool(self.basis_ready.item()):
            return float("nan")
        f = feats.detach().float().to(self.basis_u.device)
        y = labels.detach().view(-1).to(self.basis_u.device)
        m0 = y == 0
        m1 = y == 1
        if m0.sum() == 0 or m1.sum() == 0:
            return float("nan")
        delta_mu = f[m1].mean(dim=0) - f[m0].mean(dim=0)
        denom = float((delta_mu @ delta_mu).item())
        if denom < 1e-12:
            return float("nan")
        u = self.basis_u.float()
        proj_mu = u.T @ delta_mu
        num = float((proj_mu @ proj_mu).item())
        return num / denom
