"""
损失函数定义（方案 2 + DCSI + 取法 3 低秩正交补残差一致性）

TotalLoss：
    L_total = L_cls + λ_adv * L_adv + λ_cons * L_cons

本文件下半部分为诊断安全条件频谱干预（DCSI）使用的组合损失：
DCSITotalLoss / RoleConstraintLoss / UncertaintyWeightedConsistency。
当启用取法 3 低秩正交补投影且激活（lowrank_active=True）时，
UncertaintyWeightedConsistency 自动将全空间余弦对齐切换为正交补残差惩罚：
    L_orth = mean_i [ ||Π_⊥(h_aug - h_orig)||_2^2 / (0.5*(||h_orig||_2^2 + ||h_aug||_2^2) + eps) ]
允许设备扰动留在低秩子空间 S 内而不受惩罚，仅压制泄漏到诊断正交补空间中的残差。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationLoss(nn.Module):
    """交叉熵分类损失，支持类别不平衡权重。"""

    def __init__(self, class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

    def forward(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        return self.criterion(logits, labels)


class DomainAdversarialLoss(nn.Module):
    """域对抗损失：通过 GRL 迫使语义特征剥离中心信息。"""

    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(
        self, domain_logits: torch.Tensor, domain_labels: torch.Tensor
    ) -> torch.Tensor:
        return self.criterion(domain_logits, domain_labels)


class ConsistencyLoss(nn.Module):
    """
    原图 vs 幅值混合图语义一致性损失：
      L_cons = mean(1 - cos_sim(feat_orig, feat_aug)) + kl_weight * SymKL(p_orig, p_aug)
    """

    def __init__(self, kl_weight: float = 0.5, temperature: float = 1.0):
        super().__init__()
        self.kl_weight = kl_weight
        self.temperature = temperature

    def forward(
        self,
        feat_orig: torch.Tensor,
        feat_aug: torch.Tensor,
        cls_logits: Optional[torch.Tensor] = None,
        cls_logits_aug: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cos_loss = (1.0 - F.cosine_similarity(feat_orig, feat_aug, dim=1)).mean()

        if (
            self.kl_weight > 0.0
            and cls_logits is not None
            and cls_logits_aug is not None
        ):
            t = self.temperature
            p_orig = F.softmax(cls_logits / t, dim=1)
            p_aug = F.softmax(cls_logits_aug / t, dim=1)
            log_p_orig = F.log_softmax(cls_logits / t, dim=1)
            log_p_aug = F.log_softmax(cls_logits_aug / t, dim=1)

            kl_1 = F.kl_div(log_p_aug, p_orig.detach(), reduction="batchmean")
            kl_2 = F.kl_div(log_p_orig, p_aug.detach(), reduction="batchmean")
            sym_kl = 0.5 * (kl_1 + kl_2) * (t * t)
            return cos_loss + self.kl_weight * sym_kl

        return cos_loss


class TotalLoss(nn.Module):
    """
    组合损失：
        L_total = L_cls + λ_adv * L_adv + λ_cons * L_cons

    原生兼容消融模式（domain_logits / amp_feat / cls_logits_aug 为 None 时自动置零）。
    """

    def __init__(
        self,
        lambda_adv: float = 1.0,
        lambda_cons: float = 0.5,
        class_weights: Optional[torch.Tensor] = None,
        kl_weight: float = 0.5,
    ):
        super().__init__()
        self.lambda_adv = lambda_adv
        self.lambda_cons = lambda_cons

        self.cls_loss = ClassificationLoss(class_weights)
        self.adv_loss = DomainAdversarialLoss()
        self.cons_loss = ConsistencyLoss(kl_weight=kl_weight)

    def forward(
        self,
        cls_logits: torch.Tensor,
        labels: torch.Tensor,
        amp_feat: Optional[torch.Tensor] = None,
        phase_feat: Optional[torch.Tensor] = None,
        domain_logits: Optional[torch.Tensor] = None,
        domain_labels: Optional[torch.Tensor] = None,
        cls_logits_aug: Optional[torch.Tensor] = None,
        src_domain_logits: Optional[torch.Tensor] = None,
        tgt_domain_logits: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict]:
        device = cls_logits.device

        if (
            self.lambda_adv > 0.0
            and (domain_logits is None or domain_labels is None)
            and src_domain_logits is not None
            and tgt_domain_logits is not None
        ):
            b_src = src_domain_logits.size(0)
            b_tgt = tgt_domain_logits.size(0)
            src_dom = torch.zeros(b_src, dtype=torch.long, device=device)
            tgt_dom = torch.ones(b_tgt, dtype=torch.long, device=device)
            domain_logits = torch.cat([src_domain_logits, tgt_domain_logits], dim=0)
            domain_labels = torch.cat([src_dom, tgt_dom], dim=0)

        if cls_logits_aug is not None:
            l_cls = 0.5 * (
                self.cls_loss(cls_logits, labels)
                + self.cls_loss(cls_logits_aug, labels)
            )
        else:
            l_cls = self.cls_loss(cls_logits, labels)

        if (
            self.lambda_adv > 0.0
            and domain_logits is not None
            and domain_labels is not None
        ):
            l_adv = self.adv_loss(domain_logits, domain_labels)
        else:
            l_adv = cls_logits.new_tensor(0.0)

        if (
            self.lambda_cons > 0.0
            and phase_feat is not None
            and amp_feat is not None
        ):
            l_cons = self.cons_loss(
                phase_feat, amp_feat, cls_logits, cls_logits_aug
            )
        else:
            l_cons = cls_logits.new_tensor(0.0)

        total = l_cls + self.lambda_adv * l_adv + self.lambda_cons * l_cons

        details = {
            "loss_cls": l_cls.item(),
            "loss_adv": l_adv.item(),
            "loss_cons": l_cons.item(),
            "loss_total": total.item(),
        }
        return total, details


# ======================================================================= #
# 诊断安全条件频谱干预（DCSI）+ 低秩正交补残差一致性损失                     #
# ======================================================================= #

class RoleConstraintLoss(nn.Module):
    """L_role = ||g - g0||^2 + lambda_s * sum_k [(Δg_k) - (Δg0_k)]^2"""

    def __init__(self, lambda_smooth: float = 0.1):
        super().__init__()
        self.lambda_smooth = float(lambda_smooth)

    def forward(
        self, gate: torch.Tensor, gate_prior: torch.Tensor
    ) -> torch.Tensor:
        role = ((gate - gate_prior) ** 2).sum()
        if gate.numel() > 1:
            dg = gate[1:] - gate[:-1]
            dg0 = gate_prior[1:] - gate_prior[:-1]
            smooth = ((dg - dg0) ** 2).sum()
        else:
            smooth = gate.new_zeros(())
        return role + self.lambda_smooth * smooth


class UncertaintyWeightedConsistency(nn.Module):
    """原图 vs 干预图一致性损失，按原图预测不确定性加权。

    普通模式（未启用低秩或处于热身阶段）：
      L_feat = mean_i [ 1 - cos_sim(f_orig, f_aug) ]
    低秩正交补模式（lowrank_active=True）：
      L_feat = mean_i [ ||Π_⊥(h_aug - h_orig)||_2^2 / (0.5*(||h_orig||_2^2 + ||h_aug||_2^2) + eps) ]
      仅惩罚设备子空间 S 之外的残差（落在 S 内的分量 Π_⊥ d = 0，不产生惩罚），
      同时通过能量归一化将数值尺度稳定在 [0, 2]，与原 lambda_cons 无缝衔接。
    """

    def __init__(
        self,
        kl_weight: float = 0.5,
        temperature: float = 1.0,
        use_uncertainty_weight: bool = True,
        uncertainty_power: float = 1.0,
        min_weight: float = 0.0,
    ):
        super().__init__()
        self.kl_weight = float(kl_weight)
        self.temperature = float(temperature)
        self.use_uncertainty_weight = bool(use_uncertainty_weight)
        self.uncertainty_power = float(uncertainty_power)
        self.min_weight = float(min_weight)

    def sample_weights(self, cls_logits: torch.Tensor) -> torch.Tensor:
        """由原图 logits 计算逐样本权重 w_i ∈ [min_weight, 1]。"""
        if not self.use_uncertainty_weight:
            return torch.ones(
                cls_logits.size(0), device=cls_logits.device, dtype=cls_logits.dtype
            )
        with torch.no_grad():
            p = F.softmax(cls_logits.detach(), dim=1)
            num_classes = p.size(1)
            entropy = -(p * p.clamp_min(1e-12).log()).sum(dim=1)
            norm_entropy = entropy / max(
                torch.log(torch.tensor(float(num_classes), device=p.device)), 1e-12
            )
            w = (1.0 - norm_entropy).clamp(0.0, 1.0) ** self.uncertainty_power
            w = w.clamp_min(self.min_weight)
        return w

    def forward(
        self,
        feat_orig: torch.Tensor,
        feat_aug: torch.Tensor,
        cls_logits: Optional[torch.Tensor] = None,
        cls_logits_aug: Optional[torch.Tensor] = None,
        lowrank_proj_orig: Optional[torch.Tensor] = None,
        lowrank_proj_aug: Optional[torch.Tensor] = None,
        lowrank_raw_orig: Optional[torch.Tensor] = None,
        lowrank_raw_aug: Optional[torch.Tensor] = None,
        lowrank_active: bool = False,
    ) -> torch.Tensor:
        if (
            lowrank_active
            and lowrank_proj_orig is not None
            and lowrank_proj_aug is not None
        ):
            # 正交补残差：Π_⊥(h_aug - h_orig) = Π_⊥ h_aug - Π_⊥ h_orig
            orth_diff = lowrank_proj_aug - lowrank_proj_orig
            orth_sq = (orth_diff ** 2).sum(dim=1)
            ref_orig = lowrank_raw_orig if lowrank_raw_orig is not None else lowrank_proj_orig
            ref_aug = lowrank_raw_aug if lowrank_raw_aug is not None else lowrank_proj_aug
            energy_ref = 0.5 * (
                (ref_orig.detach() ** 2).sum(dim=1)
                + (ref_aug.detach() ** 2).sum(dim=1)
            ).clamp_min(1e-6)
            feat_loss = (orth_sq / energy_ref).mean()
        else:
            cos_sim = F.cosine_similarity(feat_orig, feat_aug, dim=1)
            feat_loss = (1.0 - cos_sim).mean()

        if self.kl_weight <= 0.0 or cls_logits is None or cls_logits_aug is None:
            return feat_loss

        t = self.temperature
        p_orig = F.softmax(cls_logits / t, dim=1)
        p_aug = F.softmax(cls_logits_aug / t, dim=1)
        log_p_orig = F.log_softmax(cls_logits / t, dim=1)
        log_p_aug = F.log_softmax(cls_logits_aug / t, dim=1)

        kl_1 = F.kl_div(log_p_aug, p_orig.detach(), reduction="none").sum(dim=1)
        kl_2 = F.kl_div(log_p_orig, p_aug.detach(), reduction="none").sum(dim=1)
        sym_kl = 0.5 * (kl_1 + kl_2) * (t * t)

        w = self.sample_weights(cls_logits)
        weighted_kl = (w * sym_kl).sum() / w.sum().clamp_min(1e-8)
        return feat_loss + self.kl_weight * weighted_kl


def domain_balance_weights(domain_labels: torch.Tensor) -> torch.Tensor:
    """按医院做样本均衡：每个中心的样本权重与其样本数成反比，均值归一为 1。"""
    labels = domain_labels.detach().view(-1)
    counts = torch.bincount(labels).to(torch.float32)
    counts = counts.clamp_min(1.0)
    inv = 1.0 / counts[labels]
    return inv / inv.mean().clamp_min(1e-12)


class DCSITotalLoss(nn.Module):
    """诊断安全条件频谱干预的四项组合损失（兼容取法 3 低秩正交补残差）。

        L = L_cls + lambda_cons * L_con + lambda_adv * L_adv + lambda_role * L_role
    """

    def __init__(
        self,
        lambda_adv: float = 1.0,
        lambda_cons: float = 0.5,
        lambda_role: float = 1.0,
        class_weights: Optional[torch.Tensor] = None,
        kl_weight: float = 0.5,
        lambda_smooth: float = 0.1,
        use_uncertainty_weight: bool = True,
        uncertainty_power: float = 1.0,
        balance_domains: bool = True,
    ):
        super().__init__()
        self.lambda_adv = float(lambda_adv)
        self.lambda_cons = float(lambda_cons)
        self.lambda_role = float(lambda_role)
        self.balance_domains = bool(balance_domains)

        self.cls_loss = ClassificationLoss(class_weights)
        self.cons_loss = UncertaintyWeightedConsistency(
            kl_weight=kl_weight,
            use_uncertainty_weight=use_uncertainty_weight,
            uncertainty_power=uncertainty_power,
        )
        self.role_loss = RoleConstraintLoss(lambda_smooth=lambda_smooth)

    def forward(
        self,
        cls_logits: torch.Tensor,
        labels: torch.Tensor,
        feat_orig: Optional[torch.Tensor] = None,
        feat_aug: Optional[torch.Tensor] = None,
        cls_logits_aug: Optional[torch.Tensor] = None,
        domain_logits: Optional[torch.Tensor] = None,
        domain_labels: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        gate_prior: Optional[torch.Tensor] = None,
        aux: Optional[dict] = None,
    ) -> tuple[torch.Tensor, dict]:
        # 1. 分类损失：原图与干预图共同监督
        if cls_logits_aug is not None:
            l_cls = 0.5 * (
                self.cls_loss(cls_logits, labels)
                + self.cls_loss(cls_logits_aug, labels)
            )
        else:
            l_cls = self.cls_loss(cls_logits, labels)

        # 2. 域对抗损失（按医院均衡）
        if (
            self.lambda_adv > 0.0
            and domain_logits is not None
            and domain_labels is not None
        ):
            if self.balance_domains:
                w = domain_balance_weights(domain_labels).to(domain_logits.dtype)
                per_sample = F.cross_entropy(
                    domain_logits, domain_labels, reduction="none"
                )
                l_adv = (w * per_sample).sum() / w.sum().clamp_min(1e-8)
            else:
                l_adv = F.cross_entropy(domain_logits, domain_labels)
        else:
            l_adv = cls_logits.new_tensor(0.0)

        # 3. 诊断保持一致性损失（启用低秩激活后自动切换为正交补残差惩罚）
        if (
            self.lambda_cons > 0.0
            and feat_orig is not None
            and feat_aug is not None
        ):
            lr_active = bool(aux.get("lowrank_active", False)) if isinstance(aux, dict) else False
            l_cons = self.cons_loss(
                feat_orig,
                feat_aug,
                cls_logits,
                cls_logits_aug,
                lowrank_proj_orig=aux.get("lowrank_proj_orig") if isinstance(aux, dict) else None,
                lowrank_proj_aug=aux.get("lowrank_proj_aug") if isinstance(aux, dict) else None,
                lowrank_raw_orig=aux.get("lowrank_raw_orig") if isinstance(aux, dict) else None,
                lowrank_raw_aug=aux.get("lowrank_raw_aug") if isinstance(aux, dict) else None,
                lowrank_active=lr_active,
            )
        else:
            l_cons = cls_logits.new_tensor(0.0)

        # 4. 频带角色先验约束
        if self.lambda_role > 0.0 and gate is not None and gate_prior is not None:
            l_role = self.role_loss(gate, gate_prior)
        else:
            l_role = cls_logits.new_tensor(0.0)

        total = (
            l_cls
            + self.lambda_adv * l_adv
            + self.lambda_cons * l_cons
            + self.lambda_role * l_role
        )

        details = {
            "loss_cls": l_cls.item(),
            "loss_adv": l_adv.item(),
            "loss_cons": l_cons.item(),
            "loss_role": l_role.item(),
            "loss_total": total.item(),
        }
        return total, details
