"""
model_adv 专用损失（对抗分支修复版）

**只被 `model_adv` 变体使用**，其余变体（full / full_no_intervention / full_minus_role 等）
完全不经过本文件，因此它们的数值结果与修改前逐位一致。

修复针对的三条 model_adv 独立缺陷（都不涉及频域干预）：

  1. 域判别是"类无关"的：判别器只区分中心，不区分"中心 × 类别"。
     当亮度既是中心标识、又是中心内的标签信号时，梯度反转会同时抹掉
     标签判别方向，特征塌陷 → 目标中心上输出近乎常数（德阳 specificity≈0.24）。
     修复：改为**类内（class-conditional）域对抗**——只在同一类别内部要求
     特征与中心无关，跨类别的判别方向不受对抗梯度惩罚。

  2. 域均衡权重按 batch 内的中心频次现算（`domain_balance_weights`）。
     batch=16 / 7 个中心时权重方差极大且逐 batch 漂移，小中心（含亮度-标签
     反相的中心）被放大后写进特征。
     修复：改为**训练集全局逆频权重**，整个训练过程固定不变。

  3. λ_adv=1.0 使对抗项约占总损失 90%+，配合按 100 轮规划、却在 ~19 轮早停的
     GRL 调度，对抗强度长期停在错误档位。
     修复：λ_adv 降到 0.2，并把 GRL 的 ramp 长度改为显式的 `adv_ramp_epochs`
     （见 engine.run_experiment），使 λ 曲线不再依赖早停时刻。

`adv_mode="vanilla"` 完整保留修改前的算法路径，用于复现历史 model_adv 结果。
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F

from .losses import DCSITotalLoss, domain_balance_weights


class AdvOnlyTotalLoss(DCSITotalLoss):
    """对抗分支修复版组合损失（仅 model_adv 使用）。

    继承 DCSITotalLoss 只为保持 `isinstance` 判定与构造参数兼容，
    forward 被整体重写：分类 / 一致性 / 角色三项与父类逐行一致，
    只有域对抗项按 `adv_mode` 改变。

    Args:
        adv_mode:
            "vanilla"           —— 与修改前完全一致（整 batch 域均衡 CE）。
            "class_conditional" —— 类内域对抗：每个类别内部做中心判别，
                                   再按各类别样本数加权平均。
        global_domain_counts:
            训练集各中心的患者数 {domain_idx: n}。给出后域均衡权重固定为
            全局逆频（均值归一为 1），不再逐 batch 重算；为 None 时退回
            旧的 batch 内逆频（仅 vanilla 兼容路径使用）。
        min_class_count:
            类内分组至少需要的样本数，不足则跳过该类别，避免单样本组噪声。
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
        adv_mode: str = "class_conditional",
        global_domain_counts: Optional[Dict[int, int]] = None,
        min_class_count: int = 2,
    ):
        super().__init__(
            lambda_adv=lambda_adv,
            lambda_cons=lambda_cons,
            lambda_role=lambda_role,
            class_weights=class_weights,
            kl_weight=kl_weight,
            lambda_smooth=lambda_smooth,
            use_uncertainty_weight=use_uncertainty_weight,
            uncertainty_power=uncertainty_power,
            balance_domains=balance_domains,
        )
        assert adv_mode in ("vanilla", "class_conditional"), (
            f"adv_mode 必须是 'vanilla' / 'class_conditional'，得到: {adv_mode}"
        )
        self.adv_mode = adv_mode
        self.min_class_count = int(min_class_count)
        self._domain_weight_table: Optional[list] = self._build_global_table(
            global_domain_counts
        )
        # 运行统计（仅用于打印核对，不参与任何计算）
        self.adv_stats = {
            "batches": 0,           # 参与对抗项的 batch 数
            "grouped_batches": 0,   # 成功按类别分组的 batch 数
            "fallback_batches": 0,  # 退化为整 batch 均值的 batch 数
            "groups": 0,            # 累计分组数
        }

    # ------------------------------------------------------------------ #
    # 域均衡权重                                                          #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_global_table(
        counts: Optional[Dict[int, int]]
    ) -> Optional[list]:
        """把 {中心: 患者数} 转成固定权重表（按中心索引取，全局均值归一为 1）。"""
        if not counts:
            return None
        size = int(max(counts.keys())) + 1
        n = torch.ones(size, dtype=torch.float64)
        for k, v in counts.items():
            n[int(k)] = float(v)
        inv = 1.0 / n.clamp_min(1.0)
        total = n.sum().clamp_min(1.0)
        mean_inv = (n * inv).sum() / total
        table = (inv / mean_inv.clamp_min(1e-12)).tolist()
        return [float(v) for v in table]

    def _domain_weights(
        self, domain_labels: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        if not self.balance_domains:
            return torch.ones(
                domain_labels.numel(), device=domain_labels.device, dtype=dtype
            )
        if self._domain_weight_table is None:
            # 兼容路径：旧的 batch 内逆频（与修改前逐位一致）
            return domain_balance_weights(domain_labels).to(dtype)
        table = torch.tensor(
            self._domain_weight_table, device=domain_labels.device, dtype=dtype
        )
        return table[domain_labels.detach().long()]

    # ------------------------------------------------------------------ #
    # 域对抗项                                                            #
    # ------------------------------------------------------------------ #
    def _adv_loss(
        self,
        domain_logits: torch.Tensor,
        domain_labels: torch.Tensor,
        class_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        per_sample = F.cross_entropy(
            domain_logits, domain_labels, reduction="none"
        )
        w = self._domain_weights(domain_labels, per_sample.dtype)
        self.adv_stats["batches"] += 1

        if self.adv_mode == "vanilla":
            l_adv = (w * per_sample).sum() / w.sum().clamp_min(1e-8)
            return l_adv, 1

        total = per_sample.new_zeros(())
        weight_sum = per_sample.new_zeros(())
        n_groups = 0
        for c in torch.unique(class_labels.detach()):
            mask = class_labels.detach() == c
            n_c = int(mask.sum().item())
            if n_c < self.min_class_count:
                continue
            w_c = w[mask]
            g_c = (w_c * per_sample[mask]).sum() / w_c.sum().clamp_min(1e-8)
            total = total + g_c * float(n_c)
            weight_sum = weight_sum + float(n_c)
            n_groups += 1

        if n_groups == 0:
            # 整个 batch 只有单一类别且样本过少：退回整 batch 加权均值
            self.adv_stats["fallback_batches"] += 1
            l_adv = (w * per_sample).sum() / w.sum().clamp_min(1e-8)
            return l_adv, 0

        self.adv_stats["grouped_batches"] += 1
        self.adv_stats["groups"] += n_groups
        return total / weight_sum.clamp_min(1e-8), n_groups

    # ------------------------------------------------------------------ #
    # forward                                                             #
    # ------------------------------------------------------------------ #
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
    ) -> tuple[torch.Tensor, dict]:
        # 1. 分类损失：与 DCSITotalLoss 完全一致
        if cls_logits_aug is not None:
            l_cls = 0.5 * (
                self.cls_loss(cls_logits, labels)
                + self.cls_loss(cls_logits_aug, labels)
            )
        else:
            l_cls = self.cls_loss(cls_logits, labels)

        # 2. 域对抗损失（唯一被修复的一项）
        n_groups = 0
        if (
            self.lambda_adv > 0.0
            and domain_logits is not None
            and domain_labels is not None
        ):
            l_adv, n_groups = self._adv_loss(domain_logits, domain_labels, labels)
        else:
            l_adv = cls_logits.new_tensor(0.0)

        # 3. 一致性（model_adv 无干预图，恒为 0；保留分支以便与其他变体对照）
        if (
            self.lambda_cons > 0.0
            and feat_orig is not None
            and feat_aug is not None
        ):
            l_cons = self.cons_loss(
                feat_orig, feat_aug, cls_logits, cls_logits_aug
            )
        else:
            l_cons = cls_logits.new_tensor(0.0)

        # 4. 角色先验约束（model_adv 无门控，恒为 0）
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
            "adv_groups": float(n_groups),
        }
        return total, details
