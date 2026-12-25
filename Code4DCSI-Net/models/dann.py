"""
FreqDANN / SDANet（方案 2 + 取法 3 低秩设备子空间正交补投影）

核心架构（完整模式 use_frequency_decomp=True）：
  训练阶段：
    原图 x ──────────────────────────► 共享语义编码器 (Swin-T) ──► feat_orig ──► [可选 LowRank Π_⊥] ──► ClassHead ──► cls_logits
                                                ▲                     ├──► GRL → DomainDisc ──► domain_logits (L_adv)
    x ──► DCSI / AmplitudeMixup ─────► x_aug ───┘──► feat_aug  ──► [可选 LowRank Π_⊥] ──► ClassHead ──► cls_logits_aug (L_cls)
                                                         │
                         孪生差分 d = h_aug - h_orig ──► EMA 协方差 C_Δ ──► 前 k 主方向 U ──► Π_⊥ = I - U U^T
                                                         │
                                    ConsistencyLoss(仅惩罚 Π_⊥ 内的正交残差 + 概率 SymKL)
  推理阶段：
    仅单次前向原图 x ──► 共享语义编码器 ──► ClassHead ──► cls_logits
    （当 lowrank_position='pre_logits' 时，可将 Π_⊥ 直接折叠进最后一层线性权重 W' = W Π_⊥，保持推理严格零开销）
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .discriminator import DomainDiscriminator
from .encoders import AmplitudeEncoder, PhaseEncoder
from .frequency import AmplitudeMixup
from .grl import GradientReversalLayer
from .lowrank_projector import LowRankSubspaceProjector
from .spectral_intervention import ConditionalSpectralIntervention


class ClassificationHead(nn.Module):
    """单流语义分类头（含 LayerNorm 稳定跨中心特征尺度）。"""

    def __init__(self, feature_dim: int, num_classes: int, single_stream: bool = True):
        super().__init__()
        in_dim = feature_dim if single_stream else feature_dim * 2
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(feature_dim, num_classes),
        )
        self.single_stream = single_stream

    def extract_hidden(
        self,
        feat_a: torch.Tensor,
        feat_b: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """提取最后一层线性分类器之前的 512 维隐藏表征（不改变 state_dict 键名）。"""
        if self.single_stream or feat_b is None:
            combined = feat_a
        else:
            combined = torch.cat([feat_a, feat_b], dim=1)
        return self.net[:-1](combined)

    def classify_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        """由 512 维隐藏表征计算最终分类 logits。"""
        return self.net[-1](hidden)

    def forward(
        self,
        feat_a: torch.Tensor,
        feat_b: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.classify_hidden(self.extract_hidden(feat_a, feat_b))


class FreqDANN(nn.Module):
    """
    SDANet / FreqDANN（支持 DCSI 频谱干预与取法 3 低秩设备子空间正交投影）。

    Args:
        phase_encoder_name  : Swin-Transformer 模型名（timm），默认主语义编码器
        amp_encoder_name    : ResNet 模型名（timm），仅 stream_mode='amp_only' 时启用
        feature_dim         : 特征投影维度 D
        disc_hidden_dim     : 域判别器隐层维度
        num_classes         : 分类类别数
        num_domains         : 源域中心数量
        pretrained          : 是否加载预训练权重
        use_frequency_decomp: 是否启用训练期频域干预
        stream_mode         : 'dual' | 'phase_only' | 'amp_only'
        freq_beta           : legacy 低频混合窗口比例
        freq_alpha          : legacy 幅值混合强度上限
        intervention        : 'legacy' | 'dcs' | 'none' | 'identity'
        dcs_kwargs          : ConditionalSpectralIntervention 构造参数
        use_lowrank         : 是否启用取法 3 低秩设备子空间正交补投影
        lowrank_k           : 低秩设备子空间维度 k（默认 8）
        lowrank_ema         : 差分协方差矩阵 EMA 衰减系数（默认 0.99）
        lowrank_update_every: 每隔多少步重新执行一次特征分解（默认 20）
        lowrank_position    : 投影位置 'pre_logits'（推荐，支持严格零开销折叠）或 'feature'
    """

    def __init__(
        self,
        phase_encoder_name: str = "swin_tiny_patch4_window7_224",
        amp_encoder_name: str = "resnet50",
        feature_dim: int = 512,
        disc_hidden_dim: int = 256,
        num_classes: int = 2,
        num_domains: int = 2,
        pretrained: bool = True,
        use_frequency_decomp: bool = True,
        stream_mode: str = "dual",
        freq_beta: float = 0.25,
        freq_alpha: float = 0.8,
        intervention: str = "legacy",
        dcs_kwargs: Optional[dict] = None,
        use_lowrank: bool = False,
        lowrank_k: int = 8,
        lowrank_ema: float = 0.99,
        lowrank_update_every: int = 20,
        lowrank_position: str = "pre_logits",
    ):
        super().__init__()

        assert stream_mode in ("dual", "phase_only", "amp_only"), (
            f"stream_mode 必须是 'dual', 'phase_only' 或 'amp_only'，得到: {stream_mode}"
        )
        assert intervention in ("legacy", "dcs", "none", "identity"), (
            f"intervention 必须是 'legacy' / 'dcs' / 'none' / 'identity'，"
            f"得到: {intervention}"
        )
        assert lowrank_position in ("pre_logits", "feature"), (
            f"lowrank_position 必须是 'pre_logits' 或 'feature'，得到: {lowrank_position}"
        )

        self.use_frequency_decomp = use_frequency_decomp
        self.stream_mode = stream_mode
        self.intervention = intervention
        self.use_lowrank = bool(use_lowrank)
        self.lowrank_position = lowrank_position

        # 训练期干预模块（互斥实例化）
        self.amp_mixup = None
        self.dcs = None
        if intervention == "dcs":
            self.dcs = ConditionalSpectralIntervention(**(dcs_kwargs or {}))
        elif intervention == "legacy":
            self.amp_mixup = AmplitudeMixup(beta=freq_beta, alpha=freq_alpha)

        # 共享语义编码器
        if stream_mode == "amp_only":
            self.phase_encoder = None
            self.amp_encoder = AmplitudeEncoder(amp_encoder_name, pretrained, feature_dim)
        else:
            self.phase_encoder = PhaseEncoder(phase_encoder_name, pretrained, feature_dim)
            self.amp_encoder = None

        # 域对抗分支
        if stream_mode != "phase_only":
            self.grl = GradientReversalLayer(alpha=1.0)
            self.domain_disc = DomainDiscriminator(
                feature_dim, disc_hidden_dim, num_domains=num_domains,
            )
        else:
            self.grl = None
            self.domain_disc = None

        # 单流语义分类头
        self.cls_head = ClassificationHead(feature_dim, num_classes, single_stream=True)

        # 取法 3：低秩设备子空间正交补投影器（仅 use_lowrank=True 时实例化，保持旧版 state_dict 兼容）
        self.lowrank_proj: Optional[LowRankSubspaceProjector] = None
        if self.use_lowrank:
            self.lowrank_proj = LowRankSubspaceProjector(
                feature_dim=feature_dim,
                rank_k=lowrank_k,
                ema_decay=lowrank_ema,
                update_every=lowrank_update_every,
            )

    def _get_encoder(self) -> nn.Module:
        return self.amp_encoder if self.stream_mode == "amp_only" else self.phase_encoder

    def set_lowrank_active(self, active: bool, refresh: bool = True) -> None:
        """控制低秩投影器的热身/激活状态。"""
        if self.lowrank_proj is not None:
            self.lowrank_proj.set_active(active, refresh=refresh)

    def fold_lowrank_into_classifier(self) -> bool:
        """
        将正交补投影 Π_⊥ 折叠进最后一层线性分类器 W' = W Π_⊥（仅 pre_logits 模式支持）。
        返回是否成功执行折叠。
        """
        if self.lowrank_proj is None or self.lowrank_position != "pre_logits":
            return False
        if not self.lowrank_proj.is_active:
            return False
        self.lowrank_proj.fold_into_linear(self.cls_head.net[-1])
        return True

    def extract_lowrank_space_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取低秩投影器所在空间的特征（用于离线诊断，如计算纠缠指数 η）。"""
        feat_orig = self._get_encoder()(x)
        if self.lowrank_position == "pre_logits":
            return self.cls_head.extract_hidden(feat_orig)
        return feat_orig

    def encode(
        self,
        x: torch.Tensor,
        domain_labels: Optional[torch.Tensor] = None,
        class_labels: Optional[torch.Tensor] = None,
    ):
        """
        提取原图语义特征；训练期且启用频域干预时，同步提取干预图特征。
        """
        encoder = self._get_encoder()
        feat_orig = encoder(x)

        feat_aug = None
        aux = None
        if self.use_frequency_decomp and self.training:
            if self.dcs is not None:
                x_aug, aux = self.dcs(
                    x, class_labels=class_labels, domain_labels=domain_labels
                )
            elif self.amp_mixup is not None:
                x_aug = self.amp_mixup(x, domain_labels=domain_labels)
            elif self.intervention == "identity":
                x_aug = x
            else:
                x_aug = None
            if x_aug is not None:
                feat_aug = encoder(x_aug)

        return feat_aug, feat_orig, aux

    def forward(
        self,
        x: torch.Tensor,
        domain_labels: Optional[torch.Tensor] = None,
        class_labels: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """
        前向传播。

        Returns:
            cls_logits     : [B, num_classes]  原图分类 logits
            domain_logits  : [B, num_domains] 或 None
            feat_aug       : [B, D] 或 None    干预图特征
            feat_orig      : [B, D]            原图特征
            cls_logits_aug : [B, num_classes] 或 None  干预图分类 logits
            aux            : dict 或 None（仅 return_aux=True；启用低秩时附带投影信息）
        """
        feat_aug, feat_orig, aux = self.encode(
            x, domain_labels=domain_labels, class_labels=class_labels
        )

        if self.lowrank_proj is not None:
            valid_mask = aux.get("valid_pair") if isinstance(aux, dict) else None
            if self.lowrank_position == "pre_logits":
                h_orig = self.cls_head.extract_hidden(feat_orig)
                h_aug = (
                    self.cls_head.extract_hidden(feat_aug)
                    if feat_aug is not None
                    else None
                )
                if self.training and h_aug is not None:
                    self.lowrank_proj.update_subspace(
                        h_aug - h_orig, valid_mask=valid_mask
                    )
                h_orig_p = self.lowrank_proj(h_orig)
                h_aug_p = self.lowrank_proj(h_aug) if h_aug is not None else None

                cls_logits = self.cls_head.classify_hidden(h_orig_p)
                cls_logits_aug = (
                    self.cls_head.classify_hidden(h_aug_p)
                    if h_aug_p is not None
                    else None
                )
                lr_raw_orig, lr_raw_aug = h_orig, h_aug
                lr_proj_orig, lr_proj_aug = h_orig_p, h_aug_p
            else:
                # feature 位置：直接在编码器输出的 512 维特征上更新与投影
                if self.training and feat_aug is not None:
                    self.lowrank_proj.update_subspace(
                        feat_aug - feat_orig, valid_mask=valid_mask
                    )
                f_orig_p = self.lowrank_proj(feat_orig)
                f_aug_p = self.lowrank_proj(feat_aug) if feat_aug is not None else None

                cls_logits = self.cls_head(f_orig_p)
                cls_logits_aug = (
                    self.cls_head(f_aug_p) if f_aug_p is not None else None
                )
                lr_raw_orig, lr_raw_aug = feat_orig, feat_aug
                lr_proj_orig, lr_proj_aug = f_orig_p, f_aug_p

            if aux is None:
                aux = {}
            else:
                aux = dict(aux)
            aux["lowrank_active"] = self.lowrank_proj.is_active
            aux["lowrank_raw_orig"] = lr_raw_orig
            aux["lowrank_raw_aug"] = lr_raw_aug
            aux["lowrank_proj_orig"] = lr_proj_orig
            aux["lowrank_proj_aug"] = lr_proj_aug
            aux.update(self.lowrank_proj.diagnostics())
        else:
            cls_logits = self.cls_head(feat_orig)
            cls_logits_aug = (
                self.cls_head(feat_aug) if feat_aug is not None else None
            )

        domain_logits = None
        if self.grl is not None and self.domain_disc is not None:
            feat_reversed = self.grl(feat_orig)
            domain_logits = self.domain_disc(feat_reversed)

        outputs = (cls_logits, domain_logits, feat_aug, feat_orig, cls_logits_aug)
        if return_aux:
            return outputs + (aux,)
        return outputs

    def gate_and_prior(self):
        """返回 (当前门控 g, 先验 g0)，供 L_role 使用。"""
        if self.dcs is None:
            return None, None
        return self.dcs.gate.gate(), self.dcs.gate.g0

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """推理接口：仅单次前向原图，返回分类 logits。"""
        feat_orig = self._get_encoder()(x)
        if self.lowrank_proj is not None and self.lowrank_proj.is_active:
            if self.lowrank_position == "pre_logits":
                h = self.cls_head.extract_hidden(feat_orig)
                return self.cls_head.classify_hidden(self.lowrank_proj(h))
            return self.cls_head(self.lowrank_proj(feat_orig))
        return self.cls_head(feat_orig)

    def set_grl_alpha(self, alpha: float):
        """由训练循环动态更新 GRL 的反转系数。"""
        if self.grl is not None:
            self.grl.set_alpha(alpha)
