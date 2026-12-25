"""
唯一执行入口：SDANet_freq 全部训练 / 消融 / 留一中心 / 频带分析 / L_role 评估 / 自检

用法（所有命令都在项目根目录执行）：

    python ablation_train.py                          # 不带任何参数：跑全部实验（等价 --variant all，种子 42 43 44）
    python ablation_train.py list                     # 列出全部变体
    python ablation_train.py train                    # 同上（等价于不带参数）
    python ablation_train.py train --variant full     # 只训练完整模型 full（低秩 + DCSI）
    python ablation_train.py train --variant core     # 主模型 + 主消融 + 角色消融 + 对比
    python ablation_train.py train --variant extended # 其余扩展/历史对照
    python ablation_train.py train --variant all --eval_only        # 只评估已有检查点
    python ablation_train.py backfill                 # 补齐"检查点在、CSV 缺行"的运行（只评估不重训）
    python ablation_train.py backfill --dry_run       # 只列出待补项
    python ablation_train.py role_eval                # L_role 三层评估（主模型 vs 关掉 L_role）
    python ablation_train.py role_eval --seeds 42 43 44 45 46 --eval_only
    python ablation_train.py all                      # 一条命令跑完：bands → 主训练 → L_role 评估
    python ablation_train.py loco --centers 医院A 医院B              # 留一中心验证
    python ablation_train.py bands                    # 阶段一：频带效应统计分析
    python ablation_train.py verify                   # DCSI 模块自检

多种子汇总口径（重要）：
    默认种子 = 42 43 44，与论文一致。
    results.csv / summary.json / ablation_loo.csv / role_eval_runs.csv /
    loco_results.csv 均为**累积合并**写入：按 (变体, 种子, 留出中心) 去重，
    本次运行覆盖同名旧记录，其余历史记录保留。分批跑种子
    （先 `--seeds 42` 再 `--seeds 43 44`）不会互相冲掉。
    要丢弃历史只保留本次，加 `--overwrite`。
    若历史运行只剩检查点、CSV 行已丢失，用 `backfill` 补评估即可，无需重训。

默认运行集合（全部 6 个变体，等价 --variant all），全部以完整模型 full 为共同参照：

    完整模型 full               低秩设备子空间正交补投影 + DCSI 频域分带幅值交换
                                + 一致性 + 角色先验（无域对抗；旧名 full_lowrank）
    主消融  full_no_lowrank     相对 full 只去掉低秩投影（旧名 full）
    主消融  full_no_intervention 相对 full 只去掉频域干预（保留低秩）：
                                第二路与第一路输入同一张原图，双流前向、
                                L_cls(aug)、L_cons 全部保留（无频带即无门控，L_role 恒为 0）
    消融    full_minus_role     相对 full 只把 lambda_role 置 0（保留低秩、DCSI 与一致性）
    对比    model_adv           对抗模型：不生成干预图、只保留域对抗
                                （其 lambda_adv 与完整模型不同，属对照而非严格"只删一项"）
    历史    model_adv_legacy    修复前的 model_adv（默认 all 时一并运行）

    model_adv 的对抗分支已修复（只影响它自己，其它变体代码路径与结果不变）：
      * 类内（class-conditional）域对抗：只在同一类别内部要求特征与中心无关；
      * 域均衡权重改为训练集全局逆频，不再逐 batch 重算；
      * GRL λ 的 ramp 显式设为 20 轮（原来按 100 轮规划，λ 长期偏弱）；
      * λ_adv 由 1.0 提到 3.0（旧日志 train_dom_acc≈0.38 ≫ 随机水平 0.14，
        判别器始终能猜出中心，对抗压力不足以压掉亮度捷径）。
    修复前的行为完整保留为 model_adv_legacy，用于复现旧结果（默认 all 时一并运行）。
    扫对抗强度用 `--adv_lambda` / `--adv_ramp_epochs`（仅对 model_adv 生效）。

L_role 评估集合（2 个，`role_eval` 子命令自动使用）：

    full              完整模型（含低秩），lambda_role=1.0
    full_minus_role   与完整模型只差 lambda_role=0.0（仍含低秩），其余完全相同

变体分组：
    default    默认运行集合：全部 6 个变体（等价 all）
    main/all   全部 6 个变体
    loo/core   完整模型 + 主消融 + 角色消融 + 对比（5 个）
    role       L_role 评估对（2 个）：full + full_minus_role
    lowrank    完整模型 full（含低秩）
    extended   不在默认集合中的扩展/历史对照（当前为空）

注意：`train` 只负责"同一数据划分下的变体对比"。完整实验还需要
      bands（产出频带先验）→ train → role_eval / loco，verify 可随时运行。
      旧版历史变体（旧版六变体、析因九变体、dcs 负对照等）已从 engine.py 移除，
      需要复现旧结果时使用备份 engine.py.bak-before-c2-trim。

向后兼容：`python ablation_train.py --variant loo` 等价于
          `python ablation_train.py train --variant loo`。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

from config import Config
from engine import (
    COMPARISON_MODEL,
    DEFAULT_VARIANTS,
    GROUPS,
    LOO_ABLATIONS,
    LOO_REFERENCE,
    MAIN_MODEL,
    ROLE_EVAL_PAIR,
    VARIANTS,
    load_run_args,
    merge_records,
    print_loo_table,
    print_summary,
    read_records_csv,
    record_key,
    resolve_variant_names,
    run_experiment,
    scan_run_dirs,
    summarize_records,
    write_loo_table,
    write_records_csv,
)

SUBCOMMANDS = ("train", "loco", "bands", "verify", "list", "role_eval",
               "backfill", "all")

# 论文口径的三种子
PAPER_SEEDS = [42, 43, 44]


# ======================================================================= #
# 参数                                                                       #
# ======================================================================= #

def add_dcs_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("频谱干预（DCSI）")
    g.add_argument("--prior_json", type=str, default=None,
                   help="`ablation_train.py bands` 产出的频带角色先验 JSON；"
                        "缺省时退化为低频先验（仅供跑通）")
    g.add_argument("--lambda_coupling", type=float, default=1.0,
                   help="Q_k = D / (P + lambda*I + eps) 中的 lambda")
    g.add_argument("--num_bands", type=int, default=16)
    g.add_argument("--gate_min", type=float, default=0.02)
    g.add_argument("--gate_max", type=float, default=0.98)
    g.add_argument("--freeze_gate", action="store_true", help="门控不参与训练（纯先验对照）")
    g.add_argument("--pairing", type=str, default="same_class",
                   choices=["same_class", "any_class"])
    g.add_argument("--negative_control_ratio", type=float, default=0.0,
                   help="以该概率故意使用跨类别配对（负对照实验）")
    g.add_argument("--rho_max", type=float, default=1.0)
    g.add_argument("--energy_budget_mode", type=str, default="fda_reference",
                   choices=["fda_reference", "absolute", "none"])
    g.add_argument("--energy_budget_ratio", type=float, default=1.0,
                   help="E_max = ratio * E_ref(经典低频 FDA)")
    g.add_argument("--energy_budget", type=float, default=None)
    g.add_argument("--reference_beta", type=float, default=0.25)
    g.add_argument("--rho_sampling", type=str, default="max", choices=["max", "uniform"])
    g.add_argument("--intensity_mode", type=str, default="gray", choices=["gray", "rgb"])
    g.add_argument("--no_pre_normalize", action="store_true",
                   help="关闭“归一化前 FFT”，退回旧版在标准化空间做频谱分析（对照 2.6）")

    l = p.add_argument_group("损失")
    l.add_argument("--lambda_smooth", type=float, default=0.1)
    l.add_argument("--no_uncertainty_weight", action="store_true",
                   help="关闭一致性损失的不确定性加权")
    l.add_argument("--no_domain_balance", action="store_true",
                   help="关闭域对抗损失的医院均衡")
    l.add_argument("--adv_lambda", type=float, default=None,
                   help="仅对 model_adv 生效：覆盖其 λ_adv（默认 3.0），"
                        "用于扫对抗强度；其它变体忽略此参数")
    l.add_argument("--adv_ramp_epochs", type=int, default=None,
                   help="仅对 model_adv 生效：覆盖 GRL λ 的 ramp 轮数（默认 20）；"
                        "其它变体忽略此参数")

    # DCSI 先验：默认自动发现真实统计先验，缺失即报错
    p.add_argument("--allow_fallback_prior", action="store_true",
                   help="允许在缺少 band_effects.json 时退化为旧版低频先验；"
                        "仅供调试/复现旧结果，正式实验不要开启")
    p.add_argument("--allow_cross_class_fallback", action="store_true",
                   help="允许 DCSI 配对在同类别跨中心候选为空时回退到跨类别/同中心；"
                        "默认严格配对（无合法配对则跳过干预），仅供复现旧结果")

    lr_g = p.add_argument_group("低秩设备子空间投影（取法 3）")
    lr_g.add_argument("--use_lowrank", action="store_true",
                      help="强制开启低秩正交补投影（full / full_no_intervention / full_minus_role 默认已开启）")
    lr_g.add_argument("--lowrank_k", type=int, default=8,
                      help="设备低秩子空间维度 k（默认 8）")
    lr_g.add_argument("--lowrank_ema", type=float, default=0.99,
                      help="差分协方差矩阵 EMA 衰减系数（默认 0.99）")
    lr_g.add_argument("--lowrank_warmup_epochs", type=int, default=5,
                      help="投影激活前的热身轮数（默认 5，期间仅累积协方差）")
    lr_g.add_argument("--lowrank_update_every", type=int, default=20,
                      help="每隔多少步重新执行特征分解（默认 20）")
    lr_g.add_argument("--lowrank_position", type=str, default="pre_logits",
                      choices=["pre_logits", "feature"],
                      help="正交投影位置：pre_logits（默认，支持推理零开销权重折叠）或 feature")


def add_train_args(p: argparse.ArgumentParser):
    p.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数")
    p.add_argument("--batch_size", type=int, default=None, help="覆盖批次大小")
    p.add_argument("--no_pretrain", action="store_true", help="不加载预训练权重")
    p.add_argument("--output_dir", type=str, default=None, help="结果根目录")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ablation_train.py",
        description="SDANet_freq 统一执行入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- train ----
    t = sub.add_parser("train", help="训练 / 评估一个或多个变体")
    t.add_argument("--variant", type=str, default="default",
                   help="变体名（逗号分隔可多选）或组名 default（本目录默认：全部变体，"
                        "等价 all）/ loo / core / role（L_role 评估对）/ extended / lowrank / main / all")
    t.add_argument("--seeds", type=int, nargs="+", default=list(PAPER_SEEDS),
                   help=f"随机种子列表（默认 {PAPER_SEEDS}，与论文口径一致）；"
                        "分批跑会自动与磁盘已有记录合并，不会互相覆盖")
    t.add_argument("--eval_only", action="store_true",
                   help="不训练，只加载各变体已有 best_model.pth 在目标域评估")
    t.add_argument("--overwrite", action="store_true",
                   help="结果文件只保留本次运行（默认与磁盘已有记录按 "
                        "(变体, 种子, 留出中心) 合并）")
    t.add_argument("--resume", type=str, default=None,
                   help="从检查点继续训练（学习率调度器不恢复）")
    t.add_argument("--lr", type=float, default=None, help="覆盖编码器学习率 lr_encoder")
    add_train_args(t)
    add_dcs_args(t)

    # ---- backfill ----
    bf = sub.add_parser(
        "backfill",
        help="补齐“检查点已在磁盘、但 results.csv 缺行”的 (变体, 种子)，只评估不重训",
    )
    bf.add_argument("--variant", type=str, default=None,
                    help="只补这些变体（组名或逗号分隔变体名）；缺省补全部")
    bf.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="只补这些种子；缺省补全部")
    bf.add_argument("--csv_name", type=str, default="results.csv",
                    help="要补齐的结果表（默认 results.csv）")
    bf.add_argument("--loo_name", type=str, default="ablation_loo.csv",
                    help="差值表文件名（默认 ablation_loo.csv）")
    bf.add_argument("--no_loo", action="store_true", help="不重算差值表")
    bf.add_argument("--dry_run", action="store_true",
                    help="只列出待补的运行，不实际评估")
    add_train_args(bf)
    add_dcs_args(bf)

    # ---- role_eval ----
    re_ = sub.add_parser(
        "role_eval",
        help="L_role（角色先验约束）三层评估：机制尺 / 反事实尺 / 泛化尺",
    )
    re_.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46],
                     help="随机种子列表；L_role 结论至少需要 5 个种子")
    re_.add_argument("--eval_only", action="store_true",
                     help="不训练，只加载已有 best_model.pth 做评估与统计")
    re_.add_argument("--overwrite", action="store_true",
                     help="role_eval_runs.csv 只保留本次运行（默认与已有记录合并）")
    re_.add_argument("--resume", type=str, default=None,
                     help="从检查点继续训练（学习率调度器不恢复）")
    re_.add_argument("--lr", type=float, default=None, help="覆盖编码器学习率 lr_encoder")
    re_.add_argument("--model_selection", type=str, default="internal",
                     choices=["internal", "holdout"])
    add_train_args(re_)
    add_dcs_args(re_)

    # ---- all：一条命令跑完全流程 ----
    al = sub.add_parser(
        "all",
        help="一条命令跑完：bands → 主训练（主模型/消融/对比）→ L_role 三层评估",
    )
    al.add_argument("--variant", type=str, default="default",
                    help="主训练阶段跑哪些变体（默认 default = 主模型 + 主消融 + 对比）")
    al.add_argument("--seeds", type=int, nargs="+", default=list(PAPER_SEEDS),
                    help=f"主训练阶段的随机种子（默认 {PAPER_SEEDS}）")
    al.add_argument("--role_seeds", type=int, nargs="+", default=[42, 43, 44],
                    help="L_role 评估阶段的随机种子（默认 42 43 44；"
                         "写论文建议 42 43 44 45 46）")
    al.add_argument("--overwrite", action="store_true",
                    help="结果文件只保留本次运行（默认与磁盘已有记录合并）")
    al.add_argument("--run_bands", action="store_true",
                    help="强制重跑频带统计分析（默认只在先验文件不存在时才跑）")
    al.add_argument("--reuse_existing", action="store_true",
                    help="L_role 阶段若磁盘上已有该 (变体, 种子) 的检查点则直接复用，"
                         "不重训（默认只复用本次主训练阶段刚训好的）")
    al.add_argument("--bands_output_dir", type=str, default=None,
                    help="bands 输出目录（默认 outputs/band_analysis）")
    al.add_argument("--model_selection", type=str, default="internal",
                    choices=["internal", "holdout"])
    al.add_argument("--resume", type=str, default=None,
                    help="从检查点继续训练（学习率调度器不恢复）")
    al.add_argument("--lr", type=float, default=None, help="覆盖编码器学习率 lr_encoder")
    add_train_args(al)
    add_dcs_args(al)

    # ---- loco ----
    lo = sub.add_parser("loco", help="留一中心交叉验证（改进方案 2.5）")
    lo.add_argument("--variant", type=str, default="full",
                    help="LOCO 使用的变体（默认完整模型 full，含低秩）")
    lo.add_argument("--centers", type=str, nargs="*", default=None,
                    help="只跑这些留出中心；缺省跑全部源中心")
    lo.add_argument("--seed", type=int, default=42)
    lo.add_argument("--model_selection", type=str, default="internal",
                    choices=["internal", "holdout"],
                    help="internal=用其余中心内部验证集选模型；holdout=用留出中心选模型")
    add_train_args(lo)
    add_dcs_args(lo)

    # ---- bands ----
    sub.add_parser("bands", help="阶段一：16 频带疾病/医院/交互效应统计分析（其余参数透传）")

    # ---- verify ----
    sub.add_parser("verify", help="DCSI 模块自检（相位不变 / 能量预算 / Parseval / 同类别配对）")

    # ---- list ----
    sub.add_parser("list", help="列出全部变体及说明")
    return parser


# ======================================================================= #
# 子命令                                                                     #
# ======================================================================= #

def cmd_list(args):
    removed = {name: comp for name, comp, _ in LOO_ABLATIONS}
    on_name, off_name = ROLE_EVAL_PAIR

    print(f"{'变体':<22} {'组':<10} {'损失':<8} {'默认':<5} {'角色':<20} 说明")
    print("-" * 134)
    for name, spec in VARIANTS.items():
        mark = "★" if name in DEFAULT_VARIANTS else ""
        if name == LOO_REFERENCE:
            role = "主模型（参照）"
        elif name == COMPARISON_MODEL:
            role = "对比模型"
        elif name in removed:
            role = f"消融 −{removed[name]}"
        elif name == off_name:
            role = "L_role 反事实对照"
        else:
            role = ""
        print(f"{name:<22} {spec['group']:<10} {spec['loss']:<8} "
              f"{mark:<5} {role:<20} {spec['desc']}")
    print("\n组名：" + "  ".join(f"{k}={len(v)}" for k, v in GROUPS.items()))
    print(f"★ = 默认运行集合（`python ablation_train.py` 不带参数时跑全部 {len(DEFAULT_VARIANTS)} 个，等价 --variant all）")
    print(f"完整模型 = {MAIN_MODEL}（含低秩）；消融与对比均以它为共同参照。")
    print(f"L_role 评估对 = {on_name}（λ_role=1）vs {off_name}（λ_role=0），"
          f"用 `python ablation_train.py role_eval` 运行。")


def persist_records(records, root, csv_name="results.csv",
                    overwrite=False, with_loo=True, loo_name="ablation_loo.csv"):
    """把本次记录与磁盘上已有记录合并后落盘，并打印汇总。

    分批跑种子时（`--seeds 42` 再 `--seeds 43 44`）后一批会整体重写
    results.csv，把前一批冲掉——这正是 w/o intervention 只剩 2 个种子的原因。
    这里改为累积合并：CSV 始终是磁盘上所有已完成运行的并集。
    """
    csv_path = os.path.join(root, csv_name)
    existing = [] if overwrite else read_records_csv(csv_path)
    merged, n_over, n_add = merge_records(existing, records)
    if existing:
        print(f"\n[合并] 已有 {len(existing)} 条 + 本次 {len(records)} 条 "
              f"→ 新增 {n_add} 条、覆盖 {n_over} 条，合计 {len(merged)} 条")
    write_records_csv(merged, csv_path)

    summary = summarize_records(merged, "overall_auc")
    with open(os.path.join(root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print_summary(summary, "overall_auc")

    if with_loo and LOO_REFERENCE in {r["variant"] for r in merged}:
        loo_rows = write_loo_table(merged, os.path.join(root, loo_name))
        print_loo_table([r for r in loo_rows if r["metric"] == "overall_auc"])
        print(f"  分中心差值表：{os.path.join(root, loo_name)}")
    return merged, csv_path


def cmd_train(args):
    cfg = Config()
    names = resolve_variant_names(args.variant)
    root = args.output_dir or os.path.join(cfg.output_dir, "variants")
    removed = {name: comp for name, comp, _ in LOO_ABLATIONS}
    off_name = ROLE_EVAL_PAIR[1]

    print("=" * 78)
    print(f"  本次将运行 {len(names)} 个变体 × {len(args.seeds)} 个种子 = "
          f"{len(names) * len(args.seeds)} 次训练")
    print(f"  种子列表：{args.seeds}"
          + ("（论文口径 42/43/44）" if list(args.seeds) == PAPER_SEEDS else ""))
    print("  对比口径：统一参照（主模型）= " + LOO_REFERENCE)
    if args.overwrite:
        print("  [覆盖模式] 结果文件将只保留本次运行，不与磁盘已有记录合并")
    print("=" * 78)
    for i, n in enumerate(names, 1):
        if n == LOO_REFERENCE:
            tag = "  [主模型]"
        elif n == COMPARISON_MODEL:
            tag = "  [对比模型]"
        elif n in removed:
            tag = f"  [消融 −{removed[n]}]"
        elif n == off_name:
            tag = "  [L_role 反事实对照]"
        else:
            tag = "  [历史/扩展对照]"
        print(f"  [{i}/{len(names)}] {n:<22}{tag} {VARIANTS[n]['desc']}")
    print("=" * 78)

    records = []
    for name in names:
        for seed in args.seeds:
            out_dir = os.path.join(root, f"{name}_seed{seed}")
            records.append(
                run_experiment(name, cfg, args, seed, out_dir, eval_only=args.eval_only)
            )

    merged, csv_path = persist_records(
        records, root, overwrite=args.overwrite,
        with_loo=LOO_REFERENCE in names,
    )
    if LOO_REFERENCE not in names:
        print(f"\n[提示] 本次未包含主模型 {LOO_REFERENCE}，跳过差值表；"
              f"需要时用 --variant loo 或 --variant core。")
    print(f"\n结果已保存：{csv_path}")
    return merged


def cmd_role_eval(args):
    """L_role 三层评估：训练/评估 full（含低秩）与 full_minus_role，再做三层统计。"""
    from analysis import role_eval

    cfg = Config()
    on_name, off_name = ROLE_EVAL_PAIR
    names = [on_name, off_name]
    root = args.output_dir or os.path.join(cfg.output_dir, "variants")
    out_dir = os.path.join(cfg.output_dir, "role_eval")

    print("=" * 78)
    print("  L_role（角色先验约束）三层评估")
    print(f"  开 L_role : {on_name}  (λ_role={VARIANTS[on_name]['lambda_role']})")
    print(f"  关 L_role : {off_name}  (λ_role={VARIANTS[off_name]['lambda_role']})")
    print(f"  两者唯一差别 = lambda_role；种子 = {args.seeds}")
    print(f"  运行次数 = {len(names)} × {len(args.seeds)} = {len(names) * len(args.seeds)}")
    if len(args.seeds) < 5:
        print("  [提示] 种子数 < 5：第 2 层只能摸底，不足以支撑统计结论。")
    print("=" * 78)

    records = []
    run_dirs = {}
    for name in names:
        for seed in args.seeds:
            d = os.path.join(root, f"{name}_seed{seed}")
            run_dirs[(name, seed)] = d
            records.append(
                run_experiment(name, cfg, args, seed, d, eval_only=args.eval_only)
            )

    # 原始宽表（与 train 口径一致，便于复核）；同样与磁盘已有记录合并
    csv_path = os.path.join(root, "role_eval_runs.csv")
    merged, _ = persist_records(
        records, root, csv_name="role_eval_runs.csv",
        overwrite=args.overwrite, with_loo=False,
    )
    print(f"\n  原始运行记录：{csv_path}")

    role_eval.evaluate(
        records=records,
        out_dir=out_dir,
        run_dirs=run_dirs,
        on_name=on_name,
        off_name=off_name,
        center_names=list(cfg.target_names),
    )
    print(f"\n  三层评估结果目录：{out_dir}")


def cmd_backfill(args):
    """补齐"检查点已在磁盘、但 results.csv 里缺行"的 (变体, 种子)。

    典型场景：分批跑种子时后一批把前一批的 CSV 行冲掉了（检查点与日志
    还在）。这里只做 eval_only 评估，不重训，用该次运行自己落盘的参数
    重建模型，保证 load_state_dict(strict=True) 能对上。
    """
    cfg = Config()
    root = args.output_dir or os.path.join(cfg.output_dir, "variants")
    csv_path = os.path.join(root, args.csv_name)
    existing = read_records_csv(csv_path)
    have = {record_key(r) for r in existing}

    todo = []
    for name, seed, run_dir in scan_run_dirs(root):
        if args.variant and name not in resolve_variant_names(args.variant):
            continue
        if args.seeds and seed not in args.seeds:
            continue
        if (name, seed, "") in have:
            continue
        ckpt = os.path.join(run_dir, "checkpoints", "best_model.pth")
        if not os.path.isfile(ckpt):
            print(f"  [跳过] {name} seed={seed}：无检查点 {ckpt}")
            continue
        todo.append((name, seed, run_dir))

    print("=" * 78)
    print(f"  backfill：{csv_path}")
    print(f"  已有记录 {len(existing)} 条；待补评估 {len(todo)} 个运行")
    for name, seed, run_dir in todo:
        print(f"    - {name} seed={seed}  ({run_dir})")
    print("=" * 78)
    if not todo:
        print("  没有需要补的运行。")
        return existing
    if args.dry_run:
        print("  [--dry_run] 仅列出，不实际评估。")
        return existing

    records = []
    for name, seed, run_dir in todo:
        run_args = load_run_args(args, run_dir)
        run_args.eval_only = True
        records.append(
            run_experiment(name, cfg, run_args, seed, run_dir, eval_only=True)
        )

    merged, _ = persist_records(
        records, root, csv_name=args.csv_name,
        overwrite=False, with_loo=not args.no_loo, loo_name=args.loo_name,
    )
    print(f"\n补齐完成：{csv_path}")
    return merged


def cmd_all(args):
    """一条命令跑完全流程：bands → 主训练 → L_role 三层评估。

    - 第 1 步 bands：产出频带角色先验 band_effects.json（已存在则跳过，--run_bands 强制重跑）
    - 第 2 步主训练：--variant（默认 default = 全部变体，等价 all）× --seeds
    - 第 3 步 role_eval：full（含低秩）vs full_minus_role × --role_seeds；
      其中本次主训练已训过的 (变体, 种子) 直接复用检查点，不重复训练。
    """
    import copy as _copy
    from analysis import band_effects, role_eval

    cfg = Config()
    root = args.output_dir or os.path.join(cfg.output_dir, "variants")
    bands_dir = args.bands_output_dir or os.path.join(cfg.output_dir, "band_analysis")
    prior_json = args.prior_json or os.path.join(bands_dir, "band_effects.json")

    # ---------------- 第 1 步：频带统计分析 ---------------- #
    need_bands = args.run_bands or not os.path.isfile(prior_json)
    if need_bands:
        print("\n" + "#" * 78)
        print("#  [1/3] 频带效应统计分析（bands）")
        print("#" * 78)
        band_argv = ["--output_dir", bands_dir]
        band_effects.main(band_argv)
        if not os.path.isfile(prior_json):
            raise FileNotFoundError(
                f"bands 已运行，但未找到先验文件：{prior_json}\n"
                f"请检查 bands 的 --output_dir，或用 --prior_json 显式指定。"
            )
    else:
        print("\n" + "#" * 78)
        print(f"#  [1/3] 跳过 bands：先验文件已存在 {prior_json}")
        print("#        （要重新统计请加 --run_bands）")
        print("#" * 78)

    # 后续所有训练都必须用同一个先验文件
    args.prior_json = prior_json
    print(f"\n  门控先验（g0 / L_role 约束目标 / 第 1 层参照）统一使用：{prior_json}")

    # ---------------- 第 2 步：主训练 ---------------- #
    print("\n" + "#" * 78)
    print("#  [2/3] 主训练（主模型 + 消融 + 对比）")
    print("#" * 78)
    train_args = _copy.copy(args)
    train_args.eval_only = False
    cmd_train(train_args)

    trained = {(n, s) for n in resolve_variant_names(args.variant) for s in args.seeds}

    # ---------------- 第 3 步：L_role 三层评估 ---------------- #
    on_name, off_name = ROLE_EVAL_PAIR
    names = [on_name, off_name]
    role_out = os.path.join(cfg.output_dir, "role_eval")

    print("\n" + "#" * 78)
    print("#  [3/3] L_role（角色先验约束）三层评估")
    print(f"#  开 L_role : {on_name}  (λ_role={VARIANTS[on_name]['lambda_role']})")
    print(f"#  关 L_role : {off_name}  (λ_role={VARIANTS[off_name]['lambda_role']})")
    print(f"#  种子 = {args.role_seeds}")
    if len(args.role_seeds) < 5:
        print("#  [提示] 种子数 < 5：第 2 层只能摸底，不足以支撑统计结论。")
    print("#" * 78)

    records = []
    run_dirs = {}
    for name in names:
        for seed in args.role_seeds:
            d = os.path.join(root, f"{name}_seed{seed}")
            run_dirs[(name, seed)] = d
            ckpt = os.path.join(d, "checkpoints", "best_model.pth")
            reuse = (name, seed) in trained and os.path.isfile(ckpt)
            if not reuse and args.reuse_existing and os.path.isfile(ckpt):
                reuse = True
            if reuse:
                print(f"\n  [复用] {name} seed={seed} 已有检查点，直接评估不重训：{ckpt}")
            records.append(
                run_experiment(name, cfg, args, seed, d, eval_only=reuse)
            )

    csv_path = os.path.join(root, "role_eval_runs.csv")
    persist_records(
        records, root, csv_name="role_eval_runs.csv",
        overwrite=args.overwrite, with_loo=False,
    )
    print(f"\n  原始运行记录：{csv_path}")

    role_eval.evaluate(
        records=records,
        out_dir=role_out,
        run_dirs=run_dirs,
        on_name=on_name,
        off_name=off_name,
        center_names=list(cfg.target_names),
    )

    print("\n" + "#" * 78)
    print("#  全流程完成")
    print(f"#    主训练结果 : {root}/results.csv, ablation_loo.csv, summary.json")
    print(f"#    L_role 评估: {role_out}/role_eval_headline.csv, role_eval_report.md")
    print("#" * 78)


def cmd_loco(args):
    cfg = Config()
    name = resolve_variant_names(args.variant)[0]
    centers: List[str] = args.centers or list(cfg.center_names)
    unknown = [c for c in centers if c not in cfg.center_names]
    if unknown:
        raise ValueError(f"以下中心不在源中心列表中：{unknown}；可选：{cfg.center_names}")

    root = args.output_dir or os.path.join(cfg.output_dir, "loco_outputs")
    records = [
        run_experiment(name, cfg, args, args.seed, os.path.join(root, c), holdout=c)
        for c in centers
    ]

    csv_path = os.path.join(root, "loco_results.csv")
    # 按 (变体, 种子, 留出中心) 合并：分批跑 --centers 时不会互相覆盖
    existing = read_records_csv(csv_path)
    merged, n_over, n_add = merge_records(existing, records)
    if existing:
        print(f"\n[合并] 已有 {len(existing)} 条 + 本次 {len(records)} 条 "
              f"→ 新增 {n_add} 条、覆盖 {n_over} 条，合计 {len(merged)} 条")
    write_records_csv(merged, csv_path)

    import numpy as np

    aucs = np.array([r["holdout_auc"] for r in records], dtype=np.float64)
    summary = {
        "variant": name,
        "n_folds": len(records),
        "holdout_auc_mean": float(np.nanmean(aucs)),
        "holdout_auc_std": float(np.nanstd(aucs)),
        "per_fold": {r["holdout_center"]: r["holdout_auc"] for r in records},
    }
    with open(os.path.join(root, "loco_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 74)
    print(f"  LOCO 汇总（{name}，留出中心患者级 AUC）")
    print("=" * 74)
    for r in records:
        print(f"  {r['holdout_center']:<24} {r['holdout_auc']:.4f}")
    print(f"\n  均值 ± 标准差：{summary['holdout_auc_mean']:.4f} "
          f"± {summary['holdout_auc_std']:.4f}")
    print(f"  结果已保存：{csv_path}")


def cmd_bands(rest: List[str]):
    from analysis import band_effects

    band_effects.main(rest)


def cmd_verify():
    from analysis import verify_intervention

    verify_intervention.main()


# ======================================================================= #
# 入口                                                                       #
# ======================================================================= #

def main(argv: List[str] | None = None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # 向后兼容：省略子命令时默认 train
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["train"] + argv

    parser = build_parser()
    args, rest = parser.parse_known_args(argv)

    if args.command == "bands":
        cmd_bands(rest)
        return
    if rest:
        parser.error(f"未识别的参数：{rest}")

    if args.command == "list":
        cmd_list(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "role_eval":
        cmd_role_eval(args)
    elif args.command == "backfill":
        cmd_backfill(args)
    elif args.command == "all":
        cmd_all(args)
    elif args.command == "loco":
        cmd_loco(args)
    elif args.command == "verify":
        cmd_verify()


if __name__ == "__main__":
    main()
