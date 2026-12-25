"""验证：修改后 --variant old_full（旧版 A1）与主 train.py 训练出的权重是否逐位一致。

用法（两个 checkpoint 已由短程训练产生）：
    python verify_full_equivalence.py

只读取临时目录里的两个 checkpoint，不修改任何项目结果。
"""
from __future__ import annotations

import os

import torch

TMP = "C:/Users/penin/AppData/Local/Temp"
PATHS = {
    "train.py": os.path.join(TMP, "ckpt_main2.pth"),
    "ablation old_full": os.path.join(TMP, "ckpt_abl2.pth"),
}


def load(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def main():
    states = {}
    for tag, path in PATHS.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"缺少 {tag} 的 checkpoint: {path}")
        ck = load(path)
        states[tag] = ck["model_state"]
        print(f"{tag:<16s} epoch={ck.get('epoch')}  "
              f"tensors={len(ck['model_state'])}")

    a = states["train.py"]
    b = states["ablation old_full"]
    keys_a, keys_b = set(a), set(b)
    print("\n[1] 键集合一致:", keys_a == keys_b,
          f"(train only: {keys_a - keys_b}; abl only: {keys_b - keys_a})")
    if keys_a != keys_b:
        return

    max_diff = 0.0
    n_diff = 0
    for k in sorted(keys_a):
        if a[k].shape != b[k].shape:
            print(f"  shape 不一致: {k} {a[k].shape} vs {b[k].shape}")
            n_diff += 1
            continue
        d = (a[k].float() - b[k].float()).abs().max().item()
        max_diff = max(max_diff, d)
        if d > 0:
            n_diff += 1
            print(f"  差异: {k} max_abs_diff={d:.3e}")

    print(f"\n[2] 权重逐位对比: {len(keys_a)} 个张量, {n_diff} 个存在差异, "
          f"最大绝对差 = {max_diff:.3e}")
    if n_diff == 0:
        print("\n[结论] PASS —— old_full 变体与主 train.py 的权重完全一致，AUC 必然相同。")
    else:
        print("\n[结论] FAIL —— 仍有差异，需进一步排查。")


if __name__ == "__main__":
    main()
