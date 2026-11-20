#!/usr/bin/env python3
"""把 2×2 每格的 5 个训练种子的 200 局评测汇总成一张表。

用法（WSL 里）：python3 /mnt/f/vla/seeds_summary.py     # 纯标准库，lerobot/vla 环境都行

读的是 outputs/eval/<评测目录>/eval_info.json 的 overall.pc_success。
缺失的种子会标出来，不当 0 处理——没评过 ≠ 失败。
"""
import json
import os
import random
import statistics as st

E = "/mnt/f/vla/outputs/eval"

# 每格 5 个种子的评测目录。gn_crop 的 100k 是 dp_repro 跑出来的（见 train_seeds_local.sh 注释）。
CELLS = {
    ("GN关", "crop关"): [
        "dp_ab_baseline_200", "dp_ab_baseline_s200k_200", "dp_ab_baseline_s300k_200",
        "dp_ab_baseline_s400k_200", "dp_ab_baseline_s500k_200",
    ],
    ("GN关", "crop开"): [
        "dp_ab_crop_only_200", "dp_ab_crop_only_s200k_200", "dp_ab_crop_only_s300k_200",
        "dp_ab_crop_only_s400k_200", "dp_ab_crop_only_s500k_200",
    ],
    ("GN开", "crop关"): [
        "dp_ab_gn_only_200", "dp_ab_gn_only_s200k_200", "dp_ab_gn_only_s300k_200",
        "dp_ab_gn_only_s400k_200", "dp_ab_gn_only_s500k_200",
    ],
    ("GN开", "crop开"): [
        "dp_ab_gn_crop_200", "dp_ab_gn_crop_s300k_200", "dp_ab_gn_crop_s400k_200",
        "dp_ab_gn_crop_s500k_200", "dp_ab_gn_crop_s600k_200",
    ],
}


def rate(tag):
    """返回该次评测的 pc_success（百分数）；目录不存在或没跑完返回 None。"""
    p = os.path.join(E, tag, "eval_info.json")
    if not os.path.exists(p):
        return None
    o = json.load(open(p))["overall"]
    return o["pc_success"] if o["n_episodes"] >= 200 else None


print("%-12s %-38s %10s" % ("格子", "各种子成功率（%）", "均值±sd"))
print("-" * 78)
vals = {}
for cell, tags in CELLS.items():
    rs = [rate(t) for t in tags]
    have = [r for r in rs if r is not None]
    vals[cell] = have
    shown = " ".join("%.1f" % r if r is not None else "—" for r in rs)
    if len(have) >= 2:
        print("%-12s %-38s  %5.1f±%.1f  (n=%d)"
              % ("×".join(cell), shown, st.mean(have), st.stdev(have), len(have)))
    elif have:
        print("%-12s %-38s  %5.1f  (n=1，sd 不可估计)" % ("×".join(cell), shown, have[0]))
    else:
        print("%-12s %-38s  缺失" % ("×".join(cell), shown))

if all(len(v) >= 2 for v in vals.values()):
    m = {c: st.mean(v) for c, v in vals.items()}
    # 合并 sd（等样本量下 = 各方差的算术平均开方）；2×2 里它代表"同一配置换个训练种子"的波动
    pooled = (sum(st.variance(v) for v in vals.values()) / 4) ** 0.5

    oo, no, on, nn = (m[("GN关", "crop关")], m[("GN开", "crop关")],
                      m[("GN关", "crop开")], m[("GN开", "crop开")])
    print()
    print("2×2 格子均值（%）            crop关     crop开")
    print("  GN关（ImageNet 骨干）      %6.1f     %6.1f" % (oo, on))
    print("  GN开（从零骨干）           %6.1f     %6.1f" % (no, nn))
    print()
    print("crop 效应 @GN关 : %+.1f pp" % (on - oo))
    print("crop 效应 @GN开 : %+.1f pp" % (nn - no))
    print("GN  效应 @crop关: %+.1f pp" % (no - oo))
    print("GN  效应 @crop开: %+.1f pp" % (nn - on))
    print("crop 主效应     : %+.1f pp" % (((on - oo) + (nn - no)) / 2))
    print("GN   主效应     : %+.1f pp" % (((no - oo) + (nn - on)) / 2))
    inter = (nn - no) - (on - oo)
    print("交互项          : %+.1f pp" % inter)
    print("合并种子 sd     : %.1f pp（四格方差的均值开方）" % pooled)

    # 种子层 bootstrap：每格有放回地抽 5 个种子，重算交互项。
    # 这是论文里那个区间该用的口径——不确定性来自"换一批训练种子"，不是换评测初始状态。
    # 抽样方式与 paper/effect_sizes.py 保持一致（同 seed、同 20000 次、同调用形式），
    # 这样本文件和论文里的区间逐位相同，不会出现"两处差 0.2pp"的情况。
    random.seed(0)
    boots = []
    for _ in range(20000):
        b = {c: sum(random.choices(v, k=len(v))) / len(v) for c, v in vals.items()}
        boots.append((b[("GN开", "crop开")] - b[("GN开", "crop关")])
                     - (b[("GN关", "crop开")] - b[("GN关", "crop关")]))
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]
    print("交互项 95%% 种子 bootstrap CI: [%+.1f, %+.1f] pp" % (lo, hi))
else:
    print()
    print("还有格子不足 2 个种子，效应量暂不计算。")