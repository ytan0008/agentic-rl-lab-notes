"""第六天。用手写数据拆开 DAPO 的四项改动，再估算动态采样要等几轮。

运行 python -X utf8 dapo_local.py，仅依赖标准库，几秒跑完。
奖励、优势、裁剪和补采规则照课程 07 的 reward.py、rollout.py、train.py 重写，
回答长度和每题答对率都是教学用的设定，不调用云服务。
"""

import math
import random

MAX_TOKENS, CACHE = 4096, 1024      # 课程当前默认：最后 1024 个词元开始扣分
GROUP, TARGET, MULTIPLIER = 8, 4, 2  # 每题 8 条，每步要 4 个有效组，最多试 8 组
PRESETS = {"GRPO": (0.8, 1.2), "DAPO": (0.8, 1.28)}


# ---------- 1. 长度惩罚与组内优势 ----------

def penalty(length):
    start = MAX_TOKENS - CACHE
    return 0.0 if length <= start else -min((length - start) / CACHE, 1.0)


def advantages(rewards):
    # 课程减均值后再除以样本标准差（分母 N − 1）。
    m = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - m) ** 2 for r in rewards) / (len(rewards) - 1))
    return [0.0 if std == 0 else (r - m) / (std + 1e-8) for r in rewards]


def show_group(title, answers):
    base = [1.0 if ok else -1.0 for ok, _ in answers]
    shaped = [b + penalty(n) for b, (_, n) in zip(base, answers)]
    a0, a1 = advantages(base), advantages(shaped)
    print(title)
    seen = set()
    for (ok, n), s, x, y in zip(answers, shaped, a0, a1):
        if (ok, n) not in seen:
            seen.add((ok, n))
            print(f"  {'对' if ok else '错'} {n:4} 词元 × {answers.count((ok, n))}  "
                  f"总分 {s:+.1f}  只看对错的优势 {x:+.2f}  加长度惩罚后 {y:+.2f}")
    return dict(zip(answers, a1))


# ---------- 2. 两种平均方式 ----------

def shares(lengths):
    # 初始比率为 1、优势绝对值相同时，每条回答在损失里占的份量。
    total = sum(lengths)
    return [1 / len(lengths)] * len(lengths), [n / total for n in lengths]


# ---------- 3. 裁剪边界 ----------

def slope(ratio, adv, low, high):
    # 损失对当前对数概率的导数：没被裁剪时为 −rA，选中裁剪分支时为 0。
    clipped = min(max(ratio, low), high)
    return 0.0 if clipped * adv < ratio * adv else -ratio * adv


# ---------- 4. 动态采样 ----------

def valid_prob(p):
    return 1 - p ** GROUP - (1 - p) ** GROUP


def lengths_of_group(rng):
    # 回答长度取对数正态，中位数约 1100，到 4096 截断。只用来比较等待时间。
    return max(min(rng.lognormvariate(7.0, 0.6), MAX_TOKENS) for _ in range(GROUP))


def one_step(strategy, q, rng):
    """返回 (轮数, 试了几组, 留下几组, 等待时间)。一轮的等待时间取该轮最长的回答。"""
    if strategy == "不补采":
        waves, budget = [TARGET], TARGET
    elif strategy == "一次采满 8 组":
        waves, budget = [TARGET * MULTIPLIER], TARGET * MULTIPLIER
    else:
        waves, budget = [], TARGET * MULTIPLIER
    tried = kept = count = 0
    clock = 0.0
    while True:
        if waves:
            size = waves.pop()
        elif strategy == "缺几组补几组" and kept < TARGET and tried < budget:
            size = min(TARGET - kept, budget - tried)
        else:
            break
        count += 1
        tried += size
        clock += max(lengths_of_group(rng) for _ in range(size))
        kept += sum(rng.random() < q for _ in range(size))
    return count, tried, min(kept, TARGET), clock


def simulate(strategy, q, runs=10000, seed=6):
    rng = random.Random(seed)
    rows = [one_step(strategy, q, rng) for _ in range(runs)]
    avg = [sum(r[i] for r in rows) / runs for i in range(4)]
    return avg + [sum(r[2] == TARGET for r in rows) / runs, max(r[0] for r in rows)]


if __name__ == "__main__":
    print("1. 长度惩罚怎样改变优势")
    a = show_group("  甲组：7 对 1 错，其中一条对的写到上限",
                   [(True, 1000)] * 6 + [(True, 4096), (False, 1000)])
    b = show_group("  乙组：1 对 7 错，六条错的写到上限",
                   [(True, 1000), (False, 1000)] + [(False, 4096)] * 6)
    assert a[True, 4096] < 0 < b[False, 1000]

    print("\n2. 100 词元和 4000 词元的两条回答，各占多少份量")
    by_answer, by_token = shares([100, 4000])
    print("  按回答平均", [f"{x:.1%}" for x in by_answer], " 按词元平均", [f"{x:.1%}" for x in by_token])

    print("\n3. 损失对当前对数概率的斜率")
    for r, adv in ((1.0, 1), (1.25, 1), (1.35, 1), (0.75, -1), (1.35, -1)):
        print(f"  比率 {r:.2f} 优势 {adv:+}  " +
              "  ".join(f"{k} {slope(r, adv, *v):+.2f}" for k, v in PRESETS.items()))
    # 刚采完就更新，比率为 1，两种上界没有区别。
    assert slope(1.0, 1, *PRESETS["GRPO"]) == slope(1.0, 1, *PRESETS["DAPO"]) == -1.0
    assert slope(1.25, 1, *PRESETS["GRPO"]) == 0 and slope(1.25, 1, *PRESETS["DAPO"]) == -1.25

    print("\n4. 每题答对率相同时，一步要等几轮（各 10000 次模拟）")
    for p in (0.5, 0.8, 0.9, 0.95):
        q = valid_prob(p)
        print(f"  答对率 {p:.0%}，一组有对有错的概率 {q:.1%}")
        for s in ("不补采", "缺几组补几组", "一次采满 8 组"):
            w, tried, kept, clock, full, most = simulate(s, q)
            base = clock if s == "不补采" else base
            print(f"    {s:7} 平均 {w:.2f} 轮（最多 {most}） 试 {tried:.2f} 组 留 {kept:.2f} 组 "
                  f"凑满 {full:.1%} 等待 {clock / base:.2f} 倍")
