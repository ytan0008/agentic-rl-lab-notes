"""第五天。同一位教师、同样的训练步数，对比离线蒸馏和在线策略蒸馏。

运行 python -X utf8 opd_vs_sft_local.py，仅依赖标准库。
苹果题被缩成两个位置，概率都是教学用的设定，不调用云服务。

第 1 个位置选运算符：减号是对的，加号是错的。
第 2 个位置看前文：
  写了减号之后，选 12（对）或 8（错）；
  写了加号之后，选 18（将错就错）或 改写（回头改成减号，最后得 12）。
离线蒸馏：每步让教师写一条回答，学生对每个词元做交叉熵，相当于在教师示范上做 SFT。
在线策略蒸馏：每步让学生写一条回答，教师给同一条回答逐词元打分，优势为 ln T − ln S。
两种方法都只看一条回答、用同样的学习率，比较多个随机种子的平均结果。
"""

import math
import random

# 教师：很少写加号，万一写了，九成会回头改写。
TEACHER = {"op": {"−": 0.90, "+": 0.10},
           "−": {"12": 0.95, "8": 0.05},
           "+": {"改写": 0.90, "18": 0.10}}
# 学生起点：六成写加号，写了加号以后几乎不会回头。
STUDENT = {"op": {"−": 0.40, "+": 0.60},
           "−": {"12": 0.70, "8": 0.30},
           "+": {"改写": 0.10, "18": 0.90}}
CORRECT = {("−", "12"), ("+", "改写")}


def softmax(logits):
    m = max(logits.values())
    e = {k: math.exp(v - m) for k, v in logits.items()}
    s = sum(e.values())
    return {k: v / s for k, v in e.items()}


def to_logits(table):
    return {pos: {k: math.log(p) for k, p in dist.items()} for pos, dist in table.items()}


def probs(logits):
    return {pos: softmax(l) for pos, l in logits.items()}


def draw(dist, rng):
    r, acc = rng.random(), 0.0
    for k, p in dist.items():
        acc += p
        if r < acc:
            return k
    return k


def rollout(table, rng):
    op = draw(table["op"], rng)
    return [("op", op), (op, draw(table[op], rng))]


def update(logits, pos, token, weight, lr):
    # 选中词元的 logprob 对各 logit 的导数为 I(k = token) − p(k)。
    p = softmax(logits[pos])
    for k in logits[pos]:
        logits[pos][k] += lr * weight * ((k == token) - p[k])


def report(logits):
    p = probs(logits)
    success = sum(p["op"][a] * p[a][b] for a, b in CORRECT)
    return {"P(+)": p["op"]["+"], "P(改写|+)": p["+"]["改写"], "答对率": success}


def train(method, steps, seed, lr=0.5):
    rng = random.Random(seed)
    logits = to_logits(STUDENT)
    visits = 0  # 训练里有几次出现了“已经写了加号”的前文
    for _ in range(steps):
        if method == "离线蒸馏":
            trace = rollout(TEACHER, rng)
            weights = [1.0, 1.0]
        else:
            trace = rollout(probs(logits), rng)
            p = probs(logits)
            weights = [math.log(TEACHER[pos][tok]) - math.log(p[pos][tok]) for pos, tok in trace]
        visits += trace[0][1] == "+"
        for (pos, tok), w in zip(trace, weights):
            update(logits, pos, tok, w, lr)
    out = report(logits)
    out["加号前文出现次数"] = visits
    return out


def average(method, steps, seeds=2000):
    runs = [train(method, steps, seed) for seed in range(seeds)]
    return {k: sum(r[k] for r in runs) / seeds for k in runs[0]}


if __name__ == "__main__":
    start = report(to_logits(STUDENT))
    teacher = report(to_logits(TEACHER))
    print(f"起点学生  P(+)={start['P(+)']:.3f}  P(改写|+)={start['P(改写|+)']:.3f}  答对率={start['答对率']:.3f}")
    print(f"教师      P(+)={teacher['P(+)']:.3f}  P(改写|+)={teacher['P(改写|+)']:.3f}  答对率={teacher['答对率']:.3f}")
    print("2000 个随机种子的平均值")
    results = {}
    for steps in (5, 10, 20, 40):
        for method in ("离线蒸馏", "在线策略蒸馏"):
            r = average(method, steps)
            results[method, steps] = r
            print(f"{steps:2} 步 {method:6}  P(+)={r['P(+)']:.3f}  P(改写|+)={r['P(改写|+)']:.3f}  "
                  f"答对率={r['答对率']:.3f}  加号前文出现 {r['加号前文出现次数']:.1f} 次")
    # 离线蒸馏练到加号前文的次数约等于 步数 × 教师写加号的概率。
    assert abs(results["离线蒸馏", 40]["加号前文出现次数"] - 4.0) < 0.3
    # 同样步数下，在线策略蒸馏学会回头改写的程度更高。
    assert results["在线策略蒸馏", 10]["P(改写|+)"] > results["离线蒸馏", 10]["P(改写|+)"]
