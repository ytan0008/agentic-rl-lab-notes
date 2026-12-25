"""第 05 节。用一个只会选加减号的学生验证在线策略蒸馏。

运行 python -X utf8 opd_local.py，仅依赖标准库。
概率和词元由教学例子设定，不调用云服务，不读取模型权重。
公式参考 https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/
"""

import math
import random


def advantage(student, teacher, beta=1.0):
    return beta * (math.log(teacher) - math.log(student))


def binary_kl(p, q):
    """在同一段前文下，穷举 + 和 − 两个候选的完整反向 KL。"""
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def inspect_trace():
    # 题目和 20−5 已给定。每行是学生实际写出的词元及两方对它的条件概率。
    trace = [("+", 0.60, 0.20), ("3", 0.80, 0.80),
             ("=", 0.90, 0.90), ("18", 0.30, 0.90)]
    prefix = "20−5"
    advantages = []
    for token, student, teacher in trace:
        a = advantage(student, teacher)
        print(f"{prefix:9} → {token:2}    S={student:.2f}  T={teacher:.2f}  A={a:+.4f}")
        prefix += token
        advantages.append(a)
    assert advantages[0] < 0 < advantages[-1] and advantages[1:3] == [0.0, 0.0]
    assert math.isclose(sum(advantages), 0, abs_tol=1e-12)
    print("整条回答的平均优势约为 0，首尾两个位置仍有信号。")


def learn_operator(steps=40, seed=7, lr=0.5):
    # 单独训练第一个位置。教师固定，学生只有一个参数 z，p(+) = sigmoid(z)。
    rng = random.Random(seed)
    q = 0.20
    z = math.log(0.60 / 0.40)
    p = 1 / (1 + math.exp(-z))
    initial_kl = binary_kl(p, q)
    print(f"第  0 步     学生 P(+)={p:.4f}   KL={initial_kl:.6f}")
    for step in range(1, steps + 1):
        # 每步都按当前学生重新抽一次，训练时只用抽到的那个符号的分数。
        plus = rng.random() < p
        old = p if plus else 1 - p
        teacher = q if plus else 1 - q
        a = advantage(old, teacher)
        # 损失为 −A × 当前概率 / 采样概率，A 和分母固定。
        # 刚采样时概率比为 1，所选符号的 logprob 对 z 的导数为 I(+) − p。
        z += lr * a * (int(plus) - p)
        p = 1 / (1 + math.exp(-z))
        if step in (1, 5, 10, 20, steps):
            sign = "+" if plus else "−"
            print(f"第 {step:2} 步  {sign}  学生 P(+)={p:.4f}   KL={binary_kl(p, q):.6f}")
    return p, binary_kl(p, q)


if __name__ == "__main__":
    inspect_trace()
    assert math.isclose(advantage(0.40, 0.80), math.log(2))
    assert advantage(0.60, 0.20, beta=0) == 0
    assert binary_kl(0.20, 0.20) == 0
    final_p, final_kl = learn_operator()
    assert abs(final_p - 0.20) < 0.01 and final_kl < 0.001
