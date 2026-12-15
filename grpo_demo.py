"""GRPO 本地教学实验：手写轨迹 + 官方评分和数据打包 + 两个参数的策略更新。

在 agentic-rl-lab 目录执行 uv run --offline python ../notes/grpo_demo.py。
不下载数据，不创建远程客户端。手写回答仅用于验证管线，不是模型生成结果。
"""

from concurrent.futures import Future
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import torch


# 教学词表中每个答案占一个 token。0 用作占位符，1 代表 12，2 代表 15。
VOCAB = {1: r"\boxed{12}", 2: r"\boxed{15}"}
GROUPS = [
    # 问题、标准答案、手写采样结果
    ("20-5-3", "12", [1, 1, 2, 2]),
    ("3*4", "12", [1, 1, 1, 1]),
    ("7+8", "15", [1, 1, 1, 1]),
]


class ManualSampler:
    """只模拟 sample().result() 的返回结构，评分和组内优势交给原脚本。"""

    def __init__(self, answers, old_logp):
        self.answers = answers
        self.old_logp = old_logp

    def sample(self, *, num_samples, **kwargs):
        assert num_samples == len(self.answers)
        sequences = [
            SimpleNamespace(
                text=VOCAB[token], tokens=[token], logprobs=[self.old_logp[token - 1]]
            )
            for token in self.answers
        ]
        result = Future()
        result.set_result(SimpleNamespace(sequences=sequences))
        return result


def main():
    root = Path(__file__).resolve().parents[1]
    demo = run_path(str(root / "agentic-rl-lab/experiments/grpo/01-demo-sync.py"))
    # 局部玩具策略：只学习第一个问题的两个答案分数，不训练语言模型。
    logits = torch.nn.Parameter(torch.zeros(2))
    before = logits.detach().softmax(0)
    old_logp = before.log().tolist()
    datums, means = [], []
    skipped = 0
    print("GRPO | LOCAL CPU | hand-written rollouts | no cloud LLM")
    print("Source: grpo/01-demo-sync.py -> run_rollout_group + build_grpo_datum")
    print("Question   Gold   Rewards     Group advantages            Action")
    for i, (question, gold, answers) in enumerate(GROUPS):
        prompt = [10, 11 + i]  # 两个占位 prompt token，便于观察掩码和目标对齐。
        group = demo["run_rollout_group"](
            sampling_client=ManualSampler(answers, old_logp),
            tokenizer=None,
            prompt_tokens=prompt,
            ground_truth=gold,
            sampling_params=None,
            group_size=len(answers),
        )
        rewards = [s.reward for s in group]
        means.append(sum(rewards) / len(group))
        advantages = [s.advantage for s in group]
        assert sum(advantages) == 0
        degenerate = all(a == 0 for a in advantages)
        scores = " ".join(f"{v:.0f}" for v in rewards)
        relative = " ".join(f"{v:+.1f}" for v in advantages)
        action = "SKIP" if degenerate else "KEEP"
        print(f"{question:<11}{gold:<7}{scores:<12}{relative:<28}{action}")
        if degenerate:
            skipped += 1
            continue
        datums.extend(demo["build_grpo_datum"](prompt, s) for s in group)

    count = demo["count_train_tokens"](datums)
    assert means == [0.5, 1.0, 0.0] and skipped == 2 and len(datums) == count == 4
    print(f"Mean reward = {sum(means)/len(means):.2f}  |  degenerate = {skipped}/{len(means)}"
          f"  |  datums = {len(datums)}  |  train tokens = {count}")

    def values(key):
        return torch.tensor([list(d.loss_fn_inputs[key].data) for d in datums])

    targets, old, adv = values("target_tokens"), values("logprobs"), values("advantages")
    assert targets[0].tolist() == [0, 1] and adv[0].tolist() == [0.0, 0.5]
    print(f"First datum: target = {targets[0].tolist()}  |  advantage = {adv[0].tolist()}"
          "  (prompt masked)")

    # 每条回答只有一个待预测 token，取最后一列即可。词表编号从 1 开始。
    optimizer = torch.optim.SGD([logits], lr=1.0)
    current = logits.log_softmax(0)[targets[:, -1] - 1]
    ratio = (current - old[:, -1]).exp()
    loss = -(ratio * adv[:, -1]).mean()
    loss.backward()
    assert torch.allclose(logits.grad, torch.tensor([-0.25, 0.25]))
    print("Toy policy | importance sampling | SGD step = 1, lr = 1.0")
    print(f"Initial loss = {loss.item():z.3f}  |  gradient = {logits.grad.tolist()}")
    optimizer.step()
    after = logits.detach().softmax(0)
    assert after[0].item() > 0.5
    print(f"P(12 | 20-5-3)  {before[0]:.4f} -> {after[0]:.4f}"
          f"    P(15)  {before[1]:.4f} -> {after[1]:.4f}")


if __name__ == "__main__":
    main()
