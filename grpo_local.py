"""CPU 上的在线采样实验，4 道固定题、每题两个可学习 logits，不训练大语言模型。

在 agentic-rl-lab 目录执行 uv run --offline python ../notes/grpo_local.py。
依赖同目录的 grpo_demo.py。所有轨迹均由当前策略采样，旧概率在更新前固定。
"""

from pathlib import Path
from runpy import run_path

import torch

from grpo_demo import ManualSampler, VOCAB


TASKS = [("20-5-3", 12), ("8+7", 15), ("7+5", 12), ("20-5", 15)]
STEPS, SIZE, SEED, LR = 10, 8, 42, 1.0


def main():
    root = Path(__file__).resolve().parents[1]
    demo = run_path(str(root / "agentic-rl-lab/experiments/grpo/01-demo-sync.py"))
    generator = torch.Generator().manual_seed(SEED)
    logits = torch.nn.Parameter(torch.zeros(len(TASKS), len(VOCAB)))
    optimizer = torch.optim.SGD([logits], lr=LR)
    row_ids = torch.arange(len(TASKS))
    correct = torch.tensor([0 if gold == 12 else 1 for _, gold in TASKS])
    print("GRPO  |  CPU tabular policy  |  on-policy sampling  |  no LLM")
    print("Tasks: " + ", ".join(q for q, _ in TASKS) + "    Choices: 12 / 15")
    print(f"IS + SGD lr={LR}   seed={SEED}   steps={STEPS}   batch={len(TASKS)}   group={SIZE}")
    print("Step    Reward    Degenerate    Datums    Mean P(correct) before -> after")
    total = 0
    for step in range(1, STEPS + 1):
        old = logits.detach().log_softmax(-1)
        before = old.exp()[row_ids, correct].mean().item()
        # 每步用当前权重重新采样。候选编号从 0 开始，教学词表编号从 1 开始。
        draws = torch.multinomial(old.exp(), SIZE, replacement=True, generator=generator)
        datums, rows = [], []
        skipped, hits = 0, 0
        for i, (_, gold) in enumerate(TASKS):
            prompt = [10, 11 + i]
            # 复用上一实验的接口适配器，把真实采样的 token 和旧概率提供给官方函数。
            client = ManualSampler((draws[i] + 1).tolist(), old[i].tolist())
            group = demo["run_rollout_group"](client, None, prompt, str(gold), None, SIZE)
            hits += sum(s.reward for s in group)
            if all(s.advantage == 0 for s in group):
                skipped += 1
                continue
            rows.extend([i] * len(group))
            datums.extend(demo["build_grpo_datum"](prompt, s) for s in group)
        assert len(datums) == (len(TASKS) - skipped) * SIZE
        if datums:
            def last(key):
                # 每条回答只含一个动作，最后一列即有效目标。
                return torch.tensor([d.loss_fn_inputs[key].data[-1] for d in datums])

            chosen = last("target_tokens").long() - 1
            logp = logits.log_softmax(-1)[rows, chosen]
            ratio = (logp - last("logprobs")).exp()
            assert torch.allclose(ratio, torch.ones_like(ratio))
            loss = -(ratio * last("advantages")).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        after = logits.detach().softmax(-1)[row_ids, correct].mean().item()
        reward = hits / (len(TASKS) * SIZE)
        total += len(datums)
        print(f"{step:4}    {reward:.4f}     {skipped/len(TASKS):7.1%}     {len(datums):5}"
              f"              {before:.4f} -> {after:.4f}")
    print(f"Rollouts: {STEPS * len(TASKS) * SIZE}   Kept datums: {total}   Training tasks only")


if __name__ == "__main__":
    main()
