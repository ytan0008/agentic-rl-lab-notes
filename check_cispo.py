"""用手写的两词元回答验证课程的 Datum 打包和 CISPO 回调，不创建远程客户端。

在课程仓库根目录运行 uv run --offline python ../notes/check_cispo.py
"""
from math import isclose, log
from pathlib import Path
from runpy import run_path

import torch


def main():
    script = Path(__file__).resolve().parents[1] / "agentic-rl-lab/experiments/grpo/01-demo-sync.py"
    grpo = run_path(str(script))
    # 虚构词元编号。假设所在组均分为 0.5，该条得 1 分。
    sample = grpo["RolloutSample"](
        tokens=[21, 22], logprobs=[log(0.4), log(0.5)],
        text=r"\boxed{12}", reward=1.0, advantage=0.5,
    )
    datum = grpo["build_grpo_datum"]([11, 12, 13], sample)
    forward = grpo["build_custom_forward_datum"](datum)
    get = grpo["get_float_tensor_values"]
    old = get(datum, "logprobs")
    adv = get(datum, "advantages")
    targets = list(forward.loss_fn_inputs["target_tokens"].data)
    assert targets == [0, 0, 21, 22] and adv == [0, 0, 0.5, 0.5]
    assert set(forward.loss_fn_inputs) == {"target_tokens"}
    print("Local CPU | synthetic token IDs and log probabilities")
    print("targets:", targets, "advantages:", adv)
    # 手动指定当前对数概率，直接测试官方回调，不做模型前向或权重更新。
    for lo, hi, weight in [(0.8, 1.2, 1.2), (0.0, 4.0, 1.5)]:
        fn = grpo["make_cispo_loss_fn"]([old], [adv], lo, hi)
        current = torch.tensor([log(0.3), log(0.2), log(0.6), log(0.5)], requires_grad=True)
        loss, metrics = fn([forward], [current])
        loss.backward()
        assert torch.allclose(current.grad, torch.tensor([0., 0., -0.5 * weight, -0.5]))
        assert metrics["cispo/train_tokens"] == 2
        assert isclose(metrics["loss_mean"], loss.item() / 4)
        assert metrics["cispo/clip_fraction"] == (0.5 if hi == 1.2 else 0.0)
        print(f"clip [{lo}, {hi}] | gradients {[round(g, 3) for g in current.grad.tolist()]}")
        print(f"loss {loss.item():.6f} | loss_mean {metrics['loss_mean']:.6f} | "
              f"train_tokens {metrics['cispo/train_tokens']:.0f} | clipped {metrics['cispo/clip_fraction']:.0%}")


if __name__ == "__main__":
    main()
