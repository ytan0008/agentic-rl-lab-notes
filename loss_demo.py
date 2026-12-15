"""Compare single-token loss gradients on CPU. No model or API needed."""
import math
import torch


def gradients(ratio, advantage, low=0.8, high=1.2):
    old_logp = math.log(0.2)
    logp = torch.tensor(math.log(0.2 * ratio), dtype=torch.float64, requires_grad=True)
    r = (logp - old_logp).exp()
    clipped = r.clamp(low, high)
    losses = (
        -r * advantage,
        -torch.minimum(r * advantage, clipped * advantage),
        -clipped.detach() * logp * advantage,
    )
    return [torch.autograd.grad(loss, logp, retain_graph=True)[0].item() for loss in losses]


if __name__ == "__main__":
    print("Single-token dLoss/dLogP | illustrative clip [0.8, 1.2]")
    print("ratio    A        IS      PPO    CISPO")
    cases = [
        (1.0, 1, (-1, -1, -1)),
        (1.5, 1, (-1.5, 0, -1.2)),
        (1.5, -1, (1.5, 1.5, 1.2)),
        (0.5, -1, (0.5, 0, 0.8)),
    ]
    for r, a, expected in cases:
        values = gradients(r, a)
        print(f"{r:5.1f}   {a:+2d}  " + " ".join(f"{v:7.2f}" for v in values))
        assert all(math.isclose(x, y, abs_tol=1e-9) for x, y in zip(values, expected))
