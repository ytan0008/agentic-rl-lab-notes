"""本地测试官方 GRPO 评分函数。输入为手写样例，不调用训练服务。"""
from pathlib import Path
from runpy import run_path

repo = Path(__file__).resolve().parents[1] / "agentic-rl-lab"
grade = run_path(str(repo / "experiments/grpo/01-demo-sync.py"))["grade_answer"]
responses = [
    r"20 - 5 - 3 = 12. \boxed{12}",
    r"20 - 5 = 15. \boxed{15}",
    r"20 - 5 - 3 = 12.",
    r"20 - (5 + 3) = 12. \boxed{12}",
]
rewards = [grade(answer, "12") for answer in responses]
mean = sum(rewards) / len(rewards)
print("GSM8K grading demo | manual inputs | target = 12")
print(f"{'Response':<36} Reward  Advantage")
for answer, reward in zip(responses, rewards):
    print(f"{answer:<36} {reward:>5.1f}  {reward - mean:>+9.1f}")
print(f"Mean reward = {mean:.2f}")
assert rewards == [1, 0, 0, 1]
