"""第 04 章。用课程编码器检查监督位置，再用自拟概率验证温度缩放。

在 agentic-rl-lab 根目录执行 uv run python -X utf8 ../notes/jev_local.py
首次运行需下载分词器。脚本不创建 PyTRIO 客户端，也不加载模型权重。
课程源码 https://github.com/datawhalechina/agentic-rl-lab/tree/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/pytrio-jev
"""
from copy import deepcopy
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from transformers import AutoTokenizer

LAB = Path.cwd() / "experiments" / "pytrio-jev"
if not (LAB / "data.py").is_file():
    raise SystemExit("请在 agentic-rl-lab 根目录执行本脚本。")
sys.path.insert(0, str(LAB))
from data import Encoder
from inference import _build_decisions, _field_logprobs, softmax
from calibrate import fit_temperature, mean_nll

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
# 根据课程 inference.py 示例改写。这里的标准答案由笔记作者指定。
RECORD = {
    "state": {"message": "耳机订单扣了两次款，请退回多扣的那笔。"},
    "questions": {
        "team": {"type": "choice", "instructions": "由谁处理？",
                 "criteria": {"billing": "账务", "delivery": "物流", "tech": "技术"}},
        "urgency": {"type": "score", "instructions": "按规则选择紧急程度。",
                    "criteria": ["普通咨询", "需跟进", "涉及重复扣费"]},
        "refund": {"type": "noul", "instructions": "用户明确要求退款了吗？"},
    },
    "targets": {"team": {"label": "billing"}, "urgency": {"label": 2},
                "refund": {"label": "yes"}},
}


def check_positions(enc):
    training = enc.encode(RECORD)
    unlabeled = {k: v for k, v in RECORD.items() if k != "targets"}
    inference = enc.encode(unlabeled, include_targets=False)
    changed = deepcopy(RECORD)
    changed["targets"]["refund"]["label"] = "no"
    assert training["ids"] == inference["ids"] == enc.encode(changed)["ids"]
    assert training["targets"] == {"team": "A", "urgency": "C", "refund": "B"}
    datum = enc.build_sft_datum(RECORD)
    weights = np.asarray(datum.loss_fn_inputs["weights"].data)
    labels = datum.loss_fn_inputs["target_tokens"].data
    assert len(weights) == len(labels) == len(training["ids"]) - 1
    assert np.flatnonzero(weights).tolist() == [m-1 for m in training["markers"].values()]
    print(f"Qwen3.5-4B tokenizer   marker=decision   id={enc.marker_id}   index base=0")
    print("field       marker m    loss m-1    target    weight")
    for field, m in training["markers"].items():
        symbol = training["targets"][field]
        assert training["ids"][m] == enc.marker_id
        assert weights[m-1] == 1 and labels[m-1] == enc.symbol_token_id(symbol)
        print(f"{field:<12}{m:>8}{m-1:>12}{symbol:>10}{weights[m-1]:>10.1f}")
    print("PASS   3 fields, 3 supervised positions; changing the label leaves input IDs unchanged.")
    return inference


def check_probabilities(enc, encoded):
    # 模拟服务端 top-k 返回。每个位置未列出的概率分散在其他词元上。
    fixtures = {"team": {"A": .6, "B": .2, "C": .1},
                "urgency": {"A": .09, "B": .27, "C": .54},
                "refund": {"A": .05, "B": .45, "C": .04}}
    rows = [None] * len(encoded["ids"])
    for field, m in encoded["markers"].items():
        rows[m] = sorted([(enc.symbol_token_id(s), math.log(p))
                          for s, p in fixtures[field].items()], key=lambda x: -x[1])
    response = SimpleNamespace(input_tokens=len(rows), topk_prompt_logprobs=rows)
    lp = _field_logprobs(enc, encoded, response)["logprobs"]
    print("\nSynthetic probabilities only / no model inference")
    for t in (1, 2):
        result = _build_decisions(RECORD, encoded, lp, t)
        p = result["refund"]["p_yes"]
        assert result["refund"]["prediction"] == "yes"
        assert np.isclose(p, .9 if t == 1 else .75)
        if t == 1:
            assert np.isclose(result["urgency"]["expected_score"], 1.5)
            assert result["urgency"]["prediction"] == "2"
        route = "auto-tag" if p >= .8 else "review"
        print(f"T={t}   P(yes)={p:.1%}   best=yes   threshold=80%   action={route}")

    # 8 个模拟二分类样本都给 yes 90%，其中 6 个真实标签为 yes。
    # 只演示拟合，不能用这 8 个样本估计泛化表现。
    demo = [(np.log([.05, .45]), y) for y in [1]*6 + [0]*2]
    fitted = fit_temperature(demo)
    before, after = mean_nll(demo, 1), mean_nll(demo, fitted)
    assert np.isclose(fitted, 2.) and after < before
    assert np.isclose(softmax(demo[0][0], fitted)[1], .75)
    print(f"PASS   6/8 yes   fitted T={fitted:.4f}   calibration NLL={before:.4f} -> {after:.4f}")


if __name__ == "__main__":
    encoder = Encoder(AutoTokenizer.from_pretrained(MODEL, revision=REVISION))
    check_probabilities(encoder, check_positions(encoder))
