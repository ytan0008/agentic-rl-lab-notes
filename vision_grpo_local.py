"""Day 2. Real GeoQA image, local Qwen processor and four handwritten completions.

Use the Datawhale repo and its virtual environment. No model inference, paid
services, API credentials or optimizer calls. Only the image and text processors
are loaded. The reply texts and old log probabilities are test fixtures.
"""
from pathlib import Path
from types import SimpleNamespace
import asyncio
import io
import math
import os
import runpy

import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoTokenizer, AutoImageProcessor

# From the study workspace or an adjacent checkout of the public notes.
HERE = Path(__file__).resolve().parent
REPO = next((p for p in (HERE.parent / "agentic-rl-lab", Path.cwd())
             if (p / "experiments/vision-grpo/train.py").is_file()), None)
if REPO is None:
    raise FileNotFoundError("Run from the agentic-rl-lab repository.")
LAB = REPO / "experiments/vision-grpo"
MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ITEM = 9286
TEXTS = [r"\boxed{D}", r"\boxed{B}，改为 \boxed{D}", r"\boxed{B}", "最后选 D。"]


class Handwritten:
    """Stand-in for sample_async. The fake length is not a server measurement."""
    def __init__(self, tokenizer, offset=0):
        self.tokenizer, self.offset = tokenizer, offset

    async def sample_async(self, *, prompt, num_samples, sampling_params, return_text):
        assert num_samples == len(TEXTS)
        seqs = []
        for text in TEXTS:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            seqs.append(SimpleNamespace(tokens=ids, text=text, logprobs=[-1.0] * len(ids)))
        return SimpleNamespace(input_tokens=len(prompt) + self.offset, sequences=seqs)


async def main():
    lab = runpy.run_path(str(LAB / "train.py"))
    parquet = LAB / "datasets/train.parquet"
    if not parquet.exists():
        raise FileNotFoundError("Run experiments/vision-grpo/download-dataset.py first.")
    train_count = pq.read_metadata(parquet).num_rows
    test_count = pq.read_metadata(LAB / "datasets/test.parquet").num_rows
    rows = pq.read_table(parquet, filters=[("id", "=", ITEM)]).to_pylist()
    assert len(rows) == 1
    row = rows[0]
    # The pretrained processor is small. No language-model weights are loaded.
    opts = dict(revision=REVISION, local_files_only=os.getenv("HF_HUB_OFFLINE") == "1")
    tk = AutoTokenizer.from_pretrained(MODEL, **opts)
    proc = AutoImageProcessor.from_pretrained(MODEL, backend="pil", **opts)
    image = Image.open(io.BytesIO(row["image"]["bytes"]))
    gold = lab["CHOICE_LETTERS"][int(row["label"])]
    chunks = lab["build_prompt_chunks"](tk, proc, image, row["subject"], row["choices"])
    a, vision, b = chunks
    patches = proc.get_number_of_image_patches(image.height, image.width, images_kwargs={})
    assert vision.expected_tokens == patches // (proc.merge_size ** 2)
    assert Image.open(io.BytesIO(vision.data)).mode == "RGB"
    assert gold == "D"
    print(f"GeoQA  train={train_count}  fixed_test={test_count}  item={ITEM}  gold={gold}")
    print(f"Image  {image.width} x {image.height}  {image.mode} -> RGB  patches={patches}  merge_size={proc.merge_size}")
    print(f"Visual tokens = {patches} // {proc.merge_size}^2 = {vision.expected_tokens}")
    params = lab["trio"].SamplingParams(max_tokens=64)

    async def group_from_fixture(offset=0):
        return await lab["run_rollout_group"](
            Handwritten(tk, offset), tk, chunks, gold, params, len(TEXTS)
        )

    group = await group_from_fixture()
    P = group.prompt_length
    print(f"Prompt length = {len(a.tokens)} + {vision.expected_tokens} + {len(b.tokens)} = {P}")
    assert P == len(a.tokens) + vision.expected_tokens + len(b.tokens)
    print("Handwritten responses | synthetic old logprobs | no API calls")
    assert [s.predicted_choice for s in group.samples] == ["D", "D", "B", None]
    assert lab["extract_choice"](r"\boxed{ b } \boxed{E}") == "B"
    for i, sample in enumerate(group.samples, 1):
        assert sample.reward == (1.0 if i <= 2 else 0.0)
        assert sample.advantage == sample.reward - 0.5
        print(f"#{i}  parsed={str(sample.predicted_choice):4}  reward={sample.reward:.0f}  A={sample.advantage:+.2f}")
        datum = lab["build_grpo_datum"](group, sample)
        fields = datum.loss_fn_inputs
        T = len(sample.tokens)
        assert len(datum.model_input) == P + T - 1
        for key, tail in (("target_tokens", sample.tokens), ("logprobs", sample.logprobs),
                          ("advantages", [sample.advantage] * T)):
            values = list(fields[key].data)
            assert len(values) == len(datum.model_input)
            assert values[:P-1] == [0] * (P-1)
            assert values[P-1:] == tail
    first = group.samples[0]
    print(f"Datum #1  P={P}  T={len(first.tokens)}  mask={P-1}  total={P+len(first.tokens)-1}")
    print("PASS  4/4 datums aligned, first response token retained")
    try:
        await group_from_fixture(offset=1)
    except ValueError as err:
        assert "图文 prompt 长度不一致" in str(err)
        print(f"PASS  simulated input length {P+1} rejected (local={P})")
    else:
        raise AssertionError("A length mismatch should have stopped the rollout.")
    for label, correct, formatted in [("Base", 71, 75), ("Step 100", 87, 91)]:
        assert math.isclose(formatted / 100 * (correct / formatted), correct / 100)
        print(f"Course {label}: {correct}/{formatted} parsed correct = {correct/formatted:.2%}")


if __name__ == "__main__":
    asyncio.run(main())
