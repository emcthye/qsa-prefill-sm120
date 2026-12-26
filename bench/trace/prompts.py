"""Build the long prompts of the server test from LongBench-v2: real documents with a question about each.

Each prompt is one LongBench-v2 item in the benchmark's own zero-shot template. Its document is cut in the middle, the
benchmark's own rule, so that the whole chat prompt is about `target` tokens. Items whose document is too short to fill
the prompt are skipped, so every user carries about the same number of tokens.
Data: bench/trace/fetch_longbench.sh. Used by bench/e2e/load.py and bench/e2e/correctness/client.py.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "longbench-v2" / "data.json"

# LongBench-v2's zero-shot prompt (its pred.py template), unchanged.
TEMPLATE = """Please read the following text and answer the question below.

<text>
$DOC$
</text>

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Format your response as follows: "The correct answer is (insert answer here)"."""


def chat_ids(tok, text):
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True,
                                  return_dict=True)["input_ids"]
    return ids[0] if ids and isinstance(ids[0], list) else list(ids)


def fill(item, doc):
    return (TEMPLATE.replace("$DOC$", doc).replace("$Q$", item["question"]).replace("$C_A$", item["choice_A"])
            .replace("$C_B$", item["choice_B"]).replace("$C_C$", item["choice_C"]).replace("$C_D$", item["choice_D"]))


def build_prompts(tok, n, target):
    items = sorted(json.loads(DATA.read_text()), key=lambda x: x["_id"])
    out = []
    for it in items:
        overhead = len(chat_ids(tok, fill(it, "")))
        budget = target - overhead
        doc = tok.encode(it["context"], add_special_tokens=False)
        if len(doc) < budget:  # only documents long enough to fill the prompt, so every user carries ~target tokens
            continue
        doc = doc[: budget // 2] + doc[len(doc) - (budget - budget // 2):]  # LongBench-v2: cut the middle
        ids = chat_ids(tok, fill(it, tok.decode(doc)))
        out.append({"id": it["_id"], "domain": it["domain"], "sub_domain": it["sub_domain"], "ids": ids})
        if len(out) == n:
            return out
    raise SystemExit(f"only {len(out)} LongBench-v2 items reach {target} tokens")
