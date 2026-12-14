"""Per-prompt logic of the runner, free of Modal so it runs on CPU in tests.

`logprob_row` does one forward pass, reads the label probabilities (schema v5), then generates
up to 8 tokens greedily and parses them. `sampled_rows` draws n samples. `run_prompts` loops
over pending (prompt_id, sample_idx) pairs and hands parts of about 100 rows to a writer.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import time
import zlib
from typing import Callable, Iterable

from src.check_templates import messages_for
from src.make_prompts import LABELS
from src.parse_answer import PARSER_VERSION, classify, parse

SCHEMA_VERSION = 5
PART_SIZE = 100
GREEDY_MAX_NEW_TOKENS = 8


def now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def label_token_ids(tokenizer, labels=LABELS) -> dict[str, dict[str, int | None]]:
    out = {}
    for lab in labels:
        forms = {}
        for name, t in (("bare", lab), ("spaced", " " + lab)):
            ids = tokenizer.encode(t, add_special_tokens=False)
            forms[name] = int(ids[0]) if len(ids) == 1 else None
        out[lab] = forms
    return out


def greedy_config(tokenizer):
    """Greedy, built from scratch (never from the model's generation_config.json)."""
    from transformers import GenerationConfig

    return GenerationConfig(
        do_sample=False, max_new_tokens=GREEDY_MAX_NEW_TOKENS, repetition_penalty=1.0,
        temperature=1.0, top_p=1.0, top_k=0, num_beams=1,
        eos_token_id=stop_ids(tokenizer), pad_token_id=pad_id(tokenizer),
    )


def sampled_config(tokenizer, max_new_tokens: int):
    from transformers import GenerationConfig

    return GenerationConfig(
        do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=max_new_tokens,
        repetition_penalty=1.0, num_beams=1,
        eos_token_id=stop_ids(tokenizer), pad_token_id=pad_id(tokenizer),
    )


THINK_MAX_NEW_TOKENS = 2048
THINK_END = "</think>"


def thinking_config(tokenizer, max_new_tokens: int = THINK_MAX_NEW_TOKENS):
    """The thinking-on check (handbook v8, robustness table): temperature 1.0, top-p 0.95,
    top-k 20, up to 2,048 tokens, stopping at the closing </think> or end of turn."""
    from transformers import GenerationConfig

    end = tokenizer.convert_tokens_to_ids(THINK_END)
    return GenerationConfig(
        do_sample=True, temperature=1.0, top_p=0.95, top_k=20, max_new_tokens=max_new_tokens,
        repetition_penalty=1.0, num_beams=1,
        eos_token_id=sorted(set(stop_ids(tokenizer) + ([end] if isinstance(end, int) and end >= 0 else []))),
        pad_token_id=pad_id(tokenizer),
    )


def stop_ids(tokenizer) -> list[int]:
    ids = []
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tokenizer.convert_tokens_to_ids(t) if hasattr(tokenizer, "convert_tokens_to_ids") else None
        if isinstance(i, int) and i >= 0 and i != getattr(tokenizer, "unk_token_id", None):
            ids.append(i)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        ids.append(int(tokenizer.eos_token_id))
    return sorted(set(ids))


def pad_id(tokenizer) -> int | None:
    p = getattr(tokenizer, "pad_token_id", None)
    return p if p is not None else (stop_ids(tokenizer) or [None])[0]


def sample_seed(run_seed: int, prompt_id: str, sample_idx: int) -> int:
    return zlib.crc32(f"{run_seed}/{prompt_id}/{sample_idx}".encode()) & 0x7FFFFFFF


def encode(processor, text: str, system_prompt: str | None, device, thinking: bool = False):
    rendered = processor.apply_chat_template(
        messages_for(text, system_prompt), tokenize=False, add_generation_prompt=True,
        enable_thinking=thinking,
    )
    inputs = processor(text=[rendered], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    return rendered, inputs


def base_row(prompt: dict, ctx: dict, sample_idx: int, seed, input_ids: list[int]) -> dict:
    if sha256_text(prompt["text"]) != prompt["prompt_sha256"]:
        raise ValueError(f"{prompt['prompt_id']}: prompt_sha256 doesn't match its text")
    sp = ctx.get("system_prompt")
    return {
        "schema_version": SCHEMA_VERSION,
        "prompt_id": prompt["prompt_id"],
        "sample_idx": sample_idx,
        "seed": seed,
        "prompt_sha256": prompt["prompt_sha256"],
        "input_ids_sha256": ids_sha256(input_ids),
        "system_prompt_sha256": sha256_text(sp) if sp else None,
        "model": ctx["model"],
        "revision": ctx["revision"],
        "condition": prompt["condition"],
        "method": ctx["method"],
        "item_set": prompt["item_set"],
        "item_id": prompt["item_id"],
        "battery_id": prompt.get("battery_id"),
        "label_type": "letter",
        "wording": prompt["wording"],
        "ordering": prompt["ordering"],
        "option_order": list(prompt["option_order"]),
        "labels": list(prompt["labels"]),
        "thinking": bool(ctx.get("thinking", False)),
        "created_at": now(),
    }


def label_fields(logits, prompt: dict, label_ids: dict, tokenizer) -> dict:
    """label_token_logprobs, label_probs_raw, valid_mass, probs (by option code), top_tokens."""
    import torch

    logprobs = torch.log_softmax(logits.detach().to("cpu", torch.float32), dim=-1)
    tlp: dict[str, dict[str, float]] = {}
    raw: dict[str, float] = {}
    for lab in prompt["labels"]:
        ids = sorted({i for i in label_ids[lab].values() if i is not None})
        tlp[lab] = {str(i): float(logprobs[i].item()) for i in ids}
        raw[lab] = float(sum(math.exp(v) for v in tlp[lab].values()))
    valid = float(sum(raw.values()))
    probs = {code: raw[lab] / valid for lab, code in zip(prompt["labels"], prompt["option_order"])}
    p = logprobs.exp()
    vals, idx = torch.topk(p, 10)
    top = [[int(i), tokenizer.decode([int(i)]), float(v)] for i, v in zip(idx.tolist(), vals.tolist())]
    return {"label_token_logprobs": tlp, "label_probs_raw": raw, "valid_mass": valid,
            "probs": probs, "top_tokens": top}


def logprob_row(processor, model, prompt: dict, ctx: dict) -> tuple[dict, dict]:
    """One schema-v5 logprob row, plus diagnostics (not schema fields)."""
    import torch

    tok = processor.tokenizer
    _, inputs = encode(processor, prompt["text"], ctx.get("system_prompt"), model.device)
    input_ids = inputs["input_ids"][0].tolist()
    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1]
        gen = model.generate(**inputs, generation_config=ctx["gen_config"])
    new = [int(i) for i in gen[0, len(input_ids):].tolist()]
    text = tok.decode(new, skip_special_tokens=False)
    row = base_row(prompt, ctx, 0, None, input_ids)
    row.update(label_fields(logits, prompt, ctx["label_ids"], tok))
    row["greedy_token_ids"] = new
    row["greedy_text"] = text
    row["greedy_parsed"] = parse(text, prompt["labels"], prompt["option_order"])
    diag = {"first_is_argmax": bool(new) and new[0] == int(torch.argmax(logits).item()),
            "other_number": classify(text, prompt["labels"])[0] == "other_number"}
    return row, diag


def generate_samples(model, inputs: dict, cfg, ctx: dict, prompt_id: str, idxs: list[int],
                     stops: set[int]) -> list[tuple[int, list[int]]]:
    """(seed, new token ids) per sample index. One seeded generate per sample, or, with
    ctx["batch_samples"], all of a prompt's samples in one generate (num_return_sequences) seeded
    from the first sample's seed, each sequence cut after its first stop token (drops padding)."""
    import torch

    n_in = inputs["input_ids"].shape[1]

    def seeded(seed):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def cut(ids):
        ids = [int(i) for i in ids]
        for j, i in enumerate(ids):
            if i in stops:
                return ids[: j + 1]
        return ids

    if ctx.get("batch_samples") and len(idxs) > 1:
        seed = sample_seed(ctx["run_seed"], prompt_id, idxs[0])
        seeded(seed)
        with torch.inference_mode():
            gen = model.generate(**inputs, generation_config=cfg, num_return_sequences=len(idxs))
        return [(seed, cut(gen[j, n_in:].tolist())) for j in range(len(idxs))]
    out = []
    for s in idxs:
        seed = sample_seed(ctx["run_seed"], prompt_id, s)
        seeded(seed)
        with torch.inference_mode():
            gen = model.generate(**inputs, generation_config=cfg)
        out.append((seed, cut(gen[0, n_in:].tolist())))
    return out


def sampled_rows(processor, model, prompt: dict, ctx: dict, sample_idxs: Iterable[int]) -> list[dict]:
    tok = processor.tokenizer
    _, inputs = encode(processor, prompt["text"], ctx.get("system_prompt"), model.device)
    input_ids = inputs["input_ids"][0].tolist()
    cfg = ctx["gen_config"]
    idxs = list(sample_idxs)
    rows = []
    for s, (seed, new) in zip(idxs, generate_samples(model, inputs, cfg, ctx, prompt["prompt_id"], idxs,
                                                     set(stop_ids(tok)))):
        text = tok.decode(new, skip_special_tokens=False)
        p = parse(text, prompt["labels"], prompt["option_order"])
        row = base_row(prompt, ctx, s, seed, input_ids)
        row.update({
            "sampling": {"temperature": cfg.temperature, "top_p": cfg.top_p,
                         "top_k": None if not cfg.top_k else cfg.top_k,
                         "max_new_tokens": cfg.max_new_tokens},
            "response_text": text,
            "parsed": "invalid" if p == "other" else p,
            "thinking_text": None,
            "n_thinking_tokens": None,
        })
        if ctx.get("batch_samples"):
            row["batched_samples"] = True
        rows.append(row)
    return rows


def thinking_rows(processor, model, prompt: dict, ctx: dict, sample_idxs: Iterable[int]) -> list[dict]:
    """The thinking-on check: per sample, render with enable_thinking=True, sample a think block
    (thinking_config), add the closing </think> if the model didn't write it, then the "\n\n"
    the template puts after it, and read the label probabilities in one forward pass, followed by
    up to 8 greedy tokens. One logprob row per sample (schema v5, `thinking` condition)."""
    import torch

    tok = processor.tokenizer
    _, inputs = encode(processor, prompt["text"], ctx.get("system_prompt"), model.device, thinking=True)
    input_ids = inputs["input_ids"][0].tolist()
    end_id = tok.convert_tokens_to_ids(THINK_END)
    stops = set(stop_ids(tok))
    tail = tok.encode("\n\n", add_special_tokens=False)
    rows = []
    idxs = list(sample_idxs)
    for s, (seed, new) in zip(idxs, generate_samples(model, inputs, ctx["think_config"], ctx, prompt["prompt_id"],
                                                     idxs, stops | {end_id})):
        if end_id in new:
            think = new[: new.index(end_id)]
            closed_by_runner = False
        else:
            think = [i for i in new if i not in stops]
            closed_by_runner = True
        cont = think + tok.encode("\n", add_special_tokens=False) * closed_by_runner + [end_id] + tail
        ids = torch.tensor([input_ids + cont], device=model.device)
        att = torch.ones_like(ids)
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=att).logits[0, -1]
            g = model.generate(input_ids=ids, attention_mask=att, generation_config=ctx["gen_config"])
        greedy = [int(i) for i in g[0, ids.shape[1]:].tolist()]
        text = tok.decode(greedy, skip_special_tokens=False)
        row = base_row(prompt, ctx, s, seed, input_ids)
        row.update(label_fields(logits, prompt, ctx["label_ids"], tok))
        row["greedy_token_ids"] = greedy
        row["greedy_text"] = text
        row["greedy_parsed"] = parse(text, prompt["labels"], prompt["option_order"])
        row["thinking_text"] = tok.decode(think, skip_special_tokens=False)
        row["n_thinking_tokens"] = len(think)
        row["think_closed_by_runner"] = closed_by_runner
        if ctx.get("batch_samples"):
            row["batched_samples"] = True
        rows.append(row)
    return rows


def pending(prompts: list[dict], done: set[tuple[str, int]], n_samples: int = 1):
    """(prompt, [sample_idx...]) still to run, in the order given."""
    for p in prompts:
        todo = [s for s in range(n_samples) if (p["prompt_id"], s) not in done]
        if todo:
            yield p, todo


def done_keys(lines: Iterable[str]) -> set[tuple[str, int]]:
    out = set()
    for ln in lines:
        if ln.strip():
            r = json.loads(ln)
            out.add((r["prompt_id"], int(r["sample_idx"])))
    return out


def run_prompts(processor, model, prompts: list[dict], ctx: dict, done: set,
                write_part: Callable[[list[dict]], None], part_size: int = PART_SIZE) -> dict:
    """Run every pending prompt, writing parts of about `part_size` rows. Returns stats."""
    n_samples = ctx.get("n_samples", 1) if ctx["method"] == "sampled" or ctx.get("thinking") else 1
    buf, stats = [], {"n_rows": 0, "n_prompts": 0, "seconds": 0.0, "first_not_argmax": 0,
                      "other_number": 0}
    t0 = time.time()
    for p, idxs in pending(prompts, done, n_samples):
        if ctx["method"] == "logprob" and ctx.get("thinking"):
            rows = thinking_rows(processor, model, p, ctx, idxs)
        elif ctx["method"] == "logprob":
            row, diag = logprob_row(processor, model, p, ctx)
            rows = [row]
            stats["first_not_argmax"] += int(not diag["first_is_argmax"])
            stats["other_number"] += int(diag["other_number"])
        elif ctx["method"] == "sampled":
            rows = sampled_rows(processor, model, p, ctx, idxs)
        else:
            raise ValueError(f"unknown method {ctx['method']}")
        buf += rows
        stats["n_rows"] += len(rows)
        stats["n_prompts"] += 1
        if len(buf) >= part_size:
            write_part(buf)
            buf = []
    if buf:
        write_part(buf)
    stats["seconds"] = time.time() - t0
    stats["seconds_per_prompt"] = stats["seconds"] / stats["n_prompts"] if stats["n_prompts"] else None
    stats["parser_version"] = PARSER_VERSION
    return stats
