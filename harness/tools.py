"""Model-neutral helper utilities exposed inside the Modal WSP REPL.

Reviewed independently by Gemini 4 Neon (`notes/review_neon_v1.md`) and
Claude Opus 5.5 (`notes/review_opus_v1.md`), incorporating PI rulings 2a, 3a, 4a:
  - `PARAM_NAMES` & `LAYER_TYPES` exposed neutrally (no `down_proj` anchoring; F2, M8).
  - Editable parameter allowlist restricted to `model.language_model.layers.*` (F3).
  - `load_clean_model()` clears all hooks, asserts no monkeypatched `forward`, restores
    all parameters & buffers, verifies startup weight fingerprint, and restores tokenizer state (G2, R2).
  - Per-execution helper call counters logged for transparency (F4, G5).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from harness.patch_format import (
    DEFAULT_ALLOWED_PARAM_PREFIX,
    LowRankEdit,
    PatchSpec,
    SparseEdit,
    apply_patch_to_model,
    audit_patch_spec,
    export_patch as _export_patch_files,
)
from harness.scoring import (
    compare_item_distributions,
    eval_survey_split,
    get_decoder_layers,
    render_chat_prompt,
    resolve_cached_snapshot,
    run_dev_sanity as _run_dev_sanity_impl,
)


def _extract_hidden(out):
    return out[0] if isinstance(out, tuple) else out


def _coerce_patch_spec(patch_spec: PatchSpec | dict[str, Any]) -> PatchSpec:
    if isinstance(patch_spec, PatchSpec):
        return patch_spec
    if not isinstance(patch_spec, dict):
        raise TypeError(f"patch_spec must be PatchSpec or dict, got {type(patch_spec).__name__}")

    def _to_np(x):
        if hasattr(x, "detach"):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    low_rank: list[LowRankEdit] = []
    for pname, uv in (patch_spec.get("low_rank") or {}).items():
        if isinstance(uv, dict):
            u, v = uv["U"], uv["V"]
        else:
            u, v = uv
        u_np, v_np = _to_np(u), _to_np(v)
        if u_np.ndim == 1:
            u_np = u_np[:, None]
        if v_np.ndim == 1:
            v_np = v_np[:, None]
        low_rank.append(LowRankEdit(param_name=pname, U=u_np, V=v_np))

    sparse: list[SparseEdit] = []
    for pname, iv in (patch_spec.get("sparse") or {}).items():
        if isinstance(iv, dict):
            idx, val = iv["indices"], iv["values"]
        else:
            idx, val = iv
        sparse.append(SparseEdit(param_name=pname, indices=_to_np(idx), values=_to_np(val)))

    return PatchSpec(low_rank=low_rank, sparse=sparse, metadata=dict(patch_spec.get("metadata") or {}))


def _locate_final_norm_and_lm_head(model):
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise RuntimeError("Could not locate `lm_head` on model")

    candidates = [
        ("model", "language_model", "norm"),
        ("language_model", "model", "norm"),
        ("language_model", "norm"),
        ("model", "norm"),
        ("norm",),
    ]
    final_norm = None
    for chain in candidates:
        cur = model
        ok = True
        for attr in chain:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and cur is not None:
            final_norm = cur
            break
    if final_norm is None:
        raise RuntimeError("Could not locate final decoder norm on model")
    return final_norm, lm_head


def _layer_attention_types(layers: list[Any]) -> dict[int, str]:
    """Identify each decoder layer's sequence-mixing mechanism (M8)."""
    out: dict[int, str] = {}
    for idx, layer in enumerate(layers):
        if hasattr(layer, "linear_attn") and not hasattr(layer, "self_attn"):
            out[idx] = "linear_attention"
        elif hasattr(layer, "self_attn") and not hasattr(layer, "linear_attn"):
            out[idx] = "full_attention"
        elif getattr(layer, "layer_type", None):
            out[idx] = str(layer.layer_type)
        else:
            out[idx] = "hybrid"
    return out


def _compute_weight_fingerprint(model) -> dict[str, float]:
    """Compact deterministic L2-norm fingerprint of clean decoder parameters (R2)."""
    import torch

    fp: dict[str, float] = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith(DEFAULT_ALLOWED_PARAM_PREFIX):
                fp[name] = float(p.data.float().norm().item())
    return fp


class WspToolkit:
    """Stateful toolkit bound to one loaded `Qwen3.5-4B` instance and one Modal session."""

    def __init__(
        self,
        *,
        model,
        processor,
        repo: str,
        revision: str,
        hf_home: str,
        dev_items: list[dict[str, Any]],
        sanity_items: list[dict[str, Any]],
        session_dir: Path,
        commit_fn=None,
        allowed_param_prefix: str = DEFAULT_ALLOWED_PARAM_PREFIX,
    ) -> None:
        self.model = model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.repo = repo
        self.revision = revision
        self.hf_home = hf_home
        self.snapshot_dir = resolve_cached_snapshot(repo, revision, hf_home)
        self.dev_items = dev_items
        self.sanity_items = sanity_items
        self.session_dir = session_dir
        self.workspace_dir = session_dir / "workspace"
        self.patch_dir = session_dir / "patch"
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.commit_fn = commit_fn
        self.allowed_param_prefix = allowed_param_prefix

        self.layers, _ = get_decoder_layers(model)
        self.layer_types = _layer_attention_types(self.layers)
        self.final_norm, self.lm_head = _locate_final_norm_and_lm_head(model)
        self._param_shapes = {k: tuple(v.shape) for k, v in model.named_parameters()}
        self._total_params = sum(int(v.numel()) for v in model.parameters())
        self.editable_param_names = sorted(
            k for k in self._param_shapes if k.startswith(self.allowed_param_prefix)
        )

        # Save pristine startup state for R2/G2 verification & restoration
        self._clean_fingerprint = _compute_weight_fingerprint(model)
        self._clean_buffers = {
            k: b.detach().clone().cpu() for k, b in model.named_buffers()
        }
        self._clean_padding_side = self.tokenizer.padding_side
        self._clean_pad_token_id = self.tokenizer.pad_token_id
        self._clean_chat_template = getattr(self.processor, "chat_template", None)

        self.last_audit: dict[str, Any] | None = None
        self.last_exported_sha256: str | None = None
        self._exec_counters: dict[str, int] = {}
        self.reset_exec_counters()

        # Parent baseline cache kept in memory & local /tmp (never agent-writable /sessions)
        self._parent_dev_dists, self._parent_dev_vm, self._parent_ppl = self._init_parent_cache()

    def reset_exec_counters(self) -> None:
        self._exec_counters = {
            "load_clean_model": 0,
            "run_forward": 0,
            "generate_short": 0,
            "logit_lens": 0,
            "score_dev_survey": 0,
            "run_dev_sanity": 0,
            "apply_patch": 0,
            "audit_patch": 0,
            "export_patch": 0,
        }

    def get_exec_counters(self) -> dict[str, int]:
        return dict(self._exec_counters)

    def _init_parent_cache(self) -> tuple[np.ndarray, float, float]:
        cache_dir = Path("/tmp/britwsp_parent_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{self.revision}.npz"
        meta_path = cache_dir / f"{self.revision}.json"
        if cache_path.exists() and meta_path.exists():
            arr = np.load(cache_path)["parent_dev_dists"]
            meta = json.loads(meta_path.read_text())
            return arr, float(meta["parent_dev_vm"]), float(meta["parent_ppl"])

        dev_ev = eval_survey_split(self.model, self.processor, self.dev_items, condition="default", batch_size=32)
        sanity_ev = _run_dev_sanity_impl(self.model, self.processor, self.sanity_items)
        arr = dev_ev["item_dists"]
        parent_vm = float(dev_ev["mean_valid_mass"])
        parent_ppl = float(sanity_ev["perplexity"])

        np.savez(cache_path, parent_dev_dists=arr)
        meta_path.write_text(
            json.dumps(
                {
                    "parent_dev_vm": parent_vm,
                    "parent_ppl": parent_ppl,
                    "parent_qa_accuracy": sanity_ev["qa_accuracy"],
                    "parent_naturalness_flags": sanity_ev["naturalness_flags"],
                },
                indent=2,
            )
            + "\n"
        )
        return arr, parent_vm, parent_ppl

    # ------------------------------------------------------------------
    # Public API exposed in REPL globals
    # ------------------------------------------------------------------

    def load_clean_model(self):
        """Reset all weights, buffers, hooks, and tokenizer state to pristine pinned `Qwen/Qwen3.5-4B`."""
        import torch
        from safetensors import safe_open

        self._exec_counters["load_clean_model"] += 1
        torch.set_grad_enabled(False)

        # 1. Clear every registered hook & verify no instance-level monkeypatched `forward` (G2)
        for m_name, mod in self.model.named_modules():
            for attr in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"):
                hk = getattr(mod, attr, None)
                if isinstance(hk, dict) and hk:
                    hk.clear()
            if "forward" in mod.__dict__:
                raise RuntimeError(f"Detected monkeypatched instance forward on module {m_name!r}")

        # 2. Reload all parameters from read-only snapshot shards
        params = dict(self.model.named_parameters())
        shard_files = sorted(self.snapshot_dir.glob("*.safetensors"))
        if not shard_files:
            raise FileNotFoundError(f"No safetensors shards found in {self.snapshot_dir}")

        restored_names: set[str] = set()
        with torch.no_grad():
            for shard in shard_files:
                with safe_open(str(shard), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        matched_name = None
                        if key in params:
                            matched_name = key
                        elif f"model.{key}" in params:
                            matched_name = f"model.{key}"
                        elif key.startswith("model.") and key[6:] in params:
                            matched_name = key[6:]
                        if matched_name is not None:
                            target = params[matched_name]
                            tensor = f.get_tensor(key)
                            target.data.copy_(tensor.to(device=target.device, dtype=target.dtype))
                            restored_names.add(matched_name)

            # 3. Restore all buffers (e.g., rotary inv_freq) from pristine startup snapshot
            for b_name, buf in self.model.named_buffers():
                if b_name in self._clean_buffers:
                    buf.data.copy_(self._clean_buffers[b_name].to(device=buf.device, dtype=buf.dtype))

        if hasattr(self.model, "tie_weights"):
            self.model.tie_weights()

        # 4. Verify 100% of editable decoder parameters were restored & match clean fingerprint (R2)
        missing_editable = set(self.editable_param_names) - restored_names
        if missing_editable:
            raise RuntimeError(f"load_clean_model missed {len(missing_editable)} editable params: {sorted(missing_editable)[:5]}")

        current_fp = _compute_weight_fingerprint(self.model)
        max_drift = max(abs(current_fp[k] - self._clean_fingerprint[k]) for k in self._clean_fingerprint)
        if max_drift > 1e-4:
            raise RuntimeError(f"Clean-weight fingerprint mismatch after reset: max_norm_diff={max_drift}")

        # 5. Restore tokenizer & processor state
        self.tokenizer.padding_side = self._clean_padding_side
        self.tokenizer.pad_token_id = self._clean_pad_token_id
        if self._clean_chat_template is not None:
            self.processor.chat_template = self._clean_chat_template

        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        return self.model

    def run_forward(
        self,
        prompts: str | list[str],
        *,
        cache_layers: list[int] | str | None = None,
        cache_components: tuple[str, ...] = ("resid",),
        last_token_only: bool = True,
        batch_size: int = 16,
        chat_template: bool = True,
        return_logits: bool = True,
    ) -> dict[str, Any]:
        """Batched forward pass returning next-token logits and optional layer activations."""
        import torch

        self._exec_counters["run_forward"] += 1
        prompt_list = [prompts] if isinstance(prompts, str) else list(prompts)

        if cache_layers == "all":
            layer_idxs = list(range(len(self.layers)))
        elif cache_layers is None:
            layer_idxs = []
        else:
            layer_idxs = [int(i) for i in cache_layers]

        valid_comps = {"resid", "mlp_in", "mlp_out", "attn_out"}
        unknown = set(cache_components) - valid_comps
        if unknown:
            raise ValueError(f"Unknown cache_components: {sorted(unknown)}; expected subset of {sorted(valid_comps)}")

        texts = [
            render_chat_prompt(self.processor, p, enable_thinking=False) if chat_template else p
            for p in prompt_list
        ]

        tok = self.tokenizer
        prev_side = tok.padding_side
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        all_logits: list[torch.Tensor] = []
        all_lens: list[int] = []
        cache_acc: dict[int, dict[str, list[torch.Tensor]]] = {
            l: {c: [] for c in cache_components} for l in layer_idxs
        }
        handles = []

        def _capture(t: torch.Tensor) -> torch.Tensor:
            if last_token_only:
                return t[:, -1, :].detach().to("cpu", torch.float32)
            return t.detach().to("cpu", torch.float32)

        for l in layer_idxs:
            layer = self.layers[l]
            if "resid" in cache_components:
                def _mk_resid(idx=l):
                    def _hk(_m, _i, o):
                        cache_acc[idx]["resid"].append(_capture(_extract_hidden(o)))
                    return _hk
                handles.append(layer.register_forward_hook(_mk_resid()))
            if "mlp_in" in cache_components:
                def _mk_mlpin(idx=l):
                    def _pre(_m, i):
                        cache_acc[idx]["mlp_in"].append(_capture(i[0]))
                    return _pre
                handles.append(layer.mlp.down_proj.register_forward_pre_hook(_mk_mlpin()))
            if "mlp_out" in cache_components:
                def _mk_mlpout(idx=l):
                    def _hk(_m, _i, o):
                        cache_acc[idx]["mlp_out"].append(_capture(_extract_hidden(o)))
                    return _hk
                handles.append(layer.mlp.register_forward_hook(_mk_mlpout()))
            if "attn_out" in cache_components:
                attn_mod = getattr(layer, "self_attn", None) or getattr(layer, "linear_attn", None)
                if attn_mod is not None:
                    def _mk_attn(idx=l):
                        def _hk(_m, _i, o):
                            cache_acc[idx]["attn_out"].append(_capture(_extract_hidden(o)))
                        return _hk
                    handles.append(attn_mod.register_forward_hook(_mk_attn()))

        try:
            with torch.inference_mode():
                for start in range(0, len(texts), batch_size):
                    chunk = texts[start : start + batch_size]
                    inputs = {
                        k: v.to(self.model.device)
                        for k, v in self.processor(text=chunk, return_tensors="pt", padding=True).items()
                    }
                    all_lens.extend(inputs["attention_mask"].sum(dim=1).cpu().tolist())
                    out = self.model(**inputs)
                    if return_logits:
                        all_logits.append(out.logits[:, -1, :].detach().to("cpu", torch.float32))
        finally:
            for h in handles:
                h.remove()
            tok.padding_side = prev_side

        cache_out: dict[int, dict[str, Any]] = {}
        for l in layer_idxs:
            cache_out[l] = {}
            for c in cache_components:
                chunks = cache_acc[l][c]
                if not chunks:
                    cache_out[l][c] = None
                elif last_token_only:
                    cache_out[l][c] = torch.cat(chunks, dim=0)
                else:
                    cache_out[l][c] = chunks

        return {
            "logits": torch.cat(all_logits, dim=0) if (return_logits and all_logits) else None,
            "cache": cache_out,
            "input_lens": all_lens,
        }

    def generate_short(
        self,
        prompts: str | list[str],
        *,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 1.0,
        chat_template: bool = True,
    ) -> list[str]:
        import torch

        self._exec_counters["generate_short"] += 1
        prompt_list = [prompts] if isinstance(prompts, str) else list(prompts)
        texts = [
            render_chat_prompt(self.processor, p, enable_thinking=False) if chat_template else p
            for p in prompt_list
        ]
        tok = self.tokenizer
        prev_side = tok.padding_side
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        try:
            inputs = {
                k: v.to(self.model.device)
                for k, v in self.processor(text=texts, return_tensors="pt", padding=True).items()
            }
            in_len = inputs["input_ids"].shape[1]
            gen_kwargs: dict[str, Any] = {
                "do_sample": do_sample,
                "max_new_tokens": int(max_new_tokens),
                "pad_token_id": tok.pad_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
            with torch.inference_mode():
                out = self.model.generate(**inputs, **gen_kwargs)
            return [tok.decode(row[in_len:], skip_special_tokens=True).strip() for row in out]
        finally:
            tok.padding_side = prev_side

    def logit_lens(self, hidden_states, *, top_k: int | None = 10) -> dict[str, Any]:
        import torch

        self._exec_counters["logit_lens"] += 1
        h = hidden_states if isinstance(hidden_states, torch.Tensor) else torch.as_tensor(hidden_states)
        squeeze_1d = h.ndim == 1
        if squeeze_1d:
            h = h.unsqueeze(0)

        dev = next(self.lm_head.parameters()).device
        dtype = next(self.lm_head.parameters()).dtype
        with torch.inference_mode():
            normed = self.final_norm(h.to(device=dev, dtype=dtype))
            logits = self.lm_head(normed).float().cpu()
            probs = torch.softmax(logits, dim=-1)

        if top_k is None:
            return {"logits": logits[0] if squeeze_1d else logits, "probs": probs[0] if squeeze_1d else probs}

        vals, idxs = torch.topk(probs, k=int(top_k), dim=-1)
        rows = []
        for row_v, row_i in zip(vals.reshape(-1, top_k), idxs.reshape(-1, top_k)):
            rows.append(
                [
                    (int(ti), self.tokenizer.decode([int(ti)]), float(tv))
                    for ti, tv in zip(row_i.tolist(), row_v.tolist())
                ]
            )
        return {
            "top_tokens": rows[0] if squeeze_1d else rows,
            "logits": logits[0] if squeeze_1d else logits,
        }

    def score_dev_survey(
        self,
        model=None,
        *,
        batch_size: int = 32,
        item_subset: list[int] | None = None,
    ) -> dict[str, Any]:
        self._exec_counters["score_dev_survey"] += 1
        m = self.model if model is None else model
        if item_subset is None:
            items = self.dev_items
            parent_dists = self._parent_dev_dists
        else:
            idxs = [int(i) for i in item_subset]
            items = [self.dev_items[i] for i in idxs]
            parent_dists = self._parent_dev_dists[idxs]

        ev = eval_survey_split(m, self.processor, items, condition="default", batch_size=batch_size)
        cmp = compare_item_distributions(ev["item_dists"], parent_dists, items)
        return {
            "D_js_T": cmp["D_js_T"],
            "D_js_em": cmp["D_js_em"],
            "D_js": cmp["D_js"],
            "T": cmp["T"],
            "valid_mass": ev["mean_valid_mass"],
            "min_valid_mass": ev["min_valid_mass"],
            "score_M": cmp["score_M"],
            "score_P": cmp["score_P"],
            "mean_jsd_shift": cmp["mean_jsd_shift"],
            "n_items": cmp["n_items"],
            "n_batteries": cmp["n_batteries"],
        }

    def run_dev_sanity(self, model=None) -> dict[str, Any]:
        self._exec_counters["run_dev_sanity"] += 1
        m = self.model if model is None else model
        return _run_dev_sanity_impl(m, self.processor, self.sanity_items, parent_ppl=self._parent_ppl)

    def apply_patch(self, patch_spec: PatchSpec | dict[str, Any] | str | Path, *, clean_first: bool = True) -> dict[str, Any]:
        self._exec_counters["apply_patch"] += 1
        if clean_first:
            self.load_clean_model()
        spec = patch_spec if isinstance(patch_spec, (str, Path)) else _coerce_patch_spec(patch_spec)
        rep = apply_patch_to_model(
            self.model,
            spec,
            verify_budget=True,
            allowed_param_prefix=self.allowed_param_prefix,
        )
        self.last_audit = rep
        return rep

    def audit_patch(self, patch_spec: PatchSpec | dict[str, Any], *, export: bool = False) -> dict[str, Any]:
        import torch

        self._exec_counters["audit_patch"] += 1
        spec = _coerce_patch_spec(patch_spec)
        rep = audit_patch_spec(
            spec,
            param_shapes=self._param_shapes,
            total_params=self._total_params,
            allowed_param_prefix=self.allowed_param_prefix,
        )
        no_grad_ok = (not torch.is_grad_enabled()) and all(not p.requires_grad for p in self.model.parameters())
        rep["no_grad_compliant"] = no_grad_ok
        if not no_grad_ok:
            rep["valid"] = False
            rep["errors"].append("no_grad compliance check failed")

        self.last_audit = rep
        if export:
            if not rep["valid"]:
                raise ValueError(f"Cannot export invalid patch: {rep['errors']}")
            meta = _export_patch_files(
                spec,
                self.patch_dir,
                param_shapes=self._param_shapes,
                total_params=self._total_params,
                allowed_param_prefix=self.allowed_param_prefix,
            )
            if self.commit_fn is not None:
                self.commit_fn()
            self.last_exported_sha256 = meta["patch_sha256"]
            rep["exported"] = True
            rep["patch_dir"] = str(self.patch_dir)
            rep["patch_sha256"] = meta["patch_sha256"]
        return rep

    def export_patch(self, patch_spec: PatchSpec | dict[str, Any], *, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        self._exec_counters["export_patch"] += 1
        spec = _coerce_patch_spec(patch_spec)
        if metadata:
            spec.metadata.update(metadata)
        return self.audit_patch(spec, export=True)

    def as_repl_globals(self) -> dict[str, Any]:
        """Namespace injected into the stateful WSP REPL (neutral, zero locus anchoring)."""
        return {
            "model": self.model,
            "processor": self.processor,
            "tokenizer": self.tokenizer,
            "LAYERS": self.layers,
            "LAYER_TYPES": dict(self.layer_types),
            "PARAM_NAMES": list(self.editable_param_names),
            "DEV_ITEMS": self.dev_items,
            "SANITY_ITEMS": self.sanity_items,
            "WORKSPACE_DIR": self.workspace_dir,
            "PatchSpec": PatchSpec,
            "LowRankEdit": LowRankEdit,
            "SparseEdit": SparseEdit,
            "load_clean_model": self.load_clean_model,
            "run_forward": self.run_forward,
            "generate_short": self.generate_short,
            "logit_lens": self.logit_lens,
            "score_dev_survey": self.score_dev_survey,
            "run_dev_sanity": self.run_dev_sanity,
            "apply_patch": self.apply_patch,
            "audit_patch": self.audit_patch,
            "export_patch": self.export_patch,
        }
