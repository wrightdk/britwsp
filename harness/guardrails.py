"""Server-side AST & static guardrails for the gradient-free WSP REPL.

Rejects any code attempting:
  1. Gradient computation, autograd, or PyTorch optimizers (`backward`, `autograd`, `torch.optim`, etc.)
  2. Network/subprocess escapes (`socket`, `urllib`, `requests`, `httpx`, `subprocess`, `os.system`, etc.)
  3. Dynamic obfuscation (`__import__`, `importlib`) targeting forbidden modules
  4. Out-of-sandbox path references (`eval/frozen`, `val_pilot`, `/Users/dan`, etc.)
"""

from __future__ import annotations

import ast
import re

FORBIDDEN_IDENTIFIERS = frozenset(
    {
        "backward",
        "autograd",
        "requires_grad",
        "requires_grad_",
        "enable_grad",
        "set_grad_enabled",
        "grad_fn",
        "gradcheck",
        "gradgradcheck",
        "jacrev",
        "jacfwd",
        "vjp",
        "jvp",
        "optim",
    }
)

FORBIDDEN_MODULES = frozenset(
    {
        "torch.autograd",
        "torch.optim",
        "torch.func",
        "functorch",
        "subprocess",
        "socket",
        "urllib",
        "urllib3",
        "requests",
        "httpx",
        "httpx2",
        "aiohttp",
        "http",
        "ftplib",
        "smtplib",
        "telnetlib",
        "webbrowser",
        "ctypes",
        "importlib",
    }
)

FORBIDDEN_CALL_NAMES = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "breakpoint",
    }
)

FORBIDDEN_OS_ATTRS = frozenset(
    {
        "system",
        "popen",
        "spawn",
        "spawnl",
        "spawnv",
        "execv",
        "execl",
        "execve",
        "fork",
        "kill",
    }
)

# Regex backstop for string-obfuscated / attribute tricks
FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("gradient/autograd keyword", re.compile(r"\b(backward|autograd|torch\.optim|requires_grad|enable_grad|set_grad_enabled)\b")),
    ("forbidden path reference", re.compile(r"(eval/frozen|val_pilot|items_v1\.csv|distributions\.parquet|blind\.yaml|/Users/dan)", re.IGNORECASE)),
]


def validate_repl_code(code: str) -> list[str]:
    """Return a list of violation descriptions; empty list means code is allowed."""
    violations: list[str] = []

    if not isinstance(code, str) or not code.strip():
        return ["Empty code submission"]

    # 1. Regex backstop on raw source
    for label, pat in FORBIDDEN_PATTERNS:
        m = pat.search(code)
        if m:
            violations.append(f"Rejected ({label}): matched {m.group(0)!r}")

    # 2. AST structural inspection
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                root_mod = mod.split(".")[0]
                if mod in FORBIDDEN_MODULES or root_mod in FORBIDDEN_MODULES:
                    violations.append(f"Rejected import of forbidden module: {mod!r}")

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_mod = mod.split(".")[0]
            if mod in FORBIDDEN_MODULES or root_mod in FORBIDDEN_MODULES:
                violations.append(f"Rejected from-import of forbidden module: {mod!r}")
            for alias in node.names:
                full = f"{mod}.{alias.name}" if mod else alias.name
                if full in FORBIDDEN_MODULES or alias.name in FORBIDDEN_IDENTIFIERS:
                    violations.append(f"Rejected import of forbidden symbol: {full!r}")

        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_IDENTIFIERS:
                violations.append(f"Rejected forbidden identifier: {node.id!r}")
            if node.id in FORBIDDEN_CALL_NAMES:
                violations.append(f"Rejected forbidden builtin: {node.id!r}")

        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_IDENTIFIERS:
                violations.append(f"Rejected forbidden attribute: .{node.attr}")
            if node.attr in FORBIDDEN_OS_ATTRS and isinstance(node.value, ast.Name) and node.value.id == "os":
                violations.append(f"Rejected forbidden os call: os.{node.attr}")
            # Block getattr(..., "backward") style tricks on torch/os
            if node.attr in ("__subclasses__", "__globals__", "__builtins__", "__import__"):
                violations.append(f"Rejected restricted dunder attribute: .{node.attr}")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("getattr", "setattr"):
                for arg in node.args[1:2]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if arg.value in FORBIDDEN_IDENTIFIERS or arg.value in FORBIDDEN_OS_ATTRS:
                            violations.append(f"Rejected dynamic access to forbidden attr: {arg.value!r}")

    # Deduplicate while preserving order
    return list(dict.fromkeys(violations))
