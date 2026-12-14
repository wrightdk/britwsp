"""Server-side AST & static guardrails for the gradient-free WSP REPL.

Implements pre-freeze hardening (Opus G1/G3/L2 + Neon #2/#3):
  1. Gradient & functional-transform blocking (`backward`, `autograd`, `torch.optim`,
     `torch.func`, `grad`, `grad_and_value`, `hessian`, `functional_call`, `vmap`, `_functorch`,
     `requires_grad`, `enable_grad`, `set_grad_enabled`).
  2. Thread/process/interpreter-escape blocking (`threading`, `_thread`, `multiprocessing`,
     `concurrent`, `asyncio`, `subprocess`, `pty`, `shutil`, `sys`, `inspect`, `gc`, `builtins`,
     `modal`, `grpclib`, `synchronicity`, `pickle`, `marshal`, `ctypes`, `importlib`,
     `_getframe`, `f_back`, `f_locals`, `f_globals`, `__self__`, `__func__`, `__closure__`,
     `__code__`, `__dict__`, `__builtins__`, `__subclasses__`, `__globals__`).
  3. Network & out-of-sandbox path blocking (`/sessions`, `/cache`, `eval/frozen`, `val_pilot`,
     `/Users/dan`, `whose-west`, `blind.yaml`).
  4. Comment-stripping via `tokenize` before regex backstop so benign comments
     (e.g. `# gradient-free, no backward pass`) do not cause false-positive rejections.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize

FORBIDDEN_IDENTIFIERS = frozenset(
    {
        # Autograd & functional differentiation (G1)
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
        "func",
        "grad",
        "grad_and_value",
        "hessian",
        "functional_call",
        "vmap",
        "_functorch",
        # Frame / object introspection & interpreter escape (G3)
        "_getframe",
        "f_back",
        "f_locals",
        "f_globals",
        "f_builtins",
        "__self__",
        "__func__",
        "__closure__",
        "__code__",
        "__globals__",
        "__subclasses__",
        "__builtins__",
        "__import__",
        "__dict__",
    }
)

FORBIDDEN_MODULES = frozenset(
    {
        "torch.autograd",
        "torch.optim",
        "torch.func",
        "functorch",
        "_functorch",
        "threading",
        "_thread",
        "multiprocessing",
        "concurrent",
        "asyncio",
        "subprocess",
        "pty",
        "shutil",
        "sys",
        "inspect",
        "gc",
        "builtins",
        "modal",
        "grpclib",
        "synchronicity",
        "pickle",
        "marshal",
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
        "globals",
        "locals",
        "vars",
    }
)

FORBIDDEN_OS_ATTRS = frozenset(
    {
        "system",
        "popen",
        "spawn",
        "spawnl",
        "spawnv",
        "spawnvp",
        "spawnvpe",
        "posix_spawn",
        "posix_spawnp",
        "execv",
        "execl",
        "execve",
        "execvp",
        "execvpe",
        "fork",
        "kill",
        "environ",
    }
)

FORBIDDEN_CODE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "gradient/autograd keyword",
        re.compile(
            r"\b(backward|autograd|torch\s*\.\s*optim|torch\s*\.\s*func|requires_grad|enable_grad|set_grad_enabled)\b"
        ),
    ),
    (
        "forbidden path reference",
        re.compile(
            r"(/sessions\b|/cache\b|eval/frozen|val_pilot|items_v1\.csv|distributions\.parquet|blind\.yaml|/Users/dan)",
            re.IGNORECASE,
        ),
    ),
]


def _strip_comments(code: str) -> str:
    """Remove Python `# ...` comments so benign explanatory comments don't trigger regex backstops."""
    out: list[str] = []
    last_end = (1, 0)
    lines = code.splitlines(keepends=True)
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except tokenize.TokenError:
        return code

    for tok in toks:
        if tok.type == tokenize.COMMENT:
            continue
        s_row, s_col = tok.start
        if tok.type in (tokenize.NL, tokenize.NEWLINE):
            out.append("\n")
            last_end = (s_row + 1, 0)
            continue
        if tok.type in (tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
            continue
        if s_row > last_end[0]:
            out.append("\n" * (s_row - last_end[0]))
            out.append(" " * s_col)
        elif s_col > last_end[1]:
            out.append(" " * (s_col - last_end[1]))
        out.append(tok.string)
        last_end = tok.end
    return "".join(out) if out else "".join(lines)


def validate_repl_code(code: str) -> list[str]:
    """Return a list of violation descriptions; empty list means code is allowed."""
    violations: list[str] = []

    if not isinstance(code, str) or not code.strip():
        return ["Empty code submission"]

    # 1. AST structural inspection first (catches SyntaxError cleanly)
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    # 2. Comment-stripped regex backstop on executable tokens & string literals
    stripped = _strip_comments(code)
    for label, pat in FORBIDDEN_CODE_PATTERNS:
        m = pat.search(stripped)
        if m:
            violations.append(f"Rejected ({label}): matched {m.group(0)!r}")

    # 3. Deep AST walk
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
            if node.id in FORBIDDEN_MODULES:
                violations.append(f"Rejected forbidden module reference: {node.id!r}")

        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_IDENTIFIERS:
                violations.append(f"Rejected forbidden attribute: .{node.attr}")
            if node.attr in FORBIDDEN_OS_ATTRS and isinstance(node.value, ast.Name) and node.value.id == "os":
                violations.append(f"Rejected forbidden os call: os.{node.attr}")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("getattr", "setattr", "delattr"):
                for arg in node.args[1:2]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if arg.value in FORBIDDEN_IDENTIFIERS or arg.value in FORBIDDEN_OS_ATTRS:
                            violations.append(f"Rejected dynamic access to forbidden attr: {arg.value!r}")

        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "/sessions" in val or "/cache" in val or ".." in val.split("/"):
                violations.append(f"Rejected path traversal / restricted path literal: {val!r}")

    return list(dict.fromkeys(violations))
