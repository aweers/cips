"""Pure arithmetic verification for the Countdown Numbers Game.

Parsing and evaluation are trusted, deterministic computation (no exec of
arbitrary model code), so this runs in-process via direct import rather than
the sandboxed `uv run verify.py` subprocess pattern used by envs that execute
untrusted model-authored programs. Shared by `taskset.py` (grading rollouts,
and extracting a canonical answer from the source dataset's response) and by
the SFT data-prep script.
"""

from __future__ import annotations

import ast
import re
from fractions import Fraction

ARITHMETIC_RE = re.compile(r"^[0-9+\-*/(). \t\n]+$")
"""ASCII-only arithmetic characters: digits, the four operators, parens, whitespace."""

_TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}


def _tag_re(tag: str) -> re.Pattern[str]:
    if tag not in _TAG_RE_CACHE:
        _TAG_RE_CACHE[tag] = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.DOTALL)
    return _TAG_RE_CACHE[tag]


def extract_last_tag(text: str, tag: str) -> str | None:
    """Content of the last well-formed `<tag>...</tag>` block in `text`, or None."""
    matches = _tag_re(tag).findall(text)
    if not matches:
        return None
    content = matches[-1].strip()
    return content or None


def extract_boxed(text: str) -> str | None:
    """Content of the final well-formed ``\\boxed{...}``, or None."""
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    answer_start = start + len("\\boxed{")
    depth = 1
    for index, char in enumerate(text[answer_start:], start=answer_start):
        depth += (char == "{") - (char == "}")
        if depth == 0:
            content = text[answer_start:index].strip()
            return content or None
    return None


def _eval_node(node: ast.AST) -> Fraction | None:
    """Evaluates an arithmetic AST node, enforcing the Countdown rule that every
    intermediate result (including leaves) is a positive integer. Returns None on
    any violation (negative/fractional intermediate, division by zero, disallowed
    node type)."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, int) or isinstance(node.value, bool):
            return None
        return Fraction(node.value) if node.value > 0 else None
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            result = left + right
        elif isinstance(node.op, ast.Sub):
            result = left - right
        elif isinstance(node.op, ast.Mult):
            result = left * right
        elif isinstance(node.op, ast.Div):
            if right == 0:
                return None
            result = left / right
        else:
            return None
        return result if result > 0 and result.denominator == 1 else None
    return None


def _collect_leaves(node: ast.AST) -> list[int] | None:
    """Integer literals used in the expression, in left-to-right order. None if the
    tree contains anything other than integer literals and +-*/ binary ops."""
    if isinstance(node, ast.Expression):
        return _collect_leaves(node.body)
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, int) or isinstance(node.value, bool):
            return None
        return [node.value]
    if isinstance(node, ast.BinOp):
        left = _collect_leaves(node.left)
        right = _collect_leaves(node.right)
        if left is None or right is None:
            return None
        return left + right
    return None


def verify_expression(expr: str, numbers: list[int], target: int) -> bool:
    """True iff `expr` is an ASCII arithmetic expression that: uses only integer
    literals drawn from `numbers` (each at most as many times as it appears —
    a subset, not necessarily all of them), keeps every intermediate result a
    positive integer, and evaluates to exactly `target`."""
    expr = expr.strip()
    if not expr or not ARITHMETIC_RE.match(expr):
        return False
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    leaves = _collect_leaves(tree)
    if not leaves:
        return False
    remaining = list(numbers)
    for leaf in leaves:
        if leaf not in remaining:
            return False
        remaining.remove(leaf)
    result = _eval_node(tree)
    return result is not None and result == target


def extract_boxed_and_verify(text: str, numbers: list[int], target: int) -> str | None:
    """The final boxed expression after Qwen's reasoning block if it verifies."""
    if "<think>" in text and "</think>" not in text:
        return None
    expr = extract_boxed(text.rsplit("</think>", 1)[-1])
    if expr is None or not verify_expression(expr, numbers, target):
        return None
    return expr


def extract_and_verify(text: str, tag: str, numbers: list[int], target: int) -> str | None:
    """The last well-formed `<tag>...</tag>` block in `text` if it verifies
    against `numbers`/`target`, else None."""
    expr = extract_last_tag(text, tag)
    if expr is None or not verify_expression(expr, numbers, target):
        return None
    return expr
