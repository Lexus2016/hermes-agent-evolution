"""repo_map scan, ranking and tool handler.

Ported from the fork's ``tools/repo_map.py`` (issue #320, first slice). Stdlib ``ast`` only: functions,
classes and one level of methods, each with ``file:line``, ranked by how often the bare name is
referenced across the tree. Non-Python files and files that fail to parse are skipped, never fatal.
"""

import ast
import os
from collections import Counter
from pathlib import Path

from tools.registry import tool_error, tool_result

# Directories never scanned: VCS, venvs, caches and build output. Dot-prefixed dirs and *.egg-info are
# matched by _is_excluded_dir, so they are not listed here.
_EXCLUDED_DIR_NAMES = frozenset({
    "node_modules",
    "venv",
    "__pycache__",
    "site-packages",
    "dist",
    "build",
    "vendor",
})

# Symbol lines are short, so a few hundred fit a context window comfortably.
_DEFAULT_MAX_SYMBOLS = 200

_FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)


def _is_excluded_dir(name: str) -> bool:
    return (
        name.startswith(".")
        or name.endswith(".egg-info")
        or name in _EXCLUDED_DIR_NAMES
    )


def _iter_python_files(root: Path):
    """Yield ``*.py`` files under *root*. Excluded dirs are pruned in place, so os.walk never enters them."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not _is_excluded_dir(d)]
        for fn in filenames:
            if fn.endswith(".py"):
                yield Path(dirpath) / fn


def _parse(file_path: Path) -> ast.Module | None:
    """Parse *file_path*, or None when it cannot be read or parsed."""
    try:
        source = file_path.read_text(encoding="utf-8-sig")
        return ast.parse(source, filename=str(file_path))
    except (OSError, SyntaxError, ValueError):
        # SyntaxError: malformed Python. ValueError: e.g. null bytes or bad encoding. OSError: unreadable.
        return None


def extract_symbols(file_path: Path) -> list[dict]:
    """Top-level functions and classes, plus one level of methods, as ``{"name", "kind", "line"}``.

    ``kind`` is ``"function"``, ``"class"`` or ``"method"``; methods are named ``ClassName.method``.
    """
    tree = _parse(file_path)
    if tree is None:
        return []
    symbols: list[dict] = []
    for node in tree.body:
        if isinstance(node, _FUNC_TYPES):
            symbols.append({"name": node.name, "kind": "function", "line": node.lineno})
        elif isinstance(node, ast.ClassDef):
            symbols.append({"name": node.name, "kind": "class", "line": node.lineno})
            for child in node.body:
                if isinstance(child, _FUNC_TYPES):
                    symbols.append({
                        "name": f"{node.name}.{child.name}",
                        "kind": "method",
                        "line": child.lineno,
                    })
    return symbols


def _count_references(file_path: Path) -> Counter[str]:
    """Bare-name usages in *file_path*: every ``Name`` load and every ``Attribute`` attr.

    Scope-free on purpose. It only shows which short names are hot across the tree.
    """
    tree = _parse(file_path)
    if tree is None:
        return Counter()
    counts: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            counts[node.id] += 1
        elif isinstance(node, ast.Attribute):
            counts[node.attr] += 1
    return counts


def build_repo_map(path: str, max_symbols: int = _DEFAULT_MAX_SYMBOLS) -> dict:
    """Ranked, budget-truncated symbol overview of *path*, or ``{"error": ...}`` if it is not a directory.

    Ranking is descending ``ref_count``, then file and line, so the order is deterministic.
    """
    root = Path(os.path.expanduser(path)).resolve()
    if not root.exists():
        return {"error": f"Path does not exist: {path}"}
    if not root.is_dir():
        return {"error": f"Path is not a directory: {path}"}

    files = list(_iter_python_files(root))

    ref_counts: Counter[str] = Counter()
    for f in files:
        ref_counts.update(_count_references(f))

    all_symbols: list[dict] = []
    for f in files:
        rel = str(f.relative_to(root))
        for sym in extract_symbols(f):
            all_symbols.append({
                "name": sym["name"],
                "kind": sym["kind"],
                "file": rel,
                "line": sym["line"],
                # Definitions are Store nodes, so this counts usages only.
                "ref_count": ref_counts[sym["name"].rsplit(".", 1)[-1]],
            })

    total = len(all_symbols)
    all_symbols.sort(key=lambda s: (-s["ref_count"], s["file"], s["line"]))
    return {
        "root": str(root),
        "files_scanned": len(files),
        "total_symbols": total,
        "truncated": total > max_symbols,
        "symbols": all_symbols[:max_symbols],
    }


REPO_MAP_SCHEMA = {
    "name": "repo_map",
    "description": (
        "Get a ranked bird's-eye overview of Python symbols in a directory tree. "
        "Each entry shows its file:line location and reference-count rank (most-used symbols "
        "first). Use this at the START of a coding task to understand code "
        "structure before editing — it is far cheaper than repeatedly calling "
        "search_files / read_file to discover where things live. Output is "
        "ranked and truncated to a symbol budget so it fits the context "
        "window. Python files only (.py); non-Python and broken-syntax files "
        "are skipped. .git, venvs, node_modules and __pycache__ are excluded."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Directory to map (absolute, relative, or ~/path). Defaults to the current working directory.",
                "default": ".",
            },
            "max_symbols": {
                "type": "integer",
                "description": "Maximum number of ranked symbols to return (context budget). Default 200.",
                "default": _DEFAULT_MAX_SYMBOLS,
                "minimum": 1,
            },
        },
        "required": [],
    },
}


def handle_repo_map(args: dict) -> str:
    """Tool handler. Dispatch turns a raised exception into an error result."""
    path = args.get("path", ".") or "."
    try:
        max_symbols = int(args.get("max_symbols", _DEFAULT_MAX_SYMBOLS))
    except (TypeError, ValueError):
        max_symbols = _DEFAULT_MAX_SYMBOLS
    if max_symbols < 1:
        max_symbols = _DEFAULT_MAX_SYMBOLS

    result = build_repo_map(path, max_symbols=max_symbols)
    if "error" in result:
        return tool_error(result["error"])
    return tool_result(result)
