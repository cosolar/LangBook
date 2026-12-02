"""示例自检：不联网、不需要 API Key，只做静态检查。

检查项：
    1. 语法能否编译（py_compile）
    2. 每个可运行脚本是否有 __main__ 守卫（避免 import 时发起真实调用）
    3. import 的模块是否落在标准库 / 声明依赖 / 本地 common 之内
    4. 是否有人把密钥硬编码进代码

用法：
    python run_all.py            # 全量检查
    python run_all.py --list     # 只列示例清单
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXTERNAL_ALLOWED = {
    "langchain",
    "langchain_core",
    "langchain_openai",
    "langgraph",
    "langchain_text_splitters",
    "dotenv",
    "pydantic",
    "fastapi",
    "uvicorn",
}
LOCAL_ALLOWED = {"common"}
SECRET_PATTERN = re.compile(r"sk-[A-Za-z0-9]{16,}")


def iter_python_files() -> list[Path]:
    return sorted(
        path
        for path in ROOT.rglob("*.py")
        if "__pycache__" not in path.parts and not path.name.startswith(".")
    )


def imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def has_main_guard(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            left = node.test.left
            if isinstance(left, ast.Name) and left.id == "__name__":
                return True
    return False


def check_file(path: Path) -> list[str]:
    problems: list[str] = []
    source = path.read_text(encoding="utf-8")

    try:
        compile(source, str(path), "exec")
    except SyntaxError as exc:
        return [f"语法错误：第 {exc.lineno} 行 {exc.msg}"]

    tree = ast.parse(source, filename=str(path))

    if path.parent != ROOT / "common" and not has_main_guard(tree):
        problems.append("缺少 if __name__ == '__main__' 守卫")

    for root in sorted(imported_roots(tree)):
        if root in sys.stdlib_module_names or root in EXTERNAL_ALLOWED or root in LOCAL_ALLOWED:
            continue
        problems.append(f"未声明的依赖：{root}")

    match = SECRET_PATTERN.search(source)
    if match:
        problems.append(f"疑似硬编码密钥：{match.group(0)[:6]}…")

    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="LangBook 示例自检")
    parser.add_argument("--list", action="store_true", help="只列示例清单")
    args = parser.parse_args()

    files = iter_python_files()
    if args.list:
        for path in files:
            print(path.relative_to(ROOT))
        return

    failures = 0
    for path in files:
        problems = check_file(path)
        label = str(path.relative_to(ROOT))
        if problems:
            failures += 1
            print(f"[FAIL] {label}")
            for problem in problems:
                print(f"       - {problem}")
        else:
            print(f"[ OK ] {label}")

    total = len(files)
    print(f"\n合计 {total} 个文件，通过 {total - failures} 个，失败 {failures} 个。")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
