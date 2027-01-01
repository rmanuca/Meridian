import ast
from pathlib import Path

EXCLUDE_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", "build", "dist"}


def format_function(node: ast.FunctionDef | ast.AsyncFunctionDef, prefix: str = "") -> str:
    kind = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args = ast.unparse(node.args)
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    doc = ast.get_docstring(node)
    summary = doc.splitlines()[0].strip() if doc else ""
    line = f"- `{prefix}{kind} {node.name}({args}){returns}` *(L{node.lineno})*"
    return f"{line} — {summary}" if summary else line


def collect_file_signatures(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=str(path))
    entries: list[str] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            entries.append(format_function(node))
        elif isinstance(node, ast.ClassDef):
            bases = f"({ast.unparse(ast.Tuple(elts=node.bases))})" if node.bases else ""
            entries.append(f"- **class `{node.name}{bases}`** *(L{node.lineno})*")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    entries.append(f"  {format_function(item, prefix='  ')}")

    return entries


def build_signatures_doc(root: Path, output: Path = Path("docs") / "SIGNATURES.md") -> None:
    sections: list[str] = ["# Project Function Signatures", ""]

    for path in sorted(root.rglob("*.py")):
        if any(part in EXCLUDE_DIRS for part in path.parts):
            continue
        if path.resolve() == output.resolve():
            continue

        entries = collect_file_signatures(path)
        if not entries:
            continue

        sections.append(f"## `{path.relative_to(root).as_posix()}`")
        sections.extend(entries)
        sections.append("")

    output.write_text("\n".join(sections).rstrip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    p: Path = Path("docs") / "SIGNATURES.md"
    build_signatures_doc(root=Path("cuas_pipeline"), output=p)
    print(f"Signatures wrote on {p}")
