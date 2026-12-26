"""Typeset every literal math label of the figure scripts in parallel, so that
the Manim renders find them in the LaTeX cache (book_style._tex_svg).

Usage: python warm_tex_cache.py [chapter dirs ...]   (default: all)
"""

from __future__ import annotations

import glob
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from book_style import _tex_svg  # noqa: E402
from tex_labels import needs_math, to_latex  # noqa: E402

PAT = re.compile(r"""\b(M|T)\(\s*(f?)(["'])((?:\\.|(?!\3).)*)\3\s*(?:,\s*[^,)]*\s*(?:,\s*[^,)]*\s*(?:,\s*(BOLD))?)?)?""")


def labels(dirs):
    out = set()
    for d in dirs:
        for f in glob.glob(str(HERE / d / "*.py")):
            for m in PAT.finditer(Path(f).read_text()):
                kind, fstr, s, bold = m.group(1), m.group(2), m.group(4), m.group(5)
                if fstr and "{" in s:
                    continue
                s = s.encode().decode("unicode_escape").encode("latin1").decode("utf-8") if "\\" in s else s
                for line in s.split("\n"):
                    if needs_math(line):
                        body = to_latex(line, kind == "M")
                        out.add(rf"\textbf{{{body}}}" if bold else body)
    return sorted(out)


if __name__ == "__main__":
    dirs = sys.argv[1:] or [p.name for p in HERE.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))]
    todo = labels(dirs) + ["M"]
    failed = []

    def work(b):
        try:
            _tex_svg(b)
        except Exception:
            failed.append(b)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(work, todo))
    print(f"{len(todo)} labels, {len(failed)} failed")
    for b in failed:
        print("FAILED:", b)
