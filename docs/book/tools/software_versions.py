"""Append (or refresh) a "Software versions" section at the end of each book chapter.

The section lists the Julia packages used by the chapter's code listings and by the
scripts that computed its figures, and the Python packages used to draw them.
Versions are those of the environment the book's results were produced with; update
VERSIONS below (and rerun) when the results are regenerated with newer releases.

Usage (from docs/book):  python3 tools/software_versions.py
"""
import re
from pathlib import Path

BOOK = Path(__file__).resolve().parent.parent
JULIA = "1.12.6"
PYTHON = "3.12.13"
VERSIONS = {  # Julia packages (stdlibs ship with Julia and are listed without a version)
    "TopOpt": "0.18.0", "Nonconvex": "3.0.0", "NonconvexCore": "1.6.0", "NonconvexMMA": "1.1.2",
    "NonconvexSemidefinite": "0.1.10", "NonconvexIpopt": "0.9.2", "NonconvexAugLagLab": "0.5.2",
    "NonconvexTOBS": "0.4.0", "Ipopt": "1.17.1", "HiGHS": "1.29.1", "ChainRulesCore": "1.26.1",
    "Zygote": "0.7.10", "FiniteDifferences": "0.12.35", "Preconditioners": "0.6.2",
    "IterativeSolvers": "0.9.4", "Ferrite": "1.6.0", "JSON": "1.7.1",
}
STDLIB = {"LinearAlgebra", "SparseArrays", "Random", "Statistics", "Printf", "DelimitedFiles"}
NOT_RUN = {"NonconvexInteriorPoint"}  # described in the book; listings not executed for it
PY = "Python {py} with NumPy 2.5.5, SciPy 1.18.1 and Manim Community 0.22.1".format(py=PYTHON)
START, END = "<!-- software-versions:start -->", "<!-- software-versions:end -->"


def julia_packages(text):
    pk = set()
    for block in re.findall(r"^```\{?\.?julia[^\n]*\n(.*?)^```", text, re.S | re.M):
        for m in re.finditer(r"^\s*(?:using|import)\s+([^:\n#]+)", block, re.M):
            for p in m.group(1).split(","):
                p = p.strip().split(".")[0].split()[0] if p.strip() else ""
                if p and p[0].isupper():
                    pk.add(p)
        # Listings that call the TopOpt.jl API without a `using` line.
        if re.search(r"\b(FEASolver|PseudoDensities|\w+Fun\(solver|TopOpt\.)", block):
            pk.add("TopOpt")
    return pk


def script_packages(slug):
    pk = set()
    for f in (BOOK / "manim" / slug).rglob("*.jl") if (BOOK / "manim" / slug).exists() else []:
        for m in re.finditer(r"^\s*using\s+([^:\n#]+)", f.read_text(), re.M):
            for p in m.group(1).split(","):
                p = p.strip().split(".")[0]
                if p:
                    pk.add(p)
    return pk


def fmt(pkgs):
    out = []
    for p in sorted(pkgs, key=str.lower):
        if p in STDLIB:
            out.append(f"{p} (standard library)")
        elif p in VERSIONS:
            out.append(f"{p} {VERSIONS[p]}")
        elif p in NOT_RUN:
            out.append(f"{p} (listings not executed for this book)")
        else:
            out.append(p)
    return ", ".join(out)


def section(slug, text):
    code = julia_packages(text)
    scripts = script_packages(slug)
    has_py = any((BOOK / "manim" / slug).glob("*.py")) if (BOOK / "manim" / slug).exists() else False
    if not (code or scripts or has_py):
        return None
    lines = ["", START, "", "## Software versions {.unnumbered .software-versions}", ""]
    if code:
        lines.append(f"- Code listings: Julia {JULIA}; {fmt(code)}.")
    if scripts:
        lines.append(f"- Computed figures (Julia scripts in `manim/{slug}/`): Julia {JULIA}; {fmt(scripts)}.")
    if has_py:
        lines.append(f"- Figure drawing and NumPy computations (`manim/{slug}/`): {PY}.")
    lines += ["", "Newer releases may print slightly different numbers or iteration counts.", "", END, ""]
    return "\n".join(lines)


# Chapters whose figure scripts live in another chapter's manim folder.
FIGURE_SLUG = {"07b-stress-implementation": "07-stress"}


def main():
    for qmd in sorted(BOOK.glob("*.qmd")):
        if qmd.stem in {"references", "index"}:
            continue
        text = qmd.read_text()
        text = re.sub(r"\n*" + re.escape(START) + r".*?" + re.escape(END) + r"\n*", "\n", text, flags=re.S)
        sec = section(FIGURE_SLUG.get(qmd.stem, qmd.stem), text)
        if sec:
            text = text.rstrip("\n") + "\n" + sec
        qmd.write_text(text)
        print(qmd.name, "updated" if sec else "no section")


if __name__ == "__main__":
    main()
