#!/usr/bin/env python3
"""Build Tahrir review artifacts for the tutorials Quarto website.

The tutorials are a Quarto website rather than a Quarto book, so they cannot
use Tahrir's book-only preview builder directly. This script creates the same
review layout expected by the Tahrir browser bundle: an editable qmd copy, a
read-only ipynb preview (code cells kept without execution), and a manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path


def fail(message: str) -> None:
    raise SystemExit(f"error: {message}")


def front_matter_title(text: str, fallback: str) -> str:
    match = re.match(r"^---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)", text, flags=re.DOTALL)
    if match:
        for line in match.group(1).splitlines():
            title = re.match(r"^\s*title:\s*(.+?)\s*$", line)
            if title:
                value = title.group(1).strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                if value:
                    return value
    return fallback


def slug_for(name: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9]+", "-", Path(name).stem).strip("-").lower() or "chapter"
    candidate = base
    counter = 2
    while candidate in used:
        candidate = f"{base}-{counter}"
        counter += 1
    used.add(candidate)
    return candidate


def strip_front_matter(lines: list[str]) -> list[str]:
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                return lines[index + 1 :]
    return lines


def qmd_to_ipynb(qmd: str) -> dict:
    """Convert tutorial qmd into a read-only notebook without running code."""
    lines = strip_front_matter(qmd.splitlines())
    cells: list[dict] = []
    markdown: list[str] = []

    def flush_markdown() -> None:
        if not markdown:
            return
        cleaned = []
        for line in markdown:
            if re.match(r"^\s*:::\s*(?:\{[^}]*\})?\s*$", line):
                continue
            cleaned.append(line)
        text = "\n".join(cleaned).strip("\n")
        if text.strip():
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text})
        markdown.clear()

    fence: tuple[str, int] | None = None
    skip_block = False
    code_lines: list[str] = []
    for line in lines:
        if fence is None:
            opening = re.match(r"^\s*(`{3,}|~{3,})\{([^}]+)\}\s*$", line)
            if opening:
                ticks, info = opening.groups()
                info = info.strip()
                fence = (ticks[0], len(ticks))
                if info.startswith("="):
                    skip_block = True
                else:
                    flush_markdown()
                    skip_block = False
                    code_lines = []
                continue
            markdown.append(line)
            continue

        char, length = fence
        if re.match(rf"^\s*{re.escape(char)}{{{length},}}\s*$", line):
            if not skip_block and any(part.strip() for part in code_lines):
                cells.append(
                    {
                        "cell_type": "code",
                        "metadata": {},
                        "source": "\n".join(code_lines).rstrip(),
                        "execution_count": None,
                        "outputs": [],
                    }
                )
            fence = None
            skip_block = False
            code_lines = []
            continue
        if not skip_block and not re.match(r"^\s*#\|", line):
            code_lines.append(line)

    flush_markdown()
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Julia", "language": "julia", "name": "julia"},
            "language_info": {"name": "julia"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def check_rendered_pages(artifacts_dir: Path | None, tutorials_dir: Path, qmds: list[Path]) -> None:
    expected = {qmd.stem + ".html" for qmd in qmds}
    found: set[str] = set()
    if artifacts_dir is not None:
        for artifact in sorted(artifacts_dir.glob("tutorial-*")):
            site = artifact / "_site"
            if not site.is_dir():
                continue
            for page in site.glob("*.html"):
                if page.name == "index.html" and artifact.name != "tutorial-index":
                    continue
                found.add(page.name)
    else:
        site = tutorials_dir / "_site"
        if site.is_dir():
            found = {page.name for page in site.glob("*.html")}
    missing = sorted(expected - found)
    if missing:
        fail(
            "missing rendered tutorial HTML pages: "
            + ", ".join(missing)
            + "; render the tutorials first or pass --artifacts-dir"
        )


def valid_ref_name(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9._/+-]{1,200}", value)) and not value.endswith(("/", ".")) and ".." not in value and "//" not in value


def source_ref_from_env(env: dict[str, str]) -> dict[str, str]:
    event = env.get("GITHUB_EVENT_NAME", "").strip()
    head_ref = env.get("GITHUB_HEAD_REF", "").strip()
    if event in ("pull_request", "pull_request_target") and head_ref and valid_ref_name(head_ref):
        return {"branch": head_ref}
    ref_type = env.get("GITHUB_REF_TYPE", "").strip()
    ref_name = env.get("GITHUB_REF_NAME", "").strip()
    if ref_type == "tag" and ref_name and valid_ref_name(ref_name):
        return {"release": ref_name}
    if ref_type == "branch" and ref_name and valid_ref_name(ref_name):
        return {"branch": ref_name}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tutorials-dir", type=Path, default=Path("docs/tutorials"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/tutorials/_site/review"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--notices", type=Path, required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--branch", default="master")
    args = parser.parse_args()

    repo_parts = args.repo.split("/")
    if len(repo_parts) != 2 or not all(repo_parts):
        fail("--repo must be owner/name")
    tutorials_dir = args.tutorials_dir.resolve()
    if not tutorials_dir.is_dir():
        fail(f"tutorials directory not found: {tutorials_dir}")
    qmds = sorted(tutorials_dir.glob("*.qmd"))
    if not qmds:
        fail(f"no tutorial .qmd files found in {tutorials_dir}")
    qmds.sort(key=lambda p: (p.name != "index.qmd", p.name))

    if not args.bundle.is_file():
        fail(f"Tahrir review bundle not found: {args.bundle}")
    if not args.notices.is_file():
        fail(f"Tahrir third-party notices not found: {args.notices}")
    check_rendered_pages(args.artifacts_dir.resolve() if args.artifacts_dir else None, tutorials_dir, qmds)

    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "qmd").mkdir(parents=True)
    (out_dir / "preview").mkdir()
    shutil.copy2(args.bundle, out_dir / "tahrir-review.js")
    shutil.copy2(args.notices, out_dir / "THIRD_PARTY_NOTICES.txt")

    chapters = []
    used: set[str] = set()
    for qmd in qmds:
        source = qmd.read_text()
        slug = slug_for(qmd.name, used)
        qmd_name = f"{slug}.qmd"
        ipynb_name = f"{slug}.ipynb"
        (out_dir / "qmd" / qmd_name).write_text(source)
        (out_dir / "preview" / ipynb_name).write_text(
            json.dumps(qmd_to_ipynb(source), indent=1) + "\n"
        )
        chapters.append(
            {
                "id": slug,
                "title": front_matter_title(source, qmd.stem),
                "qmdPath": f"docs/tutorials/{qmd.name}",
                "qmdUrl": f"qmd/{qmd_name}",
                "ipynbUrl": f"preview/{ipynb_name}",
                "htmlPath": f"{qmd.stem}.html",
            }
        )

    manifest = {
        "bookTitle": "TopOpt.jl Tutorials",
        "bookFolder": "docs/tutorials",
        "repo": {
            "owner": repo_parts[0],
            "name": repo_parts[1],
            "defaultBranch": args.branch,
        },
        "chapters": chapters,
    }
    manifest.update(source_ref_from_env(os.environ))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Tutorial review artifacts ready in {out_dir}")


if __name__ == "__main__":
    main()
