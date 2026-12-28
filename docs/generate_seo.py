#!/usr/bin/env python3
"""Generate the topopt.dev root files: landing page, version lists, robots.txt,
sitemap.xml, and the redirects from /book to the stable book.

The sitemap is built from the HTML pages in the deployed ``stable/`` tree. Each
page's canonical link is used when present; pages deployed before canonical
links were added are mapped from their file path.

The version lists are built from the ``vX.Y.Z`` folders on gh-pages: the newest
patch of each of the most recent minor versions that include the book.
``versions.json`` feeds the landing page's version selector and ``versions.js``
the version menu in the Documenter pages.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path
from xml.sax.saxutils import escape

BASE_URL = "https://topopt.dev"
STABLE_URL = f"{BASE_URL}/stable"
MAX_HEAD_BYTES = 1024 * 1024
LANDING_PAGE = Path(__file__).resolve().parent / "landing" / "index.html"
MAX_RECENT_VERSIONS = 5
VERSION_DIR = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


class HeadMetadataParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.canonicals: list[str] = []
        self.noindex = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {name.lower(): value or "" for name, value in attrs}
        if tag == "link":
            rel = attributes.get("rel", "").lower().split()
            href = attributes.get("href", "").strip()
            if "canonical" in rel and href:
                self.canonicals.append(href)
        elif tag == "meta":
            name = attributes.get("name", "").lower()
            content = attributes.get("content", "").lower()
            if name == "robots" and "noindex" in content:
                self.noindex = True


def read_head(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        chunks: list[str] = []
        size = 0
        while size < MAX_HEAD_BYTES:
            chunk = stream.read(65536)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
            text = "".join(chunks)
            end = text.lower().find("</head>")
            if end != -1:
                return text[: end + len("</head>")]
    raise ValueError(f"{path}: no </head> found in the first {MAX_HEAD_BYTES} bytes")


def stable_page_url(relative: Path) -> str:
    posix = relative.as_posix()
    if posix == "index.html":
        return f"{STABLE_URL}/"
    if posix.endswith("/index.html"):
        return f"{STABLE_URL}/{posix[: -len('index.html')]}"
    return f"{STABLE_URL}/{posix}"


def collect_urls(stable_dir: Path) -> list[str]:
    urls: dict[str, Path] = {}
    for path in sorted(stable_dir.rglob("*.html")):
        relative = path.relative_to(stable_dir)
        if path.name == "404.html" or "review" in relative.parts:
            continue
        parser = HeadMetadataParser()
        parser.feed(read_head(path))
        if parser.noindex:
            continue
        if len(parser.canonicals) > 1:
            raise ValueError(
                f"{relative}: multiple canonical links: {parser.canonicals}"
            )
        if parser.canonicals:
            url = parser.canonicals[0]
            if url != STABLE_URL and not url.startswith(f"{STABLE_URL}/"):
                raise ValueError(
                    f"{relative}: canonical URL {url!r} is outside {STABLE_URL}/"
                )
        else:
            url = stable_page_url(relative)
        if url in urls:
            raise ValueError(
                f"duplicate canonical URL {url!r} in {urls[url]} and {relative}"
            )
        urls[url] = relative
    if not urls:
        raise ValueError(f"{stable_dir}: no indexable HTML pages found")
    return sorted(urls)


def sitemap_xml(urls: list[str]) -> str:
    entries = "\n".join(
        f"  <url>\n    <loc>{escape(url)}</loc>\n  </url>" for url in urls
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{entries}\n"
        "</urlset>\n"
    )


def robots_txt() -> str:
    return (
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /preview/\n"
        "\n"
        f"Sitemap: {BASE_URL}/sitemap.xml\n"
    )


def released_versions(gh_pages: Path) -> list[tuple[tuple[int, int, int], str]]:
    found = []
    for path in gh_pages.iterdir():
        match = VERSION_DIR.match(path.name)
        if match and path.is_dir():
            found.append((tuple(int(g) for g in match.groups()), path.name))
    return sorted(found, reverse=True)


def recent_versions(gh_pages: Path) -> list[str]:
    """Newest patch of each recent minor version that has the book."""
    newest_patch: dict[tuple[int, int], str] = {}
    for (major, minor, _), name in released_versions(gh_pages):
        newest_patch.setdefault((major, minor), name)
    recent = [
        name
        for _, name in sorted(newest_patch.items(), reverse=True)
        if (gh_pages / name / "book" / "index.html").is_file()
    ]
    return recent[:MAX_RECENT_VERSIONS]


def versions_json(stable: str | None, recent: list[str]) -> str:
    data = {
        "stable": stable,
        "versions": [{"name": name, "book": True} for name in recent],
    }
    return json.dumps(data, indent=2) + "\n"


def versions_js(recent: list[str]) -> str:
    entries = ["stable", *recent, "dev"]
    lines = "".join(f"  {json.dumps(name)},\n" for name in entries)
    newest = json.dumps(recent[0] if recent else "dev")
    return (
        f"var DOC_VERSIONS = [\n{lines}];\n"
        f"var DOCUMENTER_NEWEST = {newest};\n"
        'var DOCUMENTER_STABLE = "stable";\n'
    )


# /book and /book/ go to the stable book. Unknown paths under /book/ (deep links
# such as /book/fea.html) reach GitHub Pages' 404 page, which forwards them to the
# same page of the stable book; any other unknown path gets a short not-found page.
BOOK_REDIRECT = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Redirecting to the TopOpt.jl book</title>
<meta name="robots" content="noindex">
<link rel="canonical" href="https://topopt.dev/stable/book/">
<meta http-equiv="refresh" content="0; url=/stable/book/">
<script>location.replace("/stable/book/" + location.search + location.hash);</script>
</head>
<body>
<p>Redirecting to <a href="/stable/book/">the TopOpt.jl book</a>.</p>
</body>
</html>
"""

NOT_FOUND_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Page not found | TopOpt.jl</title>
<meta name="robots" content="noindex">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script>
(function () {
  var m = location.pathname.match(/^\\/book(\\/.*)?$/);
  if (m) location.replace("/stable/book" + (m[1] || "/") + location.search + location.hash);
})();
</script>
<style>
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;
font:16px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;color:#13201c;background:#f7f9f8}
main{max-width:32rem;padding:2rem;text-align:center}
a{color:#075e45;font-weight:600}
</style>
</head>
<body>
<main>
<h1>Page not found</h1>
<p>This page does not exist. Try the <a href="/">TopOpt.jl home page</a>,
the <a href="/stable/book/">book</a> or the <a href="/stable/">documentation</a>.</p>
</main>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gh_pages", type=Path, help="Path to a gh-pages checkout")
    args = parser.parse_args()
    gh_pages = args.gh_pages.resolve()
    stable_dir = gh_pages / "stable"
    if not stable_dir.is_dir():
        raise SystemExit(f"Missing stable site directory: {stable_dir}")
    urls = [f"{BASE_URL}/", *collect_urls(stable_dir)]
    released = released_versions(gh_pages)
    stable = released[0][1] if released else None
    recent = recent_versions(gh_pages)
    (gh_pages / "robots.txt").write_text(robots_txt(), encoding="utf-8")
    (gh_pages / "sitemap.xml").write_text(sitemap_xml(urls), encoding="utf-8")
    shutil.copyfile(LANDING_PAGE, gh_pages / "index.html")
    media = gh_pages / "media"
    if media.exists():
        shutil.rmtree(media)
    shutil.copytree(LANDING_PAGE.parent / "media", media)
    (gh_pages / "versions.json").write_text(
        versions_json(stable, recent), encoding="utf-8"
    )
    (gh_pages / "versions.js").write_text(versions_js(recent), encoding="utf-8")
    (gh_pages / "book").mkdir(exist_ok=True)
    (gh_pages / "book" / "index.html").write_text(BOOK_REDIRECT, encoding="utf-8")
    (gh_pages / "404.html").write_text(NOT_FOUND_PAGE, encoding="utf-8")
    print(
        f"Wrote index.html, versions.json, versions.js (stable {stable}; "
        f"{', '.join(recent)}), robots.txt, book/index.html, 404.html, and "
        f"sitemap.xml with {len(urls)} URLs"
    )


if __name__ == "__main__":
    main()
