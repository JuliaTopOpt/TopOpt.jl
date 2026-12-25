#!/usr/bin/env python3
"""Generate the topopt.dev root robots.txt, sitemap.xml, and redirect page.

The sitemap is built from the HTML pages in the deployed ``stable/`` tree. Each
page's canonical link is used when present; pages deployed before canonical
links were added are mapped from their file path.
"""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path
from xml.sax.saxutils import escape

BASE_URL = "https://topopt.dev"
STABLE_URL = f"{BASE_URL}/stable"
MAX_HEAD_BYTES = 1024 * 1024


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


def root_index_html() -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        "  <title>TopOpt.jl</title>\n"
        f'  <link rel="canonical" href="{STABLE_URL}/">\n'
        f'  <meta http-equiv="refresh" content="0; url={STABLE_URL}/">\n'
        "</head>\n"
        "<body>\n"
        f'  <p>Redirecting to the <a href="{STABLE_URL}/">TopOpt.jl documentation</a>.</p>\n'
        "</body>\n"
        "</html>\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gh_pages", type=Path, help="Path to a gh-pages checkout")
    args = parser.parse_args()
    gh_pages = args.gh_pages.resolve()
    stable_dir = gh_pages / "stable"
    if not stable_dir.is_dir():
        raise SystemExit(f"Missing stable site directory: {stable_dir}")
    urls = collect_urls(stable_dir)
    (gh_pages / "robots.txt").write_text(robots_txt(), encoding="utf-8")
    (gh_pages / "sitemap.xml").write_text(sitemap_xml(urls), encoding="utf-8")
    (gh_pages / "index.html").write_text(root_index_html(), encoding="utf-8")
    print(
        f"Wrote robots.txt, sitemap.xml, and index.html with {len(urls)} stable URLs"
    )


if __name__ == "__main__":
    main()
