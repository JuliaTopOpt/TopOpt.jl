"""Pull the inline Mermaid SVG out of a Quarto HTML page for embedding in the book.

Usage: python3 extract_svg.py page.html out.svg
The SVG keeps its <a href> links (rendered with securityLevel "loose"), gets a
unique id derived from the output name, and scales to the column width.
"""
import html
import os
import re
import sys

src, out = sys.argv[1], sys.argv[2]
page = open(src, encoding="utf-8").read()
m = re.search(r"<svg\b.*?</svg>", page, re.S)
if not m:
    sys.exit(f"no <svg> found in {src}")
svg = m.group(0)
old = re.search(r'<svg[^>]*\bid="([^"]+)"', svg).group(1)
new = "map-" + re.sub(r"[^a-z0-9]+", "-", os.path.splitext(os.path.basename(out))[0].lower())
svg = svg.replace(old, new)
svg = re.sub(r'(<svg[^>]*?)\s(width|height)="[^"]*"', r"\1", svg, count=2)
svg = re.sub(r'(<svg[^>]*?)\s(width|height)="[^"]*"', r"\1", svg, count=1)
svg = svg.replace("<svg ", '<svg width="100%" style="max-width: 900px; height: auto;" ', 1)
# The HTML parser lowercased SVG's camelCase attributes; SVG is case-sensitive,
# so e.g. "markerwidth" is ignored and arrowheads shrink to the default size.
for _a in ("viewBox", "refX", "refY", "markerUnits", "markerWidth", "markerHeight",
           "preserveAspectRatio", "gradientUnits", "patternUnits"):
    svg = re.sub(r"(\s)" + _a.lower() + "=", r"\g<1>" + _a + "=", svg)


def _fo_to_text(m):
    """Replace a Mermaid HTML label (foreignObject) by centred SVG <text> lines.

    HTML labels depend on the page's CSS (paragraph margins, fonts) and get
    clipped when the SVG is inlined into the book; plain text does not.
    """
    w = float(m.group(1))
    h = float(m.group(2))
    inner = m.group(3)
    inner = re.sub(r"<br\s*/?>", "\n", inner)
    inner = re.sub(r"<[^>]+>", "", inner)
    lines = [html.unescape(t.strip()) for t in inner.split("\n")]
    lines = [t for t in lines if t]
    if not lines:
        return ""
    lh = 24.0
    y0 = h / 2 - lh * (len(lines) - 1) / 2
    out = []
    for k, t in enumerate(lines):
        t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        out.append(
            f'<text x="{w / 2:.2f}" y="{y0 + k * lh:.2f}" text-anchor="middle" '
            f'dominant-baseline="central" class="map-label">{t}</text>'
        )
    return "".join(out)


svg = re.sub(
    r'<foreignobject[^>]*?width="([\d.]+)"[^>]*?height="([\d.]+)"[^>]*>(.*?)</foreignobject>',
    _fo_to_text,
    svg,
    flags=re.S | re.I,
)
svg = svg.replace(
    "</style>",
    "#" + new + " .map-label{font-family:\"Noto Sans\",sans-serif;font-size:18px;fill:#0F172A;}</style>",
    1,
)


def standalone(svg, map_id):
    """Make the SVG work on its own inside <object>: links replace the page
    (target="_top") and the hover style lives in the SVG, because page CSS
    does not reach into an <object>."""
    svg = re.sub(r"<a (?![^>]*\btarget=)", '<a target="_top" ', svg)
    hover = (f"#{map_id} a{{cursor:pointer;}}"
             f"#{map_id} a:hover rect,#{map_id} a:hover polygon{{stroke:#2563EB !important;stroke-width:2.5px !important;}}")
    if hover not in svg:
        svg = svg.replace("</style>", hover + "</style>", 1)
    return svg


svg = standalone(svg, new)
open(out, "w", encoding="utf-8").write(svg + "\n")
