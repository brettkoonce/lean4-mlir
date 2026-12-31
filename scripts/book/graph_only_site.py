#!/usr/bin/env python3
"""The published slice of the web blueprint: the dependency graph and nothing else.

    scripts/book/graph_only_site.py blueprint/web public/blueprint

leanblueprint builds the whole book into `blueprint/web`; the Pages site ships only what this
script copies out of it:

  index.html, dep_graph_document.html   the dependency graph: every definition and theorem as a
                                        node, its statement in a popup, a link to its Lean source
  js/, styles/, symbol-defs.svg         what that page loads (no prose in any of them)
  <every other page>.html               a redirect to the graph, so a chapter address that is
                                        already linked from somewhere does not end in a 404

Edits to the graph page: each popup's "LaTeX" link pointed into a chapter page and is removed,
a statement's cross-references into the chapters keep their text and lose their link, and
"Home" goes to the site root instead of the book's table of contents.

The redirects carry `noindex` and the marker REDIRECT_MARK, which gen_sitemap.py reads to leave
them out of the sitemap. The workflow's run artifact is this same slice, and the PDF is
built and stored as before."""
import re, shutil, sys
from pathlib import Path

GRAPH = "dep_graph_document.html"
REDIRECT_MARK = "<!-- graph-only-redirect -->"
STUB = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8" />
{REDIRECT_MARK}
<title>Dependency graph</title>
<meta name="robots" content="noindex" />
<link rel="canonical" href="{GRAPH}" />
<meta http-equiv="refresh" content="0; url={GRAPH}" />
</head><body><p>This page has moved to the <a href="{GRAPH}">dependency graph</a>.</p></body></html>
"""


def graph_page(html):
    html, n = re.subn(r'\s*<a class="latex_link" href="[^"]*">LaTeX</a>', "", html)
    html, home = re.subn(r'<a class="toc" href="index\.html">Home</a>', '<a class="toc" href="../">Home</a>', html)
    # a statement's cross-references into the chapters keep their text and lose their link
    html, refs = re.subn(r'<a\b[^>]*\bhref="(?!https?:|#|\.\./)[^"]*\.html(?:#[^"]*)?"[^>]*>(.*?)</a>', r"\1", html, flags=re.S)
    left = re.findall(r'href="((?!https?:|#|styles/|js/|\.\./|symbol-defs\.svg)[^"]*)"', html)
    if home != 1 or left:
        sys.exit(f"graph_only_site: the graph page's links are not what this script expects (Home ×{home}, "
                 f"other local links {sorted(set(left))[:5]})")
    return html, n, refs


def main(web, out):
    web, out = Path(web), Path(out)
    if not (web / GRAPH).is_file():
        sys.exit(f"graph_only_site: {web / GRAPH} is missing; the web build did not produce the graph")
    out.mkdir(parents=True, exist_ok=True)
    html, n, refs = graph_page((web / GRAPH).read_text(encoding="utf-8"))
    for name in (GRAPH, "index.html"):
        (out / name).write_text(html, encoding="utf-8")
    for d in ("js", "styles"):
        shutil.copytree(web / d, out / d, dirs_exist_ok=True)
    shutil.copy(web / "symbol-defs.svg", out)
    stubs = [p.name for p in sorted(web.glob("*.html")) if p.name not in (GRAPH, "index.html")]
    for name in stubs:
        (out / name).write_text(STUB, encoding="utf-8")
    print(f"graph_only_site: {out}: the graph ({n} statements; their LaTeX links and {refs} cross-references into chapters unlinked) and {len(stubs)} redirects; "
          f"{len(list(web.glob('*.html'))) - 1} book pages not published")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
