#!/usr/bin/env python3
"""Build a paginated study book (PDF + HTML) from a Markdown book.

- Each "## Chapter N: ..." heading starts on a new page and gets id chapter-N.
- Every reference to a chapter ("Chapter N", or a session filename in code) becomes
  an internal link to that chapter and shows its start page, e.g. "Chapter 12 (p. 34)".
- The contents list shows the start page of every chapter.
- Page numbers are measured from a first render, then written in and re-checked.

Usage: python3 build_book.py <book.md> <out_base> [--title TITLE]
Writes <out_base>.html and <out_base>.pdf. Needs pandoc, bs4, pypdf, playwright, and
mermaid.min.js in ./node_modules/mermaid/dist (npm install mermaid@10).
"""
import re
import subprocess
import sys
import json
import pathlib
from bs4 import BeautifulSoup, NavigableString
from pypdf import PdfReader
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).resolve().parent
CHROME = "/usr/bin/google-chrome"
MERMAID_JS = (HERE / "node_modules/mermaid/dist/mermaid.min.js").read_text()

CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.45; color: #111; }
h1 { font-size: 22pt; margin: 0 0 8pt 0; }
h2 { font-size: 15pt; margin: 14pt 0 6pt 0; }
h2.chapter { break-before: page; border-bottom: 1px solid #999; padding-bottom: 4pt; }
h3 { font-size: 12pt; margin: 12pt 0 4pt 0; }
h4 { font-size: 11pt; margin: 10pt 0 3pt 0; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.8pt; background: #f2f2f2; padding: 0 2px; }
pre { background: #f6f6f6; padding: 6pt; font-size: 8.4pt; white-space: pre-wrap; word-break: break-word; border: 1px solid #ddd; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 6pt 0; }
th, td { border: 1px solid #bbb; padding: 3pt 5pt; vertical-align: top; text-align: left; }
th { background: #eee; }
a { color: #0b4fa8; text-decoration: underline; }
a.ref .pg, .pg { color: #444; font-size: 0.9em; white-space: nowrap; }
.mermaid { text-align: center; margin: 8pt 0; break-inside: avoid; }
.mermaid svg { max-width: 100%; height: auto; }
ol li, ul li { margin-bottom: 2pt; }
.toc-note { font-size: 9pt; color: #444; }
"""

CHAPTER_RE = re.compile(r"^Chapter\s+(\d+):")
REF_RE = re.compile(r"\bChapter\s+(\d{1,2})\b")


def pandoc_html(md_path: pathlib.Path) -> str:
    out = subprocess.run(
        ["pandoc", "-f", "gfm", "-t", "html5", "--wrap=none", str(md_path)],
        check=True, capture_output=True, text=True,
    )
    return out.stdout


def parse_session_files(md_text: str) -> dict:
    """Map session filename -> chapter number, from the Contents list."""
    mapping = {}
    for line in md_text.splitlines():
        m = re.match(r"^(\d+)\. .*\(`([^`]+\.md)`\)", line)
        if m:
            mapping[m.group(2)] = int(m.group(1))
    return mapping


def prepare(md_path: pathlib.Path, title: str):
    md_text = md_path.read_text(encoding="utf-8")
    session_files = parse_session_files(md_text)
    soup = BeautifulSoup(pandoc_html(md_path), "html.parser")

    # Mermaid code blocks -> div.mermaid for client-side rendering
    mermaid_count = 0
    for pre in soup.find_all("pre"):
        code = pre.find("code")
        classes = (pre.get("class") or []) + ((code.get("class") or []) if code else [])
        if "mermaid" in classes or "language-mermaid" in classes:
            text = code.get_text() if code else pre.get_text()
            div = soup.new_tag("div", attrs={"class": "mermaid"})
            div.string = text
            pre.replace_with(div)
            mermaid_count += 1

    # Chapter headings get stable ids and a page break
    chapters = {}
    for h in soup.find_all("h2"):
        m = CHAPTER_RE.match(h.get_text().strip())
        if m:
            n = int(m.group(1))
            h["id"] = f"chapter-{n}"
            h["class"] = ["chapter"]
            chapters[n] = h.get_text().strip()

    # Contents list: link each entry to its chapter, add a page span later
    for li in soup.find_all("li"):
        code = li.find("code")
        if code and code.get_text() in session_files:
            n = session_files[code.get_text()]
            li["data-toc-ch"] = str(n)
            link = soup.new_tag("a", href=f"#chapter-{n}")
            link.string = li.get_text()[:0]  # placeholder, text kept below
            # keep original children, wrap them in the link
            children = list(li.contents)
            for c in children:
                link.append(c.extract())
            li.append(link)
            pg = soup.new_tag("span", attrs={"class": "pg", "data-pg-ch": str(n)})
            li.append(NavigableString(" "))
            li.append(pg)

    # Links to session files appearing as code elsewhere in the body
    for code in soup.find_all("code"):
        if code.find_parent(["pre", "h1", "h2", "h3", "h4", "a"]):
            continue
        t = code.get_text()
        if t in session_files:
            n = session_files[t]
            a = soup.new_tag("a", href=f"#chapter-{n}", attrs={"class": "ref"})
            code.replace_with(a)
            a.append(code)
            pg = soup.new_tag("span", attrs={"class": "pg", "data-pg-ch": str(n)})
            a.append(NavigableString(" "))
            a.append(pg)

    # "Chapter N" references in running text
    skip = {"code", "pre", "a", "h1", "h2", "h3", "h4", "h5", "h6", "script"}
    text_nodes = [t for t in soup.find_all(string=True)
                  if isinstance(t, NavigableString) and not any(p.name in skip for p in t.parents)]
    ref_count = 0
    for node in text_nodes:
        s = str(node)
        if not REF_RE.search(s):
            continue
        # Do not turn the chapter heading text itself into links
        if CHAPTER_RE.match(s.strip()):
            continue
        parts = []
        last = 0
        for m in REF_RE.finditer(s):
            n = int(m.group(1))
            if n not in chapters:
                continue
            parts.append(NavigableString(s[last:m.start()]))
            a = soup.new_tag("a", href=f"#chapter-{n}", attrs={"class": "ref"})
            a.string = m.group(0)
            pg = soup.new_tag("span", attrs={"class": "pg", "data-pg-ch": str(n)})
            a.append(NavigableString(" "))
            a.append(pg)
            parts.append(a)
            last = m.end()
            ref_count += 1
        if not parts:
            continue
        parts.append(NavigableString(s[last:]))
        for p in parts:
            node.insert_before(p)
        node.extract()

    return soup, chapters, mermaid_count, ref_count


def page_html(soup, title, pg_map: dict) -> str:
    body = str(soup)
    # Fill page numbers into every placeholder
    def fill(match):
        n = int(match.group(1))
        p = pg_map.get(n)
        return f'<span class="pg" data-pg-ch="{n}">(p. {p})</span>' if p else match.group(0)
    body = re.sub(r'<span class="pg" data-pg-ch="(\d+)"></span>', fill, body)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>{CSS}</style></head>
<body>
{body}
<script>{MERMAID_JS}</script>
<script>
window.renderDone = false;
(async () => {{
  mermaid.initialize({{ startOnLoad: false, securityLevel: 'loose', theme: 'default' }});
  const nodes = Array.from(document.querySelectorAll('.mermaid'));
  let ok = 0, bad = 0;
  for (const n of nodes) {{
    try {{
      const id = 'm' + Math.random().toString(36).slice(2);
      const {{ svg }} = await mermaid.render(id, n.textContent);
      n.innerHTML = svg; ok++;
    }} catch (e) {{ bad++; n.setAttribute('data-error', String(e)); }}
  }}
  document.body.setAttribute('data-mermaid', ok + '/' + nodes.length + ' bad=' + bad);
  window.renderDone = true;
}})();
</script>
</body></html>"""


def render(html_path: pathlib.Path, pdf_path: pathlib.Path, title: str):
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox", "--allow-file-access-from-files"])
        page = browser.new_page()
        page.goto(html_path.as_uri(), wait_until="load")
        page.wait_for_function("window.renderDone === true", timeout=240000)
        status = page.evaluate("document.body.getAttribute('data-mermaid')")
        page.pdf(
            path=str(pdf_path),
            format="A4",
            print_background=True,
            display_header_footer=True,
            header_template="<span></span>",
            footer_template=(
                "<div style='font-size:8px;width:100%;text-align:center;color:#555;font-family:Georgia,serif;'>"
                f"{title} &middot; page <span class='pageNumber'></span> of <span class='totalPages'></span></div>"
            ),
            margin={"top": "18mm", "bottom": "20mm", "left": "16mm", "right": "16mm"},
        )
        browser.close()
    return status


def find_chapter_pages(pdf_path: pathlib.Path, chapters: dict) -> dict:
    """Start page of each chapter: first page whose text has a line starting 'Chapter N:'."""
    reader = PdfReader(str(pdf_path))
    found = {}
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for line in text.splitlines():
            m = CHAPTER_RE.match(line.strip())
            if m:
                n = int(m.group(1))
                if n in chapters and n not in found:
                    found[n] = i
    return found


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        print(__doc__)
        sys.exit(1)
    md_path = pathlib.Path(args[0]).resolve()
    out_base = pathlib.Path(args[1]).resolve()
    title = "Learnbay GenAI Study Book"
    if "--title" in args:
        title = args[args.index("--title") + 1]

    soup, chapters, mermaid_count, ref_count = prepare(md_path, title)
    print(f"chapters={len(chapters)} mermaid={mermaid_count} references_linked={ref_count}")

    out_base.parent.mkdir(parents=True, exist_ok=True)
    html_path = out_base.with_suffix(".html")
    pdf_path = out_base.with_suffix(".pdf")

    pg_map = {}
    for attempt in range(1, 4):
        html_path.write_text(page_html(soup, title, pg_map), encoding="utf-8")
        status = render(html_path, pdf_path, title)
        found = find_chapter_pages(pdf_path, chapters)
        print(f"pass {attempt}: mermaid {status}; pages found {len(found)}/{len(chapters)}")
        if found == pg_map:
            print("page numbers stable")
            break
        pg_map = found
    missing = sorted(set(chapters) - set(found))
    if missing:
        print("chapters not located:", missing)
    print(json.dumps({"pdf": str(pdf_path), "html": str(html_path), "pages": found}, indent=None))


if __name__ == "__main__":
    main()
