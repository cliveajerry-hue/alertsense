"""Download the public troubleshooting docs listed in docs/rag_sources.csv into data/docs/ as plain text.

Run from the project root:  python src/fetch_docs.py
Pages are saved locally only (data/ is not in git). Only the list of URLs is committed.
"""
import csv
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

SOURCES = Path("docs/rag_sources.csv")
OUT = Path("data/docs")
SKIP_TAGS = {"script", "style", "nav", "header", "footer", "noscript", "svg", "form", "aside"}
BLOCK_TAGS = {"p", "div", "li", "pre", "tr", "br", "h1", "h2", "h3", "h4", "h5", "section", "dt", "dd"}


class TextExtractor(HTMLParser):
    """Keep the visible text of a page, one block per line. Drops menus, scripts and styles."""

    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in SKIP_TAGS
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        self.skip -= tag in SKIP_TAGS and self.skip > 0
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = TextExtractor()
    parser.feed(html)
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)


def read_sources() -> list[dict]:
    with SOURCES.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ok = 0
    for src in read_sources():
        req = urllib.request.Request(src["url"], headers={"User-Agent": "Mozilla/5.0 (docs fetcher)"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                text = html_to_text(resp.read().decode("utf-8", errors="replace"))
        except Exception as e:  # one bad page should not stop the rest
            print(f"FAILED {src['id']}: {e}")
            continue
        (OUT / f"{src['id']}.txt").write_text(text, encoding="utf-8")
        ok += 1
        print(f"saved {src['id']}: {len(text)} chars")
    print(f"done: {ok} of {len(read_sources())} docs")


if __name__ == "__main__":
    main()
