"""Validate relative report links, assets and GitHub Pages download aliases."""
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        value = attrs.get("src") or attrs.get("href")
        if not value or value.startswith(("#", "//", "data:")):
            return
        url = urlsplit(value)
        if not url.scheme and url.path:
            self.paths.append(unquote(url.path))


def main():
    pages = [ROOT / "index.html"]
    for folder in ("studies", "interviews", "archive/previous_layout"):
        pages.extend((ROOT / folder).rglob("*.html"))
    failures = []
    for page in pages:
        source = page.read_text(encoding="utf-8-sig")
        parent = page.parent
        if source.startswith("---\n"):
            front, source = source[4:].split("\n---\n", 1)
            route = re.search(r"^permalink: /(.+)$", front, re.MULTILINE)
            parent = (ROOT / route[1]).parent
            include = re.fullmatch(r"\s*{% include_relative (.+?) %}\s*", source)
            if include:
                if not (page.parent / include[1]).is_file():
                    failures.append(f"{page.relative_to(ROOT)}: {include[1]}")
                continue
        parser = LocalLinks()
        parser.feed(source)
        for target in parser.paths:
            if not (parent / target).exists():
                failures.append(f"{page.relative_to(ROOT)}: {target}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Verified local links in {len(pages)} report and compatibility pages.")


if __name__ == "__main__":
    main()
