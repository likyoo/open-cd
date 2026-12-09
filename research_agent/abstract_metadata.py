"""Read official arXiv abstract metadata when the Atom endpoint is unavailable."""

from html.parser import HTMLParser
import re
from urllib.parse import urlsplit

import requests

from .arxiv import normalize_id


class CitationMetadata(HTMLParser):
    def __init__(self):
        super().__init__()
        self.meta = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta" and "content" in attrs:
            key = attrs.get("name", attrs.get("property", "")).lower()
            self.meta.setdefault(key, []).append(attrs["content"])


def from_abstract(number: str, version: int | None) -> tuple[dict, str]:
    url = "https://arxiv.org/abs/" + number + (f"v{version}" if version else "")
    response = requests.get(url, timeout=35)
    response.raise_for_status()
    if urlsplit(response.url).hostname != "arxiv.org":
        raise ValueError("Unexpected metadata host")
    parser = CitationMetadata()
    parser.feed(response.content.decode("utf-8"))
    meta = parser.meta
    base_id, _ = normalize_id(meta["citation_arxiv_id"][0])
    versions = [int(x) for x in re.findall(r"\[v(\d+)\]",response.text)]
    if base_id != number or not versions or version and version not in versions:
        raise ValueError("arXiv abstract page does not confirm the requested version")
    chosen = version or max(versions)
    canonical = f"https://arxiv.org/abs/{number}v{chosen}"
    abstract = meta["og:description"][0]
    if not abstract.strip():
        raise ValueError("Missing abstract")
    return {"paper_id":number,"version":chosen,"title":meta["citation_title"][0],"abstract":abstract,
            "authors":meta.get("citation_author",[]),"categories":[], "published":meta.get("citation_date",[""])[0],
            "updated":meta.get("citation_online_date",[""])[0], "url":canonical,"pdf_url":canonical.replace("/abs/","/pdf/")}, url
