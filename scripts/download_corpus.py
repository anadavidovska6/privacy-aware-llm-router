"""
Recreate data/documents/ from data/corpus_manifest.csv.

The documents are not in git: the GitLab handbook is "All Rights
Reserved" and the collective agreement may not be copied without the
signatories' consent. This script downloads them again instead:

- GitLab handbook pages (rows with repo_path) are fetched from the
  handbook repository at repo_commit and converted to clean Markdown;
- every other row is downloaded from source_url as is.

Each file is checked against the sha256 in the manifest, so a source
that changed since the corpus was built is reported.

Usage:
    python scripts/download_corpus.py            # skip files that are already correct
    python scripts/download_corpus.py --force    # download everything again
"""

import argparse
import csv
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

MANIFEST_FILE = Path("data/corpus_manifest.csv")
DOCUMENTS_DIR = Path("data/documents")

HANDBOOK_RAW = "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/{commit}/{path}"
HANDBOOK_SITE = "https://handbook.gitlab.com"

# Some servers refuse requests without a browser user agent.
HEADERS = {"User-Agent": "Mozilla/5.0 (corpus download for enterprise-ai-router)"}


# --------------------------------------------------
# HANDBOOK MARKDOWN CLEANUP
# --------------------------------------------------
# Only markup is removed (front matter, Hugo shortcodes, HTML tags and
# comments); the page text is kept exactly as written.

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
SHORTCODE = re.compile(r"\{\{[<%]\s*(/?[\w-]+)(.*?)[>%]\}\}", re.DOTALL)


def _front_matter_value(front: str, key: str) -> str:
    match = re.search(rf"^{key}:\s*(.+)$", front, re.MULTILINE)
    return match.group(1).strip().strip("\"'") if match else ""


def _shortcode(match: re.Match) -> str:
    """Keep the visible heading of a details/panel/alert box, drop the rest."""
    name, args = match.group(1), match.group(2) or ""
    if name.startswith("/"):
        return ""
    label = re.search(r'(?:summary|header|title)="([^"]*)"', args)
    if name in ("details", "panel", "alert", "card") and label:
        text = label.group(1).strip()
        if not text.startswith("**"):
            text = f"**{text}**"
        return f"\n{text}\n"
    return ""   # label, youtube, include, cardpane, ...


def clean_handbook_page(markdown: str) -> str:
    """Turn a handbook source page into Markdown with only its content."""
    markdown = markdown.replace("\r\n", "\n")
    match = FRONT_MATTER.match(markdown)
    front = match.group(1) if match else ""
    body = markdown[match.end():] if match else markdown
    title = _front_matter_value(front, "title")
    description = _front_matter_value(front, "description")

    body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    body = SHORTCODE.sub(_shortcode, body)
    body = re.sub(r"<i [^>]*></i>\s*", "", body)
    body = re.sub(r"<br\s*/?>", "\n", body)
    body = re.sub(r"</?(?:details|summary|div|span|p)(?:\s[^>]*)?>", "", body)
    # Heading anchors such as "## Title {#title}"
    body = re.sub(r"\s*\{#[\w-]+\}", "", body)
    # Relative handbook links become absolute.
    body = re.sub(r"\]\((/handbook/[^)]*)\)",
                  lambda m: f"]({HANDBOOK_SITE}{m.group(1)})", body)
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()

    header = f"# {title}\n\n" + (f"{description}\n\n" if description else "")
    return header + body + "\n"


# --------------------------------------------------
# DOWNLOAD
# --------------------------------------------------

def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def document_bytes(row: dict) -> bytes:
    """The file content for one manifest row."""
    if row["repo_path"]:
        url = HANDBOOK_RAW.format(commit=row["repo_commit"], path=row["repo_path"])
        page = _fetch(url).decode("utf-8")
        return clean_handbook_page(page).encode("utf-8")
    return _fetch(row["source_url"])


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(force: bool = False) -> int:
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST_FILE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    problems = 0
    for row in rows:
        target = DOCUMENTS_DIR / row["filename"]

        if (not force and target.exists()
                and sha256(target.read_bytes()) == row["sha256"]):
            print(f"ok       {row['filename']}")
            continue

        try:
            data = document_bytes(row)
        except Exception as error:
            print(f"FAILED   {row['filename']}: {error}")
            problems += 1
            continue

        target.write_bytes(data)
        if row["sha256"] and sha256(data) != row["sha256"]:
            print(f"CHANGED  {row['filename']}: content differs from the manifest")
            problems += 1
        else:
            print(f"saved    {row['filename']}")

    print(f"\n{len(rows)} documents, {problems} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--force", action="store_true",
                        help="download files even when they are already correct")
    sys.exit(main(parser.parse_args().force))
