import csv
from pathlib import Path

from scripts.download_corpus import MANIFEST_FILE, clean_handbook_page

PAGE = """---
title: "Time Off Types"
description: "GitLab's time-off policies."
controlled_document: true
---

{{< label name="Visibility: Audit" color="#E24329" >}}

## Overview {#overview}

<!-- internal note -->
Team members may take [PTO](/handbook/people-group/time-off/) as needed.<br>
Second line.

{{% details summary="Pay while on Jury Duty" %}}
GitLab pays team members while on jury duty.
{{% /details %}}

## <i class="fas fa-users" id="icon"></i> The Team
"""


def test_handbook_page_keeps_only_content():
    cleaned = clean_handbook_page(PAGE)

    assert cleaned.startswith("# Time Off Types\n\nGitLab's time-off policies.\n\n")
    assert "controlled_document" not in cleaned
    assert "{{" not in cleaned and "<" not in cleaned
    assert "internal note" not in cleaned
    assert "## Overview\n" in cleaned
    assert "**Pay while on Jury Duty**\n\nGitLab pays team members while on jury duty." in cleaned
    assert "## The Team" in cleaned


def test_relative_handbook_links_become_absolute():
    cleaned = clean_handbook_page(PAGE)
    assert "[PTO](https://handbook.gitlab.com/handbook/people-group/time-off/)" in cleaned


def test_windows_line_endings_give_the_same_page():
    assert clean_handbook_page(PAGE.replace("\n", "\r\n")) == clean_handbook_page(PAGE)


def test_manifest_rows_can_be_downloaded():
    with Path(MANIFEST_FILE).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert rows
    for row in rows:
        assert row["doc_type"] in {"company_policy", "law", "regulation", "guidance"}
        assert row["sensitivity"] in {"public", "internal", "confidential"}
        assert row["split"] in {"tuning", "held_out"}
        assert len(row["sha256"]) == 64
        # Handbook pages come from the repository, everything else from its URL.
        if row["filename"].endswith(".md"):
            assert row["repo_path"].startswith("content/handbook/") and len(row["repo_commit"]) == 40
        else:
            assert row["source_url"].startswith("https://")
