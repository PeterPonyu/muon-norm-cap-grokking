"""The project page: addresses, links, words, numbers, privacy. Run portal/build.sh first."""

from __future__ import annotations

import json
import re

import pytest

from conftest import BASE_PATH, CONCEPT_DOI, FILENAME_LEAKS, FORBIDDEN_UI, GITHUB_URL, HOME, LEAK_PATTERNS, MOVED, PORTAL_DIR, REPO_ROOT
from pagecheck import Page, built_pages, dead_links, head_faults, other_hosts, reading_faults

SITE = REPO_ROOT / "_site"
SUMMARIES = REPO_ROOT / "papers" / "figs" / "summaries"
# the parts of the study on the page and the summary that holds the four questions of each
PARTS = {
    "dose": "A_gap_normcap",
    "timecourse": "A_normctl_timecourse",
    "optimizers": "A_norm_discriminator",
    "lmc": "A_lmc",
    "floor": "A_floor",
    "sink": "A_sink",
    "plasticity": "A_plasticity",
    "synthesis": "A_synth",
}
INTERNAL = re.compile(
    r"\bHOLD\b|\bVERIFIED\b|\b(?:redacted|receipt|canonical|companion|flagship|curated|seamless|powerful|comprehensive|instrument)\b|"
    r"public-safe|proof ceiling|evidence rail|state-of-the-art|\bstub\b",
    re.I,
)
EMOJI = re.compile(r"[\U0001F300-\U0001FAFF]")


@pytest.fixture(scope="module")
def pages() -> dict[str, Page]:
    assert (SITE / "index.html").is_file(), "run portal/build.sh first"
    return built_pages(SITE)


def test_all_addresses_exist(pages) -> None:
    assert (SITE / ".nojekyll").is_file()
    assert (SITE / "404.html").is_file()
    for slug, part in MOVED.items():
        page = pages[f"{slug}/index.html"]
        assert page.refresh() == f"../#{part}"
        assert any(a.get("href") == page.refresh() for t, a in page.tags if t == "a"), slug


def test_links_and_anchors_lead_somewhere() -> None:
    assert not dead_links(SITE, BASE_PATH)


def test_nothing_is_loaded_from_other_hosts() -> None:
    assert not other_hosts(SITE)


def test_index_data_is_published_without_captions() -> None:
    data = json.loads((SITE / "data" / "figures.json").read_text(encoding="utf-8"))
    assert data["paper_id"] == "A" and data["figures"]
    assert "caption" not in json.dumps(data)
    for fig in data["figures"]:
        for key in ("summary", "preview_svg"):
            assert not fig[key] or (SITE / "data" / fig[key]).is_file(), fig["id"]
    assert not (SITE / "experiments").exists()
    assert not list(SITE.rglob("*.pdf")) and not list(PORTAL_DIR.rglob("*.pdf"))


def test_head_data() -> None:
    assert not head_faults(SITE, "index.html", HOME)


def test_front_page_reads_well(pages) -> None:
    assert not reading_faults(pages["index.html"])
    assert not reading_faults(pages["404.html"])
    first = [a for t, a in pages["index.html"].tags if t == "a"][0]
    assert first["href"] == "#main" and first["class"] == "skip"


def test_questions_are_those_of_the_summaries(pages) -> None:
    raw = pages["index.html"].raw
    for part, stem in PARTS.items():
        section = raw[raw.index(f'<section id="{part}">') :]
        section = section[: section.index("</section>")]
        shown = re.findall(r"<dd>([^<]+)</dd>", section)
        panels = json.loads((SUMMARIES / f"{stem}.json").read_text(encoding="utf-8"))["panels"]
        assert shown == [p["question"] for p in panels], part


def test_no_new_number_about_the_study(pages) -> None:
    raw = pages["index.html"].raw
    study = raw[raw.index('id="study"') : raw.index('id="again"')].split(">", 1)[1]
    study = re.sub(r"<svg.*?</svg>", " ", study, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", study)
    assert re.findall(r"\d+(?:\.\d+)?", text) == ["8", "5", "5", "8"]  # seeds: dose, connectivity (also n=5), all together


def test_drawings_say_what_they_are(pages) -> None:
    text = pages["index.html"].text
    assert "computed in your browser" in text and "Not data from the study" in text
    assert "they are drawings, not data" in text
    assert "Computed from the formula on this page" in text


def test_no_findings_leak() -> None:
    hits = []
    for root in (SITE, PORTAL_DIR):
        for path in root.rglob("*"):
            if path.suffix.lower() not in {".html", ".js", ".css", ".json", ".svg", ".sh"} or "figs" in path.parts or path.name == "figures.json":
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            hits += [f"{path.name}: {pat}" for pat in LEAK_PATTERNS if pat.lower() in text.lower()]
            if EMOJI.search(text):
                hits.append(f"{path.name}: emoji")
    assert not hits, hits


def test_words(pages) -> None:
    hits = []
    for name, page in pages.items():
        lower = page.text.lower()
        hits += [f"{name}: {word}" for word in FORBIDDEN_UI if word in lower]
        hits += [f"{name}: {m.group(0)}" for m in INTERNAL.finditer(page.text)]
        prose = re.sub(r"<[^>]+>", " ", re.sub(r"<pre.*?</pre>", " ", page.raw, flags=re.S)).lower()
        hits += [f"{name}: {tok}" for tok in FILENAME_LEAKS if tok in prose]
    assert not hits, hits


def test_doi_code_and_licence(pages) -> None:
    raw = pages["index.html"].raw
    assert f"https://doi.org/{CONCEPT_DOI}" in raw and GITHUB_URL in raw
    assert "MIT" in raw and "CC BY 4.0" in raw
    assert (PORTAL_DIR / "site" / "fonts" / "OFL.txt").is_file()


def test_page_is_light() -> None:
    files = [p for p in (PORTAL_DIR / "site").rglob("*") if p.is_file() and p.name != "og.png"]
    assert sum(p.stat().st_size for p in files) < 350_000
    assert sum(p.stat().st_size for p in files if p.suffix == ".js") < 30_000
