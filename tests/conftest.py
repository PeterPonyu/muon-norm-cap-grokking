"""Warehouse-root fixtures for figure-contract tests."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = REPO_ROOT / "papers" / "FIGURE-INDEX.json"
SCHEMA_PATH = REPO_ROOT / "papers" / "FIGURE-INDEX.schema.json"
PORTAL_DIR = REPO_ROOT / "portal"
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
CANONICAL_TEX = REPO_ROOT / "papers" / "A" / "main.tex"
PAPER_TITLE = "A causal norm cap preserves—and can accelerate—Muon grokking"

CONCEPT_DOI = "10.5281/zenodo.21020291"
VERSION_DOI = "10.5281/zenodo.22683066"
GITHUB_REPO = "PeterPonyu/muon-norm-cap-grokking"
GITHUB_URL = f"https://github.com/{GITHUB_REPO}"
BASE_PATH = "/muon-norm-cap-grokking/"
HOME = "https://peterponyu.github.io/muon-norm-cap-grokking/"
# addresses of the earlier version; each forwards to its part of the front page
MOVED = {"dose": "dose", "floor": "floor", "lmc": "lmc", "boundary": "sink", "reproduce": "again"}

def workflow_path(name: str) -> Path:
    return WORKFLOWS_DIR / name
