#!/usr/bin/env bash
# Check the figure index, then put the pages and the index data into _site/. No framework, no LaTeX.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 - <<'PY'
import json
from pathlib import Path

import jsonschema

root = Path(".")
schema = json.loads((root / "papers/FIGURE-INDEX.schema.json").read_text(encoding="utf-8"))
index = json.loads((root / "papers/FIGURE-INDEX.json").read_text(encoding="utf-8"))
jsonschema.validate(instance=index, schema=schema)
pdfs = sorted(p for p in (root / "papers").rglob("*.pdf") if p.is_file())
if pdfs:
    raise SystemExit(f"refuse: PDFs under papers/: {pdfs}")
print("INDEX valid; no papers/**/*.pdf")
PY

rm -rf _site
mkdir -p _site/data/figs
cp -a portal/site/. _site/
cp -a papers/figs/summaries _site/data/figs/
if compgen -G "papers/figs/previews/*.svg" > /dev/null; then
  cp -a papers/figs/previews _site/data/figs/
fi

# The published index carries no captions, and every summary and preview it names must be there.
python3 - <<'PY'
import json
from pathlib import Path

index = json.loads(Path("papers/FIGURE-INDEX.json").read_text(encoding="utf-8"))
keys = ("id", "generator", "summary", "preview_svg", "tex_build", "vec_build")
public = {k: index[k] for k in ("paper_id", "github", "zenodo_concept_doi", "pipeline")}
public["figures"] = [{k: fig.get(k) for k in keys} for fig in index["figures"]]
Path("_site/data/figures.json").write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8")
missing = [
    f"{fig['id']}.{key}: {fig[key]}"
    for fig in public["figures"]
    for key in ("summary", "preview_svg")
    if fig[key] and not (Path("_site/data") / fig[key]).is_file()
]
if missing:
    raise SystemExit(f"_site/data paths do not resolve: {missing}")
print("index without captions written; every summary and preview resolves")
PY

: > _site/.nojekyll
if [[ -e _site/experiments || -e _site/.omc ]]; then
  echo "experiments or .omc leaked into _site" >&2
  exit 1
fi
echo "built _site/"
