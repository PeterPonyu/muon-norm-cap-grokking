#!/usr/bin/env bash
# Copy the pages into _site/.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf _site
cp -a portal/site _site
: > _site/.nojekyll
echo "built _site/"
