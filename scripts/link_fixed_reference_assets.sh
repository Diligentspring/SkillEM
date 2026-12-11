#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${1:?Usage: link_fixed_reference_assets.sh /path/to/SkillEM-online-fixed-reference}"
BASE=$(cd "$1" && pwd)
assets=(data/processed data/processed_clean materials/models/Search-7B-SFT)
for item in "${assets[@]}"; do
  test -d "$BASE/$item" || { echo "Missing existing asset: $BASE/$item" >&2; exit 1; }
  target="$ROOT/$item"
  if [[ -L "$target" && "$(readlink "$target")" == "$BASE/$item" ]]; then continue; fi
  if [[ -e "$target" || -L "$target" ]]; then
    echo "Asset already exists: $target" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$target")"
  ln -s "$BASE/$item" "$target"
done
