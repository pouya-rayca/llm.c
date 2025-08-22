#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for name in test study decode; do
  "${CC:-cc}" -std=gnu11 -O2 -Wall -Wno-unknown-pragmas llmc/speculative.c "dev/speculative/$name.c" -lm -o "$work/$name"
done
"$work/test" >&2
"$work/decode" >&2
"$work/study"
