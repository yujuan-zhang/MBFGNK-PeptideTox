#!/usr/bin/env sh
set -eu
EXAMPLE_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$EXAMPLE_DIR/run_example.py"
