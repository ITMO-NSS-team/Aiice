#!/usr/bin/env sh
set -eu

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <config.yaml>" >&2
    exit 2
fi

if [ ! -f "$1" ]; then
    echo "Configuration file not found: $1" >&2
    exit 2
fi

exec python scripts/experiments/cli.py --config "$1"
