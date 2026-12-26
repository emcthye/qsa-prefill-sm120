#!/usr/bin/env bash
# Put FlashInfer's build tool on PATH after env/activate.sh has set PATH. Usage: NINJA_DIR=<dir> with_ninja.sh <command ...>
export PATH="$PATH:$NINJA_DIR"
exec "$@"
