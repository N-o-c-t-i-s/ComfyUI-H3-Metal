#!/bin/zsh
set -euo pipefail
cd -- "$(dirname "$0")"
export PATH="$HOME/.local/bin:$HOME/homebrew/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
exec python3 run.py "$@"
