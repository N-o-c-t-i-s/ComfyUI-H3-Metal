#!/bin/zsh
# Reveal the two portable graph files. Do not install, queue, or download anything.
set -eu
base="${0:A:h}/workflows"
mode=both
check=0
for arg in "$@"; do
    case "$arg" in
        --basic) mode=basic ;;
        --hq) mode=hq ;;
        --check) check=1 ;;
        *) print -ru2 -- "Usage: $0 [--basic | --hq] [--check]"; exit 2 ;;
    esac
done
basic="$base/01-motion-transfer.json"
hq="$base/02-motion-transfer-hq.json"
for graph in "$basic" "$hq"; do
    if [[ ! -s "$graph" || ! -r "$graph" ]]; then
        print -ru2 -- "Missing workflow: $graph"
        exit 1
    fi
done
case "$mode" in
    basic) target="$basic" ;;
    hq) target="$hq" ;;
    both) target="$base" ;;
esac
print -r -- "$target"
if (( check )); then exit 0; fi
if [[ -d "/Applications/Comfy Desktop.app" ]]; then
    /usr/bin/open "/Applications/Comfy Desktop.app"
fi
if [[ -d "$target" ]]; then
    /usr/bin/open "$target"
else
    /usr/bin/open -R "$target"
fi
