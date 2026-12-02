#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
base=8eeed908bef4fb63c8bfc7c4e2fa2f5684eb067f

if [[ $# != 1 || ! -d "$1" ]]; then
    echo "Usage: bash scripts/install-tools.sh /path/to/guava-release" >&2
    exit 2
fi
guava="$(cd -- "$1" && pwd)"
if [[ ! -d "$guava/guava/tools" || ! -d "$guava/scripts" ]] ||
   [[ "$(git -C "$guava" rev-parse --show-prefix)" != "" ]] ||
   ! git -C "$guava" merge-base --is-ancestor "$base" HEAD; then
    echo "Use a Guava checkout based on $base: $guava" >&2
    exit 1
fi

adapter="$guava/scripts/libero_pro"
if [[ -L "$adapter" || ( -e "$adapter" && ! -d "$adapter" ) ]]; then
    echo "Expected a directory for the LIBERO-PRO adapter: $adapter" >&2
    exit 1
fi

sources=("$root/overlay/guava/tools/libero_skills.py")
destinations=("$guava/guava/tools/libero_skills.py")
for name in libero-transfer.py libero_state.py prepare-libero.py \
            run-libero-transfer.py summarize-libero-table3.py; do
    sources+=("$root/src/$name")
    destinations+=("$adapter/$name")
done

for index in "${!destinations[@]}"; do
    path="${destinations[index]}"
    if [[ ! -e "$path" && ! -L "$path" ]]; then
        continue
    fi
    if [[ -f "$path" && ! -L "$path" ]] && cmp -s "${sources[index]}" "$path"; then
        continue
    fi
    echo "Existing file differs. Use a fresh checkout or merge it manually: $path" >&2
    exit 1
done

patches=()
for name in guava-libero-tools.patch sam3-local-checkpoint.patch; do
    patch="$root/patches/$name"
    if ! git -C "$guava" apply --reverse --check "$patch" 2>/dev/null; then
        patches+=("$patch")
    fi
done

if (( ${#patches[@]} )); then
    git -C "$guava" apply --check "${patches[@]}"
    git -C "$guava" apply "${patches[@]}"
fi
mkdir -p -- "$adapter"
for index in "${!destinations[@]}"; do
    if [[ ! -e "${destinations[index]}" ]]; then
        cp -- "${sources[index]}" "${destinations[index]}"
    fi
done

echo "Installed optimized tools in $guava/guava/tools"
echo "LIBERO-PRO evaluation entry: $adapter/run-libero-transfer.py"
