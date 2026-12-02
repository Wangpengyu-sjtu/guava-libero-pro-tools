#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
if [[ $# != 1 || ! -f "$1" ]]; then
    echo "Usage: bash scripts/setup.sh /path/to/sam3.pt" >&2
    exit 2
fi
sam_checkpoint="$(realpath "$1")"
for command in git uv nvidia-smi sha256sum; do
    command -v "$command" >/dev/null
done
sam_sha="$(sha256sum "$sam_checkpoint")"
if [[ "${sam_sha%% *}" != 9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e ]]; then
    echo "SAM3 checkpoint hash differs from the evaluation checkpoint." >&2
    exit 1
fi

deps="$root/deps"
mkdir -p "$deps" "$root/models"
export GUAVA_REPO="$deps/guava"
export LIBERO_PRO_ROOT="$deps/libero-pro"
robosuite="$deps/libero-robosuite"
dataset="$deps/libero-data"

checkout() {
    local repo="$1" revision="$2" target="$3"
    if [[ ! -e "$target" ]]; then
        git init -q "$target"
        git -C "$target" remote add origin "$repo"
    fi
    if ! git -C "$target" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$target" fetch --depth=1 origin "$revision"
        git -C "$target" checkout --detach FETCH_HEAD
    fi
    if [[ "$(git -C "$target" rev-parse HEAD)" != "$revision" ]]; then
        echo "Expected $revision at $target. Use a fresh dependency directory." >&2
        exit 1
    fi
}

checkout https://github.com/hdacnw/guava-release.git 8eeed908bef4fb63c8bfc7c4e2fa2f5684eb067f "$GUAVA_REPO"
checkout https://github.com/Zxy-MLlab/LIBERO-PRO.git eafdb809426b13153aa1e4c42d6601844217dfec "$LIBERO_PRO_ROOT"
checkout https://github.com/ARISE-Initiative/robosuite.git a498b087d4bc5a3981e3d27030d09bc537a537f3 "$robosuite"
git -C "$GUAVA_REPO" submodule update --init third_party/robosuite third_party/sam3
for patch in "$root/patches/"*.patch; do
    if ! git -C "$GUAVA_REPO" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$GUAVA_REPO" apply "$patch"
    fi
done
cp "$root/overlay/guava/tools/libero_skills.py" "$GUAVA_REPO/guava/tools/"

uv run --no-project --python 3.11 "$GUAVA_REPO/scripts/setup_sam3_compat.py"
for group in eval sam3 serve; do
    UV_PROJECT_ENVIRONMENT="$deps/.venv-$group" \
        uv sync --project "$GUAVA_REPO" --python 3.11 --locked --no-default-groups --group "$group"
done

export GUAVA_EVAL="$deps/.venv-eval/bin/python"
export GUAVA_SAM3="$deps/.venv-sam3/bin/python"
export GUAVA_SERVE="$deps/.venv-serve"
uv pip install --python "$GUAVA_EVAL" --extra-index-url https://download.pytorch.org/whl/cu130 \
    'torch==2.13.0+cu130'
uv pip install --python "$GUAVA_EVAL" \
    'numpy==1.26.4' 'bddl==1.0.1' 'matplotlib==3.11.2' 'gym==0.26.2' 'easydict==1.14'

hf="$deps/.venv-eval/bin/hf"
"$hf" download zhouxueyang/LIBERO-Pro --repo-type dataset \
    --revision c86fc3b8293185a6f373677018ff3e37f8391602 --local-dir "$dataset"
export GUAVA_WEIGHTS="$root/models/guava-4b"
"$hf" download AIcell/Guava-4B \
    --revision 19a8c77544cf7c161966f49bbb2654b85c6b2fa3 --local-dir "$GUAVA_WEIGHTS"

export GUAVA_SAM3_CHECKPOINT="$sam_checkpoint"
export LIBERO_CONFIG_PATH="$root/.libero"
export PYTHONPATH="$robosuite:$LIBERO_PRO_ROOT:$GUAVA_REPO"
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$GUAVA_EVAL" "$root/src/prepare-libero.py" "$LIBERO_PRO_ROOT" "$dataset"
{
    for key in GUAVA_REPO LIBERO_PRO_ROOT GUAVA_EVAL GUAVA_SAM3 GUAVA_SERVE GUAVA_WEIGHTS \
               GUAVA_SAM3_CHECKPOINT LIBERO_CONFIG_PATH PYTHONPATH MUJOCO_GL \
               OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS; do
        printf 'export %s=%q\n' "$key" "${!key}"
    done
} > "$deps/runtime.env"
echo "Setup complete. Run: source deps/runtime.env"
