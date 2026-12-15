#!/bin/bash
# The hash-locked stack of the ZeroGPU Space (torch), Python 3.10 (the ZeroGPU image's Python; its README python_version is
# ignored), resolved with uv from requirements-zero.txt into requirements-zero.lock, every distribution with its sha256, for
# linux x86_64 (glibc >= 2.28). The deploy derives the Space's requirements.txt pins, and the zero smoke and acceptance job
# install it verbatim. The CPU tests also install requirements-tools.lock, which adds the asset builders' dependencies.
#
#     tools/lock.sh           re-resolve (the pins already in the lock are kept where the input still allows them, so only
#                             an edited requirement moves a version) and write the lock
#     tools/lock.sh --check   re-resolve into a scratch file and fail when it differs from the lock: the lock is not
#                             current with its input (someone edited the input without re-locking)
#     tools/lock.sh --upgrade re-resolve every package to the newest version the input allows
#
# Needs uv (https://docs.astral.sh/uv/), $UV to name it if it is not `uv` on the PATH. The lock tool's version is
# recorded in each lock's header.
set -euo pipefail
cd "$(dirname "$0")/.."
UV="${UV:-uv}"
INPUTS=(requirements-zero.txt requirements-tools.txt)
pyver() {   # pyver INPUT: the Python used to install the lock
  case "$1" in
    requirements-zero.txt) echo 3.10 ;;
    requirements-tools.txt) pyver requirements-zero.txt ;;
    *) echo "no Python known for $1" >&2; return 1 ;;
  esac
}
lock_of() { echo "${1%.txt}.lock"; }
resolve() {   # resolve() INPUT OUT [extra uv flags]
  local in="$1" out="$2"; shift 2
  if [[ "$in" == requirements-tools.txt ]]; then
    # Keep shared dependencies at the Space's versions and emit only additional packages.
    local zero_lock package
    zero_lock="$(lock_of requirements-zero.txt)"
    set -- "$@" --constraints "$zero_lock"
    while IFS= read -r package; do
      set -- "$@" --no-emit-package "$package"
    done < <(sed -nE 's/^([[:alnum:]_.-]+)==.*/\1/p' "$zero_lock")
  fi
  "$UV" pip compile "$in" --generate-hashes --python-version "$(pyver "$in")" --python-platform x86_64-manylinux_2_28 \
    --no-annotate --custom-compile-command "tools/lock.sh" -o "$out" "$@"
}
case "${1:-}" in
  "")        for in in "${INPUTS[@]}"; do resolve "$in" "$(lock_of "$in")"; done ;;
  --upgrade) for in in "${INPUTS[@]}"; do resolve "$in" "$(lock_of "$in")" --upgrade; done ;;
  --check)
    scratch="$(mktemp -d "${TMPDIR:-/tmp}/lock-check.XXXXXX")"
    trap 'rm -f -- "$scratch/err" "$scratch/"*.lock; rmdir -- "$scratch"' EXIT
    rc=0
    for in in "${INPUTS[@]}"; do
      lock="$(lock_of "$in")"
      cp "$lock" "$scratch/$lock" || { rc=1; continue; }  # the existing pins are preferred, so a current lock re-resolves to itself
      resolve "$in" "$scratch/$lock" >/dev/null 2>"$scratch/err" || { cat "$scratch/err"; echo "$in cannot be resolved against $lock: run tools/lock.sh" >&2; rc=1; continue; }
      if ! diff -u "$lock" "$scratch/$lock"; then
        echo "$lock is not current with $in: run tools/lock.sh and commit the result" >&2
        rc=1
      else
        echo "$lock is current with $in"
      fi
    done
    exit $rc ;;
  *) echo "usage: tools/lock.sh [--check|--upgrade]" >&2; exit 2 ;;
esac
