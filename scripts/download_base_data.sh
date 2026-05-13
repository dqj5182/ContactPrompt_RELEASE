#!/bin/bash
set -e

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

export GIT_LFS_SKIP_SMUDGE=1

git clone -q --depth 1 \
  https://huggingface.co/datasets/dqj5182/contactprompt-data \
  "$TMP_DIR/contactprompt-data"
git -C "$TMP_DIR/contactprompt-data" lfs pull --include="test/base_data/**"

mkdir -p data/base_data
cp -a "$TMP_DIR/contactprompt-data/test/base_data/." data/base_data/
