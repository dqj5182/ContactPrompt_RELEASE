#!/bin/bash
set -e

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

export GIT_LFS_SKIP_SMUDGE=1

git clone -q --depth 1 \
  https://huggingface.co/datasets/dqj5182/haco-data \
  "$TMP_DIR/haco-data"
git -C "$TMP_DIR/haco-data" lfs pull --include="train/data/MOW/data/masks.tar.gz,train/data/MOW/preprocessed_data.tar.gz,train/data/MOW/splits.tar.gz"

# Download and extract MOW masks
mkdir -p data/MOW/data
cp "$TMP_DIR/haco-data/train/data/MOW/data/masks.tar.gz" data/MOW/data/masks.tar.gz
tar -xzf data/MOW/data/masks.tar.gz -C data/MOW/data

# Download and extract MOW preprocessed contact data
cp "$TMP_DIR/haco-data/train/data/MOW/preprocessed_data.tar.gz" data/MOW/data/preprocessed_data.tar.gz
tar -xzf data/MOW/data/preprocessed_data.tar.gz -C data/MOW

# Download and extract MOW splits
cp "$TMP_DIR/haco-data/train/data/MOW/splits.tar.gz" data/MOW/data/splits.tar.gz
tar -xzf data/MOW/data/splits.tar.gz -C data/MOW
