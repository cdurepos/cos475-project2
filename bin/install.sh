#!/usr/bin/env bash
set -euo pipefail

DATASET="uciml/human-activity-recognition-with-smartphones"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data"
ZIP_PATH="${DATA_DIR}/har.zip"

mkdir -p "${DATA_DIR}"

echo "Downloading ${DATASET}..."
curl -fSL "https://www.kaggle.com/api/v1/datasets/download/${DATASET}" -o "${ZIP_PATH}"

echo "Extracting to ${DATA_DIR}..."
unzip -o "${ZIP_PATH}" -d "${DATA_DIR}"
rm -f "${ZIP_PATH}"

echo "Files successfully installed in ${DATA_DIR}:"
ls -lh "${DATA_DIR}"