#!/usr/bin/env bash
# Скачивает исходные видео (*.mp4) из релиза «1.0» репозитория в папку source/.
# Нужен авторизованный GitHub CLI (gh auth login). Уже скачанные файлы пропускаются.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="${REPO:-brazginartur32-sys/TRAILER}"
TAG="${TAG:-1.0}"
mkdir -p source
gh api "repos/$REPO/releases/tags/$TAG" --jq '.assets[] | select(.name | endswith(".mp4")) | "\(.id) \(.name)"' |
while read -r id name; do
  if [ -s "source/$name" ]; then
    echo "есть: source/$name"
    continue
  fi
  echo "качаю: $name"
  gh api -H "Accept: application/octet-stream" "repos/$REPO/releases/assets/$id" > "source/$name.part"
  mv "source/$name.part" "source/$name"
done
ls -lh source
