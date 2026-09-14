#!/usr/bin/env bash
set -euo pipefail

directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$directory"
cat model.safetensors.part-* > model.safetensors
sha256sum --check model.safetensors.sha256
