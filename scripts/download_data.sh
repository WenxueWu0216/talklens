#!/usr/bin/env bash
# Download the freely licensed (CC BY 4.0) AMI and ICSI annotation releases.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m talklens download "$@"
