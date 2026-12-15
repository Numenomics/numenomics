#!/usr/bin/env bash
# Linux x86_64, with Rust and Cargo already on PATH.
set -euo pipefail

version=0.2.0-alpha.18
toolchain=anneal-toolchain-f0489d845663-6f5c841a7b2cddad
archive=anneal-toolchain-linux-x86_64.tar.zst
digest=6f5c841a7b2cddada1d3663f88cf8001212da41b31d082b90ed6f9f8881e63b7

cargo install --locked "cargo-anneal@$version"
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
curl -fsSL --retry 4 -o "$temp/$archive" \
  "https://github.com/google/anneal/releases/download/$toolchain/$archive"
printf '%s  %s\n' "$digest" "$temp/$archive" | sha256sum --check
cargo anneal setup --local-archive "$temp/$archive"
