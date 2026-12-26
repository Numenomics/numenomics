#!/usr/bin/env bash
# Linux x86_64, with Rust and Cargo already on PATH.
set -euo pipefail

version=0.2.0-alpha.18
toolchain=anneal-toolchain-f0489d845663-6f5c841a7b2cddad
archive=anneal-toolchain-linux-x86_64.tar.zst
digest=6f5c841a7b2cddada1d3663f88cf8001212da41b31d082b90ed6f9f8881e63b7

installed_version=""
if command -v cargo-anneal >/dev/null 2>&1; then
  installed_version=$(cargo anneal --version 2>/dev/null || true)
fi
if grep -Fxq "cargo-anneal $version" <<< "$installed_version"; then
  echo "cargo-anneal $version already installed; skipping cargo install"
else
  cargo install --locked "cargo-anneal@$version"
fi

cache_dir="${XDG_CACHE_HOME:-$HOME/.cache}/anneal"
toolchain_dir="$cache_dir/toolchain"
marker="$cache_dir/.installed-${toolchain}-${digest}"

if [ -f "$marker" ] && [ -d "$toolchain_dir" ] && [ -n "$(ls -A "$toolchain_dir" 2>/dev/null || true)" ]; then
  echo "Anneal toolchain $toolchain already cached at $toolchain_dir; skipping setup"
  exit 0
fi

rm -f "$cache_dir"/.installed-*
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
curl -fsSL --retry 4 -o "$temp/$archive" \
  "https://github.com/google/anneal/releases/download/$toolchain/$archive"
printf '%s  %s\n' "$digest" "$temp/$archive" | sha256sum --check
cargo anneal setup --local-archive "$temp/$archive"
mkdir -p "$cache_dir"
touch "$marker"
