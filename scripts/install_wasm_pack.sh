#!/usr/bin/env bash
# Install a pinned, SHA-256-verified wasm-pack binary for Linux x86_64 CI/release jobs.
set -euo pipefail

WASM_PACK_VERSION="0.15.2"
WASM_PACK_ARCH="x86_64-unknown-linux-musl"
WASM_PACK_SHA256="2de6f571dc0dcaa5e141930310b2ac63be16d93712f74897c110399a16203adf"

INSTALL_DIR="${1:-${HOME}/.local/bin}"
ARCHIVE="wasm-pack-v${WASM_PACK_VERSION}-${WASM_PACK_ARCH}.tar.gz"
URL="https://github.com/wasm-bindgen/wasm-pack/releases/download/v${WASM_PACK_VERSION}/${ARCHIVE}"

if command -v wasm-pack >/dev/null 2>&1; then
  installed_ver=$(wasm-pack --version | awk '{print $2}')
  if [[ "${installed_ver}" == "${WASM_PACK_VERSION}" ]]; then
    echo "wasm-pack ${WASM_PACK_VERSION} already installed at $(command -v wasm-pack)"
    exit 0
  fi
fi

tmp_dir=$(mktemp -d)
trap 'rm -rf "${tmp_dir}"' EXIT

curl -fsSL --retry 3 --retry-delay 2 -o "${tmp_dir}/${ARCHIVE}" "${URL}"
echo "${WASM_PACK_SHA256}  ${tmp_dir}/${ARCHIVE}" | sha256sum -c -
tar -xzf "${tmp_dir}/${ARCHIVE}" -C "${tmp_dir}"

mkdir -p "${INSTALL_DIR}"
install -m 0755 "${tmp_dir}/wasm-pack-v${WASM_PACK_VERSION}-${WASM_PACK_ARCH}/wasm-pack" "${INSTALL_DIR}/wasm-pack"

if [[ -n "${GITHUB_PATH:-}" ]]; then
  echo "${INSTALL_DIR}" >> "${GITHUB_PATH}"
fi

"${INSTALL_DIR}/wasm-pack" --version
