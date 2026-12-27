#!/bin/sh
# Builds dist/g2p-rust.wasm, which the tests compare with the engine we ship. Set CARGO_TARGET_DIR to keep build files off a small disk.
set -eu
cd "$(dirname "$0")"
cargo build --release --locked --target wasm32-unknown-unknown
mkdir -p ../dist
cp "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/gato_g2p_engine.wasm" ../dist/g2p-rust.wasm
