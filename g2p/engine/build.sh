#!/bin/sh
# Builds dist/g2p.wasm with Blood 0.0.24, or with "native" a library for this machine and its C header:
# engine/build.sh [native]. BLOOD names the compiler if it is not on the PATH, BLOOD_CC a clang and BLOOD_WASM_LD a
# wasm-ld if the system has none. BLOOD_DB and BLOOD_CACHE_DIR keep its files off a small disk.
set -eu
cd "$(dirname "$0")"
blood="${BLOOD:-blood}"
case "$("$blood" --version)" in *0.0.24*) ;; *) echo "engine/build.sh needs Blood 0.0.24" >&2; exit 1 ;; esac
mkdir -p ../dist
if [ "${1:-}" = native ]; then
  case "$(uname -s)" in Darwin) out=libg2p.dylib ;; Linux) out=libg2p.so ;; *) out=g2p.dll ;; esac
  exec "$blood" build g2p.engine.root -o "../dist/$out" --cdylib --release --opt 3 --lto full --emit-header ../dist/g2p.h
fi
"$blood" test
"$blood" build g2p.engine.root -o ../dist/g2p.wasm --cdylib --target wasm32-unknown-unknown --release --opt 3 --lto full
