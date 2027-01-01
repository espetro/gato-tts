"""Runs the engine from Python: the native library with ctypes, or dist/g2p.wasm, the file of browsers, with wasmtime."""

from __future__ import annotations

import ctypes
from pathlib import Path


class G2P:
    """engine is dist/g2p.wasm (needs the package wasmtime) or a library that `engine/build.sh native` made (needs nothing)."""

    def __init__(self, engine: str | Path, pack: str | Path | bytes) -> None:
        """pack is the file of a pack, or what is in it."""
        self._x = (_Wasm if str(engine).endswith(".wasm") else _Native)(engine)
        data = pack if isinstance(pack, bytes) else Path(pack).read_bytes()
        self._pack = self._x.load(data)
        if not self._pack:
            raise ValueError(f"pack refused: {self._x.take('g2p_error', data)}")

    def words(self, text: str) -> str:
        """A text in lower case with its numbers, dates and addresses in words."""
        return self._x.take("g2p_words", text.encode(), self._pack)

    def ipa(self, text: str) -> str:
        """The phones of a text. Numbers are read where the pack has rules for them."""
        return self._x.take("g2p_ipa", text.encode(), self._pack)


class _Native:
    def __init__(self, path: str | Path) -> None:
        self._lib = ctypes.CDLL(str(Path(path).resolve()))
        data = [ctypes.c_char_p, ctypes.c_size_t]
        for name, args, result in (("g2p_load", data, ctypes.c_uint64), ("g2p_error", data * 2, ctypes.c_uint32),
                                   ("g2p_ipa", [ctypes.c_uint64, *data, *data], ctypes.c_uint32),
                                   ("g2p_words", [ctypes.c_uint64, *data, *data], ctypes.c_uint32)):
            f = getattr(self._lib, name)
            f.argtypes, f.restype = args, result

    def load(self, data: bytes) -> int:
        return self._lib.g2p_load(data, len(data))

    def take(self, name: str, data: bytes, *pack: int) -> str:
        """What a call writes. It gives the length, and writes nothing if there is not enough room."""
        room = max(4096, 8 * len(data))  # more than any language needs, so that nothing is read twice
        while True:
            out = ctypes.create_string_buffer(room)
            n = getattr(self._lib, name)(*pack, data, len(data), out, room)
            if n <= room:
                return out.raw[:n].decode()
            room = n


class _Wasm:
    def __init__(self, path: str | Path) -> None:
        from wasmtime import Engine, Instance, Module, Store

        engine = Engine()
        self._store = Store(engine)
        self._x = Instance(self._store, Module.from_file(engine, str(path)), []).exports(self._store)
        if "__wasm_call_ctors" in self._x:
            self._call("__wasm_call_ctors")
        self._room = 0
        self._grow(4096)

    def load(self, data: bytes) -> int:
        p = self._put(data)
        pack = self._call("g2p_load", p, len(data))
        self._call("blood_free", p, max(1, len(data)))
        return pack

    def take(self, name: str, data: bytes, *pack: int) -> str:
        """What a call writes. It gives the length, and writes nothing if there is not enough room."""
        if self._room < 8 * len(data):  # more than any language needs, so that nothing is read twice
            self._grow(8 * len(data))
        p = self._put(data)
        n = self._call(name, *pack, p, len(data), self._out, self._room) & 0xFFFFFFFF
        if n > self._room:
            self._grow(n)
            n = self._call(name, *pack, p, len(data), self._out, self._room) & 0xFFFFFFFF
        self._call("blood_free", p, max(1, len(data)))
        return bytes(self._x["memory"].read(self._store, self._out, self._out + n)).decode()

    def _call(self, name: str, *args: int) -> int:
        return self._x[name](self._store, *args)

    def _put(self, data: bytes) -> int:
        p = self._call("blood_alloc", max(1, len(data)), 16) & 0xFFFFFFFF
        self._x["memory"].write(self._store, data, p)
        return p

    def _grow(self, room: int) -> None:
        if self._room:
            self._call("blood_free", self._out, self._room)
        self._out, self._room = self._call("blood_alloc", room, 16) & 0xFFFFFFFF, room
