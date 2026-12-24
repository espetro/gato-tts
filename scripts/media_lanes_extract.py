#!/usr/bin/env python3
"""Extract selected members from the PodcastFillers Zenodo split-zip archive.

The Zenodo record distributes PodcastFillers as a ZIP64 split archive
(.z01/.z02/.z03/.zip). This script reads only the central directory and the
requested members through HTTP Range requests, so a small CC-BY pilot does not
require downloading the full ~25 GB archive.

License discipline: PodcastFillers metadata is NC, but LICENSE_AUDIO.csv inside
the archive gives per-episode SoundCloud licenses. This tool only extracts
members named explicitly on the command line; callers must pass names from the
CC BY 3.0 subset of LICENSE_AUDIO.csv for shipping-adjacent experiments.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import struct
import sys
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path

RECORD_ID = "7121457"
API_BASE = f"https://zenodo.org/api/records/{RECORD_ID}"
SEGMENT_ORDER = ["PodcastFillers.z01", "PodcastFillers.z02", "PodcastFillers.z03", "PodcastFillers.zip"]


@dataclass
class Segment:
    name: str
    size: int
    base: int
    url: str


@dataclass
class ZipEntry:
    name: str
    disk: int
    method: int
    flag: int
    crc: int
    csize: int
    usize: int
    loff: int


class ZenodoRangeZip:
    def __init__(self, record_id: str = RECORD_ID):
        self.record_id = record_id
        self.api = f"https://zenodo.org/api/records/{record_id}"
        self.segments = self._load_segments()
        self.total_size = sum(s.size for s in self.segments)
        self.entries: list[ZipEntry] = []
        self._load_central_directory()

    def _get_json(self, url: str) -> dict:
        with urllib.request.urlopen(url, timeout=60) as resp:
            return json.loads(resp.read())

    def _load_segments(self) -> list[Segment]:
        record = self._get_json(self.api)
        files = {f["key"]: f for f in record.get("files", [])}
        missing = [name for name in SEGMENT_ORDER if name not in files]
        if missing:
            raise RuntimeError(f"record {self.record_id} is missing split members: {missing}")
        segments = []
        base = 0
        for name in SEGMENT_ORDER:
            size = int(files[name]["size"])
            url = files[name]["links"]["self"]
            segments.append(Segment(name=name, size=size, base=base, url=url))
            base += size
        return segments

    def _read_url_range(self, url: str, start: int, end: int) -> bytes:
        if end < start:
            return b""
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = resp.read()
        expected = end - start + 1
        if len(data) != expected:
            raise RuntimeError(f"short range read from {url}: got {len(data)}, expected {expected}")
        return data

    def read_global(self, start: int, length: int) -> bytes:
        """Read `length` bytes from the concatenated split-zip byte stream."""
        end = start + length - 1
        out = bytearray()
        for seg in self.segments:
            seg_end = seg.base + seg.size - 1
            if end < seg.base or start > seg_end:
                continue
            part_start = max(start, seg.base)
            part_end = min(end, seg_end)
            rel_start = part_start - seg.base
            rel_end = part_end - seg.base
            out.extend(self._read_url_range(seg.url, rel_start, rel_end))
            if part_end == end:
                break
        if len(out) != length:
            raise RuntimeError(f"global read underflow at {start}+{length}: got {len(out)}")
        return bytes(out)

    def _zip64_eocd(self) -> tuple[int, int, int]:
        last = self.segments[-1]
        tail_len = min(2_000_000, last.size)
        tail = self._read_url_range(last.url, last.size - tail_len, last.size - 1)
        tail_base = last.size - tail_len
        eocd_rel = tail.rfind(b"PK\x05\x06")
        if eocd_rel < 0:
            raise RuntimeError("ZIP EOCD not found")
        eocd_abs = tail_base + eocd_rel
        fields = struct.unpack_from("<4s4H2IH", tail, eocd_rel)
        cd_size = fields[5]
        cd_offset = fields[6]
        total_entries = fields[4]
        if cd_offset != 0xFFFFFFFF and total_entries != 0xFFFF:
            # Non-ZIP64 fallback: offsets are relative to the last segment.
            return cd_offset, cd_size, total_entries
        locator_rel = tail.rfind(b"PK\x06\x07", 0, eocd_rel)
        if locator_rel < 0:
            raise RuntimeError("ZIP64 EOCD locator not found")
        locator_abs = tail_base + locator_rel
        _, zip64_disk, zip64_offset, _ = struct.unpack_from("<4sLQL", tail, locator_rel)
        rec = self._read_url_range(last.url, zip64_offset, zip64_offset + 55)
        vals = struct.unpack_from("<4sQ2H2L4Q", rec, 0)
        return int(vals[9]), int(vals[8]), int(vals[6])

    @staticmethod
    def _zip64_extra_values(extra: bytes, need_usize: bool, need_csize: bool, need_loff: bool):
        values = []
        pos = 0
        while pos + 4 <= len(extra):
            header_id, data_size = struct.unpack_from("<HH", extra, pos)
            pos += 4
            data = extra[pos:pos + data_size]
            pos += data_size
            if header_id != 0x0001:
                continue
            qpos = 0
            if need_usize:
                values.append(struct.unpack_from("<Q", data, qpos)[0])
                qpos += 8
            if need_csize:
                values.append(struct.unpack_from("<Q", data, qpos)[0])
                qpos += 8
            if need_loff:
                values.append(struct.unpack_from("<Q", data, qpos)[0])
                qpos += 8
            return values
        return []

    def _load_central_directory(self):
        cd_offset, cd_size, expected = self._zip64_eocd()
        last = self.segments[-1]
        data = self._read_url_range(last.url, cd_offset, cd_offset + cd_size - 1)
        pos = 0
        entries = []
        while pos + 46 <= len(data):
            if data[pos:pos + 4] != b"PK\x01\x02":
                break
            (sig, vmade, vneed, flag, method, mtime, mdate, crc, csize, usize,
             nlen, xlen, clen, disk, iattr, eattr, loff) = struct.unpack_from(
                "<4s6H3L5H2L", data, pos)
            name = data[pos + 46:pos + 46 + nlen].decode("utf-8", "replace")
            extra = data[pos + 46 + nlen:pos + 46 + nlen + xlen]
            need = [usize == 0xFFFFFFFF, csize == 0xFFFFFFFF, loff == 0xFFFFFFFF]
            vals = self._zip64_extra_values(extra, *need) if any(need) else []
            vi = 0
            if usize == 0xFFFFFFFF:
                usize = vals[vi]; vi += 1
            if csize == 0xFFFFFFFF:
                csize = vals[vi]; vi += 1
            if loff == 0xFFFFFFFF:
                loff = vals[vi]; vi += 1
            entries.append(ZipEntry(name=name, disk=disk, method=method, flag=flag,
                                    crc=crc, csize=csize, usize=usize, loff=loff))
            pos += 46 + nlen + xlen + clen
        if expected and len(entries) != expected:
            raise RuntimeError(f"central directory parse mismatch: {len(entries)} != {expected}")
        self.entries = entries

    def find(self, name: str) -> ZipEntry:
        for entry in self.entries:
            if entry.name == name or entry.name.endswith("/" + name):
                return entry
        raise KeyError(name)

    def extract(self, entry: ZipEntry, out_path: Path) -> dict:
        if entry.disk >= len(self.segments):
            raise RuntimeError(f"entry {entry.name} is on disk {entry.disk}, only {len(self.segments)} segments")
        seg = self.segments[entry.disk]
        header = self._read_url_range(seg.url, entry.loff, entry.loff + 29)
        if header[:4] != b"PK\x03\x04":
            raise RuntimeError(f"bad local header for {entry.name} at disk {entry.disk} offset {entry.loff}")
        nlen, xlen = struct.unpack_from("<HH", header, 26)
        data_start_global = seg.base + entry.loff + 30 + nlen + xlen
        comp = self.read_global(data_start_global, entry.csize)
        if entry.method == 0:
            raw = comp
        elif entry.method == 8:
            raw = zlib.decompress(comp, -15)
        else:
            raise RuntimeError(f"unsupported zip method {entry.method} for {entry.name}")
        if len(raw) != entry.usize:
            raise RuntimeError(f"size mismatch for {entry.name}: {len(raw)} != {entry.usize}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw)
        return {"name": entry.name, "bytes": len(raw), "path": str(out_path)}


def episode_base_name(entry_name: str) -> str:
    return Path(entry_name).stem


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path, help="output directory")
    ap.add_argument("--episodes", nargs="+", required=True,
                    help="episode basenames exactly as in LICENSE_AUDIO.csv / archive member names")
    ap.add_argument("--subdir", default="episode_mp3",
                    choices=["episode_mp3", "episode_wav", "metadata"])
    ap.add_argument("--record-id", default=RECORD_ID)
    ap.add_argument("--license-csv", default=None,
                    help="optional LICENSE_AUDIO.csv path; if given, only CC BY 3.0 episodes are allowed")
    args = ap.parse_args()

    allowed = None
    if args.license_csv:
        with open(args.license_csv, newline="", encoding="utf-8") as f:
            allowed = {row["Episode_Name"] for row in csv.DictReader(f) if row["license"] == "CC BY 3.0"}

    z = ZenodoRangeZip(args.record_id)
    results = []
    for episode in args.episodes:
        if allowed is not None and episode not in allowed:
            raise SystemExit(f"refusing {episode!r}: not in CC BY 3.0 license subset")
        member = f"PodcastFillers/audio/{args.subdir}/" if args.subdir != "metadata" else "PodcastFillers/metadata/"
        candidates = [e for e in z.entries if e.name.startswith(member) and episode_base_name(e.name) == episode]
        if not candidates:
            raise SystemExit(f"no archive member found for episode {episode!r} under {member}")
        entry = candidates[0]
        out = args.out / (episode + (".wav" if args.subdir == "episode_wav" else ".mp3" if args.subdir == "episode_mp3" else Path(entry.name).suffix))
        info = z.extract(entry, out)
        info["license"] = "CC BY 3.0" if allowed is not None else "UNVERIFIED"
        results.append(info)
        print(json.dumps(info, ensure_ascii=False), flush=True)

    provenance = {
        "source": "PodcastFillers Zenodo split-zip remote range extraction",
        "record": f"https://zenodo.org/records/{args.record_id}",
        "license_gate": "LICENSE_AUDIO.csv CC BY 3.0 subset" if allowed is not None else "caller-provided names only",
        "extracted": results,
    }
    (args.out / "extraction-provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
