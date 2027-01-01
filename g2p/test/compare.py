"""Runs phoneme libraries on benchmarks that others made and writes the table of docs/g2p-alternatives.md.

python3 test/compare.py <tinyg2p checkout> <heb-g2p-benchmark checkout> [system ...]

The systems are those of tinyg2p's benchmark/systems and of test/systems here; `he` reads the Hebrew sentences. Results are
kept in docs/g2p-alternatives.json, so systems can be run one at a time. Only totals are printed: the reference readings
are not for the people who write rules. A row of a system that was not run here is the figure its benchmark publishes.
"""

import json, os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[1] / "docs" / "g2p-alternatives.md"
KEPT = DOC.with_suffix(".json")
TAGS = {"es-ES": "Spanish", "en-US": "English", "fr-FR": "French", "de-DE": "German", "zh-CN": "Mandarin"}


def once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def bench(checkout, work):
    """A copy of the benchmark with our systems in it, that reads each language once instead of seven times."""
    shutil.copytree(checkout, work, ignore=shutil.ignore_patterns(".git", "target", "node_modules", ".venv"))
    run = work / "benchmark" / "run.py"
    text = once(run.read_text(encoding="utf8"), "while len(ts) < 7 and sum(ts) < 60:", "while not ts:")
    run.write_text(once(text, "for tag in load(name).TAGS:", f"for tag in [t for t in load(name).TAGS if t in {tuple(TAGS)}]:"), encoding="utf8")
    espeak = work / "benchmark" / "systems" / "espeak.py"
    lib = os.environ.get("ESPEAK", "/opt/homebrew/lib/libespeak-ng.dylib")  # macOS hides the folder of Homebrew from uv's Python
    espeak.write_text(once(espeak.read_text(encoding="utf8"), 'ctypes.util.find_library("espeak-ng")', repr(lib)), encoding="utf8")
    for f in (HERE / "systems").glob("*.py"):
        shutil.copy(f, work / "benchmark" / "systems")
    return work / "benchmark"


def measure(folder, system):
    out = subprocess.run(["uv", "run", "--script", folder / "systems" / f"{system}.py"], stdout=subprocess.PIPE, text=True, check=True).stdout
    got = json.loads(out.splitlines()[-1])
    sys.path.insert(0, str(folder))
    from run import errors

    return {tag: errors(tag, r["out"], r["iso"])[1] for tag, r in got["tags"].items()}


def hebrew(checkout, work):
    """Scores of all systems of the Hebrew benchmark, with ours, by its own script."""
    shutil.copytree(checkout, work, ignore=shutil.ignore_patterns(".git"))
    data = work / "web" / "data"
    lines = [l.split("\t")[0] for l in (data / "phonikud.tsv").read_text(encoding="utf8").splitlines()]
    said = subprocess.run(["uv", "run", "--no-project", "--with", "wasmtime", HERE / "say.py", "he"], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(said) == len(lines)
    rows = []
    for line, ipa in zip(lines, said):
        ipa = ipa.replace("ʦ", "ts").replace("ʧ", "tʃ").replace("ʤ", "dʒ")
        words, heard = line.split(), ipa.split()
        if len(words) == len(heard):  # its notation writes the glottal stop at the start of a word too, ours leaves it out
            heard = [re.sub("^(?=ˈ?[aeiou])", "ʔ", h) if re.match("[^א-ת]*[אע]", w) else h for w, h in zip(words, heard)]
        rows.append(line + "\t" + " ".join(heard))
    (data / "ours.tsv").write_text("\n".join(rows) + "\n", encoding="utf8")
    out = subprocess.run(["uv", "run", "scripts/benchmark.py"], cwd=work, capture_output=True, text=True, check=True).stdout
    return {m[1].strip(): [f"{100 * float(m[i]):.1f}" for i in (2, 3)] for m in re.finditer(r"^(\w+) +([\d.]+) +([\d.]+) +[\d.]+ +\d+$", out, re.M)}


def published(checkout):
    """The table of tinyg2p's README."""
    text = (checkout / "README.md").read_text(encoding="utf8").split("## Accuracy")[1].split("## Speed")[0]
    rows = [[c.strip().strip("*") for c in l.strip("|").split("|")] for l in text.splitlines() if l.startswith("|")]
    return {r[0]: {t: c for t, c in zip(rows[0][1:], r[1:]) if c and t in TAGS} for r in rows[2:]}


def table(kept, checkout):
    names, theirs = json.loads((HERE / "systems" / "names.json").read_text(encoding="utf8")), published(checkout)
    out = ["| | licence of code | licence of data | to ship | " + " | ".join(TAGS.values()) + " | Hebrew |", "|---" * (len(TAGS) + 5) + "|"]
    for key, n in names.items():
        mine, other, he = kept["words"].get(key, {}), theirs.get(n["name"], {}), kept["hebrew"].get(n.get("hebrew", key))
        cells = [mine[t] if t in mine else other[t] + "°" if t in other else "" for t in TAGS]
        out.append(f"| {n['name']} | {n['code']} | {n['data']} | {n['size']} | " + " | ".join(cells) + f" | {he[0] if he else ''} |")
    return "\n".join(out)


def main():
    checkout, heb, systems = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    kept = json.loads(KEPT.read_text(encoding="utf8")) if KEPT.exists() else {"words": {}, "hebrew": {}, "run": {}}
    os.environ.setdefault("G2P", str(HERE.parent))
    with tempfile.TemporaryDirectory() as work:
        folder = bench(checkout, Path(work) / "tinyg2p")
        with ThreadPoolExecutor(4) as pool:
            runs = {pool.submit(hebrew, heb, Path(work) / "heb") if s == "he" else pool.submit(measure, folder, s): s for s in systems}
            for r in as_completed(runs):
                s = runs[r]
                try:
                    got = r.result()
                except subprocess.CalledProcessError as e:
                    print(s, "failed", (e.stderr or "")[-300:], flush=True)
                    continue
                if s == "he":
                    kept["hebrew"] = got
                else:
                    kept["words"][s] = got
                kept["run"][s] = str(date.today())
                print(s, got, flush=True)
    KEPT.write_text(json.dumps(kept, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf8")
    if DOC.exists():
        head, rest = DOC.read_text(encoding="utf8").split("<!-- table -->\n")[0], DOC.read_text(encoding="utf8").split("<!-- /table -->")[1]
        DOC.write_text(f"{head}<!-- table -->\n{table(kept, checkout)}\n<!-- /table -->{rest}", encoding="utf8")


main()
