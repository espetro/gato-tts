"""python bench/test_bench.py: the benchmark's own rules, on made-up readings."""
import json, random, re, tempfile, zlib
from pathlib import Path

from listen import VOICES, line as spoken, word
from score import score, words, wrong
from sheet import main, sentences, short, sounds, spoil, write
from take import named, take

assert sounds("ʃpˈiːlə") == [("ʃ", 0), ("p", 1), ("iː", 3), ("l", 5), ("ə", 6)]
line, k = spoil("aʊf deːm vˈeːk", ["a", "eː", "v", "k", "s", "uː", "ʊ"], random.Random(1)) or ("", 0)
assert not line, "words under four sounds stay as they are"
line, k = spoil("aʊf ʃtˈʁaːsə", ["a", "s", "k", "uː"], random.Random(1))
assert k == 1 and line != "aʊf ʃtˈʁaːsə" and line.startswith("aʊf ")

planted = {"a": dict(word=1, right="to", shown="tu"), "b": dict(word=0, right="so", shown="su")}
out, found, seen = take(["a\t1\tgo to_it", "b\t1\tsu me", "c\t0\tno", "d\t1\tyes"], planted)
assert (found, seen) == (1, 2) and out == {"a": "go to it", "b": "so me", "d": "yes"}

assert named(["a\t1\tgo tu\t1 to tu", "b\t0\tno\t"]) == {"a": dict(word=1, right="to", shown="tu")}, "phonebench names our mistakes in its file"
assert take(["a\t1\tsj'ete _ ˈ ot'enta_i"], {})[0] == {"a": "sjˈete otˈenta i"}, "removed words are gone, a typed apostrophe is stress"
assert words("tʰjɛ˨˩˦lu˥˩ ʈʂʰɤ˥, ɗɯək˨˩ˀ.") == ["tʰjɛ˨˩˦", "lu˥˩", "ʈʂʰɤ˥", "ɗɯək˨˩ˀ"]
assert words("vˈeːk, nˈaɪn!") == ["vˈeːk", "nˈaɪn"]
assert wrong("a b c".split(), "a c".split()) == ([False, True, False], 0)
assert wrong("a b".split(), "a x b".split()) == ([False, False], 1)
assert score([("a, b!", "a b"), ("a b", "a x")], str) == (4, 25.0, 50.0)

assert spoken("es", "ˈola, ʧˈiko.") == "[['o|l|a _: tS|'i|k|o _:]]"
assert word("es", "dˈos") == "_d|'o|s" and word("es", "nˈada") == "n|'a|d|a" and word("it", "nˈada") == "n|'a|_d|a", "a hard d"
assert word("fr", "bɔ̃ʒuʁ") == "b|O~|Z|'u|r" and word("en", "ɡˈoʊ") == "g|'oU"
assert word("de", "ˈɪç") == "'I|C", "ç is one sound, also when Unicode takes it apart"
page = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")
assert sorted(VOICES) == json.loads(re.search(r"speaks = (\[.*?\])", page)[1]), "the page shows play buttons for the languages the player has"
with tempfile.TemporaryDirectory() as d:
    made, out = dict(language="es", pack="x", items=[dict(id="a", text="¿Sí? </script>", ipa="sˈi")], signs=["s", "i"]), Path(d) / "es.html"
    write(made, out)
    first = out.read_text(encoding="utf-8")
    main(["--refresh", str(out)])
    assert out.read_text(encoding="utf-8") == first, "a refreshed page keeps its sentences"

files = sorted((Path(__file__).parent / "sentences").glob("*.txt"))
assert {f.stem for f in files} == {p.name for p in (Path(__file__).parents[1] / "packs").iterdir() if (p / "pack.toml").exists()}
for f in files:
    rows = sentences(f.stem)
    assert len({n for n, _, _ in rows}) == 100, f.stem
    groups = [g for _, g, _ in rows]
    assert groups in (["everyday"] * 60 + ["numbers"] * 20 + ["names"] * 20, ["drawn"] * 60 + ["numbers"] * 20 + ["names"] * 20), f.stem
    few = short(rows)
    assert len({n for n, _, _ in few}) == 40 and [sum(g == k for _, g, _ in few) for k in ("numbers", "names")] == [10, 10], f.stem
    assert sum(zlib.crc32(n.encode()) % 2 for n, _, _ in few) in range(17, 24), f"{f.stem}: about half of the short page is sealed"
print("ok")
