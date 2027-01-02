"""The rule-based number formats of CLDR (common/rbnf/<language>.xml,
https://unicode.org/reports/tr35/tr35-numbers.html) as data for engine/src/number.blood. packs/<language>/numbers.txt
holds their text.
"""

from __future__ import annotations

import re
import unicodedata

from gato_rules import PackError, Rules

SET_NAME = "%+[A-Za-z0-9_-]+"


def _clean(s: str) -> str:
    """CLDR marks word parts with soft hyphens and zero-width spaces."""
    return s.replace("\u00ad", "").replace("\u200b", "")


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _forms(texts: list[str]) -> list[str]:
    """ "one|more", or "one|few|many|fraction" as in Polish."""
    one = texts[0] if texts else ""
    two = texts[1] if len(texts) > 1 else one
    if len(texts) < 3:
        return [one, two]
    return [one, two, texts[2], texts[3] if len(texts) > 3 else texts[2]]


def parse_numbers(r: Rules, source: str) -> dict:
    names: dict[str, int] = {}
    texts: list[list[str]] = []
    for raw in source.split("\n"):
        line = raw.strip()
        head = re.fullmatch(rf"({SET_NAME}):", line)
        if head:
            names[head[1]] = len(texts)
            texts.append([])
        elif line and not line.startswith("//") and texts:
            texts[-1].append(line)

    def index(name: str) -> int:
        if name not in names:
            raise PackError(f"numbers.txt has no rule set {name}")
        return names[name]

    def parts(text: str, own: int) -> list:
        out: list = []
        rest = text
        while rest:
            plural = re.match(r"\$\((?:cardinal|ordinal),([^)]*)\)\$", rest)
            sub = re.match(rf"(<|>>>|>|=)({SET_NAME}|[#,.0]+)?(<|>|=|)", rest)
            if plural:
                forms = {m[1]: _clean(m[2]) for m in re.finditer(r"([A-Za-z0-9_]+)\{([^}]*)\}", plural[1])}
                other = forms.get("other", "")
                out.append([forms.get("one", other), forms.get("few", other), other])
                rest = rest[len(plural[0]):]
            elif rest[0] == "[":
                end = rest.index("]")
                some, *none = rest[1:end].split("|")
                out.append([parts(some, own), parts(none[0] if none else "", own)])
                rest = rest[end + 1:]
            elif sub:
                what = {"<": "q", "=": "w", ">>>": "p"}.get(sub[1], "r")
                target = sub[2] or ""
                out.append([what, index(target) if target.startswith("%") else own])
                rest = rest[3 if what == "p" else len(sub[0]):]
            else:
                plain = re.match(r"[^<>=$\[]+|[$]", rest)[0]
                out.append(_clean(plain))
                rest = rest[len(plain):]
        return out

    minus: list[str] = []
    sets = []
    for own, lines in enumerate(texts):
        rules = []
        for line in lines:
            m = re.fullmatch(r"([^:]+):\s*(.*);", line)
            if not m:
                raise PackError(f"numbers.txt: not a rule: {line}")
            text = re.sub(r"^'", "", m[2])
            if m[1] == "-x":
                minus.append(_clean(re.sub(r">.*$", "", text)).strip())
            key = re.fullmatch(r"([0-9]+)(?:/([0-9]+))?(>*)", m[1])
            if not key or re.search(r"=[#0]", text):
                continue  # fractions and negative numbers are read by the engine itself
            base, radix = int(key[1]), int(key[2] or 10)
            divisor = 1
            while divisor * radix <= base:
                divisor *= radix
            for _ in key[3]:
                divisor = max(1, divisor // radix)
            rules.append({"base": base, "divisor": divisor, "parts": parts(text, own)})
        # A set may start above 0 because it is only used for a remainder.
        if not rules or rules[0]["base"] != 0:
            rules.insert(0, {"base": 0, "divisor": 1, "parts": []})
        sets.append(rules)

    out: dict = {"sets": sets, "cardinal": -1, "year": None, "ordinals": [], "before": [], "counters": [], "group": "",
                 "point": [], "minus": minus[0] if minus else "", "plus": "", "units": [], "cents": [], "ahead": [], "digits": [],
                 "solid": False}
    more: dict = {}  # left out of the pack where unused
    months: list[str] = []
    for line, key, value in r.numbers:
        word, *rest = key.split()
        cells = [x.strip() for x in value.split("|")]
        cell = lambda i, other="": cells[i] if i < len(cells) else other  # noqa: E731

        def fail():
            raise PackError(f"line {line}: not a number setting: {key}")

        if key == "cardinal":
            out["cardinal"] = index(value)
        elif key == "year":
            name, low, high = value.split()[:3]
            out["year"] = [index(name), int(low), int(high)]
        elif word == "ordinal":
            out["ordinals"] += [[x, index(value)] for x in rest]
        elif word == "before":
            out["before"] += [[x, index(value)] for x in rest]
        elif word == "counter":
            out["counters"] += [[_nfc(x), index(value)] for x in rest]
        elif key == "group":
            out["group"] = value.replace(" ", "").replace("space", " ", 1)
        elif word == "point":
            out["point"] += [[x, value] for x in rest]
        elif key in ("minus", "plus"):
            out[key] = value
        elif word == "unit":
            forms = _forms(value.split("|"))
            out["units"] += [[x, *forms] for x in rest]
        elif word == "cents":
            joint, *names_ = value.split("|")
            out["cents"] += [[x, joint, *_forms(names_)] for x in rest]
        elif word == "after":
            more.setdefault("after", []).extend([_nfc(x), index(value)] for x in rest)
        elif word in ("time", "time-after"):
            hour = cell(0)
            for before in [""] if word == "time" else rest:
                more.setdefault("times", []).append(
                    {"after": before, "hour": index(hour), "join": cell(1), "minute": index(cell(2, hour) or hour), "zero": cell(3)})
        elif key == "time-h":
            more["hour_h"] = True
        elif key == "months":
            months = cells
        elif key == "date":
            if len(months) != 12:
                raise PackError(f"line {line}: a date needs twelve months before it")
            more["dates"] = [{"day": index(cell(0)), "join": cell(1), "year": index(cell(2, cell(0))), "months": months}]
            if cell(3) == "year first":
                more["dates"][0]["first"] = True
        elif word == "spell" and len(rest) == 1:
            more.setdefault("spell", []).append([rest[0], value])
        elif word == "name" and len(rest) == 1:
            more.setdefault("names", []).append([_nfc(rest[0]), value])
        elif word == "capitals":
            letters = dict(more.get("names", []))
            for x in rest:
                said = " ".join(letters.get(c) or fail() for c in x) if value == "spelled" else value
                more.setdefault("capitals", []).append([_nfc(x), said])
        elif word == "fraction" and len(rest) == 1:
            m = re.fullmatch(r"(%[A-Za-z0-9_-]+)\s+(.+)", value) or fail()
            more.setdefault("fractions", []).append({"of": int(rest[0]), "set": index(m[1]), "forms": _forms(m[2].split("|"))})
        elif key == "endings":
            more.setdefault("endings", []).extend(value.split())
        elif word == "joint" and len(rest) == 2:
            more.setdefault("joints", []).append([*rest, value])
        elif key == "price" and value == "sign last":
            more["last"] = True
        elif key == "decimals" and value == "pairs":
            more["pairs"] = True
        elif word in ("roman-after", "roman-before"):
            name, upto, *beyond = [*value.split(), "39"] if len(value.split()) == 1 else value.split()
            for x in rest:
                more.setdefault("romans", []).append({
                    "word": _nfc(x), "after": word == "roman-after", "set": index(name), "upto": int(upto),
                    "beyond": index(beyond[0] if beyond else name)})
        elif word == "ahead":
            out["ahead"] += [[x, value] for x in rest]
        elif key == "digits":
            out["digits"] = value.split()
        elif key == "solid":
            out["solid"] = True
        else:
            fail()
    out["units"].sort(key=lambda u: -len(u[0]))
    if out["cardinal"] < 0:
        raise PackError("the numbers section names no cardinal")
    return {**out, **more}
