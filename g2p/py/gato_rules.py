"""The rule file of a language pack: parsing, and a plain interpreter that defines what the rules mean.

Every rule rewrites the lower-case word, in file order. Private letters, written {name}, hold a decision ("this c is
a θ"), so later rules and the sound table can use it. The engine must agree with `read_word` below:
test/test_packs.py compares the two.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

NO_SOUND = "°"
"""The phone of a silent vowel. The engine removes it."""
CLITIC = "ˑ"
"""Marks the joined side of a clitic. A letter to Unicode, so it stays in the word."""
GAP = "_"
"""Printed as a space: a spelled word such as "km" has one name per letter."""
VOWEL_PHONES = set("aeiouɛɔəɨʉɯɪʊæɑɒʌøœyɐʏɵɘɜɞɶɤ")
NAME = "[A-Za-z0-9_]+"


class PackError(Exception):
    pass


@dataclass
class Slot:
    """One position of a context: one of these strings. star: any number of them, also none. negated: one letter that
    is none of them."""

    any: list[str]
    star: bool = False
    negated: bool = False


@dataclass
class Anchored:
    edge: bool
    slots: list[Slot]


@dataclass
class Rule:
    line: int
    pairs: list[tuple[str, str]]
    left: Anchored
    right: Anchored


@dataclass
class Sound:
    plain: list[str]
    stressed: list[str] | None
    """For a vowel, its phones under stress."""
    in_stressed: list[str] | None
    """For a consonant, its phones after the stressed vowel."""


@dataclass
class Link:
    """The last phone of a word before a phone of the next word. word: only this word. next_to: the next phone changes
    too."""

    word: str | None
    last: str
    next: list[str]
    to: list[str]
    next_to: str | None


@dataclass
class Example:
    line: int
    word: str
    ipa: str


def _text() -> dict:
    """The text section: how a sentence is cleaned and its clitics marked. The order of the keys is that of the pack."""
    return {"keep": " 0123456789", "signs": "", "apart": False, "replace": [], "join": "", "silent": "",
            "proclitics": [], "enclitics": [], "hosts": "", "split": "", "attach": []}


@dataclass
class Rules:
    sets: dict[str, list[str]] = field(default_factory=dict)
    rules: list[Rule] = field(default_factory=list)
    sounds: dict[str, Sound] = field(default_factory=dict)
    vowels: set[str] = field(default_factory=set)
    accents: list[str] = field(default_factory=list)
    stress: list[tuple[int, list[str]]] = field(default_factory=list)
    """(from the end, endings)."""
    fallback: str = "last"
    """Where stress falls without an accent or a listed ending. "start" is the second vowel, but never the last one."""
    avoid: dict[str, None] = field(default_factory=dict)
    """Weak vowels: with fallback "second", stress moves from one of these to the last vowel."""
    words: dict[str, str] = field(default_factory=dict)
    unstressed: list[str] = field(default_factory=list)
    letter_names: dict[str, str] = field(default_factory=dict)
    spelled_if_without: dict[str, None] = field(default_factory=dict)
    links: list[Link] = field(default_factory=list)
    after: list[Rule] = field(default_factory=list)
    """Rules on the finished phones of a stretch of words, with a space between words."""
    line: list[Rule] = field(default_factory=list)
    """Rules on the whole text once it is read, marks included."""
    text: dict = field(default_factory=_text)
    numbers: list[tuple[int, str, str]] = field(default_factory=list)
    """(line, key, value) of the numbers section."""
    split_other: float | None = None
    """The price of a letter that the word list for splitting text does not have."""
    examples: list[Example] = field(default_factory=list)
    texts: list[Example] = field(default_factory=list)
    """Whole texts with their phones, for the engine only: numbers, splits and nets are not in the interpreter."""
    privates: dict[str, str] = field(default_factory=dict)

    def private(self, name: str) -> str:
        # Private Use Area letters. The engine lower-cases and normalises words, and neither changes these.
        if name not in self.privates:
            self.privates[name] = chr(0xE200 + len(self.privates))
        return self.privates[name]

    def letters_of(self, text: str, line: int = 0) -> list[str]:
        """ "{ll}a" to its letters, one string per letter."""
        out = []
        for m in re.finditer(r"\{([^{}\s]+)\}|([{}])|([\s\S])", text):
            if m[2] is not None:
                raise PackError(f"line {line}: unmatched brace in {text}")
            out.append(self.private(m[1]) if m[1] is not None else m[3])
        return out

    def letters(self, text: str) -> str:
        """The letters of a string in the notation of the rule file, with private letters as {name}."""
        return "".join(self.letters_of(text))


def codes(s: str) -> str:
    """U+200C in a rule file stands for that character, for those that cannot be seen."""
    return re.sub(r"U\+([0-9A-F]{4,5})", lambda m: chr(int(m[1], 16)), s)


def parse_rules(source: str, parent: str = "") -> Rules:
    """parent: the rules of the pack that this one extends. They run first; sounds and words given again here replace
    theirs."""
    if re.search(r"^apart = yes$", source, re.M):
        source = unicodedata.normalize("NFD", source)  # the rules see letters, so syllables in the file are letters too
    own = 0 if parent == "" else len(parent.split("\n"))
    given: set[str] = set()
    r = Rules()
    line = 0

    def fail(why: str, at: int | None = None):
        raise PackError(f"line {line if at is None else at}: {why}")

    def named(name: str) -> list[str]:
        return r.sets[name] if name in r.sets else fail(f"unknown set <{name}>")

    def items(text: str) -> list[str]:
        out = []
        for token in text.split():
            # "c<V>d" is one item per vowel.
            combined = [""]
            for part in filter(None, re.split(rf"(<{NAME}>)", token)):
                m = re.fullmatch(rf"<({NAME})>", part)
                following = named(m[1]) if m else ["".join(r.letters_of(part, line))]
                combined = [a + b for a in combined for b in following]
            out += combined
        return out

    # "<V>s#": a set, the letter s, the word edge. "<V>*": any number from the set. "<^V>": a letter outside the set.
    def context(text: str, side: str) -> Anchored:
        edge = False
        rest = text
        if side == "left" and rest.startswith("#"):
            edge, rest = True, rest[1:]
        if side == "right" and rest.endswith("#"):
            edge, rest = True, rest[:-1]
        if "#" in rest:
            fail("# belongs at the outer edge of a context")
        slots = []
        for part in filter(None, re.split(rf"(<\^?{NAME}>\*?)", rest)):
            m = re.fullmatch(rf"<(\^?)({NAME})>(\*?)", part)
            if m:
                slots.append(Slot(named(m[2]), m[3] != "", m[1] != ""))
            else:
                slots += [Slot([c]) for c in r.letters_of(part, line)]
        return Anchored(edge, slots)

    # A set at the start of a left context may list whole beginnings, "#ser": these make a second rule with the edge.
    def edges(rule: Rule) -> list[Rule]:
        first = rule.left.slots[0] if rule.left.slots else None
        whole = [x for x in first.any if x.startswith("#")] if first else []
        if any(len(y) > 1 and "#" in y for x in rule.left.slots[1:] + rule.right.slots for y in x.any):
            fail("a set with # can only start a left context", rule.line)
        if not whole:
            return [rule]
        if first.negated or first.star or rule.left.edge:
            fail("a set with # stands alone at the start of a left context", rule.line)

        def with_(any_: list[str], edge: bool) -> Rule:
            left = Anchored(edge, [Slot(any_, first.star, first.negated), *rule.left.slots[1:]])
            return Rule(rule.line, rule.pairs, left, rule.right)

        rest = [x for x in first.any if not x.startswith("#")]
        return [with_([x[1:] for x in whole], True), *([with_(rest, False)] if rest else [])]

    def examples(text: str | None) -> None:
        for pair in filter(None, (x.strip() for x in (text or "").split(","))):
            m = re.fullmatch(r"(\S+) (.+)", pair) or fail(f'example "{pair}" is not "word ipa"')
            r.examples.append(Example(line, m[1], m[2]))

    section = ""
    for i, raw in enumerate((source if parent == "" else f"{parent}\n{source}").split("\n")):
        line = i + 1 if i < own else i + 1 - own  # the parent's lines are checked in its own build
        if i == own:
            section = ""
            given.clear()
        text = re.sub(r"(^|\s)//.*$", "", raw, count=1).strip()
        if not text:
            continue
        head = re.fullmatch(rf"\[({NAME})\]", text)
        if head:
            section = head[1]
            continue
        cut = text.find(" | ")
        body = (text if cut < 0 else text[:cut]).strip()
        if i >= own:
            examples(None if cut < 0 else text[cut + 3:])
        eq = re.split(r"\s+=\s+|\s+=$", body)

        def two() -> tuple[str, str]:
            return (eq[0], eq[1]) if len(eq) == 2 else fail('expected "x = y"')

        if section == "sets":
            k, v = two()
            r.sets[k] = items(v)
        elif section in ("rules", "after", "line"):  # "+" in an after or line rule is the space between two words
            m = re.fullmatch(r"(.+?) ->(.*?)(?: / (\S*)_(\S*))?", body) or fail(f"not a rule: {body}")
            source_ = ["" if x == "0" else x for x in items(m[1])]  # "0 -> x" puts a letter in
            to = [""] if m[2].strip() == "" else ["" if x == "0" else x for x in items(m[2])]
            if len(to) != len(source_) and len(to) != 1:
                fail("one target, or one per source")
            pairs = [(f, to[0] if len(to) == 1 else to[k]) for k, f in enumerate(source_)]
            rule = Rule(line, pairs, context(m[3] or "", "left"), context(m[4] or "", "right"))
            if section == "rules":
                r.rules += edges(rule)
                continue
            for side in (rule.left, rule.right):
                side.slots = [Slot([a.replace("+", " ") for a in s.any], s.star, s.negated) for s in side.slots]
            rule.pairs = [(f.replace("+", " "), t.replace("+", " ")) for f, t in pairs]
            (r.after if section == "after" else r.line).append(rule)
        elif section == "sounds":
            k, v = two()

            def phones(x: str) -> list[str]:
                return [] if x == "0" else list("".join(x.split()))

            silent = re.fullmatch(r"(.+) / (.+) in stressed syllable", v)
            parts = [phones(x) for x in ([silent[1]] if silent else v.split(" / "))]
            plain, stressed = parts[0], parts[1] if len(parts) > 1 else None
            for letter in items(k):
                if letter in given:
                    fail(f"second sound for {k}")
                given.add(letter)
                r.vowels.discard(letter)
                r.sounds[letter] = Sound(plain, stressed, phones(silent[2]) if silent else None)
                if stressed is not None:
                    r.vowels.add(letter)
        elif section == "stress":
            if body.startswith("accent "):
                r.accents += items(body[7:])
                continue
            if body.startswith("avoid "):
                r.avoid.update(dict.fromkeys(items(body[6:])))
                continue
            m = (re.fullmatch(r"(none|(last|second|third|fourth)(?: (from start)| if ends in (.+))?)", body)
                 or fail(f"not a stress rule: {body}"))
            if m[4]:
                r.stress.append((["last", "second", "third", "fourth"].index(m[2]) + 1, items(m[4])))
            elif body == "second from start":
                r.fallback = "start"
            elif body in ("none", "last", "second"):
                r.fallback = body
            else:
                fail(f"not a stress rule: {body}")
        elif section == "words":  # "flor(s) = flˈɔ(s)" is two words; "@" reads the word as another spelling
            k, v = two()
            read = "@" + r.letters(v[1:]) if v.startswith("@") else v
            if ("(" in k) != ("(" in v):
                fail("( ) must stand on both sides")
            for word in k.split():
                r.words[re.sub(r"\(.*\)", "", word, count=1)] = re.sub(r"\(.*\)", "", read, count=1)
                if "(" in word:
                    r.words[re.sub(r"[()]", "", word)] = re.sub(r"[()]", "", read)
        elif section == "accented":  # words with the accents that the usual spelling leaves out: "sàbato"
            for w in body.split():
                plain = unicodedata.normalize("NFC", re.sub("[\u0300-\u0302]", "", unicodedata.normalize("NFD", w)))
                if plain == w:
                    fail(f"{w} has no accent")
                r.words[plain] = "@" + w
        elif section == "links":
            m = (re.fullmatch(r"(?:(\S+): )?(.+?) -> (\S+) / _ ([^>]+?)(?: -> (\S+))?", body)
                 or fail(f"not a link: {body}"))
            last, to, following = m[2].split(), list(m[3]), m[4].split()
            if len(last) == 1:
                r.links.append(Link(m[1], last[0], following, to, m[5]))
            elif len(to) != len(last):
                fail("one target phone per phone")
            else:
                r.links += [Link(m[1], x, following, [to[k]], m[5]) for k, x in enumerate(last)]
        elif section == "text":
            k, v = two()
            t = r.text
            if k == "keep":
                t["keep"] += v
            elif k == "signs":
                t["signs"] += codes(v).replace(" ", "")  # belong to a word like letters
            elif k == "apart":
                t["apart"] = v == "yes"  # 한 is ㅎ ㅏ ㄴ
            elif k == "join":
                t["join"] = v
            elif k == "split":
                t["split"] = v  # these marks are a space between two words
            elif k == "attach":
                t["attach"] += v.split()  # read as one word with the next: Polish w, z
            elif k == "silent":
                t["silent"] = v  # a vowel without sound, for words that have none (dvd)
            elif k == "hosts":
                t["hosts"] = v
            elif k in ("proclitics", "enclitics"):
                t[k] += v.split()
            elif k.startswith("replace "):
                t["replace"] += [[codes(x), " " if v == "space" else codes(v)] for x in k[8:].split()]
            else:
                fail(f"unknown text field {k}")
        elif section == "numbers":
            key, value = (body, "") if len(eq) == 1 else two()
            r.numbers.append((line, codes(key), codes(value)))
        elif section == "split":
            k, v = two()
            if k != "other" or not float(v) > 0:
                fail('expected "other = price"')
            r.split_other = int(float(v)) if float(v).is_integer() else float(v)
        elif section == "texts":
            m = re.fullmatch(r"(.+?) => (.+)", body) or fail(f'not "text => ipa"')
            if i >= own:
                r.texts.append(Example(line, m[1], m[2]))
        elif section == "unstressed":
            r.unstressed += body.split()
        elif section == "letters":
            k, v = two()
            if k == "vowels":
                r.spelled_if_without.update(dict.fromkeys(items(v)))
            else:
                r.letter_names[k] = v
        elif section == "tests":
            if i >= own:
                examples(body)
        else:
            fail("text outside a known section")

    line = 0
    silent = r.text["silent"]
    if silent:
        for w, x in list(r.words.items()):
            if not any(c in r.vowels for c in w):
                r.words[w + silent] = x

    def plain_of(c: str) -> list[str]:
        return r.sounds[c].plain if c in r.sounds else fail(f"no sound for {c}", 0)

    # The text step marks a clitic on its joined side: "l'home" is lˑ home, "anar-se" is anarˑ ˑse.
    for w in r.text["proclitics"]:
        if w + CLITIC not in r.words:
            r.words[w + CLITIC] = "".join(p for c in w for p in plain_of(c))
    for w in r.text["enclitics"]:
        if w in r.words:
            r.words[CLITIC + w] = r.words[w]
        else:
            r.unstressed.append(CLITIC + w)
    for a in r.text["attach"]:
        r.unstressed += [a + CLITIC + w for w in list(r.unstressed)]
    return r


def finish(r: Rules, phones: list[str]) -> str:
    """The phones of one word on its own, as the engine prints them."""
    s = "".join(phones)
    for rule in r.after:
        s = apply_rule(s, rule)
    s = s.replace(NO_SOUND, "").replace(GAP, " ")
    for rule in r.line:
        s = apply_rule(s, rule)
    return s


def _matches(s: str, at: int, x: Anchored, right: bool) -> bool:
    """Whether the context matches s outward from position at (left: the letters before it, right: from it on)."""
    end = len(s) if right else 0

    def ends(slot: Slot, i: int) -> list[int]:  # where i can move over this slot
        hits = [a for a in slot.any if (s.startswith(a, i) if right else i >= len(a) and s.startswith(a, i - len(a)))]
        if not slot.negated:
            return [i + len(a) if right else i - len(a) for a in hits]
        return [] if hits or i == end else [i + 1 if right else i - 1]

    def go(k: int, i: int) -> bool:
        if k == len(x.slots):
            return not x.edge or i == end
        slot = x.slots[k if right else len(x.slots) - 1 - k]
        if not slot.star:
            return any(go(k + 1, j) for j in ends(slot, i))
        for _ in range(64):
            if go(k + 1, i):
                return True
            moved = ends(slot, i)
            if not moved or moved[0] == i:
                return False
            i = moved[0]
        return False

    return go(0, at)


def typed(r: Rules, word: str) -> str:
    """A typed word as the text step hands it to the rules."""
    if r.text["apart"]:
        word = unicodedata.normalize("NFD", word)
    for source, to in r.text["replace"]:
        word = word.replace(source, to)
    return word


def apply_rule(s: str, rule: Rule) -> str:
    """One rule on every place of s at once: contexts see the word as it was before the rule."""
    out = []
    i = 0
    while i <= len(s):
        for source, to in rule.pairs:
            if s.startswith(source, i) and _matches(s, i, rule.left, False) and _matches(s, i + len(source), rule.right, True):
                out.append(to)
                i += len(source)
                if source:
                    break
                out.append(s[i:i + 1])  # a letter was put in, the next one stays
                i += 1
                break
        else:
            out.append(s[i:i + 1])
            i += 1
    return "".join(out)


def rewrite(r: Rules, word: str) -> str:
    for rule in r.rules:
        word = apply_rule(word, rule)
    return word


def stress_at(r: Rules, s: str) -> int:
    """The stressed position in the rewritten word, or -1."""
    vowels = [i for i, c in enumerate(s) if c in r.vowels]
    n = len(vowels)
    for i in reversed(vowels):
        if s[i] in r.accents:
            return i
    if n == 0 or r.fallback == "none":
        return -1
    if n == 1:
        return vowels[0]
    for from_end, endings in r.stress:
        if n >= from_end and s.endswith(tuple(endings)):
            return vowels[n - from_end]
    if r.fallback == "start":
        return vowels[0 if n == 2 else 1]
    weak = lambda i: s[i] in r.avoid  # noqa: E731
    return vowels[n - 1 if r.fallback == "last" or (weak(vowels[n - 2]) and not weak(vowels[n - 1])) else n - 2]


def mark(phones: list[str]) -> list[str]:
    v = next((i for i, p in enumerate(phones) if p in VOWEL_PHONES), -1)
    return phones if v < 0 or "ˈ" in phones else [*phones[:v], "ˈ", *phones[v:]]


def _guess(r: Rules, word: str, stressed: bool) -> list[str]:
    s = rewrite(r, word)
    q = stress_at(r, s) if stressed else -1
    syllable = -1  # consonants belong to the vowel before them, as in the compiled model
    out: list[str] = []
    for i, c in enumerate(s):
        if c in r.vowels:
            syllable = i
        sound = r.sounds.get(c)
        if sound is None:
            raise PackError(f'"{word}": no sound for letter {c} (U+{ord(c):x})')
        if i == q:
            out += mark(sound.stressed)
        else:
            out += sound.in_stressed if q >= 0 and syllable == q and sound.in_stressed is not None else sound.plain
    return out


def read_word(r: Rules, word: str) -> list[str]:
    """The phones of one lower-case word."""
    listed = r.words.get(word)
    if listed is not None:
        return read_word(r, listed[1:]) if listed.startswith("@") else list(listed)

    def sounds(w: str) -> list[str]:
        return [p for p in _guess(r, w, True) if p != NO_SOUND]

    if r.text["silent"] != "" and not any(c == CLITIC or c in r.vowels for c in word):
        return sounds(word + r.text["silent"])
    if word in r.unstressed:
        return _guess(r, word, False)
    name = r.letter_names.get(word)
    if name is not None:
        return read_word(r, name)
    if r.letter_names and (len(word) > 1 or word in r.letter_names) and not any(c in r.spelled_if_without for c in word):
        out: list[str] = []
        for i, c in enumerate(word):
            out += [GAP] if i else []
            out += read_word(r, r.letter_names.get(c, c))
        return out
    return sounds(word)
