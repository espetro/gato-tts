"""Writes the training table for the Hebrew net from vowelled sentences: each letter with the phones that it stands for.

python3 data/he.py <knesset_nikud_v6.txt> <out.tsv> [--rows 250000]

The text marks more than usual spelling with points does: U+05AB on the stressed syllable if it is not the last, U+05BD
on a shva that is heard, U+05AF on a letter of the full spelling that is silent, and | after a prefix.
"""
import argparse, random, re, unicodedata

VOWELS = {"\u05b7": "a", "\u05b2": "a", "\u05b8": "a", "\u05c7": "o", "\u05b3": "o", "\u05b6": "e", "\u05b5": "e", "\u05b1": "e", "\u05b4": "i", "\u05b9": "o", "\u05ba": "o", "\u05bb": "u"}
SHVA, DAGESH, SIN, STRESS, HEARD, SILENT = "\u05b0", "\u05bc", "\u05c2", "\u05ab", "\u05bd", "\u05af"
SOUND = dict(zip("אבגדהוזחטיכךלמםנןסעפףצץקרשת", "ʔ v ɡ d h v z χ t j χ χ l m m n n s ʔ f f ʦ ʦ k ʁ ʃ t".split()))
HARD = {"ב": "b", "כ": "k", "ך": "k", "פ": "p", "ף": "p"}
WEAK = set("את של על אל עם כי גם אם או מן עד אך".split())
FOREIGN = {"ג": ("ɡ", "ʤ"), "ז": ("z", "ʒ"), "צ": ("ʦ", "ʧ")}

# Words with an early stress that the text often leaves out, after up to two prefix letters.
EARLY = re.compile("[ובהלמשכ]{0,2}(הביתה|אבא|אמא|סבא|סבתא|לנו|אתנו|איתנו|עמנו|לצערנו|"
                   "(גרמנ|סור|אתיופ|רוס|אוסטר|אוסטרל|בלג|דנ|נורבג|שבד|הונגר|רומנ|בולגר|אלבנ|סרב|קרואט|איטל|אנגל|בריטנ|גאורג|ארמנ|אס|טורק)יה)")


def early(plain, units, out):
    """Whether a word without the sign of an early stress has one all the same: on the vowel before the last."""
    voiced = [j for j in range(len(out)) if out[j][2]]
    if len(voiced) < 2:
        return False
    a, b = voiced[-2:]
    segol = "\u05b6"
    return bool(
        EARLY.fullmatch(plain)
        # מים, ידיים, ירושלים, but not חיים
        or plain.endswith("ים") and out[b][:3] == ["י", "j", "i"] and out[a][2] == "a" and not plain.endswith("חיים")
        # אחרת, במסגרת, פרס, שגב
        or b == a + 1 and b == len(out) - 2 and segol in units[a][1] and segol in units[b][1] and plain != "ושאת"
        # עלינו, אבינו, but not אינו, ציינו, שינו
        or re.search("[^י]ינו$", plain) and len(plain) > 4 and out[b][2] == "u" and out[a][2] in "ei" and not re.fullmatch("[ושה]{0,2}[שפמזקעדכ]ינו", plain)
        or len(plain) > 5 and plain.endswith("ציה") and out[a][2] in "aeo" and plain[-4] in "זטאלנרמד"
    )


def read(word):
    """[[letter, consonant, vowel, vowel before consonant]] of a word with points, stress included, or None."""
    units = [(m[1], m[2]) for m in re.finditer("([א-ת])([\u0591-\u05c7]*)", word)]
    out, stressed = [], None
    for k, (c, marks) in enumerate(units):
        last = k == len(units) - 1
        vowel = next((VOWELS[m] for m in marks if m in VOWELS), "")
        before = out[-1] if out else None
        open_ = before is not None and before[2] == "" and not before[4]  # the letter before has no vowel of its own yet
        sound = HARD.get(c, SOUND[c]) if DAGESH in marks else SOUND[c]
        # The vowel of this letter may be written on a vav after it, as in הוּא and יוֹם: the letter is heard then.
        after = units[k + 1] if k + 1 < len(units) and not vowel and SHVA not in marks else ("", "")
        carried = after[0] == "ו" and (DAGESH in after[1] and SHVA not in after[1] or any(VOWELS.get(m) == "o" for m in after[1])) and not (DAGESH in after[1] and any(m in VOWELS for m in after[1]))
        if c == "ש" and SIN in marks:
            sound = "s"
        if SILENT in marks:
            sound = vowel = ""
        elif c == "ו":
            if DAGESH in marks and not vowel and SHVA not in marks and (before is None or open_):
                sound, vowel = "", "u"
            elif vowel == "o" and open_:
                sound = ""
        elif c == "י" and not vowel and not carried and SHVA not in marks:
            if before is not None and before[2] in ("i", "e") or before is not None and before[2] == "a" and k + 1 < len(units) and units[k + 1] == ("ו", ""):
                sound = "j" if "\u05b5" in units[k - 1][1] else ""  # tsere and yod are ej, as in בין and לפני; segol and yod are e
        elif c in "אע" and not vowel and not carried:
            sound = ""
        elif c == "ה" and not vowel and not carried and SHVA not in marks and DAGESH not in marks:
            sound = ""
        elif c == "ה" and last and not vowel:
            sound = ""  # the h of שלה is not heard today
        if c in "אע" and k == 0:
            sound = ""
        if SHVA in marks and HEARD in marks:
            vowel = "e"
        furtive = last and vowel == "a" and c in "חעה" and before is not None and any(u[2] for u in out)
        if furtive and (c == "ח" or DAGESH in marks or c == "ע"):
            out.append([c, "a", "", "", False])
            if c == "ח":
                out[-1][1] = "aχ"
        else:
            out.append([c, sound, vowel, "", SHVA in marks])
        if STRESS in marks:
            stressed = k
    plain = "".join(c for c, _ in units)
    if stressed is not None and not out[stressed][2]:  # the sign stands on the consonant, the vowel may be the next letter
        after = stressed + 1 if stressed + 1 < len(out) and out[stressed + 1][2] and not out[stressed + 1][1] and SHVA not in units[stressed][1] else None
        stressed = after if after is not None else next((j for j in range(stressed, -1, -1) if out[j][2]), None)
    if plain not in WEAK:
        if stressed is None and early(plain, units, out):
            stressed = [j for j in range(len(out)) if out[j][2]][-2]
        if stressed is None or not out[stressed][2]:
            stressed = next((j for j in range(len(out) - 1, -1, -1) if out[j][2] and SHVA not in units[j][1]), None)
        if stressed is not None:
            out[stressed][3] = "ˈ"
    return [(c, (s + stress + v) or "-") for c, s, v, stress, _ in out]


def foreign(rows, k):
    """The same row with one letter written as in foreign words: ש as צ', ג as ג', ז as ז'."""
    c, x = rows[k]
    if c == "ש" and x.startswith("ʃ"):
        return rows[:k] + [("צ", x.replace("ʃ", "ʧ")), ("׳", "-")] + rows[k + 1:]
    if c in FOREIGN and x.startswith(FOREIGN[c][0]):
        return rows[:k] + [(c, x.replace(*FOREIGN[c])), ("׳", "-")] + rows[k + 1:]
    return rows


def initials():
    """Initials read as a word with a: מנכ"ל."""
    n = random.choice((3, 3, 4))
    first = {"ב": "b", "כ": "k", "פ": "p"}
    cs = [random.choice("אבגדהזחטכלמנסעפצקרשת") for _ in range(n)]
    out = []
    for k, c in enumerate(cs):
        s = first.get(c, SOUND[c]) if k == 0 else SOUND[c]
        s = "" if c in "אע" and (k == 0 or k == n - 1) else s
        if n == 4 and k == 1 or k == n - 1:
            out.append((c, s or "-"))
        else:
            out.append((c, s + ("ˈ" if k == n - 2 else "") + "a"))
    end = {"כ": "ך", "מ": "ם", "נ": "ן", "פ": "ף", "צ": "ץ"}
    return out[:-1] + [('"', "-"), out[-1]] if out[-1][0] not in end else out[:-1] + [('"', "-"), out[-1]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("out")
    p.add_argument("--rows", type=int, default=250000)
    a = p.parse_args()
    random.seed(1)
    rows, seen = [], set()
    with open(a.text, "rb") as f:
        size = f.seek(0, 2)
        while len(rows) < a.rows:
            f.seek(random.randrange(size))
            f.readline()
            for line in f.readlines(20000):
                for part in re.split(r"[^\u0591-\u05c7א-ת| ]+", unicodedata.normalize("NFC", line.decode("utf8", "ignore")).strip()):
                    words = [w for w in part.replace("|", "").split() if re.search("[א-ת]", w)]
                    if not 1 <= len(words) <= 25 or hash(part) in seen:
                        continue
                    seen.add(hash(part))
                    row = [(" ", "-")]
                    for w in words:
                        r = read(w)
                        if random.random() < 0.02:
                            r = foreign(r, random.randrange(len(r)))
                        if random.random() < 0.004:
                            r = initials()
                        row += r + [(" ", "-")]
                    rows.append(row[random.random() < 0.5:])
    random.shuffle(rows)
    uses = {}
    for r in rows:
        for _, x in r:
            uses[x] = uses.get(x, 0) + 1
    rows = [r for r in rows[: a.rows] if all(uses[x] >= 50 for _, x in r)]
    with open(a.out, "w", encoding="utf8") as f:
        for r in rows:
            f.write("".join(c for c, _ in r) + "\t" + " ".join(x for _, x in r) + "\n")
    print(len(rows), "rows,", sum(map(len, rows)), "letters,", len({x for r in rows for _, x in r}), "labels")


if __name__ == "__main__":
    main()
