"""Copies rule sets of a CLDR file with everything they call:
python3 py/gato_cldr.py common/rbnf/es.xml %spellout-numbering-year %spellout-ordinal-masculine > packs/es/numbers.txt
"""

import re
import sys
from pathlib import Path


def copy(xml: str, wanted: list[str]) -> str:
    source = xml.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    spellout = re.search(r'<rulesetGrouping type="SpelloutRules">[\s\S]*?<!\[CDATA\[([\s\S]*?)\]\]>', source)[1]
    sets = {re.match(r"%[%A-Za-z0-9_-]+", s)[0]: s.strip() for s in re.split(r"(?m)^(?=%)", spellout) if s.strip()}
    used: set[str] = set()

    def add(name: str) -> None:
        if name not in sets:
            raise SystemExit(f"no rule set {name}")
        if name in used:
            return
        used.add(name)
        for other in re.findall(r"%[%A-Za-z0-9_-]+", sets[name][len(name):]):
            add(other)

    for name in wanted:
        add(name)
    head = "// From CLDR, common/rbnf (Unicode License v3). Copied by py/gato_cldr.py."
    return "\n".join([head, *(s for name, s in sets.items() if name in used)]) + "\n"


if __name__ == "__main__":
    sys.stdout.write(copy(Path(sys.argv[1]).read_text(encoding="utf-8"), sys.argv[2:]))
