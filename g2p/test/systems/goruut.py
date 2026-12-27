# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""goruut, a server written in Go. GORUUT is the path of its program (github.com/neurlang/goruut/releases)."""

if __name__ == "__main__":
    import pathlib, sys
    sys.path[0] = str(pathlib.Path(__file__).parents[1])
    import run
    sys.exit(run.serve())

import atexit, json, os, subprocess, tempfile, time, urllib.request

NAME = "goruut"
LANGUAGES = {"de-DE": "German", "en-US": "EnglishAmerican", "es-ES": "Spanish", "fr-FR": "French", "it-IT": "Italian", "ko-KR": "Korean", "pt-BR": "Portuguese", "zh-CN": "ChineseMandarin"}
TAGS = tuple(LANGUAGES)
# Its own letters for sounds that the benchmark writes in another way.
SIGNS = {"de-DE": str.maketrans({"r": "ʁ", "ɾ": "ʁ", "ɜ": "ɐ", "ø": "ʏ"})}
PORT = 20000 + os.getpid() % 20000
server = None


def ask(text, language):
    body = json.dumps({"Language": language, "Languages": [], "Sentence": text, "IsReverse": False}).encode()
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/tts/phonemize/sentence", body, {"Content-Type": "application/json"}), timeout=60) as r:
        return " ".join(w["Phonetic"] for w in json.load(r)["Words"] or [])


def start():
    global server
    work = tempfile.mkdtemp()
    with open(work + "/config.json", "w") as f:
        json.dump({"Port": str(PORT), "AdminPort": str(PORT - 1), "PolicyMaxWords": 9999999}, f)
    # It gets no network but the local one, and may write only to its folder.
    fence = f'(version 1)(allow default)(deny network-outbound (remote ip))(allow network-outbound (remote ip "localhost:*"))(deny file-write*)(allow file-write* (subpath "{os.path.realpath(work)}") (literal "/dev/null"))'
    server = subprocess.Popen((["sandbox-exec", "-p", fence] if os.uname().sysname == "Darwin" else []) + [os.environ["GORUUT"], "--configfile", work + "/config.json"],
                              cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    atexit.register(server.terminate)
    for _ in range(120):
        try:
            return ask("a", "Spanish")
        except OSError:
            time.sleep(0.5)
    raise SystemExit("goruut did not start")


def read_sentence(text, tag):
    if server is None:
        start()
    return ask(text, LANGUAGES[tag]).replace("g", "ɡ").translate(SIGNS.get(tag, {}))
