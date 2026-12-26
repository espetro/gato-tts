"""Checks for ops/pico. The ones that need Kitten's files skip when the cache volume is absent."""
import importlib
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pytest

OPS = Path(__file__).resolve().parents[2] / "ops/pico"
KITTEN = Path(os.environ.get("KITTEN_DIR", "/Volumes/KeVagiBe/agents/cache/tiny-tts/kitten"))
pytestmark = pytest.mark.skipif(not (KITTEN / "pico/vocab.json").exists(), reason="Kitten Pico files not on this machine")


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(OPS))
    yield lambda name: importlib.import_module(name)
    sys.path.remove(str(OPS))


def test_best_path_matches_brute_force(mod):
    best_path, rng = mod("align").best_path, np.random.default_rng(0)
    for _ in range(100):
        f, t = rng.integers(3, 9), rng.integers(1, 4)
        lp = rng.normal(size=(f, t)).astype("float32")
        d = best_path(lp)
        assert d.sum() == f and d.min() >= 1
        cost = lambda d: lp[np.arange(f), np.repeat(np.arange(t), d)].sum()  # noqa: E731
        every = [c for c in itertools.product(range(1, f + 1), repeat=int(t)) if sum(c) == f]
        assert np.isclose(cost(d), max(cost(np.array(c)) for c in every), atol=1e-4)


def test_int4_rounding_error_is_bounded_and_packs_in_order(mod):
    from onnx import TensorProto, numpy_helper
    X, x = mod("export"), np.random.default_rng(0).normal(size=(6, 300)).astype("float32")
    q, s = X.quantize(x, (6, 3), 7)  # blocks of 100
    assert q.min() >= -8 and q.max() <= 7 and s.shape == (6, 3)
    assert np.linalg.norm(q * X.spread(s.astype("float32"), x.shape) - x) / np.linalg.norm(x) < 0.15
    t = TensorProto(data_type=TensorProto.INT4, dims=[5, 3], name="t")
    v = np.arange(-7, 8, dtype=np.int8).reshape(5, 3)
    X.pack(t, v)
    assert (numpy_helper.to_array(t).astype(int) == v).all()


@pytest.mark.parametrize("lang,text", [("es", "¿Qué día vendrá el guía?"), ("ca", "Demà plourà a les comarques de Girona."),
                                       ("gl", "Unha muller galega xogaba na choiva , e o avó dixo adeus."),
                                       ("eu", "Atzo euria egin zuen, baina gaur ez da hotzik; andereño, onddo ttipi hauek hartu!"),
                                       ("pl", "Dzień dobry, źdźbło trawy i dżem są w szczęśliwym ogrodzie; zjedz gęś!"),
                                       ("el", "Ο τζίτζικας και η γάτα βγήκαν στον κήπο· έχεις δει τσάντα, αγκάλη ή άγγελο;")])
def test_every_phoneme_is_in_the_vocabulary(mod, lang, text):
    ph, vocab = mod("phonemes"), mod("pico").VOCAB
    ipa = ph.LANGS[lang](text)
    assert ph.unknown(ipa, vocab) == []
    tok = ph.tokens(ipa, vocab)
    assert tok[0] == 0 and tok[-2:] == [10, 0] and len(tok) == len(ipa) + 3


def test_exported_graph_speaks_like_the_weights(mod, tmp_path):
    """Kitten's own weights through our exporter: same durations, or nearly, as the fp32 network."""
    import onnxruntime as ort
    pico, ph = mod("pico"), mod("phonemes")
    w = KITTEN / "pico/kitten_tts_2_pico_es.safetensors"
    info = mod("export").export(w, tmp_path / "m.onnx")
    assert info["bytes"] < 5_200_000
    tok = ph.tokens(ph.spanish("Buenos días, hoy vamos a la playa con mis amigos."), pico.VOCAB)
    st = pico.voices()["sofia"][len(tok) - 1]
    _, want, _, _ = pico.synth(pico.load(w), tok, st)
    wav, got = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"]).run(
        None, {"input_ids": np.array([tok]), "style": st[None], "speed": np.ones(1, "float32")})
    assert np.isfinite(wav).all() and np.abs(wav).max() > 0.05
    assert np.abs(np.reshape(got, -1) - want).mean() < 0.5  # frames of 25 ms


def test_trim_keeps_audio_pitch_and_durations_in_step(mod):
    r = {"off": 1000, "n": 100 * 600, "f0": 50, "nf": 200}
    d = mod("train").trim(r, [40, 10, 10, 40])
    assert d == [15, 10, 10, 17] and r == {"off": 1000 + 25 * 600, "n": 52 * 600, "f0": 100, "nf": 104}
