"""CPU proofs for docs/research/2026-12-22-width-reduction-tokenizer-design.md.

Four measurements, all local, nothing written to eval/:

1. Config-derived size: the released d1024 backbone and the width-256 band,
   pinned as exact numbers from the instantiated modules.
2. Packed-int4 real measurement (fake-quantize + nibble-pack + brotli),
   including the decoder-probe caveat (fp32-stored quantized weights).
3. Width-256-band forward smoke: TrainableTTS forward executes on CPU with a
   finite loss — the band is no longer paper-only.
4. Tokenizer fertility on harvested shard transcripts and hardtext refs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training import fertility, sizecheck

REPO = Path(__file__).resolve().parents[2]
FORK = sizecheck.resolve_fork()
SPANISH_YAML = FORK / "pocket_tts" / "config" / "spanish.yaml"
KO_TOKENIZER = REPO / "training" / "assets" / "ko" / "ko_tokenizer.json"
ES_DONOR_TOKENIZER = (
    Path.home()
    / ".cache/huggingface/hub/models--kyutai--pocket-tts-without-voice-cloning"
    / "snapshots/4e1e0a3e611c51c0b4ed8174fc10f32a54644303"
    / "languages/spanish/tokenizer.json"
)
SHARD = REPO / "ops/kaggle/shard_kernel"

WIDTH_BAND_SETS = [
    "flow_lm.transformer.d_model=256",
    "flow_lm.transformer.num_heads=4",
    "flow_lm.lookup_table.dim=256",
    "flow_lm.flow.dim=192",
    "flow_lm.flow.depth=4",
]


def _size(sets=None):
    return sizecheck.size_config(SPANISH_YAML, fork=FORK, sets=sets,
                                 tokenizer_path=KO_TOKENIZER)


def test_released_d1024_backbone_is_89m_params():
    """Measured 2026-12-22: the doc's hand estimate said ~80M."""
    report = _size()
    assert report.params == 89_414_721
    by_group = {g.name: g.params for g in report.groups}
    assert by_group["transformer"] == 75_522_048
    assert by_group["flow_net"] == 9_758_752  # the head the doc under-counted
    assert by_group["conditioner"] == 4_097_024
    # 47 MB packed int4 with an int8 embedding table: 13-16x the ~3 MB shard
    assert report.packed_mb == pytest.approx(47.11, abs=0.05)


def test_width_256_band_is_pico_class_not_3mb():
    """Measured band: 6.8M params, ~4.0 MB packed (int8 table). The doc's
    ~6M/~3.0 MB estimate ignored the flow head; the real band is Pico-class
    (Kitten Pico = 3.97 MB), which is the honest external calibration."""
    report = _size(WIDTH_BAND_SETS)
    assert report.params == 6_810_049
    assert report.packed_mb == pytest.approx(4.01, abs=0.05)


def test_sizecheck_budget_verdict():
    assert not _size().fits(3.0)
    assert _size(WIDTH_BAND_SETS).fits(4.5)


def test_packed_int4_bytes_match_formula_and_brotli():
    """Actually pack the width-256 model's weights: nibble packing + fp16
    per-row scales, brotli q11 on packed vs fp32-stored quantized."""
    brotli = pytest.importorskip("brotli")
    flow, cfg = sizecheck.load_flow_lm_config(
        FORK, SPANISH_YAML, sets=WIDTH_BAND_SETS, tokenizer_path=KO_TOKENIZER)
    model = sizecheck.build_flow_lm(flow, latent_dim=cfg.mimi.inner_dim,
                                    insert_bos_before_voice=True)
    import torch

    from training import quant as quantmod

    def _blob(param, bits):
        # Delegate to the canonical quantizer so this reference packer and the
        # training fake-quant share one grid (no 1e-12/1e-8 divergence).
        if bits == 4:
            return quantmod.pack_int4(param), quantmod.quantize_int(param, 4)[0]
        return quantmod.pack_int8(param), quantmod.quantize_int(param, 8)[0]
    packed_total = 0
    packed_brotli = 0
    fp32_brotli = 0
    # compress per-tensor to bound memory; the embedding table rides at int8,
    # matching sizecheck.analyze's sensitive-group default
    for name, param in model.named_parameters():
        if param.dim() != 2:
            packed_total += 4 * param.numel()
            continue
        bits = 8 if name.startswith("conditioner") else 4
        blob, codes = _blob(param, bits)
        packed_total += len(blob)
        packed_brotli += len(brotli.compress(blob, quality=11))
        # The honest fp32-stored baseline is the DEQUANTIZED float32 values,
        # not the integer codes: an int8 code array is already 1 byte per
        # value, so comparing packed bytes against it understates the gap.
        # The old test compared against int8 codes and reported 1.22x.
        deq = quantmod.quantize_dequantize(param, bits=bits).detach()
        fp32_brotli += len(brotli.compress(deq.numpy().tobytes(), quality=11))
    report = sizecheck.analyze(model, config_label="band")
    # packed measurement agrees with the analytic formula within 2%
    assert abs(packed_total - report.packed_bytes) / report.packed_bytes < 0.02
    # decoder-probe caveat: fp32-stored quantized weights still brotli LARGER
    # than packed. Measured 2026-12-24 against the fp32-dequantized baseline
    # (the old int8-code baseline reported 1.22x).
    assert packed_brotli < fp32_brotli
    assert fp32_brotli / packed_brotli == pytest.approx(1.78, abs=0.1)


def test_width_256_forward_smoke(tmp_path):
    """TrainableTTS forward (conditioner + transformer + flow loss) executes
    end-to-end on CPU at the width-256 band with a finite loss — the venue
    overlay layout (fork first on sys.path), like test_pocket_glue."""
    pytest.importorskip("torch")
    fork = sizecheck.resolve_fork()
    if not (fork / "training" / "args.py").exists():
        pytest.skip("pinned fork cache not cloned on this machine")
    import shutil
    import subprocess
    import sys

    overlay = tmp_path / "overlay"
    shutil.copytree(fork / "training", overlay / "training")
    shutil.copytree(fork / "pocket_tts", overlay / "pocket_tts")
    for module in ("sizecheck.py", "fertility.py", "pocket.py", "quant.py"):
        (overlay / "training" / module).write_text(
            (REPO / "training" / module).read_text())
    assets = REPO / "training" / "assets"
    shutil.copytree(assets, overlay / "training" / "assets")

    code = r'''
import sys
sys.path.insert(0, %r)
import torch
from training import sizecheck, fertility
from training.modules.model import TrainableTTS
from training.modules.samplers import LSD
from types import SimpleNamespace

fork = sizecheck.resolve_fork()
sets = %r
flow, cfg = sizecheck.load_flow_lm_config(
    fork, fork / "pocket_tts" / "config" / "spanish.yaml",
    sets=sets, tokenizer_path="training/assets/ko/ko_tokenizer.json")
model = sizecheck.build_flow_lm(flow, latent_dim=cfg.mimi.inner_dim,
                                insert_bos_before_voice=True)
# builders.py:155 attaches this after construction; the smoke attaches it
# like the fork's own training/tests/test_smoke.py:102
model.speaker_proj_weight = torch.nn.Parameter(
    torch.randn(model.dim, model.ldim) * 0.1)
args = SimpleNamespace(text_dropout=0.0, voice_dropout=0.0,
                       flow_batch_multiplier=1, eos_loss_weight=0.1,
                       stats_ema_decay=0.99)
tts = TrainableTTS(model, LSD(), args)
tts.train()
tok = fertility._load_tokenizer("training/assets/ko/ko_tokenizer.json")
text = "Die Besprechung ist am 3. März 2027 um 9:45 Uhr."
text_tokens = [torch.tensor(tok.encode(text).ids)]
batch, rows, frames = 1, 25, 20
latents = torch.randn(batch, frames, model.ldim)
mask = torch.ones(batch, frames, dtype=torch.bool)
voice = torch.randn(batch, rows, model.ldim)
num_voice = torch.tensor([rows])
with torch.no_grad():
    tts.flow_lm.emb_mean.zero_()
    tts.flow_lm.emb_std.fill_(1.0)
    loss, metrics = tts(latents, mask, text_tokens, voice,
                        update_stats=False,
                        num_voice_prompt_frames=num_voice)
assert torch.isfinite(loss), f"loss not finite: {loss}"
print("width-256 forward smoke ok, loss=", float(loss))
''' % (str(overlay), WIDTH_BAND_SETS)

    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=600,
                            cwd=str(overlay))
    assert result.returncode == 0, result.stderr
    assert "width-256 forward smoke ok" in result.stdout


SHARDS = {
    "ko": SHARD / "out-ko/shard/shard_manifest.jsonl",
    "es": SHARD / "out-es-v2/shard/shard_manifest.jsonl",
    "fr": SHARD / "out-fr/shard/shard_manifest.jsonl",
}


@pytest.mark.parametrize(
    "tokenizer_path,name,lang",
    [
        (KO_TOKENIZER, "ko", "ko"),
        pytest.param(ES_DONOR_TOKENIZER, "es-donor", "es",
                     marks=pytest.mark.skipif(
                         not ES_DONOR_TOKENIZER.exists(),
                         reason="es donor tokenizer not in HF cache")),
    ],
)
def test_fertility_measured(tokenizer_path, name, lang):
    manifest = SHARDS[lang]
    texts = fertility._texts_from_shard_manifest(manifest)
    assert len(texts) >= 300
    report = fertility.measure(tokenizer_path, name, texts, str(manifest))
    measured = report.to_dict()
    assert 0 < measured["pieces_per_word"] < 5
    assert measured["byte_fallback_rate"] < 0.2
    # recorded in docs/research/2026-12-22-width-tokenizer-cpu-proofs.md
    print(json.dumps(measured, indent=2))


def test_hardtext_fertility_ko():
    suite = REPO / "eval/ttseval/suites/hardtext-ko.jsonl"
    texts = fertility._texts_from_hardtext(suite)
    report = fertility.measure(KO_TOKENIZER, "ko", texts, str(suite))
    assert report.pieces_total > 0
