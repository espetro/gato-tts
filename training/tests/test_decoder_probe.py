"""CPU-tiny smoke for training/decoder_probe.py: no teacher, ASR or network."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training import decoder_probe as dp  # noqa: E402

TINY = dp.Preset("tiny", 8, 24, (1, 1, 1), mult=2)


def _codes(frames: int, batch: int = 1, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.stack(
        [torch.randint(0, n, (batch, frames), generator=generator) for n in dp.CODEBOOK_SIZES], dim=1
    )


def test_output_is_1920_samples_per_frame():
    wav = dp.StudentDecoder(TINY)(_codes(5, batch=2))
    assert wav.shape == (2, 5 * 1920)
    assert torch.isfinite(wav).all()


@pytest.mark.parametrize("name", sorted(dp.PRESETS))
def test_presets_fit_the_band_and_the_chunk_context(name):
    model = dp.StudentDecoder(dp.PRESETS[name])
    assert 3e6 <= dp.param_count(model) <= 15e6
    assert model.receptive_field_frames() <= dp.LEFT_CONTEXT


@pytest.mark.parametrize("name", ["xs", "s"])
def test_decoder_is_causal(name):
    torch.manual_seed(0)
    model = dp.StudentDecoder(dp.PRESETS[name]).eval()
    codes = _codes(40)
    changed = codes.clone()
    changed[..., 20:] = _codes(20, seed=1)
    with torch.no_grad():
        a, b = model(codes), model(changed)
    cut = 20 * 1920
    assert torch.allclose(a[:, :cut], b[:, :cut], atol=1e-6)
    assert not torch.allclose(a[:, cut:], b[:, cut:])


@pytest.mark.parametrize("name", ["xs", "s"])
def test_chunked_decode_matches_full_decode(name):
    torch.manual_seed(0)
    model = dp.StudentDecoder(dp.PRESETS[name]).eval()
    codes = _codes(90)
    with torch.no_grad():
        full = model(codes)
    assert torch.allclose(model.chunked_decode(codes, chunk_size=17), full, atol=1e-5)


def test_istft_basis_matches_torch_irfft():
    bins = dp.N_FFT // 2 + 1
    spec = torch.randn(1, bins, 1, dtype=torch.complex64)
    stacked = torch.cat([spec.real, spec.imag], dim=1)
    ours = torch.nn.functional.conv_transpose1d(stacked, dp.istft_basis(), stride=dp.HOP)[0, 0]
    expected = torch.fft.irfft(spec[0, :, 0], n=dp.N_FFT) * torch.hann_window(dp.N_FFT)
    assert torch.allclose(ours, expected, atol=1e-5)


def test_codebook_init_keeps_sums_additive():
    torch.manual_seed(0)
    basis = torch.randn(8, 32)
    books = [torch.randn(n, 8) @ basis for n in dp.CODEBOOK_SIZES]
    model = dp.StudentDecoder(TINY)
    model.init_from_codebooks(books)
    codes = _codes(3)
    student = model.embed(codes + model.offsets).sum(1)[0]
    teacher = sum(book[codes[0, i]] for i, book in enumerate(books))
    # Rank-8 teacher space and embed_dim 8: distances survive up to one scale.
    ratio = torch.pdist(student) / torch.pdist(teacher)
    assert torch.allclose(ratio, ratio[0].expand_as(ratio), rtol=1e-3)


def test_codebook_init_rejects_wrong_layout():
    with pytest.raises(ValueError):
        dp.StudentDecoder(TINY).init_from_codebooks([torch.zeros(4, 8)])


def test_training_reduces_loss():
    torch.manual_seed(0)
    t = torch.arange(8 * 1920) / dp.SAMPLE_RATE
    wavs = (torch.sin(2 * np.pi * 220 * t)[None] * 0.3 * 32767).to(torch.int16)
    codes = _codes(8).to(torch.int16)
    model = dp.StudentDecoder(TINY)
    loss_fn = dp.ReconstructionLoss()
    target = wavs.float() / 32767
    with torch.no_grad():
        before = loss_fn(model(codes.long()), target).item()
    stats = dp.train_student(model, codes, wavs, minutes=2, max_steps=40, lr=3e-3, log=lambda _: None)
    with torch.no_grad():
        after = loss_fn(model(codes.long()), target).item()
    assert stats["steps"] == 40
    assert after < before * 0.8


def test_segment_audio_pads_long_tails_and_drops_short_ones():
    size = dp.SEGMENT_FRAMES * 1920
    pieces = dp.segment_audio(np.ones(size + size // 2, dtype=np.float32))
    assert [len(p) for p in pieces] == [size, size]
    assert len(dp.segment_audio(np.ones(size + 10, dtype=np.float32))) == 1


def test_build_pairs_respects_the_hours_cap(tmp_path):
    sf = pytest.importorskip("soundfile")
    path = tmp_path / "a.wav"
    sf.write(path, np.zeros(dp.SAMPLE_RATE * 40, dtype=np.float32), dp.SAMPLE_RATE)

    class FakeTeacher:
        def encode(self, wavs):
            return _codes(wavs.shape[1] // 1920, batch=wavs.shape[0])

        def decode(self, codes):
            return torch.zeros(codes.shape[0], codes.shape[-1] * 1920)

    codes, wavs = dp.build_pairs(FakeTeacher(), [{"path": str(path)}] * 3, max_hours=12 * 5.12 / 3600,
                                 batch=5, log=lambda _: None)
    assert codes.shape == (12, 16, dp.SEGMENT_FRAMES)
    assert wavs.shape == (12, dp.SEGMENT_FRAMES * 1920)


def test_fake_quantize_changes_weights_without_touching_the_original():
    torch.manual_seed(0)
    model = dp.StudentDecoder(TINY)
    before = model.head.weight.detach().clone()
    quantized = dp.fake_quantize(model)
    assert torch.equal(model.head.weight, before)
    assert not torch.equal(quantized.head.weight, before)
    assert quantized.head.weight[0].unique().numel() <= 15


def test_split_by_speaker_is_disjoint():
    rows = [{"speaker": str(i % 5), "path": str(i)} for i in range(25)]
    train, held = dp.split_by_speaker(rows, 2)
    assert len({r["speaker"] for r in held}) == 2
    assert not {r["speaker"] for r in train} & {r["speaker"] for r in held}


def test_checkpoint_roundtrip(tmp_path):
    model = dp.StudentDecoder(TINY).eval()
    torch.save({"preset": dp.asdict(TINY), "state": model.state_dict()}, tmp_path / "c.pt")
    loaded = dp.load_checkpoint(tmp_path / "c.pt")
    codes = _codes(4)
    with torch.no_grad():
        assert torch.equal(loaded(codes), model(codes))
