"""Training package for tiny-tts.

Project-owned training code. Upstream reference: kyutai-labs/pocket-tts
(MIT), pinned in docs/decisions.md; the upstream fork is integrated at the
remote-venue bootstrap, not vendored here (see docs/training-pilot.md).

`python -m training.pilot` runs the measured training pilot on any of the
three venues (Kaggle batch, Colab, HF Jobs) with no interactive input.
"""

__version__ = "0.1.0"
