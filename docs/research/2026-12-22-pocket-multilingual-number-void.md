# pocket-tts multilingual variants cannot read digits at all

2026-12-22, coordinator verification after the pocket es/fr/de baseline lanes scored far
worse than kitten (es 0.4572 / fr 0.5633 / de 0.3695 vs kitten es 0.107 at v4).

## Finding

pocket-tts ships no text normalization anywhere in its pipeline. The input text goes
raw into a sentencepiece tokenizer (`pocket_tts/modules/text_conditioner.py`); there is
no number verbalization, no expansion of digits, dates or currencies, in any language.
Whatever number reading the models produce is emergent in the weights.

Per language the emergent behavior differs wildly:

- English: mostly works, with the systematic million-drop defect already registered
  (`2403118` read without "million").
- Spanish/French/German: catastrophic. Digit positions produce non-word noise.

## Evidence

Per-utterance hypotheses of the es lane (whisper-small): non-digit words transcribe
correctly, every digit position is gibberish:

- ref `El total es 1.247 unidades a 38,5 euros cada una.` ->
  hyp `El total es el sep. Vayan velovunidades a Kwon-Ru. Va de euros cada una.`
- ref `La población creció de 2.403.118 a 2.511.006 en una década.` ->
  hyp `La población creció de vacía. Bebo cité. Vejo. Propeh. Repare padi. ...`

Decisive controlled experiment (same model, same sentence):

| input text | whisper-small transcription |
|---|---|
| `El total es 1247 unidades.` (raw digits) | `El total es excebojable en mavedo unidades.` |
| `El total es mil doscientas cuarenta y siete unidades.` (verbalized) | `El total es 1.247 unidades.` (perfect) |

The Spanish acoustic model speaks correct, clean Spanish when fed verbalized text.
The failure is entirely in the missing text frontend.

## Consequences for the shard architecture

1. Text normalization is a first-class pipeline component, not a nicety. For any
   language beyond English it is the difference between a working and a broken product.
2. tiny-tts's own per-language normalization investment (v4 en, es/fr/de/ko v1, the
   misaki-port G2P decision) is directly on the critical value path, not just scoring
   infrastructure: our students must learn from verbalized text, which means the
   shard prep must normalize transcripts before training, and the runtime must ship
   the same normalizer.
3. Incumbent comparison caveat: pocket multilingual lane scores measure a broken
   pipeline, not the acoustic model's ceiling. kitten's better es/fr/de scores are
   explained by espeak-ng doing number verbalization in its G2P. Fair acoustic
   comparison would require pre-normalized input for pocket; not needed for the
   baseline matrix purpose (as-shipped quality is what users get), but worth
   remembering when borrowing architectural ideas from pocket.
4. The same applies in reverse to training data: MLS/Zeroth transcripts are already
   verbalized (audiobook text), so shards feed clean input; the runtime normalizer
   must reproduce that verbalization at inference time or the student sees
   out-of-distribution digit tokens, exactly like pocket.

## Open question

Does pocket's English number handling come from training-data normalization on their
side? If yes, their training pipeline has a normalizer we cannot see; the per-language
variants presumably got the same treatment, which makes the digit-token void in the
shipped models even more surprising. Registered as a research note, not pursued further.
