# The listener-preference instrument

Every naturalness number in this project is a proxy, and the proxies are close to chance on clean synthetic speech. The shipping gate is therefore a human listener preferring the candidate over the currently released pack, in at least two of the three gating languages, with the interval reported.

This document is how to run that measurement. It is written for the person running the sessions, not for the person building the instrument.

## What a session is

Twenty pairs. Each pair is the same sentence read twice, by two different systems. The listener picks the one that sounds more like a person talking, or presses "Both the same".

One language per listener, and only the listener's own language. A Catalan speaker judging Polish cannot tell us anything about the Polish pack.

The whole session takes under five minutes. That is a hard constraint, not a goal: a long session gets abandoned, and an abandoned session produces nothing.

## Building the instrument

```bash
TTSEVAL_PACK_ROOT=/path/to/released-packs \
python -m ttseval.listener_runner \
  --lang ca \
  --baseline /path/to/released-packs/ca \
  --candidate /path/to/candidate-packs/ca \
  --out eval/ttseval/listener/ca
```

The output directory is a complete instrument:

| File | What it is |
|---|---|
| `page.html` | the page the listener opens |
| `clips/*.wav` | the two clips of every pair, 40 files for 20 pairs |
| `pairs.json` | the answer key: which side is the baseline, and the hash of every clip |
| `manifest.json` | what was compared: packs, voices, suite, seed, sentences |

The page can be opened from the file system or served over HTTP. Serving it over HTTP is better on a phone, because some browsers restrict local file access.

The three instruments built for the 6d comparison are in `listener-6d/{ca,gl,pl}/`. Before anyone spends time on them, they are verified as delivered, not only as a design: `runtime/web/test/listener_6d_real.test.mjs` opens each real instrument in a browser, checks that all 40 clips are served as audio, answers all 20 pairs, downloads the answers and scores them through the real analysis. That is the exact path a listener takes, and it is the test that would catch a shipped instrument whose clips are missing or whose download does not score. It runs as part of `node --test test/` in `runtime/web`.

## Running a session

Open `page.html` with a query parameter naming the listener:

```
page.html?listener=L42
```

Without the parameter the listener is recorded as "anonymous". Two anonymous files do not collapse into one listener: a file that carries no listener id is named after the file itself (`anonymous:<filename>`), so two people who both leave the id blank still contribute two panels instead of one of them being thrown away as duplicates.

The listener clicks through the pairs, sees a progress bar, and at the end presses "Download your answers". That download is the deliverable: a JSON file with one record per pair.

Send the file back. Its name is `listener-<lang>-<listener>.json`, so it says which language it belongs to.

## Scoring it

```bash
python -m ttseval.listener_analysis \
  --instrument eval/ttseval/listener/ca \
  --responses eval/ttseval/listener/ca/responses/L42.json \
  --out eval/ttseval/listener/ca/scored.json
```

For the shipping gate, give all three instruments and all the answer files at once:

```bash
python -m ttseval.listener_analysis \
  --instrument eval/ttseval/listener/ca \
  --instrument eval/ttseval/listener/gl \
  --instrument eval/ttseval/listener/pl \
  --responses eval/ttseval/listener/*/responses/*.json \
  --gate \
  --out eval/ttseval/listener/gate.json
```

The output is per language: the candidate's share of the decided pairs, the 95% interval, the tie count, and the per-listener breakdown. Then the gate line: how many of the three gating languages the candidate won, and whether that is two.

## What the analysis refuses to do

**It does not trust the answer file.** Every response carries the hashes of the two clips that were played, and the analysis checks them against the key. A response about different audio is rejected, not counted.

A response with only one of the two hashes is rejected as a mismatch. A response with no hashes at all is still scored, because the analysis has to be able to score a hand-built answer, but it is counted separately as unchecked. The hashes are the integrity mechanism, so an answer nobody can check should not look the same as one that passed the check.

**It does not trust the clips on disk.** Every clip file is re-hashed and compared against the key. A clip that was replaced after the instrument was built is reported as a problem, and the responses about it are rejected.

**It does not drop ties.** A tie is an answer. It is reported as its own count, because a panel that says "these are the same" is a different result from a panel that says "the baseline is better". Ties are excluded from the preference share and reported next to it, so a panel that decided almost nothing is visible rather than hidden behind a wide interval.

**It does not pool languages.** A preference is a per-language number. Pooling would let a strong language carry a weak one.

**It does not score itself.** The instrument records preferences. The analysis is a separate step, because the analysis is the part that has to be right.

## The interval

The preference share carries a Wilson score interval, not a normal approximation. The normal approximation is wrong exactly where this instrument lives: small counts, and proportions near zero or one. Wilson stays inside [0, 1] and keeps a sensible width when there are only a handful of decided pairs.

A win on four decided pairs is a win, and the interval says so. Read the interval before the verdict.

## What counts as a win

A language counts toward the gate only when the candidate's share among decided pairs is above one half AND the panel decided at least ten pairs. The floor exists because one decided pair is not a preference: a listener who tied on nineteen pairs and picked the candidate on the twentieth would otherwise count as a whole language won, and two such languages would report a shipping decision built on two answers.

A language below the floor is reported as "too little data" and counts in neither direction.

The gate also reports how many listeners each language had. A shipping decision that rests on two people is a different claim from one that rests on ten, and the count belongs in the gate's own output rather than only in the per-listener breakdown.

## The response time is reported, not used to reject

The page records how long the listener took on each pair, from pressing "Play both" to picking an answer. The analysis reports the median, mean and range of those times over the scored answers.

The number is not a gate and it is not used to throw answers away: there is no honest threshold that separates a fast listener from an inattentive one. It is there so that a panel which answered every pair in a second is visible as such, instead of producing a verdict that looks the same as a panel that listened. Answers the page did not time are counted as missing, not as zero.

**A missing time does not mean the listener did not listen.** The clock is started only by the "Play both" button. A listener who plays each clip through its own native player never starts it, so every one of their answers arrives with no time at all. Those answers are good, and they belong in the verdict. Read "missing" as "not measured", not as "skipped".

**The time is also reported relative to the audio.** The recorded time includes playing both clips, so its floor is the length of the two clips, which on these instruments is between 6 and 10 seconds. An absolute cut would be a guess about the population, and a low cut would reject every honest answer while keeping only answers that skipped the audio. So the analysis also reports each answer's time as a ratio against the length of the audio it covers, and counts how many answers came back in less time than the audio could take. That ratio is a property of the instrument rather than of the panel, so it does not need a population to calibrate against.

A panel that answered in 16 seconds against 8 seconds of clips reads as about 2x, which is a listener who heard everything and then decided. A panel that answered every pair in one second reads as about 0.12x, with 20 of 20 answers faster than the audio. The second panel did not listen, and now it is visible rather than hidden behind a verdict identical to the first one's. The count is reported and nothing is rejected: a filter on speed would turn the panel into the subset that survived a filter nobody voted for.

The relative-timing summary carries a `status` field so that an empty summary says why it is empty. `ok` means there were ratios to summarize, `no_timed_answers` means the panel carried no timings, and `no_audio_floor` means the caller supplied no clip lengths to measure against. The last one matters: `score()` takes the floor as an optional argument, so calling it directly without a floor yields an empty summary even when every answer carries a valid time. That used to read identically to an untimed panel. Use `score_instrument` rather than `score` when you have an instrument directory, because it reads the delivered clips and supplies the floor itself, so it cannot be forgotten.

## What happens if the same answers arrive twice

If the same answer file is handed in twice, or a listener answers the same pair again, the repeat is counted once and reported as a duplicate. One listener answers one pair once. Without that rule a doubled count would be a louder result than the panel produced, and the interval would be narrower than the panel justifies.

## The page does not know the answer

The page is handed the pair table without the key. It stores the hash of each side it played and the side the listener picked, and the analysis resolves that against the key.

This means a listener who opens the page source learns nothing about which side is the candidate, and it means a response can be checked against the audio it was actually about.

The two clips are addressed by their file letter, so the first player is always the file named A and the button labelled "First sounds better" votes for the clip that was heard first. The page used to address the first player by the pair's baseline side, which inverted the votes on every pair whose baseline sat on B and made the page's own recorded hashes fail the analysis check. The same addressing also leaked the answer key into the page.

## An instrument cannot compare a pack with itself

The builder refuses to build a pair whose two clips are the same audio. A pair has to measure a preference, and if both arms are the same audio there is nothing to prefer.

Every other integrity check on a pair is symmetric, so a null comparison passes all of them: the clip matches the key, the hash matches the file, the vote resolves. It only shows up as a result, where it looks like a clean panel that preferred one side. The check is at build time so that it cannot be missed.

## Reproducibility

The exported Kitten graph carries a `RandomNormalLike` node, so the same pack and the same sentence do not produce the same waveform twice unless the runtime is seeded. The runner seeds both sides with the same seed, so rebuilding an instrument with the same seed produces byte-identical clips and the same hashes.

That matters for the second listener: an instrument that changes when it is rebuilt cannot take a second listener without invalidating the first one's answers. If you need a fresh page for a new listener, rebuild it from the key alone:

```bash
python -m ttseval.listener_runner --page-from eval/ttseval/listener/ca
```

## What this is not

This is not paper-grade listening. That is 30 or more listeners per condition, paired CMOS, Bonferroni-corrected Wilcoxon, and it costs money, so it is a separate and later step that needs approval.

The panel here is acquaintances, one language each, twenty pairs. That is enough to catch a regression that a listener would notice and to say which direction a change moved the pack. It is not enough to claim a small improvement, and the interval is what keeps that honest.

If the gate says two of three languages with a wide interval, the honest reading is "the candidate is probably better in those two, and we do not know how much". If it says two of three with a narrow interval, the change is real.
