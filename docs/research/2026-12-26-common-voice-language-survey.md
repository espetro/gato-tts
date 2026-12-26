# Common Voice 17.0: which languages have enough CC0 speech

Counted on 2026-12-26 from the transcript files of `fsicoli/common_voice_17_0` at revision 8262c16bf297c87a9cd88c51997c4758ed7a8ba2. Common Voice is CC0, so a model trained on it can stay Apache-2.0 or MIT.

Hours are the validated and the not yet voted (`other`) recordings together. The archives leave out validated clips that are in no split, so less can be downloaded: Indonesian drops from 62.0 to 46.3 hours. Gender is what speakers reported; the rest gave none. I have not listened to any of it or measured its noise.

| Language | Hours | Validated | Speakers | Women, h | Men, h | Largest speakers, h |
|---|---|---|---|---|---|---|
| Thai | 410.3 | 177.0 | 7850 | 81.7 | 220.5 | 65.8 m, 43.8 m, 16.9 f |
| Urdu | 223.9 | 60.7 | 346 | 61.3 | 154.9 | 4.1 m, 3.1 m, 3.0 f |
| Arabic | 136.2 | 88.6 | 1516 | 42.8 | 70.9 | 11.9 m, 7.4 m, 4.9 f |
| Indonesian | 62.0 | 31.4 | 541 | 17.2 | 31.0 | 5.0 m, 4.9 m, 4.9 f |
| Greek | 30.6 | 18.5 | 391 | 1.1 | 23.5 | 4.5 m, 4.4 m, 2.9 m |
| Vietnamese | 18.3 | 6.0 | 275 | 4.5 | 11.2 | 6.3 m, 2.5 f, 1.4 f |
| Malayalam | 10.0 | 3.4 | 133 | 2.2 | 5.1 | 2.0 f, 1.2 unknown, 1.1 m |
| Hebrew | 5.8 | 2.3 | 21 | 0.0 | 5.7 | 4.2 m, 0.6 m, 0.5 m |

This copy has no Malay, Tagalog/Filipino or Sicilian. Mandarin is there but was not counted.

## Order

1. Indonesian: enough speech from both women and men, and the spelling gives every sound except the two values of e. Started, see `training/ipa_id.py`.
2. Greek: regular spelling with written stress, but only 1.1 hours are marked as female, so a female voice needs a second source. LibriVox has two female readers of modern Greek with about 57 hours between them (see the provenance register).
3. Urdu and Arabic have the speech, but their spelling leaves out short vowels. They need a vowel restorer first.
4. Thai and Vietnamese are tonal, and the Spanish model we start from has no tones. Whether fine-tuning can add them is untested.
5. Malayalam and Hebrew are too small here on their own.
