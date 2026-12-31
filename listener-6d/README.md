# Running a listener session

This directory holds the three instruments for the 6d comparison, one per
gating language. Each one is a complete, verified instrument: the page the
listener opens, the 40 clips, the answer key, and a manifest of what was
compared.

| Directory | Language |
|---|---|
| `ca/` | Catalan |
| `gl/` | Galician |
| `pl/` | Polish |

## Before you start

One listener, one language. A Catalan speaker judging Polish tells us
nothing about the Polish pack, so the panel is organised that way.

You need a person who speaks the language natively and is willing to spend
five minutes. That is the whole requirement. They do not need to know
anything about the project, and they should not be told which system is
which.

## The three steps

**1. Serve the page.** From the repository root:

```bash
python -m ttseval.listener_serve --lang ca
```

It prints a local URL. On the same machine, open that URL. On a phone, use
the LAN address it also prints.

**2. The listener answers 20 pairs.** Each pair is the same sentence read
twice. They pick the one that sounds more like a person talking, or press
"Both the same" when they cannot tell. "Both the same" is a useful answer,
not a failure, and they should use it freely.

The page ends with a **Download your answers** button. That download is the
deliverable.

**3. The answers come back.** The file is named `listener-<lang>-<name>.json`,
so it says which language it belongs to. Put it in:

```
listener-6d/<lang>/responses/
```

Then score all three languages and get the shipping gate:

```bash
python -m ttseval.listener_serve --score
```

## The instruction to give the listener

Read it out or paste it. It is short on purpose.

> You will hear the same sentence read twice, by two different systems. For
> each one, pick the version that sounds more like a person talking. If they
> sound the same to you, press "Both the same", that is a useful answer too.
> There are 20 pairs and it takes about five minutes. Please use headphones
> if you can. When you finish, press "Download your answers" and send me that
> file.

Do not mention that one version is a candidate and one is the released
version. The page does not say either, and it should not be said out loud.

## What makes a session count

Twenty pairs, one language, under five minutes, answered by someone who
speaks the language. Everything else the analysis takes care of: it checks
that the answers are about the audio that was played, it refuses to double
count a repeated answer, and it reports ties instead of dropping them.

## If something goes wrong

The analysis refuses to score an answer it cannot check. If it rejects
answers, that is a real problem with the instrument, not with the listener,
and it is reported with the reason. Do not hand-edit an answer file to get
past a rejection.

If the page will not load on a phone, some browsers restrict local file
access, which is why the page is served over HTTP rather than opened from
the file system.
