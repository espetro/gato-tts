// ttseval verbalize bridge: reads JSON lines {text, lang} on stdin, writes
// {verbalized} (or {error}) on stdout. One process serves a whole matrix run;
// the Python side (verbalize_bridge.py) owns the lifecycle. The verbalizer
// itself is the committed runtime/web/src/verbalize module — this runner is
// a pipe, never a second implementation.
import { verbalize } from '../../../runtime/web/src/verbalize/index.ts';
import readline from 'node:readline';

const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) {
  if (!line.trim()) continue;
  let req;
  try {
    req = JSON.parse(line);
  } catch (err) {
    console.log(JSON.stringify({ error: `bad request line: ${err.message}` }));
    continue;
  }
  try {
    const out = verbalize(String(req.text), String(req.lang));
    console.log(JSON.stringify({ verbalized: out }));
  } catch (err) {
    console.log(JSON.stringify({ error: String(err && err.message || err) }));
  }
}
