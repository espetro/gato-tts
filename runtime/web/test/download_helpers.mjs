// Wait for a downloaded answer file and parse it once it is complete.
//
// Chrome's download lands in two steps: the file appears, then it is
// written. Polling for existence and parsing immediately reads the file
// while it is still being written, which on a fast disk fails as
// "Unexpected end of JSON input". A human listener never reads their own
// download mid-write, but a test does, so the test has to wait for the
// write to finish rather than for the name to appear.
//
// The wait is on the byte size settling, not on a fixed delay: a fixed
// sleep is either too short on a slow run or wasted time on a fast one.
import fs from 'node:fs';
import assert from 'node:assert/strict';

export async function readDownloadedAnswers(file, { timeoutMs = 10000 } = {}) {
  const deadline = Date.now() + timeoutMs;
  let lastSize = -1;
  let stableSince = null;
  while (Date.now() < deadline) {
    if (fs.existsSync(file)) {
      const size = fs.statSync(file).size;
      if (size > 0 && size === lastSize) {
        if (stableSince === null) stableSince = Date.now();
        // Two consecutive reads of the same size, 50ms apart, then parse.
        // If Chrome is still appending the size moves and the clock resets.
        if (Date.now() - stableSince >= 100) {
          return JSON.parse(fs.readFileSync(file, 'utf8'));
        }
      } else {
        lastSize = size;
        stableSince = null;
      }
    }
    await new Promise((r) => setTimeout(r, 50));
  }
  assert.ok(fs.existsSync(file), `the download has to produce ${file}`);
  // Last attempt: if it is there but never settled, surface the real parse
  // error rather than a bare "file missing" assertion.
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}
