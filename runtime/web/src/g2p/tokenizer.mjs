// In-house tokenizer + rule tagger standing in for spaCy en_core_web_sm (which misaki uses only to supply
// Penn tags and token boundaries). The tagger covers exactly the tags the lexicon branches on: closed-class
// words, punctuation classes, CD, NNP, and verb/noun context for the lexicon's tag-keyed entries. It is a
// heuristic and the main source of non-parity; see docs/research/2026-12-22-m1-g2p.md.

const CLOSED = {
  DT: 'a an the this these those some any each every no another all both either neither',
  PRP: 'i you he she it we they me him them us myself yourself himself herself itself ourselves themselves',
  'PRP$': 'my your his its our their',
  TO: 'to',
  IN: 'in on at by for with of from into about over under after before between through during against without within across along among around behind beyond despite near since until upon toward towards than as if because while although though whether unless once',
  CC: 'and or but nor yet',
  MD: 'will would can could shall should may might must',
  EX: 'there',
  WDT: 'which whatever',
  WP: 'who whom whose what',
  WRB: 'when where why how',
  RB: 'not n\'t very too also just now then so only even still already never always often soon here quite rather almost again ever away together',
  VBZ: 'is has does',
  VBP: 'am are have do',
  VBD: 'was were had did',
  VBN: 'been',
  VBG: 'being',
  VB: 'be',
};
const TAG_OF = new Map();
for (const [tag, words] of Object.entries(CLOSED)) for (const w of words.split(' ')) TAG_OF.set(w, tag);
const AUX_HAVE = new Set(['had', 'has', 'have', 'been', 'be', 'was', 'were', 'is', 'are', 'am', 'being']);
const SENT_END = new Set(['.', '!', '?']);

const CONTRACTIONS = /^(.+?)(n't|'s|'re|'ve|'ll|'d|'m)$/i;
const OPEN_PUNCT = /^[("“‘'\[{$£€#]/;
const CLOSE_PUNCT = /[)"”’'\]},.;:!?…%]$/;

export function tokenize(text) {
  // 1. whitespace chunks, remembering trailing whitespace
  const raw = [];
  const re = /(\S+)(\s*)/g; let m;
  const lead = /^\s*/.exec(text)[0];
  const body = text.slice(lead.length);
  while ((m = re.exec(body))) raw.push([m[1], m[2]]);
  const toks = [];
  for (const [chunk, ws] of raw) {
    const prefix = [], suffix = [];
    let core = chunk;
    // peel prefixes
    for (;;) {
      const mm = OPEN_PUNCT.exec(core);
      if (!mm || core.length === 1) break;
      if (mm[0] === '$' || mm[0] === '£' || mm[0] === '€' || !/^['‘]/.test(mm[0]) || !/^\p{L}/u.test(core.slice(1))) { prefix.push(mm[0]); core = core.slice(1); } else break;
    }
    // peel suffixes ("..." stays one token; trailing 's keeps for contraction handling below)
    for (;;) {
      if (core.length > 1 && /\.\.\.$|…$/.test(core)) { const e = /(\.\.\.|…)$/.exec(core)[0]; suffix.unshift(e); core = core.slice(0, -e.length); continue; }
      const mm = CLOSE_PUNCT.exec(core);
      if (!mm || core.length === 1) break;
      // keep a final period on dotted abbreviations (p.m. U.S.)
      if (mm[0] === '.' && /^(?:\p{L}\.)+\p{L}$/u.test(core.slice(0, -1))) break;
      if (mm[0] === "'" && /s$/i.test(core.slice(0, -1))) { /* possessive plural: s' */ break; }
      suffix.unshift(mm[0]); core = core.slice(0, -1);
    }
    const parts = [];
    const cm = CONTRACTIONS.exec(core);
    if (cm && cm[1]) {
      const head = cm[1];
      if (/^n't$/i.test(cm[2]) && /^(ca|wo|do|does|did|is|are|was|were|has|have|had|should|could|would|must|need|ai|sha|might|ought)$/i.test(head)) parts.push(head, cm[2]);
      else if (!/^n't$/i.test(cm[2])) parts.push(head, cm[2]);
      else parts.push(core);
    } else if (core) parts.push(core);
    const all = [...prefix, ...parts, ...suffix];
    all.forEach((t, i) => toks.push({ text: t, whitespace: i === all.length - 1 ? ws : '' }));
  }
  tag(toks);
  return toks;
}

function punctTag(t, i, toks, openQuote) {
  if (/^[.!?]+$/.test(t)) return '.';
  if (t === ',') return ',';
  if (t === '(' || t === '[' || t === '{') return '-LRB-';
  if (t === ')' || t === ']' || t === '}') return '-RRB-';
  if (t === '"' || t === '“' || t === '”') return openQuote ? '``' : "''";
  if (/^['‘’]+$/.test(t)) return openQuote ? '``' : "''";
  if (/^(\.\.\.|…|;|:|-|–|—)$/.test(t)) return ':';
  if (t === '$' || t === '£' || t === '€') return '$';
  if (t === '#') return '#';
  return 'NFP';
}

function tag(toks) {
  let open = true;                  // next quote opens
  toks.forEach((tk, i) => {
    const t = tk.text;
    if (/^[^\p{L}\p{N}]+$/u.test(t) && !/^[%&@+]$/.test(t)) {
      const isQuote = /^["“”'‘’]+$/.test(t);
      const prevWs = i === 0 || toks[i - 1].whitespace !== '';
      const o = isQuote ? (prevWs || /^[(\[{]$/.test(toks[i - 1]?.text || '')) : false;
      tk.tag = punctTag(t, i, toks, o);
      if (isQuote) open = !o ? true : false;
      return;
    }
    if (/^[\d][\d,.]*$/.test(t) || /^[-−]?\d/.test(t)) { tk.tag = 'CD'; return; }
    tk.tag = null;
  });
  // second pass: word tags
  const prevWord = (i) => { for (let k = i - 1; k >= 0; k--) if (toks[k].tag && !/^(``|''|-LRB-|-RRB-|,)$/.test(toks[k].tag)) return toks[k]; return null; };
  toks.forEach((tk, i) => {
    if (tk.tag) return;
    const t = tk.text, low = t.toLowerCase();
    const prev = i > 0 ? toks[i - 1] : null;
    const sentStart = !prev || SENT_END.has(prev.text) || prev.tag === '``' || prev.tag === ':' && false;
    if (/^'s$/i.test(t)) { tk.tag = (prev && /^(it|he|she|that|there|what|who|where|how|here|let)$/i.test(prev.text)) ? 'VBZ' : 'POS'; return; }
    if (/^'(re)$/i.test(t)) { tk.tag = 'VBP'; return; }
    if (/^'(ve)$/i.test(t)) { tk.tag = 'VBP'; return; }
    if (/^'(ll)$/i.test(t)) { tk.tag = 'MD'; return; }
    if (/^'d$/i.test(t)) { tk.tag = 'MD'; return; }
    if (/^'m$/i.test(t)) { tk.tag = 'VBP'; return; }
    if (/^n't$/i.test(t)) { tk.tag = 'RB'; return; }
    if (t === 'I') { tk.tag = 'PRP'; return; }
    if (low === 'that') {
      const next = toks[i + 1];
      const dem = sentStart || !next || /^'s$/i.test(next.text) || /^(is|was|are|were|will|would)$/i.test(next.text) || /^[.,!?;]$/.test(next.text);
      tk.tag = dem ? 'DT' : 'IN'; return;
    }
    if (low === 'to') { tk.tag = 'TO'; return; }
    if (TAG_OF.has(low) && !(t !== low && !sentStart && t === t.toUpperCase() && t.length > 1)) { tk.tag = TAG_OF.get(low); return; }
    const pw = prevWord(i);
    const pt = pw ? pw.tag : null;
    const plow = pw ? pw.text.toLowerCase() : '';
    const isCap = /^\p{Lu}/u.test(t);
    if (isCap && !sentStart && /\p{L}/u.test(t)) { tk.tag = 'NNP'; tk.nnp = true; return; }
    if (isCap && sentStart && t === t.toUpperCase() && t.length > 1) { tk.tag = 'NNP'; return; }
    // verb vs noun context for lexicon heteronyms and general content words
    const next = toks[i + 1];
    const nlow = next ? next.text.toLowerCase() : '';
    const nextDet = next && (TAG_OF.get(nlow) === 'DT' || TAG_OF.get(nlow) === 'PRP$' || TAG_OF.get(nlow) === 'PRP');
    if (/ing$/.test(low) && low.length > 4) { tk.tag = 'VBG'; return; }
    if (/ly$/.test(low) && low.length > 4) { tk.tag = 'RB'; return; }
    if (pt === 'TO' || pt === 'MD' || plow === 'please') { tk.tag = 'VB'; return; }
    if (pt === 'PRP' && !/^(it|that)$/.test(plow) && low !== plow) { tk.tag = /s$/.test(low) && low.length > 3 ? 'VBZ' : (isPastForm(low) ? 'VBD' : 'VBP'); return; }
    if (pt && /^(VBZ|VBP|VBD|VBN)$/.test(pt) && AUX_HAVE.has(plow)) {
      if (/^(had|has|have|been|being)$/.test(plow)) { tk.tag = 'VBN'; return; }
      if (/ed$/.test(low)) { tk.tag = 'VBN'; return; }
    }
    if (pt === 'DT' || pt === 'PRP$' || pt === 'POS' || pt === 'IN' || pt === 'CD' || pt === 'JJ') { tk.tag = 'NN'; return; }
    if (sentStart && nextDet) { tk.tag = 'VB'; return; }
    if (/ed$/.test(low) && low.length > 4) { tk.tag = (pt === 'NN' || pt === 'NNP' || pt === 'PRP') ? 'VBD' : 'VBN'; return; }
    if (pt === 'NN' || pt === 'NNP' || pt === 'NNS') {
      // noun followed by a bare word: likely a verb if a determiner or noun phrase follows
      if (nextDet) { tk.tag = isPastForm(low) ? 'VBD' : 'VBP'; return; }
    }
    tk.tag = /s$/.test(low) && !/ss$/.test(low) ? 'NNS' : 'NN';
  });
}

function isPastForm(w) {
  return /ed$/.test(w) || /^(read|wound|led|saw|came|went|took|made|said|got|knew|ran|sat|stood|told|felt|left|kept|held|brought|thought|bought|found|gave|began|wrote|spoke|broke|chose|fell|grew|threw|drew|wore|swam|sang|rang|drank|ate|flew|blew|hid|rode|rose|woke|shook|lost|met|paid|sold|sent|spent|built|heard|meant|taught|caught|fought|slept|won)$/.test(w);
}
