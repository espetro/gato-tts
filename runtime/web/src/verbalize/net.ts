// Spoken forms of URLs and e-mail addresses: per-language letter names plus a tiny connective vocabulary.
// The scheme ("https://") is dropped; every run of Latin letters is spelled letter by letter, digit runs are
// read as whole numbers, and punctuation maps to the at/dot/slash/dash/underscore words. Known TLDs
// (com/org/...) are spoken as words; everything else, country codes included, is spelled. See
// docs/research/2026-12-22-verbalize-url-email-abbrev.md for the per-language conventions.
import { whole, type Lang } from './core.ts';

export interface Net {
  at: string;
  dot: string;
  slash: string;
  dash: string;
  under: string;
  /** lowercase Latin letter -> the name a speaker of the language gives it when spelling aloud */
  letters: Record<string, string>;
  /** lowercase TLD -> spoken word; absent TLDs are spelled letter by letter */
  tlds: Record<string, string>;
}

const RUNS = /[a-z]+|\d+|[^a-z\d]/gi;

function spell(net: Net, run: string): string {
  return [...run.toLowerCase()].map((c) => net.letters[c] ?? c).join(' ');
}

/** letter runs spelled, digit runs read as whole numbers, punctuation chars mapped to words */
function speak(net: Net, L: Lang, seg: string): string {
  const out: string[] = [];
  for (const m of seg.match(RUNS) ?? []) {
    if (/^\d+$/.test(m)) out.push(whole(L, m));
    else if (/^[a-z]+$/i.test(m)) out.push(spell(net, m));
    else for (const c of m) out.push(({ '.': net.dot, '-': net.dash, '_': net.under, '@': net.at, '+': L.plus } as Record<string, string>)[c] ?? c);
  }
  return out.filter(Boolean).join(' ');
}

function speakHost(net: Net, L: Lang, host: string): string {
  const labels = host.split('.');
  const last = labels.pop()!;
  const tld = net.tlds[last.toLowerCase()] ?? spell(net, last);
  return [...labels.map((l) => speak(net, L, l)), tld].filter(Boolean).join(` ${net.dot} `);
}

export function speakUrl(L: Lang, net: Net, url: string): string {
  const rest = url.replace(/^https?:\/\//i, '');
  const [host = '', ...path] = rest.split('/');
  const segs = [speakHost(net, L, host)];
  for (const p of path) if (p) segs.push(speak(net, L, p));
  return segs.filter(Boolean).join(` ${net.slash} `);
}

export function speakEmail(L: Lang, net: Net, addr: string): string {
  const [local = '', host = ''] = addr.split('@');
  return `${speak(net, L, local)} ${net.at} ${speakHost(net, L, host)}`;
}
