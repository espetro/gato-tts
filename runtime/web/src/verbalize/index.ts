// Digit strings and number formats in input text -> the words a TTS model should speak. Utf-8 in, utf-8 out.
// Policies and known gaps: docs/research/2026-12-22-ml-verbalization-js.md
import { separate } from './core.ts';
import { verbalize as ca } from './ca.ts';
import { verbalize as de } from './de.ts';
import { verbalize as en } from './en.ts';
import { verbalize as es } from './es.ts';
import { verbalize as fr } from './fr.ts';
import { verbalize as gl } from './gl.ts';
import { verbalize as ko } from './ko.ts';
import { verbalize as pl } from './pl.ts';

const LANGS = { ca, de, en, es, fr, gl, ko, pl };
export type VerbalizeLang = keyof typeof LANGS;
export const languages = Object.keys(LANGS) as VerbalizeLang[];

/** letters that may stay attached to a digit run because a language pass reads the pair ("1er", "1r", "9h45", "3등") */
const GLUED = /(?<![\p{L}\d])\d+(?:\.?(?:ers?|res?|ères?|ndes?|nds?|des?|èmes?|ièmes?|es?|è|os?|as?|º|ª)|rta|nta|era|ona|rt|nt|ra|na|ta|er|on|r|n|t|st|nd|rd|th|h(?:\d\d)?|(?<=\d0)s|k|K|M|B|bn)(?![\p{L}\d])/u;

export function verbalize(text: string, lang: VerbalizeLang): string {
  const fn = LANGS[lang];
  if (!fn) throw new RangeError(`verbalize: unsupported language "${lang}"`);
  if (!/[\d０-９]/.test(text) && !/[@]|:\/\//.test(text)) return text;
  // "A4" -> "A 4"; trailing letters are split off only when they are not an ordinal or hour marker.
  // Korean attaches particles to numbers, so it is left alone.
  let s = text;
  if (lang !== 'ko') {
    s = s.split(/(\s+)/).map((tok) => (/[@]|:\/\/|^www\./.test(tok) || GLUED.test(tok) ? tok : separate(tok))).join('');
  }
  return fn(s);
}
