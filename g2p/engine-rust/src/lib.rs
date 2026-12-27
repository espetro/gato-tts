//! Text to phones, with a plain C interface so that every host shares one WASM file.
//!
//! A text goes through numbers, letter replacements, words, an optional split of text without spaces, an optional net
//! that labels letters, rewrite rules, sounds and stress, and changes between words. Each step is data in the pack, so
//! nothing here knows a language.
mod json;
mod marks;
mod net;
mod number;
mod rules;
mod table;
mod unicode;

use json::read;
use net::{Net, Shape};
use number::Numbers;
use rules::{Rule, Sets, Sounds, Stress};
use std::collections::{HashMap, HashSet};
use table::Table;
use unicode::{base, is_mark, nfc, nfd};

/// These three match src/rules.ts.
const CLITIC: char = 'ˑ';
const NO_SOUND: char = '°';
const GAP: char = '_';
/// At the end of a word that a link makes one with the next.
const JOIN: char = '‿';
/// The most letters that a net reads at once.
const NET_LETTERS: usize = 400;

struct Text {
    /// Letters the rules know. Any other letter becomes its base letter (ê is e), or nothing.
    letters: HashSet<char>,
    vowels: HashSet<char>,
    /// Signs that belong to a word although Unicode does not call them letters.
    signs: HashSet<char>,
    /// Marks and digits that pass through. Every other character is a space.
    keep: HashSet<char>,
    replace: Vec<(String, String)>,
    /// Whether letters are taken apart: 한 is ㅎ ㅏ ㄴ.
    apart: bool,
    /// Marks that vanish between two words: pot-ser is one spoken word.
    join: HashSet<char>,
    /// Added to a word without a vowel. Without one, such a word is spelled by letter names.
    silent: String,
    /// Bare before an apostrophe: l'home.
    proclitics: HashSet<String>,
    /// Without stress after a joining mark: anar-se.
    enclitics: HashSet<String>,
    /// Last letters that are heard before a hyphen and an enclitic: the r of anar-se.
    hosts: HashSet<char>,
    /// Marks that are a space between two words: polsko-czeski.
    split: HashSet<char>,
    /// Words read as one with the next word, if that has a vowel: w domu.
    attach: HashSet<String>,
}

/// The last phone of a word before a phone of the next word.
struct Link {
    word: Option<String>,
    last: String,
    next: Vec<String>,
    to: String,
    next_to: Option<String>,
}

/// Where a table lies after the head, and how to split a run of letters with it.
struct Split {
    at: (usize, usize),
    longest: usize,
    other: f32,
}

struct Head {
    text: Text,
    sets: Sets,
    rules: Vec<Rule>,
    /// Rules on the finished phones of a stretch of words.
    after: Vec<Rule>,
    sounds: Sounds,
    stress: Stress,
    links: Vec<Link>,
    /// The phones of letter names. A word without any letter of `spelled_without` is spelled with them.
    names: HashMap<char, String>,
    spelled_without: HashSet<char>,
    words: (usize, usize),
    split: Option<Split>,
    net: Option<(Shape, (usize, usize))>,
    numbers: Option<Numbers>,
}

read!(Text { letters, vowels, signs, keep, replace, apart, join, silent, proclitics, enclitics, hosts, split, attach });
read!(Link { word, last, next, to, next_to });
read!(Split { at, longest, other });
read!(Head { text, sets, rules, after, sounds, stress, links, names, spelled_without, words, split, net, numbers });

pub struct Pack {
    head: Head,
    words: Table,
    split: Option<(Table, usize, f32)>,
    net: Option<Net>,
}

struct Word {
    raw: String,
    /// What the rules read, if a split or a net gave something else than the word itself.
    spelling: Option<String>,
}

enum Token {
    Word(Word),
    Mark(char),
}

fn word(raw: String) -> Token {
    Token::Word(Word { raw, spelling: None })
}

impl Pack {
    /// A pack is the length of its head (u32, little endian), the head as JSON, then tables and weights.
    fn new(bytes: &[u8]) -> Result<Pack, String> {
        let n = u32::from_le_bytes(bytes.get(..4).ok_or("pack too short")?.try_into().unwrap()) as usize;
        let head = bytes.get(4..).and_then(|b| b.get(..n)).ok_or("pack too short")?;
        let mut head: Head = json::parse(head).map_err(|e| format!("pack head: {e}"))?;
        let parts = &bytes[4 + n..];
        let part = |(at, n): (usize, usize)| parts.get(at..).and_then(|b| b.get(..n)).ok_or("pack too short");
        if head.rules.iter().chain(&head.after).any(|r| r.broken(&head.sets)) {
            return Err("a rule is broken".into());
        }
        if let Some(numbers) = &head.numbers {
            numbers.check()?;
        }
        let words = Table::new(part(head.words)?)?;
        let split = match &head.split {
            Some(s) => Some((Table::new(part(s.at)?)?, s.longest, s.other)),
            None => None,
        };
        let net = match head.net.take() {
            Some((shape, at)) => Some(Net::new(shape, part(at)?)?),
            None => None,
        };
        Ok(Pack { head, words, split, net })
    }

    fn known(&self, c: char) -> Option<char> {
        let letters = &self.head.text.letters;
        if letters.contains(&c) { Some(c) } else { Some(base(c)).filter(|b| letters.contains(b)) }
    }

    fn tokens(&self, s: &str) -> Vec<Token> {
        let t = &self.head.text;
        let whole = |s: &str| nfc(s).replace('\u{ad}', "");
        let clean = |s: &str| nfc(&whole(s).to_lowercase());
        let mut s = whole(s);
        if let Some(numbers) = &self.head.numbers {
            s = numbers.expand(&clean(&numbers.romans_in(&s)));
        }
        s = clean(&s);
        if t.apart {
            s = nfd(&s);
        }
        s = format!(" {s} "); // so that a replacement can ask for the start of a word: " dr."
        for (from, to) in &t.replace {
            s = s.replace(from, to);
        }
        let letter = |c: char| c.is_alphabetic() || t.signs.contains(&c);
        let mut out: Vec<Token> = vec![];
        let mut inside = false;
        let mut before = ' ';
        let mut rest = s.chars().filter(|&c| letter(c) || !is_mark(c)).peekable();
        while let Some(c) = rest.next() {
            let between = before.is_alphanumeric() && rest.peek().is_some_and(|x| x.is_alphanumeric());
            before = c;
            // A " inside a word belongs to it, as in the Hebrew צה"ל. Elsewhere it is a quotation mark.
            let part = letter(c) && (c != '"' || between);
            if part {
                if !inside {
                    out.push(word(String::new()));
                }
                if let (Some(Token::Word(w)), Some(c)) = (out.last_mut(), self.known(c)) {
                    w.raw.push(c);
                }
            } else {
                out.push(Token::Mark(if t.keep.contains(&c) && !(between && t.split.contains(&c)) { c } else { ' ' }));
            }
            inside = part;
        }
        if t.signs.contains(&'\'') {
            // An apostrophe inside a word belongs to it, one at its edge is a quotation mark: don't, 'yes'.
            for token in &mut out {
                if let Token::Word(w) = token {
                    w.raw = w.raw.trim_matches('\'').to_string();
                }
            }
            out.retain(|token| !matches!(token, Token::Word(w) if w.raw.is_empty()));
        }
        if let Some((table, longest, other)) = &self.split {
            out = out.into_iter().flat_map(|token| match token {
                Token::Word(w) => {
                    let mut words = vec![];
                    for (raw, spelling) in table.split(&w.raw, *longest, *other) {
                        if !words.is_empty() {
                            words.push(Token::Mark(' '));
                        }
                        words.push(Token::Word(Word { raw, spelling: Some(spelling) }));
                    }
                    words
                }
                mark => vec![mark],
            }).collect();
        }
        if let Some(net) = &self.net {
            self.label(net, &mut out);
        }
        out
    }

    /// Gives words the spelling that the net finds.
    fn label(&self, net: &Net, tokens: &mut [Token]) {
        let marks = &net.shape.marks;
        let mut letters: Vec<char> = vec![];
        let mut first = 0;
        for i in 0..tokens.len() {
            let ends = match &tokens[i] {
                Token::Word(w) => {
                    if net.shape.sentences || self.words.get(&w.raw).is_none() {
                        letters.extend(w.raw.chars().filter(|c| !marks.contains(c)));
                    }
                    !net.shape.sentences || letters.len() > NET_LETTERS
                }
                Token::Mark(c) => {
                    letters.push(' ');
                    !net.shape.sentences || *c != ' '
                }
            };
            if !ends && i + 1 < tokens.len() {
                continue;
            }
            if letters.iter().any(|&c| c != ' ') {
                self.spell(net, &letters, &mut tokens[first..=i]);
            }
            letters.clear();
            first = i + 1;
        }
    }

    fn spell(&self, net: &Net, letters: &[char], tokens: &mut [Token]) {
        let marks = &net.shape.marks;
        let labels = net.labels(letters);
        let mut at = 0;
        for token in tokens {
            let Token::Word(w) = token else {
                at += 1;
                continue;
            };
            let mut spelling = String::new();
            let mut rest = w.raw.chars().peekable();
            while rest.peek().is_some_and(|c| marks.contains(c)) {
                rest.next();
            }
            while let Some(c) = rest.next() {
                if net.shape.keep {
                    spelling.push(c);
                }
                let mut written = false;
                while let Some(m) = rest.next_if(|c| marks.contains(c)) {
                    spelling.push(m);
                    written = true;
                }
                if !written {
                    spelling.push_str(&net.shape.labels[labels[at]]);
                }
                at += 1;
            }
            w.spelling = Some(spelling);
        }
    }

    /// The phones of one word.
    fn read(&self, w: &Word) -> String {
        let h = &self.head;
        if let Some(phones) = self.words.get(&w.raw) {
            return phones.to_string();
        }
        let sounds = |s: &str| h.stress.read(&rules::rewrite(&h.rules, &h.sets, s.to_string()), &h.sounds);
        if !h.names.is_empty() && !w.raw.chars().any(|c| h.spelled_without.contains(&c)) {
            let names: Vec<String> = w.raw.chars().map(|c| h.names.get(&c).cloned().unwrap_or_else(|| sounds(c.encode_utf8(&mut [0; 4])))).collect();
            return names.join(&GAP.to_string());
        }
        sounds(w.spelling.as_deref().unwrap_or(&w.raw))
    }

    fn ipa(&self, s: &str) -> String {
        let t = &self.head.text;
        let tokens = self.tokens(s);
        let word = |i: usize| match tokens.get(i) {
            Some(Token::Word(w)) => Some(w.raw.as_str()),
            _ => None,
        };
        let mark = |i: usize| match tokens.get(i) {
            Some(Token::Mark(c)) => Some(*c),
            _ => None,
        };
        let mut out = String::new();
        let mut run: Vec<Word> = vec![]; // words with single spaces between them
        let mut attached = false;
        for (i, token) in tokens.iter().enumerate() {
            match token {
                Token::Word(w) => {
                    let mut raw = w.raw.clone();
                    let before = i.checked_sub(2).and_then(word);
                    let after = before.is_some() && mark(i - 1).is_some_and(|c| t.join.contains(&c));
                    let voiced = |x: &str| x.contains(|c| t.vowels.contains(&c));
                    let mut attach = false;
                    if mark(i + 1) == Some('\'') && word(i + 2).is_some() && t.proclitics.contains(&raw) {
                        raw.push(CLITIC);
                    } else if t.attach.contains(&raw) && mark(i + 1) == Some(' ') && word(i + 2).is_some_and(voiced) {
                        raw.push(CLITIC);
                        attach = true;
                    } else if after && t.enclitics.contains(&raw) {
                        raw.insert(0, CLITIC);
                    } else if !raw.is_empty() && !voiced(&raw) {
                        raw.push_str(&t.silent);
                    } else if raw.chars().last().is_some_and(|c| t.hosts.contains(&c)) && mark(i + 1) == Some('-') && word(i + 2).is_some_and(|x| t.enclitics.contains(x)) {
                        raw.push(CLITIC);
                    }
                    match run.last_mut() {
                        Some(last) if attached => last.raw.push_str(&raw),
                        _ => run.push(Word { raw, spelling: w.spelling.clone() }),
                    }
                    attached = attach;
                }
                Token::Mark(' ') => {
                    if !attached {
                        out.push_str(if run.is_empty() { " " } else { "" });
                    }
                }
                Token::Mark(c) => {
                    let between = i > 0 && word(i - 1).is_some() && word(i + 1).is_some();
                    let joins = t.join.contains(c) && between;
                    self.flush(&mut run, &mut out, mark(i.wrapping_sub(1)) == Some(' '));
                    // An apostrophe is part of the spelling, not a pause.
                    if *c == '\'' {
                        out.push_str(if between && !joins { " " } else { "" });
                    } else if !joins {
                        out.push(*c);
                    }
                }
            }
        }
        self.flush(&mut run, &mut out, false);
        out.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Reads the words of a run into out and empties it.
    fn flush(&self, run: &mut Vec<Word>, out: &mut String, space: bool) {
        let h = &self.head;
        let words: Vec<Word> = std::mem::take(run).into_iter().filter(|w| !w.raw.is_empty()).collect();
        let mut phones: Vec<String> = words.iter().map(|w| self.read(w)).collect();
        for i in 1..phones.len() {
            let next = phones[i].chars().next();
            let link = h.links.iter().find(|x| {
                x.word.as_ref().is_none_or(|w| *w == words[i - 1].raw) && phones[i - 1].ends_with(&x.last) && x.next.iter().any(|n| next.is_some_and(|c| n.chars().eq([c])))
            });
            let Some(link) = link else { continue };
            let kept = phones[i - 1].len() - link.last.len();
            phones[i - 1].replace_range(kept.., &link.to);
            if let Some(to) = &link.next_to {
                let first = next.map_or(0, char::len_utf8);
                phones[i].replace_range(..first, to);
            }
        }
        let mut s = String::new();
        for p in &phones {
            if s.ends_with(JOIN) {
                s.pop();
            } else if !s.is_empty() {
                s.push(' ');
            }
            s.push_str(p);
        }
        s = rules::rewrite(&h.after, &h.sets, s);
        out.extend(s.chars().filter(|&c| c != NO_SOUND && c != JOIN).map(|c| if c == GAP { ' ' } else { c }));
        if space {
            out.push(' ');
        }
    }
}

/// Copies s to out if there is room for all of it. Returns its length.
/// # Safety
/// out points to room writable bytes.
unsafe fn hand_over(s: &str, out: *mut u8, room: usize) -> u32 {
    if s.len() <= room {
        unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), out, s.len()) };
    }
    s.len() as u32
}

// The exports have the names and types of the Blood engine, so that one binding runs both.

#[unsafe(no_mangle)]
pub extern "C" fn blood_alloc(n: usize, _align: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; n].into_boxed_slice()) as *mut u8
}

/// # Safety
/// p and n are from blood_alloc.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blood_free(p: *mut u8, n: usize) {
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)) });
}

/// A handle of the pack, or 0 if it is refused: g2p_error says why.
/// # Safety
/// p points to n readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn g2p_load(p: *const u8, n: usize) -> u64 {
    match Pack::new(unsafe { std::slice::from_raw_parts(p, n) }) {
        Ok(pack) => Box::into_raw(Box::new(pack)) as u64,
        Err(_) => 0,
    }
}

/// Writes why the pack is refused, nothing if it is not. Returns the length.
/// # Safety
/// p points to n readable bytes, out to room writable ones.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn g2p_error(p: *const u8, n: usize, out: *mut u8, room: usize) -> u32 {
    let why = Pack::new(unsafe { std::slice::from_raw_parts(p, n) }).err().unwrap_or_default();
    unsafe { hand_over(&why, out, room) }
}

/// # Safety
/// pack is from g2p_load and not yet unloaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn g2p_unload(pack: u64) -> u32 {
    drop(unsafe { Box::from_raw(pack as *mut Pack) });
    1
}

/// Writes the phones of a text. Returns their length: if that is more than there is room for, nothing is written.
/// # Safety
/// pack is from g2p_load, p points to n readable bytes, out to room writable ones. Invalid UTF-8 is read with
/// replacement characters.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn g2p_ipa(pack: u64, p: *const u8, n: usize, out: *mut u8, room: usize) -> u32 {
    let s = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(p, n) });
    unsafe { hand_over(&(*(pack as *const Pack)).ipa(&s), out, room) }
}
