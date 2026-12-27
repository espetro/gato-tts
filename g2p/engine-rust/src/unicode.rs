//! The normal forms NFC and NFD of Unicode, and which characters are combining marks.
use crate::marks::{APART, CLASSES, MARKS};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::LazyLock;

/// Hangul syllables follow from their number: the first syllable, consonant, vowel and final, and how many of each.
const HAN: u32 = 0xac00;
const L: u32 = 0x1100;
const V: u32 = 0x1161;
const T: u32 = 0x11a7;
const LS: u32 = 19;
const VS: u32 = 21;
const TS: u32 = 28;

static PAIRS: LazyLock<HashMap<(u32, u32), u32>> = LazyLock::new(|| APART.iter().filter(|r| r.3 == 1).map(|r| ((r.1, r.2), r.0)).collect());

fn within(c: u32, first: u32, last: u32) -> Ordering {
    if last < c { Ordering::Less } else if first > c { Ordering::Greater } else { Ordering::Equal }
}

pub fn is_mark(c: char) -> bool {
    c as u32 >= 0x300 && MARKS.binary_search_by(|r| within(c as u32, r.0, r.1)).is_ok()
}

fn class(c: char) -> u8 {
    if (c as u32) < 0x300 {
        return 0;
    }
    CLASSES.binary_search_by(|r| within(c as u32, r.0, r.1)).map_or(0, |i| CLASSES[i].2)
}

fn take_apart(c: char, out: &mut Vec<char>) {
    let n = c as u32;
    let mut push = |x: u32| out.extend(char::from_u32(x));
    if n < 0xc0 {
        out.push(c);
    } else if (HAN..HAN + LS * VS * TS).contains(&n) {
        let s = n - HAN;
        push(L + s / (VS * TS));
        push(V + s / TS % VS);
        if s % TS > 0 {
            push(T + s % TS);
        }
    } else if let Ok(i) = APART.binary_search_by_key(&n, |r| r.0) {
        let (_, a, b, _) = APART[i];
        take_apart(char::from_u32(a).unwrap_or(c), out);
        if b > 0 {
            take_apart(char::from_u32(b).unwrap_or(c), out);
        }
    } else {
        out.push(c);
    }
}

/// The letter without its marks.
pub fn base(c: char) -> char {
    let mut out = vec![];
    take_apart(c, &mut out);
    out[0]
}

fn decomposed(s: &str) -> Vec<char> {
    let mut out = Vec::with_capacity(s.len());
    for c in s.chars() {
        take_apart(c, &mut out);
    }
    // Marks after a letter stand in the order of their classes.
    for run in out.chunk_by_mut(|_, b| class(*b) > 0) {
        if run.len() > 2 || class(run[0]) > 0 {
            run.sort_by_key(|c| class(*c));
        }
    }
    out
}

fn together(a: char, b: char) -> Option<char> {
    let (x, y) = (a as u32, b as u32);
    if (L..L + LS).contains(&x) && (V..V + VS).contains(&y) {
        return char::from_u32(HAN + ((x - L) * VS + y - V) * TS);
    }
    if (HAN..HAN + LS * VS * TS).contains(&x) && (x - HAN) % TS == 0 && (T + 1..T + TS).contains(&y) {
        return char::from_u32(x + y - T);
    }
    if y < 0x300 { None } else { PAIRS.get(&(x, y)).and_then(|&c| char::from_u32(c)) }
}

pub fn nfd(s: &str) -> String {
    decomposed(s).into_iter().collect()
}

pub fn nfc(s: &str) -> String {
    if s.is_ascii() {
        return s.to_string();
    }
    let mut out: Vec<char> = Vec::with_capacity(s.len());
    let mut start = None; // the last letter that marks can join
    let mut before = 0; // the class of the last mark that stayed after it
    for c in decomposed(s) {
        let k = class(c);
        if let Some(i) = start {
            let next = out.len() == i + 1;
            if (next || before < k && before > 0) && let Some(x) = together(out[i], c) {
                out[i] = x;
                continue;
            }
        }
        if k == 0 {
            start = Some(out.len());
        }
        before = k;
        out.push(c);
    }
    out.into_iter().collect()
}
