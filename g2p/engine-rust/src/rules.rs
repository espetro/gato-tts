//! Rewrite rules with contexts, sounds and stress. The interpreter in src/rules.ts defines what they mean.
use crate::json::{Json, Read, read};
use std::collections::{HashMap, HashSet};

/// The most places that a starred slot takes, so that hostile text stays cheap.
const STAR: usize = 64;

struct Slot {
    /// Index into the sets of the pack.
    set: usize,
    /// Any number of these letters, also none.
    star: bool,
    /// Any one letter that is not in the set.
    not: bool,
}

struct Side {
    edge: bool,
    slots: Vec<Slot>,
}

pub struct Rule {
    pairs: Vec<(String, String)>,
    left: Side,
    right: Side,
}

pub type Sets = Vec<Vec<String>>;

fn step(slot: &Slot, sets: &Sets, s: &str, right: bool) -> Vec<usize> {
    let next = if right { s.chars().next() } else { s.chars().next_back() };
    let hit = |a: &String| if right { s.starts_with(a.as_str()) } else { s.ends_with(a.as_str()) };
    if slot.not {
        return match next {
            Some(c) if !sets[slot.set].iter().any(hit) => vec![c.len_utf8()],
            _ => vec![],
        };
    }
    sets[slot.set].iter().filter(|a| hit(a)).map(|a| a.len()).collect()
}

/// Whether the side matches s outward: s is the text before the place (left) or after it (right).
fn matches(side: &Side, sets: &Sets, s: &str, right: bool) -> bool {
    fn go(slots: &[Slot], edge: bool, sets: &Sets, s: &str, right: bool) -> bool {
        let first = if right { slots.first() } else { slots.last() };
        let Some(slot) = first else { return !edge || s.is_empty() };
        let rest = if right { &slots[1..] } else { &slots[..slots.len() - 1] };
        let cut = |s: &str, n: usize| -> usize { if right { n } else { s.len() - n } };
        let left_over = |s, n| -> &str {
            let s: &str = s;
            if right { &s[cut(s, n)..] } else { &s[..cut(s, n)] }
        };
        if !slot.star {
            return step(slot, sets, s, right).into_iter().any(|n| go(rest, edge, sets, left_over(s, n), right));
        }
        let mut s = s;
        for _ in 0..STAR {
            if go(rest, edge, sets, s, right) {
                return true;
            }
            match step(slot, sets, s, right).first() {
                Some(&n) if n > 0 => s = left_over(s, n),
                _ => return false,
            }
        }
        false
    }
    go(&side.slots, side.edge, sets, s, right)
}

impl Rule {
    /// The rule on every place of s at once: contexts see s as it was before the rule.
    pub fn apply(&self, sets: &Sets, s: &str) -> Option<String> {
        let mut out: Option<String> = None;
        let mut i = 0;
        let mut kept = 0; // up to here s is in out
        'places: while i <= s.len() {
            for (from, to) in &self.pairs {
                if s[i..].starts_with(from.as_str()) && matches(&self.left, sets, &s[..i], false) && matches(&self.right, sets, &s[i + from.len()..], true) {
                    let out = out.get_or_insert_default();
                    out.push_str(&s[kept..i]);
                    out.push_str(to);
                    i += from.len();
                    kept = i;
                    if from.is_empty() {
                        break; // a letter is put in, the next one stays
                    }
                    continue 'places;
                }
            }
            i += s[i..].chars().next().map_or(1, char::len_utf8);
        }
        out.map(|mut o| {
            o.push_str(&s[kept..]);
            o
        })
    }

    pub fn broken(&self, sets: &Sets) -> bool {
        self.left.slots.iter().chain(&self.right.slots).any(|x| x.set >= sets.len())
    }
}

pub fn rewrite(rules: &[Rule], sets: &Sets, mut s: String) -> String {
    for rule in rules {
        if let Some(new) = rule.apply(sets, &s) {
            s = new;
        }
    }
    s
}

pub struct Sound {
    plain: String,
    /// For a vowel: its phones under stress, with the mark.
    stressed: Option<String>,
    /// For a consonant: its phones after the stressed vowel.
    in_stressed: Option<String>,
}

pub struct Stress {
    accents: HashSet<char>,
    /// How many vowels from the end, and the endings.
    endings: Vec<(usize, Vec<String>)>,
    fallback: Fallback,
    avoid: HashSet<char>,
}

#[derive(PartialEq)]
enum Fallback {
    Last,
    Second,
    Start,
    None,
}

read!(Slot { set; star, not });
read!(Side { slots; edge });
read!(Rule { pairs, left, right });
read!(Sound { plain, stressed, in_stressed });
read!(Stress { accents, endings, fallback, avoid });

impl Read for Fallback {
    fn read(j: &Json) -> Result<Self, String> {
        Ok(match String::read(j)?.as_str() {
            "last" => Fallback::Last,
            "second" => Fallback::Second,
            "start" => Fallback::Start,
            "none" => Fallback::None,
            x => return Err(format!("unknown stress {x}")),
        })
    }
}

pub type Sounds = HashMap<char, Sound>;

impl Stress {
    /// The stressed position in the rewritten word.
    fn at(&self, letters: &[char], sounds: &Sounds) -> Option<usize> {
        let vowels: Vec<usize> = (0..letters.len()).filter(|&i| sounds.get(&letters[i]).is_some_and(|s| s.stressed.is_some())).collect();
        let n = vowels.len();
        if let Some(&i) = vowels.iter().rev().find(|&&i| self.accents.contains(&letters[i])) {
            return Some(i);
        }
        if n == 0 || self.fallback == Fallback::None {
            return None;
        }
        if n == 1 {
            return Some(vowels[0]);
        }
        let word: String = letters.iter().collect();
        if let Some((k, _)) = self.endings.iter().find(|(k, ends)| n >= *k && ends.iter().any(|e| word.ends_with(e.as_str()))) {
            return Some(vowels[n - k]);
        }
        let weak = |i: usize| self.avoid.contains(&letters[i]);
        Some(match self.fallback {
            Fallback::Start => vowels[if n == 2 { 0 } else { 1 }],
            Fallback::Second if !(weak(vowels[n - 2]) && !weak(vowels[n - 1])) => vowels[n - 2],
            _ => vowels[n - 1],
        })
    }

    /// The phones of a rewritten word.
    pub fn read(&self, word: &str, sounds: &Sounds) -> String {
        let letters: Vec<char> = word.chars().collect();
        let q = self.at(&letters, sounds);
        let mut syllable = None; // consonants belong to the vowel before them
        let mut out = String::new();
        for (i, c) in letters.iter().enumerate() {
            let Some(sound) = sounds.get(c) else { continue };
            if sound.stressed.is_some() {
                syllable = Some(i);
            }
            let special = if q == Some(i) { &sound.stressed } else if q.is_some() && syllable == q { &sound.in_stressed } else { &None };
            out.push_str(special.as_ref().unwrap_or(&sound.plain));
        }
        out
    }
}
