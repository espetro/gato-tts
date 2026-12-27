//! Numbers to words with the rule-based number formats of CLDR. src/numbers.ts turns their text into this data.
use crate::json::{Json, Read, read};

enum Part {
    Text(String),
    /// What to write (q quotient, r remainder, p remainder by the rule before, w the number itself) and by which set.
    Sub(char, usize),
    /// The second list is for a remainder of zero.
    Maybe(Vec<Part>, Vec<Part>),
    /// The words for one, few and other quotients.
    Plural(String, String, String),
}

struct Rule {
    base: u64,
    divisor: u64,
    parts: Vec<Part>,
}

/// A word that calls for a Roman numeral after it, siglo XX, or before it, XX secolo: how to read one up to a number
/// and how beyond it.
struct Roman {
    word: String,
    after: bool,
    set: usize,
    upto: u64,
    beyond: usize,
}

pub struct Numbers {
    sets: Vec<Vec<Rule>>,
    cardinal: usize,
    /// A set for bare numbers of four digits from the first to the last year given.
    year: Option<(usize, u64, u64)>,
    /// Letters right after a number and the set that they call for: 1st.
    ordinals: Vec<(String, usize)>,
    /// Words after a number, perhaps with a full stop between them, and the set that they call for: 3. Oktober.
    before: Vec<(String, usize)>,
    /// What a number counts, the start of the letters after it: 3개.
    counters: Vec<(String, usize)>,
    /// Marks between groups of digits, and marks before a fraction, with their word.
    group: String,
    point: Vec<(char, String)>,
    minus: String,
    /// Signs and their words, for one and for more, said after the number also when written before it: $5.
    /// A sign of letters counts only right after a number: 5 km. Longer signs come first.
    units: Vec<(String, String, String)>,
    /// Signs whose words are said before the number: 20% is "ehuneko hogei" in Basque.
    ahead: Vec<(char, String)>,
    /// Signs of money, and the words before and after its two decimals (after one, after more): and, cent, cents.
    cents: Vec<(String, String, String, String)>,
    /// The sign of a price is said after its decimals: tres con setenta y cinco euros.
    last: bool,
    /// Two decimals are read as one number: uno coma ochenta.
    pairs: bool,
    romans: Vec<Roman>,
    /// Digits of other scripts, zero first.
    digits: Vec<String>,
    /// Words stand without spaces around them.
    solid: bool,
}

read!(Rule { base, divisor, parts });
read!(Roman { word, after, set, upto, beyond });
read!(Numbers { sets, cardinal, year, ordinals, before, counters, group, point, minus, units, ahead, digits; cents, solid, last, pairs, romans });

impl Read for Part {
    /// A text, or a list whose length and first value tell which of the others it is.
    fn read(j: &Json) -> Result<Self, String> {
        let Ok(l) = j.list() else { return Ok(Part::Text(Read::read(j)?)) };
        Ok(match l {
            [Json::List(_), Json::List(_)] => Part::Maybe(Read::read(&l[0])?, Read::read(&l[1])?),
            [sign, set] => Part::Sub(Read::read(sign)?, Read::read(set)?),
            [one, few, other] => Part::Plural(Read::read(one)?, Read::read(few)?, Read::read(other)?),
            _ => return Err("unknown part of a number rule".into()),
        })
    }
}

impl Numbers {
    pub fn check(&self) -> Result<(), String> {
        fn ok(parts: &[Part], n: usize) -> bool {
            parts.iter().all(|p| match p {
                Part::Sub(_, set) => *set < n,
                Part::Maybe(a, b) => ok(a, n) && ok(b, n),
                _ => true,
            })
        }
        let n = self.sets.len();
        let named = [self.cardinal].into_iter().chain(self.year.map(|y| y.0)).chain(self.romans.iter().flat_map(|r| [r.set, r.beyond])).chain(self.ordinals.iter().chain(&self.before).chain(&self.counters).map(|o| o.1));
        let whole = self.sets.iter().all(|s| s.first().is_some_and(|r| r.base == 0) && s.iter().all(|r| r.divisor > 0 && ok(&r.parts, n)));
        if whole && named.into_iter().all(|s| s < n) { Ok(()) } else { Err("number rules point outside their sets".into()) }
    }

    fn spell(&self, set: usize, n: u64, depth: usize, out: &mut String) {
        let rules = &self.sets[set];
        let mut k = rules.partition_point(|r| r.base <= n) - 1;
        // The rollback of ICU: 200 is "two hundred", not "two hundred zero".
        let r = &rules[k];
        if k > 0 && n % r.divisor == 0 && r.base % r.divisor != 0 && r.parts.iter().any(|p| matches!(p, Part::Sub('r' | 'p', _))) {
            k -= 1;
        }
        self.write(set, k, n, depth, &rules[k].parts, out);
    }

    fn write(&self, set: usize, k: usize, n: u64, depth: usize, parts: &[Part], out: &mut String) {
        if depth > 40 {
            return; // a rule that calls itself
        }
        let divisor = self.sets[set][k].divisor;
        for part in parts {
            match part {
                Part::Text(t) => out.push_str(t),
                Part::Sub('q', s) => self.spell(*s, n / divisor, depth + 1, out),
                Part::Sub('r', s) => self.spell(*s, n % divisor, depth + 1, out),
                Part::Sub('p', s) if k > 0 => self.write(*s, k - 1, n % divisor, depth + 1, &self.sets[*s][k - 1].parts, out),
                Part::Sub(_, s) => self.spell(*s, n, depth + 1, out),
                Part::Maybe(some, none) => self.write(set, k, n, depth + 1, if n % divisor == 0 { none } else { some }, out),
                Part::Plural(one, few, other) => {
                    let q = n / divisor;
                    let few_ = (2..=4).contains(&(q % 10)) && !(12..=14).contains(&(q % 100));
                    out.push_str(if q == 1 { one } else if few_ { few } else { other });
                }
            }
        }
    }

    fn one_by_one(&self, digits: &[char], out: &mut Vec<String>) {
        for d in digits {
            let mut w = String::new();
            self.spell(self.cardinal, d.to_digit(10).unwrap_or(0) as u64, 0, &mut w);
            out.push(w);
        }
    }

    /// The value of a word that is a Roman numeral up to 39, perhaps with the ending of an ordinal number: XXe.
    fn numeral(&self, w: &str) -> Option<u64> {
        let tens = w.chars().take(3).take_while(|c| *c == 'X').count();
        let ones = ["VIII", "VII", "III", "IX", "IV", "VI", "II", "V", "I", ""];
        let text = ones.into_iter().find(|o| w[tens..].starts_with(o))?;
        let rest = &w[tens + text.len()..];
        let ones = match text { "IX" => 9, "IV" => 4, t => t.chars().map(|c| if c == 'V' { 5 } else { 1 }).sum() };
        let n = tens as u64 * 10 + ones;
        (n > 0 && (rest.is_empty() || self.ordinals.iter().any(|o| o.0 == rest))).then_some(n)
    }

    /// The text with the Roman numerals in words that stand by one of the words for them. Needs the capitals.
    pub fn romans_in(&self, text: &str) -> String {
        if self.romans.is_empty() {
            return text.to_string();
        }
        // Every other piece is a run of letters.
        let mut pieces = vec![String::new()];
        for c in text.chars() {
            if c.is_alphabetic() != (pieces.len() % 2 == 0) {
                pieces.push(String::new());
            }
            pieces.last_mut().unwrap().push(c);
        }
        let n = pieces.len();
        let space = |k: usize| pieces.get(k).is_some_and(|p| p.chars().count() == 1 && p.starts_with(char::is_whitespace));
        let by = |k: usize, after: bool| self.romans.iter().find(|r| r.after == after && r.word == pieces[k].to_lowercase());
        let values: Vec<Option<u64>> = (0..n).map(|k| {
            let apart = k % 2 == 1 && !pieces[k - 1].ends_with(char::is_alphanumeric) && !pieces.get(k + 1).is_some_and(|p| p.starts_with(char::is_alphanumeric));
            if apart { self.numeral(&pieces[k]) } else { None }
        }).collect();
        let mut rows: Vec<Option<&Roman>> = (0..n).map(|k| {
            values[k]?;
            // "UN SEGLE I MIG" has the word i.
            let small = |p: &str| p.chars().last().is_some_and(|c| c.to_lowercase().eq([c]));
            let before = k >= 2 && space(k - 1) && (pieces[k].len() > 1 || small(&pieces[k - 2]));
            let row = if before { by(k - 2, true) } else { None };
            row.or_else(|| if k + 2 < n && space(k + 1) { by(k + 2, false) } else { None })
        }).collect();
        // The word that a numeral may share its reading with: siglos XV y XVI, XV e XVI secolo.
        let chained = |k: usize| {
            if k + 2 < n && matches!(pieces[k + 1].as_str(), "-" | "–" | ", ") {
                return Some(k + 2);
            }
            (k + 4 < n && space(k + 1) && space(k + 3) && pieces[k + 2].chars().count() <= 3).then_some(k + 4)
        };
        for k in (1..n).step_by(2) {
            if let (Some(row), Some(t)) = (rows[k], chained(k)) {
                if values[t].is_some() && rows[t].is_none() {
                    rows[t] = Some(row);
                }
            }
        }
        for k in (1..n).step_by(2).rev() {
            if let (None, Some(_), Some(t)) = (rows[k], values[k], chained(k)) {
                rows[k] = rows[t];
            }
        }
        (0..n).map(|k| match (rows[k], values[k]) {
            (Some(r), Some(v)) => {
                let mut w = String::new();
                self.spell(if v <= r.upto { r.set } else { r.beyond }, v, 0, &mut w);
                w
            }
            _ => pieces[k].clone(),
        }).collect()
    }

    /// The text with every number written in words.
    pub fn expand(&self, s: &str) -> String {
        let s: Vec<char> = s.chars().map(|c| {
            let native = self.digits.iter().find_map(|d| d.chars().position(|x| x == c));
            native.and_then(|i| char::from_digit(i as u32, 10)).unwrap_or(c)
        }).collect();
        let digit = |i: usize| s.get(i).is_some_and(char::is_ascii_digit);
        let counted = |i: usize| s[..i].iter().rev().find(|c| **c != ' ').is_some_and(char::is_ascii_digit);
        let sign = |i: usize| self.units.iter().find(|u| {
            let end = i + u.0.chars().count();
            // A sign may touch a particle in a script of its own: 5km를.
            let letter = |c: Option<char>| c.is_some_and(|c| c.is_alphabetic() && c < '\u{e00}');
            end <= s.len()
                && s[i..end].iter().copied().eq(u.0.chars())
                && !(letter(u.0.chars().next()) && i > 0 && s[i - 1].is_alphabetic())
                && !(letter(u.0.chars().last()) && (!counted(i) || letter(s.get(end).copied())))
        });
        let mut out = String::new();
        let mut i = 0;
        let mut unit = None;
        let mut single = false;
        while i < s.len() {
            let c = s[i];
            if let Some((text, one, more)) = sign(i) {
                let end = i + text.chars().count();
                let gap = usize::from(s.get(end) == Some(&' '));
                if digit(end + gap) && !counted(i) {
                    unit = Some((one, more));
                    i = end + gap;
                } else {
                    self.say(&mut out, if single { one } else { more }, s.get(end).is_some_and(|c| c.is_alphanumeric()));
                    i = end;
                }
                continue;
            }
            let bare = i == 0 || s[i - 1].is_whitespace() || self.units.iter().any(|u| u.0.ends_with(s[i - 1]));
            if (c == '-' || c == '−') && bare && digit(i + 1) && !self.minus.is_empty() {
                self.say(&mut out, &self.minus, true);
                i += 1;
                continue;
            }
            if !c.is_ascii_digit() {
                let time = c == ':' && i > 0 && digit(i - 1) && digit(i + 1); // 8:45
                out.push(if time { ' ' } else { c });
                i += 1;
                continue;
            }
            let mut words = vec![];
            let start = i;
            i = self.number(&s, i, &mut words);
            if let Some(end) = self.money(&s, start, &mut out) {
                unit = None;
                i = end;
                continue;
            }
            single = s[start..i] == ['1'];
            words.extend(unit.take().map(|(one, more): (&String, &String)| if single { one.clone() } else { more.clone() }));
            let gap = usize::from(s.get(i) == Some(&' '));
            if let Some((_, word)) = self.ahead.iter().find(|u| s.get(i + gap) == Some(&u.0)) {
                words.insert(0, word.clone());
                i += gap + 1;
            }
            let before = out.chars().last().is_some_and(char::is_alphanumeric);
            if before && !self.solid {
                out.push(' ');
            }
            out.push_str(&words.join(if self.solid { "" } else { " " }));
            if s.get(i).is_some_and(|c| c.is_alphanumeric()) && !self.solid {
                out.push(' ');
            }
        }
        out
    }

    /// Writes a price with two decimals, $3.50 or 3,50 €, and returns the place after it.
    fn money(&self, s: &[char], start: usize, out: &mut String) -> Option<usize> {
        let digits = |i: usize| s[i.min(s.len())..].iter().take_while(|c| c.is_ascii_digit()).count();
        let sign = |i: usize| self.cents.iter().find(|c| s.get(i..).is_some_and(|s| s.iter().take(c.0.chars().count()).copied().eq(c.0.chars())));
        let mut point = start + digits(start);
        while let Some(n) = self.group_at(s, point) {
            point += 1 + n;
        }
        if !self.point.iter().any(|p| s.get(point) == Some(&p.0)) || digits(point + 1) != 2 {
            return None;
        }
        let mut end = point + 3;
        let ahead = (start.saturating_sub(4)..start).find_map(|i| sign(i).filter(|c| {
            let gap = i + c.0.chars().count();
            gap == start || gap + 1 == start && s[gap] == ' '
        }));
        let cents = ahead.or_else(|| {
            let gap = usize::from(s.get(end) == Some(&' '));
            sign(end + gap).inspect(|c| end += gap + c.0.chars().count())
        })?;
        let unit = self.units.iter().find(|u| u.0 == cents.0)?;
        let mut words = vec![];
        let small: u64 = s[point + 1..point + 3].iter().fold(0, |n, d| n * 10 + d.to_digit(10).unwrap_or(0) as u64);
        let mut whole = s[start..point].to_vec();
        if !self.last || small == 0 {
            whole.extend(cents.0.chars()); // the sign may ask for a set of its own: un euro
        }
        self.number(&whole, 0, &mut words);
        let one = s[start..point] == ['1'];
        if !self.last {
            words.push(if one { unit.1.clone() } else { unit.2.clone() });
        }
        if small > 0 {
            let mut w = String::new();
            self.spell(self.cardinal, small, 0, &mut w);
            words.push(cents.1.clone());
            if self.last && small < 10 {
                self.one_by_one(&['0'], &mut words);
            }
            words.extend([w, if small == 1 { cents.2.clone() } else { cents.3.clone() }]);
        }
        if self.last {
            words.push(if one && small == 0 { unit.1.clone() } else { unit.2.clone() });
        }
        words.retain(|w| !w.is_empty());
        self.say(out, &words.join(if self.solid { "" } else { " " }), s.get(end).is_some_and(|c| c.is_alphanumeric()));
        Some(end)
    }

    fn say(&self, out: &mut String, word: &str, after: bool) {
        if !self.solid && !out.is_empty() && !out.ends_with(' ') {
            out.push(' ');
        }
        out.push_str(word);
        if after && !self.solid {
            out.push(' ');
        }
    }

    /// How many digits stand after the mark at i if it is one between groups: three, or two before another mark in the
    /// Indian way, 12,34,567.
    fn group_at(&self, s: &[char], i: usize) -> Option<usize> {
        let mark = |i: usize| s.get(i).is_some_and(|c| self.group.contains(*c));
        let run = |i: usize| s[i.min(s.len())..].iter().take_while(|c| c.is_ascii_digit()).count();
        let n = if mark(i) { run(i + 1) } else { 0 };
        (n == 3 || n == 2 && mark(i + 3) && matches!(run(i + 4), 2 | 3)).then_some(n)
    }

    /// Reads the number at i into words and returns the place after it.
    fn number(&self, s: &[char], mut i: usize, words: &mut Vec<String>) -> usize {
        let run = |i: usize| s[i..].iter().take_while(|c| c.is_ascii_digit()).count();
        let mut digits: Vec<char> = s[i..i + run(i)].to_vec();
        i += digits.len();
        let first = digits.len();
        let mut grouped = false;
        while let Some(n) = self.group_at(s, i).filter(|_| first <= 3 && digits[0] != '0') {
            digits.extend(&s[i + 1..i + 1 + n]);
            i += 1 + n;
            grouped = true;
        }
        let zeros = digits.len() > 1 && digits[0] == '0';
        if zeros || digits.len() > 15 {
            self.one_by_one(&digits, words);
            return i;
        }
        let n: u64 = digits.iter().fold(0, |n, d| n * 10 + d.to_digit(10).unwrap_or(0) as u64);
        let suffix = self.ordinals.iter().find(|(x, _)| {
            let k = x.chars().count();
            s[i..].iter().take(k).copied().eq(x.chars()) && !s.get(i + k).is_some_and(|c| c.is_alphabetic())
        });
        let starts = |at: usize, x: &str| s.get(at..).is_some_and(|s| s.iter().take(x.chars().count()).copied().eq(x.chars()));
        let dot = usize::from(s.get(i) == Some(&'.'));
        let before = self.before.iter().find(|(x, _)| {
            s.get(i + dot) == Some(&' ') && starts(i + dot + 1, x) && !s.get(i + dot + 1 + x.chars().count()).is_some_and(|c| c.is_alphabetic())
        });
        let gap = usize::from(s.get(i) == Some(&' '));
        let latin = |c: Option<&char>| c.is_some_and(|c| c.is_alphabetic() && *c < '\u{e00}');
        let counter = self.counters.iter().find(|(x, _)| {
            let end = i + gap + x.chars().count();
            starts(i + gap, x) && !(end > i + gap && latin(s.get(end - 1)) && latin(s.get(end))) // 1 m, not 1 mes
        });
        let mut set = self.cardinal;
        if let Some((x, ordinal)) = suffix {
            set = *ordinal;
            i += x.chars().count();
        } else if let Some((_, ordinal)) = before {
            set = *ordinal;
            i += dot;
        } else if let Some((_, count)) = counter {
            set = *count;
        } else if let Some((year, from, to)) = self.year {
            if !grouped && digits.len() == 4 && (from..=to).contains(&n) {
                set = year;
            }
        }
        let mut w = String::new();
        self.spell(set, n, 0, &mut w);
        words.push(w);
        let fraction = self.point.iter().find(|p| s.get(i) == Some(&p.0));
        if let (Some((mark, word)), true, true) = (fraction, suffix.is_none(), i + 1 < s.len() && run(i + 1) > 0) {
            let k = run(i + 1);
            let again = s.get(i + 1 + k) == Some(mark) && s.get(i + 2 + k).is_some_and(char::is_ascii_digit); // 1.2.3
            if !again {
                words.push(word.clone());
                if self.pairs && k == 2 && s[i + 1] != '0' {
                    let n = s[i + 1..i + 3].iter().fold(0, |n, d| n * 10 + d.to_digit(10).unwrap_or(0) as u64);
                    let mut w = String::new();
                    self.spell(self.cardinal, n, 0, &mut w);
                    words.push(w);
                } else {
                    self.one_by_one(&s[i + 1..i + 1 + k], words);
                }
                i += 1 + k;
            }
        }
        i
    }
}
