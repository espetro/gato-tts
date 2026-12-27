//! Reads JSON, only as much as the head of a pack needs, so that the engine builds without any library.
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
    List(Vec<Json>),
    Map(Vec<(String, Json)>),
}

/// How deep lists and maps may lie in each other.
const DEEP: usize = 64;

struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl Reader<'_> {
    fn next(&mut self) -> Option<u8> {
        let b = self.text.as_bytes();
        while matches!(b.get(self.at), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.at += 1;
        }
        b.get(self.at).copied()
    }

    fn take(&mut self, sign: u8) -> Option<()> {
        (self.next()? == sign).then(|| self.at += 1)
    }

    /// What stands between `self.at` and `close`, with commas between.
    fn many(&mut self, close: u8, mut one: impl FnMut(&mut Self) -> Option<()>) -> Option<()> {
        self.at += 1;
        if self.next()? != close {
            one(self)?;
            while self.next()? == b',' {
                self.at += 1;
                one(self)?;
            }
        }
        self.take(close)
    }

    fn value(&mut self, deep: usize) -> Option<Json> {
        if deep == 0 {
            return None;
        }
        for (name, value) in [("null", Json::Null), ("true", Json::Bool(true)), ("false", Json::Bool(false))] {
            self.next()?;
            if self.text[self.at..].starts_with(name) {
                self.at += name.len();
                return Some(value);
            }
        }
        Some(match self.next()? {
            b'"' => Json::Text(self.string()?),
            b'[' => {
                let mut list = vec![];
                self.many(b']', |r| Some(list.push(r.value(deep - 1)?)))?;
                Json::List(list)
            }
            b'{' => {
                let mut map = vec![];
                self.many(b'}', |r| {
                    r.next()?;
                    let key = r.string()?;
                    r.take(b':')?;
                    Some(map.push((key, r.value(deep - 1)?)))
                })?;
                Json::Map(map)
            }
            _ => {
                let rest = &self.text[self.at..];
                let n = rest.find(|c: char| !matches!(c, '0'..='9' | '+' | '-' | '.' | 'e' | 'E')).unwrap_or(rest.len());
                self.at += n;
                Json::Number(rest[..n].parse().ok()?)
            }
        })
    }

    fn string(&mut self) -> Option<String> {
        self.take(b'"')?;
        let mut out = String::new();
        loop {
            let rest = &self.text[self.at..];
            let n = rest.find(['"', '\\'])?;
            out.push_str(&rest[..n]);
            self.at += n + 1;
            if rest.as_bytes()[n] == b'"' {
                return Some(out);
            }
            let sign = *rest.as_bytes().get(n + 1)?;
            self.at += 1;
            out.push(match sign {
                b'"' | b'\\' | b'/' => sign as char,
                b'n' => '\n',
                b't' => '\t',
                b'r' => '\r',
                b'b' => '\u{8}',
                b'f' => '\u{c}',
                b'u' => {
                    let high = self.hex()?;
                    if (0xd800..0xdc00).contains(&high) {
                        self.text[self.at..].starts_with("\\u").then(|| self.at += 2)?;
                        let low = self.hex()?.checked_sub(0xdc00).filter(|x| *x < 0x400)?;
                        char::from_u32(0x10000 + ((high - 0xd800) << 10) + low)?
                    } else {
                        char::from_u32(high)?
                    }
                }
                _ => return None,
            });
        }
    }

    fn hex(&mut self) -> Option<u32> {
        let digits = self.text.get(self.at..self.at + 4)?;
        self.at += 4;
        u32::from_str_radix(digits, 16).ok()
    }
}

pub fn parse<T: Read>(bytes: &[u8]) -> Result<T, String> {
    let mut r = Reader { text: std::str::from_utf8(bytes).map_err(|e| e.to_string())?, at: 0 };
    let value = r.value(DEEP).filter(|_| r.next().is_none());
    T::read(&value.ok_or_else(|| format!("not JSON at byte {}", r.at))?)
}

/// What can be read from JSON. The error says where.
pub trait Read: Sized {
    fn read(j: &Json) -> Result<Self, String>;
}

impl Json {
    /// A field of a map, null if it is missing.
    pub fn get(&self, name: &str) -> &Json {
        match self {
            Json::Map(m) => m.iter().find(|(k, _)| k == name).map_or(&Json::Null, |(_, v)| v),
            _ => &Json::Null,
        }
    }

    pub fn list(&self) -> Result<&[Json], String> {
        if let Json::List(l) = self { Ok(l) } else { Err("not a list".into()) }
    }
}

/// `read!(Name { a, b; c })` reads a struct from a map. The fields after the semicolon may be missing.
macro_rules! read {
    ($name:ident { $($field:ident),* $(; $($open:ident),*)? }) => {
        impl crate::json::Read for $name {
            fn read(j: &crate::json::Json) -> Result<Self, String> {
                Ok($name {
                    $($field: crate::json::Read::read(j.get(stringify!($field))).map_err(|e| format!("{}: {e}", stringify!($field)))?,)*
                    $($($open: match j.get(stringify!($open)) {
                        crate::json::Json::Null => Default::default(),
                        x => crate::json::Read::read(x).map_err(|e| format!("{}: {e}", stringify!($open)))?,
                    },)*)?
                })
            }
        }
    };
}
pub(crate) use read;

impl Read for bool {
    fn read(j: &Json) -> Result<Self, String> {
        if let Json::Bool(b) = j { Ok(*b) } else { Err("not true or false".into()) }
    }
}

impl Read for f32 {
    fn read(j: &Json) -> Result<Self, String> {
        if let Json::Number(n) = j { Ok(*n as f32) } else { Err("not a number".into()) }
    }
}

impl Read for u64 {
    fn read(j: &Json) -> Result<Self, String> {
        match j {
            Json::Number(n) if *n >= 0.0 && *n < u64::MAX as f64 && n.fract() == 0.0 => Ok(*n as u64),
            _ => Err("not a whole number".into()),
        }
    }
}

impl Read for usize {
    fn read(j: &Json) -> Result<Self, String> {
        usize::try_from(u64::read(j)?).map_err(|e| e.to_string())
    }
}

impl Read for String {
    fn read(j: &Json) -> Result<Self, String> {
        if let Json::Text(s) = j { Ok(s.clone()) } else { Err("not a text".into()) }
    }
}

fn letter(s: &str) -> Result<char, String> {
    let mut chars = s.chars();
    chars.next().filter(|_| chars.next().is_none()).ok_or_else(|| "not one letter".into())
}

impl Read for char {
    fn read(j: &Json) -> Result<Self, String> {
        letter(&String::read(j)?)
    }
}

impl<T: Read> Read for Option<T> {
    fn read(j: &Json) -> Result<Self, String> {
        if let Json::Null = j { Ok(None) } else { T::read(j).map(Some) }
    }
}

impl<T: Read> Read for Vec<T> {
    fn read(j: &Json) -> Result<Self, String> {
        j.list()?.iter().map(T::read).collect()
    }
}

impl<T: Read + Eq + Hash> Read for HashSet<T> {
    fn read(j: &Json) -> Result<Self, String> {
        j.list()?.iter().map(T::read).collect()
    }
}

impl<T: Read> Read for HashMap<char, T> {
    fn read(j: &Json) -> Result<Self, String> {
        let Json::Map(m) = j else { return Err("not a map".into()) };
        m.iter().map(|(k, v)| Ok((letter(k)?, T::read(v)?))).collect()
    }
}

macro_rules! tuple {
    ($n:literal: $($t:ident $i:tt),*) => {
        impl<$($t: Read),*> Read for ($($t,)*) {
            fn read(j: &Json) -> Result<Self, String> {
                match j.list()? {
                    l if l.len() == $n => Ok(($($t::read(&l[$i])?,)*)),
                    l => Err(format!("{} values instead of {}", l.len(), $n)),
                }
            }
        }
    };
}
tuple!(2: A 0, B 1);
tuple!(3: A 0, B 1, C 2);
tuple!(4: A 0, B 1, C 2, D 3);
