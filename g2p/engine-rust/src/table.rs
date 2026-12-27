//! Sorted lines "key TAB value" as they lie in the pack, and the split of text without spaces into the words of one.

/// Bytes of the pack. Lines are sorted by the bytes of their keys and each ends with a newline.
pub struct Table {
    text: String,
}

impl Table {
    pub fn new(bytes: &[u8]) -> Result<Table, String> {
        let text = String::from_utf8(bytes.to_vec()).map_err(|e| e.to_string())?;
        if !text.is_empty() && !text.ends_with('\n') {
            return Err("a table ends without a newline".into());
        }
        Ok(Table { text })
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        let b = self.text.as_bytes();
        let (mut low, mut high) = (0, b.len()); // both at the start of a line
        while low < high {
            let mid = low + (high - low) / 2;
            let start = b[low..mid].iter().rposition(|&c| c == b'\n').map_or(low, |i| low + i + 1);
            let end = start + b[start..].iter().position(|&c| c == b'\n')?;
            let line = &self.text[start..end];
            let (k, v) = line.split_once('\t').unwrap_or((line, ""));
            match k.as_bytes().cmp(key.as_bytes()) {
                std::cmp::Ordering::Equal => return Some(v),
                std::cmp::Ordering::Less => low = end + 1,
                std::cmp::Ordering::Greater => high = start,
            }
        }
        None
    }

    /// The cheapest split of a run into words, with the reading of each. A value is "cost" or "cost TAB reading". A letter
    /// outside the table is a word of its own at the price `other`.
    pub fn split(&self, run: &str, longest: usize, other: f32) -> Vec<(String, String)> {
        let at: Vec<usize> = run.char_indices().map(|(i, _)| i).chain([run.len()]).collect();
        let n = at.len() - 1;
        let mut best: Vec<(f32, usize, &str)> = vec![(f32::INFINITY, 0, ""); n + 1];
        best[0].0 = 0.0;
        for i in 0..n {
            for j in i + 1..=n.min(i + longest) {
                let word = &run[at[i]..at[j]];
                let (cost, reading) = match self.get(word) {
                    Some(v) => {
                        let (cost, reading) = v.split_once('\t').unwrap_or((v, word));
                        (cost.parse().unwrap_or(other), reading)
                    }
                    None if j == i + 1 => (other, word),
                    None => continue,
                };
                let cost = best[i].0 + cost;
                if cost < best[j].0 {
                    best[j] = (cost, i, reading);
                }
            }
        }
        let mut out = vec![];
        let mut j = n;
        while j > 0 {
            let (_, i, reading) = best[j];
            out.push((run[at[i]..at[j]].to_string(), reading.to_string()));
            j = i;
        }
        out.reverse();
        out
    }
}
