//! A small net that gives every letter a label: a letter embedding, layers of GRU cells in both directions, one matrix.
//! training/tag.py trains it and writes the weights.
use crate::json::read;
use std::collections::HashMap;

pub struct Shape {
    /// The letters by number. Number 0 is any other letter.
    letters: Vec<char>,
    embed: usize,
    hidden: usize,
    layers: usize,
    /// The text of each label. It takes the place of the letter, or follows it if `keep` is set.
    pub labels: Vec<String>,
    pub keep: bool,
    /// Whether the net reads whole sentences or one word at a time.
    pub sentences: bool,
    /// Letters the net does not see: a vowel mark that is written already is kept instead of the label.
    pub marks: Vec<char>,
}

read!(Shape { letters, embed, hidden, layers, labels, keep, sentences, marks });

/// Rows of i8, each with a scale. They stay i8 in memory, and the sums are of integers.
struct Matrix {
    columns: usize,
    scales: Vec<f32>,
    values: Vec<i8>,
}

impl Matrix {
    fn read(bytes: &mut &[u8], rows: usize, columns: usize) -> Result<Matrix, String> {
        // 127 · 32767 · 512 is the largest sum that fits an i32.
        if columns > 512 {
            return Err("net too wide".into());
        }
        let n = rows * (columns + 4);
        let own = bytes.get(..n).ok_or("net too short")?;
        *bytes = &bytes[n..];
        let mut scales = Vec::with_capacity(rows);
        let mut values = Vec::with_capacity(rows * columns);
        for row in own.chunks_exact(columns + 4) {
            scales.push(f32::from_le_bytes([row[0], row[1], row[2], row[3]]));
            values.extend(row[4..].iter().map(|&x| x as i8));
        }
        Ok(Matrix { columns, scales, values })
    }

    fn row(&self, i: usize) -> impl Iterator<Item = f32> {
        self.values[i * self.columns..][..self.columns].iter().map(move |&v| v as f32 * self.scales[i])
    }

    /// out = bias + self · x
    fn times(&self, x: &Whole, bias: &[f32], out: &mut [f32]) {
        let rows = self.values.chunks_exact(self.columns).zip(&self.scales);
        for ((row, scale), (o, b)) in rows.zip(out.iter_mut().zip(bias)) {
            *o = b + dot(row, &x.values) as f32 * scale * x.scale;
        }
    }
}

fn plain_dot(a: &[i8], b: &[i16]) -> i32 {
    a.iter().zip(b).map(|(&p, &q)| p as i32 * q as i32).sum()
}

#[cfg(not(target_feature = "simd128"))]
use plain_dot as dot;

/// Sixteen products at a time. The compiler does not find this instruction by itself.
#[cfg(target_feature = "simd128")]
fn dot(a: &[i8], b: &[i16]) -> i32 {
    use core::arch::wasm32::*;
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    let mut sums = i32x4_splat(0);
    for (p, q) in a.iter().zip(b) {
        // SAFETY: p has 16 bytes and q has 32, and these loads need no alignment.
        let (p, q0, q1) = unsafe { (v128_load(p.as_ptr().cast()), v128_load(q.as_ptr().cast()), v128_load(q[8..].as_ptr().cast())) };
        sums = i32x4_add(sums, i32x4_dot_i16x8(i16x8_extend_low_i8x16(p), q0));
        sums = i32x4_add(sums, i32x4_dot_i16x8(i16x8_extend_high_i8x16(p), q1));
    }
    let sums = i32x4_add(sums, i32x4_shuffle::<2, 3, 0, 1>(sums, sums));
    i32x4_extract_lane::<0>(sums) + i32x4_extract_lane::<1>(sums) + plain_dot(a_rest, b_rest)
}

/// Numbers as i16 with one scale, so that the largest is 32767.
#[derive(Default)]
struct Whole {
    scale: f32,
    values: Vec<i16>,
}

impl Whole {
    fn set(&mut self, x: &[f32]) {
        let most = x.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-9);
        self.scale = most / 32767.0;
        self.values.clear();
        self.values.extend(x.iter().map(|v| (v * (32767.0 / most)).round_ties_even() as i16));
    }
}

/// tanh as a fraction of polynomials (Lambert), within 0.00002. The compiler can use SIMD for it, unlike for f32::tanh.
fn tanh(x: f32) -> f32 {
    let x = if x > 6.6 { 6.6 } else if x < -6.6 { -6.6 } else { x };
    let s = x * x;
    let top = 34459425.0 + s * (4729725.0 + s * (135135.0 + s * (990.0 + s)));
    x * top / (34459425.0 + s * (16216200.0 + s * (945945.0 + s * (13860.0 + s * 45.0))))
}

fn sigmoid(x: f32) -> f32 {
    0.5 + 0.5 * tanh(0.5 * x)
}

/// One GRU direction: reset, update and new gates stacked, for the input, the state and the bias.
struct Cell {
    input: Matrix,
    state: Matrix,
    input_bias: Vec<f32>,
    state_bias: Vec<f32>,
}

pub struct Net {
    pub shape: Shape,
    numbers: HashMap<char, usize>,
    embed: Matrix,
    cells: Vec<Cell>,
    out: Matrix,
    out_bias: Vec<f32>,
    /// Which labels carry the stress sign, and which have a vowel.
    stressed: Vec<bool>,
    vowels: Vec<bool>,
}

fn floats(bytes: &mut &[u8], n: usize) -> Result<Vec<f32>, String> {
    let own = bytes.get(..4 * n).ok_or("net too short")?;
    *bytes = &bytes[4 * n..];
    Ok(own.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

impl Net {
    pub fn new(shape: Shape, mut bytes: &[u8]) -> Result<Net, String> {
        let b = &mut bytes;
        let h = shape.hidden;
        let embed = Matrix::read(b, shape.letters.len() + 1, shape.embed)?;
        let mut cells = vec![];
        for layer in 0..shape.layers {
            for _ in 0..2 {
                let input = Matrix::read(b, 3 * h, if layer == 0 { shape.embed } else { 2 * h })?;
                let state = Matrix::read(b, 3 * h, h)?;
                cells.push(Cell { input, state, input_bias: floats(b, 3 * h)?, state_bias: floats(b, 3 * h)? });
            }
        }
        let out = Matrix::read(b, shape.labels.len(), 2 * h)?;
        let out_bias = floats(b, shape.labels.len())?;
        let numbers = shape.letters.iter().enumerate().map(|(i, &c)| (c, i + 1)).collect();
        let stressed: Vec<bool> = shape.labels.iter().map(|l| l.contains('ˈ')).collect();
        let after: Vec<char> = shape.labels.iter().filter_map(|l| l.split('ˈ').nth(1)?.chars().next()).chain(['ə', 'ɐ']).collect();
        let vowels = shape.labels.iter().map(|l| l.contains(|c| after.contains(&c))).collect();
        Ok(Net { shape, numbers, embed, cells, out, out_bias, stressed, vowels })
    }

    /// The label number of every letter.
    pub fn labels(&self, letters: &[char]) -> Vec<usize> {
        let (h, e) = (self.shape.hidden, self.shape.embed);
        let mut x: Vec<f32> = letters.iter().flat_map(|c| self.embed.row(self.numbers.get(c).copied().unwrap_or(0))).collect();
        let mut width = e;
        let (mut a, mut b) = (vec![0f32; 3 * h], vec![0f32; 3 * h]);
        let mut whole = Whole::default();
        for pair in self.cells.chunks_exact(2) {
            let mut next = vec![0f32; letters.len() * 2 * h];
            for (side, cell) in pair.iter().enumerate() {
                let mut state = vec![0f32; h];
                for k in 0..letters.len() {
                    let t = if side == 0 { k } else { letters.len() - 1 - k };
                    whole.set(&x[t * width..(t + 1) * width]);
                    cell.input.times(&whole, &cell.input_bias, &mut a);
                    whole.set(&state);
                    cell.state.times(&whole, &cell.state_bias, &mut b);
                    // Three plain loops over slices of one length, which the compiler turns into SIMD.
                    for (a, b) in a[..2 * h].iter_mut().zip(&b[..2 * h]) {
                        *a = sigmoid(*a + b);
                    }
                    let ((reset, a), b_new) = (a.split_at_mut(h), &b[2 * h..]);
                    let (keep, new) = a.split_at_mut(h);
                    for ((new, reset), b) in new.iter_mut().zip(&*reset).zip(b_new) {
                        *new = tanh(*new + reset * b);
                    }
                    for ((s, new), keep) in state.iter_mut().zip(&*new).zip(&*keep) {
                        *s = new + keep * (*s - new);
                    }
                    next[(2 * t + side) * h..][..h].copy_from_slice(&state);
                }
            }
            (x, width) = (next, 2 * h);
        }
        let scores: Vec<Vec<f32>> = x.chunks_exact(width).map(|x| {
            let mut y = vec![0f32; self.out_bias.len()];
            whole.set(x);
            self.out.times(&whole, &self.out_bias, &mut y);
            y
        }).collect();
        let labels = scores.iter().map(|y| best(y, |_| true).0).collect();
        if self.shape.sentences { labels } else { self.one_stress(&scores, labels) }
    }

    /// The net labels each letter by itself, so a word can come out with two stresses or with none. Then the letter
    /// where a stressed label wins by most, or loses by least, gets the stress, and no other.
    fn one_stress(&self, scores: &[Vec<f32>], labels: Vec<usize>) -> Vec<usize> {
        let signs = labels.iter().filter(|&&l| self.stressed[l]).count();
        let vowels = labels.iter().filter(|&&l| self.vowels[l]).count();
        if signs == 1 || signs == 0 && vowels < 2 {
            return labels;
        }
        // A language whose labels have no stress sign, such as Darija.
        if !self.stressed.contains(&true) {
            return labels;
        }
        let with: Vec<_> = scores.iter().map(|y| best(y, |l| self.stressed[l])).collect();
        let without: Vec<_> = scores.iter().map(|y| best(y, |l| !self.stressed[l])).collect();
        let margin: Vec<f32> = with.iter().zip(&without).map(|(a, b)| a.1 - b.1).collect();
        let at = best(&margin, |_| true).0;
        (0..labels.len()).map(|i| if i == at { with[i].0 } else { without[i].0 }).collect()
    }
}

/// The place and value of the highest score among those allowed.
fn best(scores: &[f32], allowed: impl Fn(usize) -> bool) -> (usize, f32) {
    scores.iter().enumerate().fold((0, f32::MIN), |m, (i, &v)| if v > m.1 && allowed(i) { (i, v) } else { m })
}
