//! A portable file made as small as it goes without changing one number of it, for keeping and for sending. FORMAT.md describes it.
//!
//! The small file holds the plain one byte for byte. Its parts are unpacked one by one when they are asked for, so `--pack` and a
//! direct start never have more than a few matrices in memory twice. Nothing of this runs once a packed file exists.
//!
//! # Where the bytes go
//!
//! 4-bit weights are close to normal noise: with one table per matrix they still need 3.66 of their 4 bits. Two things are known
//! before a weight comes:
//!
//! - **What its unit does elsewhere.** The vector with which a hidden unit writes into the stream looks like the vectors with which it
//!   reads from it. So a matrix can name others in which the same units have vectors, and every unit says with one factor for each how
//!   much of them to expect. In Cohere Transcribe that explains a third of the output matrices.
//! - **How large the weights are**, in its column and in its row, counted in steps of its own scale.
//!
//! Expected value and expected size choose one of 2,600 tables. They start as normal distributions and count what comes.
//!
//! Writer and reader are the same code: `Coder` either writes the numbers it is given, or fills them in. Only operations that every CPU
//! rounds in the same way are used for the expectations: no fused products, no functions such as `exp`.
use crate::Result;
use crate::kernels::{self, Bytes};
use serde_json::Value;
use std::cell::RefCell;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

pub const MAGIC: &[u8; 8] = b"QUILL\0\0\x02";
/// Magic, length of the plain file, length of the directory, checksum of both and of the directory.
const FRONT: usize = 24;
/// Finished matrices that are kept, because others refer to them.
const KEPT: usize = 4;
/// Tensors start at multiples of this in the plain file, and in an unpacked part.
const ALIGN: usize = 64;

// ---------------------------------------------------------------------------------------------------------------------------
// Numbers into bytes and back
// ---------------------------------------------------------------------------------------------------------------------------

/// A range coder with 32 bits. Probabilities have 15.
struct Coder<const READ: bool> {
    bytes: Vec<u8>,
    at: usize,
    range: u32,
    /// Writing: the lower end, with a carry in bit 32. Reading: where in the range the file is.
    low: u64,
    held: u8,
    waiting: u64,
}

const ONE: u32 = 1 << 15;

/// The probability of a zero, and how often it was asked.
#[derive(Clone, Copy)]
struct Bit(u16, u16);
const EVEN: Bit = Bit(1 << 14, 0);

impl Bit {
    #[inline]
    fn learn(&mut self, bit: u32, slowest: u16) {
        let target = if bit == 0 { ONE as i32 - 40 } else { 40 };
        self.0 = (i32::from(self.0) + (target - i32::from(self.0)) * 2 / (2 * i32::from(self.1) + 3)) as u16;
        self.1 = (self.1 + 1).min(slowest);
    }
}

impl<const READ: bool> Coder<READ> {
    fn new(bytes: &[u8]) -> Coder<READ> {
        let mut coder = Coder {
            bytes: if READ { bytes.to_vec() } else { Vec::new() },
            at: 0,
            range: u32::MAX,
            low: 0,
            held: 0,
            waiting: 1,
        };
        if READ {
            // The first byte is always zero.
            (0..5).for_each(|_| coder.low = coder.low << 8 & 0xffff_ffff | u64::from(coder.byte()));
        }
        coder
    }

    /// Past the end come zeros. The checksum has already said that the part is whole.
    #[inline]
    fn byte(&mut self) -> u8 {
        let byte = self.bytes.get(self.at).copied().unwrap_or(0);
        self.at += 1;
        byte
    }

    #[inline]
    fn widen(&mut self) {
        while self.range < 1 << 24 {
            self.range <<= 8;
            if READ {
                self.low = self.low << 8 & 0xffff_ffff | u64::from(self.byte());
            } else {
                self.shift();
            }
        }
    }

    /// Writes the top byte once it is certain that no carry can reach it.
    fn shift(&mut self) {
        if self.low < 0xff00_0000 || self.low > 0xffff_ffff {
            let carry = (self.low >> 32) as u8;
            let mut byte = self.held;
            while self.waiting > 0 {
                self.bytes.push(byte.wrapping_add(carry));
                byte = 0xff;
                self.waiting -= 1;
            }
            self.held = (self.low >> 24) as u8;
        }
        self.waiting += 1;
        self.low = (self.low & 0x00ff_ffff) << 8;
    }

    fn finish(mut self) -> Vec<u8> {
        (0..5).for_each(|_| self.shift());
        // Zeros at the end come by themselves.
        while self.bytes.last() == Some(&0) {
            self.bytes.pop();
        }
        self.bytes
    }

    /// One of 16 values, whose shares of [`ONE`] begin at `ends`.
    #[inline]
    fn value(&mut self, ends: &[u16; 17], value: usize) -> usize {
        let part = self.range >> 15;
        let mut value = value;
        if READ {
            let at = (self.low as u32 / part).min(ONE - 1) as u16;
            value = usize::from(ends[1..].iter().map(|&e| u16::from(e <= at)).sum::<u16>());
        }
        let start = part * u32::from(ends[value]);
        self.low = if READ {
            self.low - u64::from(start)
        } else {
            self.low + u64::from(start)
        };
        self.range = part * u32::from(ends[value + 1] - ends[value]);
        self.widen();
        value
    }

    #[inline]
    fn bit_with(&mut self, zero: u32, bit: u32) -> u32 {
        let bound = (self.range >> 15) * zero;
        let mut bit = bit;
        if READ {
            bit = u32::from(self.low as u32 >= bound);
        }
        if bit == 0 {
            self.range = bound;
        } else {
            self.low = if READ {
                self.low - u64::from(bound)
            } else {
                self.low + u64::from(bound)
            };
            self.range -= bound;
        }
        self.widen();
        bit
    }

    #[inline]
    fn bit(&mut self, p: &mut Bit, bit: u32, slowest: u16) -> u32 {
        let bit = self.bit_with(u32::from(p.0), bit);
        p.learn(bit, slowest);
        bit
    }

    /// `count` bits, the highest first, each with a probability that depends on those before it. `tree` has 2^count places.
    fn tree(&mut self, tree: &mut [Bit], count: u32, value: u32) -> u32 {
        let mut node = 1;
        for i in (0..count).rev() {
            node = node * 2 + self.bit(&mut tree[node as usize], value >> i & 1, 250);
        }
        node - (1 << count)
    }

    /// A whole number of any size (up to 2^40), small ones for less.
    fn number(&mut self, n: &mut Numbers, about: usize, value: i64) -> i64 {
        let size = value.unsigned_abs();
        let class = self.tree(&mut n.class[about.min(15)], 6, 64 - size.leading_zeros());
        if class == 0 {
            return 0;
        }
        let sign = self.bit(&mut n.sign, u32::from(value < 0), 250);
        let (mut got, below) = (1u64, class.min(41) - 1);
        // The two bits behind the first are not quite even, the rest is.
        for i in (0..below).rev() {
            let bit = (size >> i & 1) as u32;
            let bit = match got {
                1..=3 => self.bit(&mut n.top[class as usize % 64][got as usize], bit, 250),
                _ => self.bit_with(ONE / 2, bit),
            };
            got = got * 2 + u64::from(bit);
        }
        if sign == 1 { -(got as i64) } else { got as i64 }
    }

    /// A number of a part's description, a byte at a time.
    fn plain(&mut self, value: usize) -> usize {
        let (mut value, mut got) = (value, 0);
        for i in 0..6 {
            let (byte, more) = (value as u32 & 127, u32::from(value > 127));
            let byte = (0..7)
                .rev()
                .fold(0, |b, k| b * 2 + self.bit_with(ONE / 2, byte >> k & 1));
            got |= (byte as usize) << (7 * i);
            if self.bit_with(ONE / 2, more) == 0 {
                break;
            }
            value >>= 7;
        }
        got
    }
}

struct Numbers {
    class: Vec<[Bit; 64]>,
    sign: Bit,
    top: Vec<[Bit; 4]>,
}

impl Numbers {
    fn new() -> Numbers {
        Numbers {
            class: vec![[EVEN; 64]; 16],
            sign: EVEN,
            top: vec![[EVEN; 4]; 64],
        }
    }
}

/// CRC-32, as in zip and png.
fn checksum(parts: &[&[u8]]) -> u32 {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        std::array::from_fn(|i| (0..8).fold(i as u32, |c, _| if c & 1 == 1 { c >> 1 ^ 0xedb8_8320 } else { c >> 1 }))
    });
    let bytes = parts.iter().flat_map(|p| p.iter());
    !bytes.fold(!0, |c, &b| c >> 8 ^ table[((c ^ u32::from(b)) & 255) as usize])
}

// ---------------------------------------------------------------------------------------------------------------------------
// Everything that is not a matrix of whole numbers
// ---------------------------------------------------------------------------------------------------------------------------

/// Text, and whatever is unknown: every bit from the up to three bytes before it.
fn text<const READ: bool>(c: &mut Coder<READ>, bytes: &mut [u8]) {
    const PLACES: usize = 1 << 18;
    let mut known = vec![EVEN; 4 * PLACES];
    let mut before = 0u32;
    for byte in bytes {
        let starts = [0, before & 0xff, before & 0xffff, before & 0xff_ffff];
        let mut node = 1u32;
        for i in (0..8).rev() {
            let places: [usize; 4] = std::array::from_fn(|k| {
                let mixed = (starts[k] << 8 | node).wrapping_mul(0x9e37_79b1);
                k * PLACES + (mixed >> 14) as usize
            });
            // Who has seen more says more, and so does who looks at more bytes.
            let (mut sum, mut weight) = (1 << 14, 1);
            for (k, &p) in places.iter().enumerate() {
                let w = u32::from(known[p].1.min(30)) << (2 * k);
                sum += w * u32::from(known[p].0);
                weight += w;
            }
            let bit = c.bit_with(sum / weight, u32::from(*byte) >> i & 1);
            places.iter().for_each(|&p| known[p].learn(bit, 60));
            node = node * 2 + bit;
        }
        *byte = node as u8;
        before = before << 8 | u32::from(*byte);
    }
}

/// f32 values. Many come from shorter numbers, and their lower half is zero. Scales can be the same several times in a row.
fn floats<const READ: bool>(c: &mut Coder<READ>, bytes: &mut [u8]) {
    let mut high = vec![EVEN; 256 * 256];
    let mut next = vec![EVEN; 256 * 256];
    let mut low = vec![EVEN; 4 * 256];
    let (mut before, mut short) = (0, 0);
    let (mut same, mut again, mut last) = ([EVEN; 2], 0, [0; 4]);
    let (values, rest) = bytes.as_chunks_mut::<4>();
    for v in values {
        again = 1 - c.bit(&mut same[again as usize], u32::from(*v != last), 250);
        if again == 1 {
            *v = last;
            continue;
        }
        let top = c.tree(&mut high[before * 256..][..256], 8, u32::from(v[3])) as usize;
        let second = c.tree(&mut next[top * 256..][..256], 8, u32::from(v[2]));
        let third = c.tree(&mut low[short * 256..][..256], 8, u32::from(v[1]));
        let place = 2 + usize::from(third == 0 && short == 1);
        let fourth = c.tree(&mut low[place * 256..][..256], 8, u32::from(v[0]));
        *v = [fourth as u8, third as u8, second as u8, top as u8];
        last = *v;
        (before, short) = (top, usize::from(third == 0 && fourth == 0));
    }
    text(c, rest);
}

/// u32 values that mostly grow.
fn growing<const READ: bool>(c: &mut Coder<READ>, bytes: &mut [u8]) {
    let (mut numbers, mut before, mut about) = (Numbers::new(), 0, 0);
    let (values, rest) = bytes.as_chunks_mut::<4>();
    for v in values {
        let step = c.number(&mut numbers, about, i64::from(u32::from_le_bytes(*v)) - before);
        before += step;
        about = class_of(step) / 2;
        *v = (before as u32).to_le_bytes();
    }
    text(c, rest);
}

fn class_of(n: i64) -> usize {
    64 - n.unsigned_abs().leading_zeros() as usize
}

/// Scales in f16. Read as whole numbers their bits grow almost with the logarithm. Each is expected at the mean of its column, moved by
/// what the row had so far. Two things that a file made for this has are found by the writer: bits at the end that no scale uses, and
/// (`steady`) rows with one and the same scale all along.
fn scales<const READ: bool>(c: &mut Coder<READ>, bytes: &mut [u8], per_row: usize, steady: bool) {
    let halves = bytes.as_chunks_mut::<2>().0;
    let used = halves.iter().fold(1 << 15, |all, v| all | u16::from_le_bytes(*v));
    let unused = c.plain(used.trailing_zeros() as usize).min(15);
    let steady = c.bit_with(ONE / 2, u32::from(steady)) == 1;
    let (mut numbers, mut sign, mut same) = (Numbers::new(), EVEN, EVEN);
    let mut columns = vec![0i64; per_row]; // times 256
    let mut off = 6 * 256i64;
    for (r, row) in halves.chunks_mut(per_row).enumerate() {
        let (mut moved, mut left) = (0, 0);
        for (i, (v, column)) in row.iter_mut().zip(&mut columns).enumerate() {
            let value = u16::from_le_bytes(*v);
            if steady && i > 0 && c.bit(&mut same, u32::from(value != left), 250) == 0 {
                *v = left.to_le_bytes();
                continue;
            }
            let expected = (*column + moved) >> 8;
            let size = i64::from((value & 0x7fff) >> unused);
            let size = expected + c.number(&mut numbers, off as usize / 256, size - expected);
            let bit = c.bit(&mut sign, u32::from(value >> 15), 250);
            left = ((size << unused) as u16 & 0x7fff) | (bit as u16) << 15;
            *v = left.to_le_bytes();
            let error = size * 256 - *column;
            moved += (error - moved) / (i as i64 + 2);
            *column += error / (r as i64 + 1).min(24);
            off += (class_of(size - expected) as i64 * 256 - off) / 8;
        }
    }
}

/// Whether most scales are the same as the one before them in their row.
fn is_steady(halves: &[u8], per_row: usize) -> bool {
    let rows = halves.as_chunks::<2>().0.chunks(per_row);
    let same = rows
        .map(|r| r.windows(2).filter(|w| w[0] == w[1]).count())
        .sum::<usize>();
    same * 4 > halves.len() / 2
}

/// Whole numbers of 8 bits: how large the ones to the left and above are tells how large to expect one.
fn eights<const READ: bool>(c: &mut Coder<READ>, bytes: &mut [u8], cols: usize) {
    let mut numbers = Numbers::new();
    let mut above = vec![4usize; cols];
    for row in bytes.chunks_mut(cols) {
        let mut left = 4;
        for (b, above) in row.iter_mut().zip(&mut above) {
            let value = c.number(&mut numbers, (left + *above).min(15), i64::from(*b as i8));
            *b = value as i8 as u8;
            left = class_of(value);
            *above = left;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// 4-bit matrices
// ---------------------------------------------------------------------------------------------------------------------------

/// Steps of the expected code: quarters from -8 to 8.
const PLACES: usize = 65;
/// Classes of the expected distance from it, eight in every octave, from 0.125 to 4.
const SIZES: usize = 41;
const SMALLEST: u32 = 0.125f32.to_bits() >> 20;
/// How many codes a normal distribution counts for before the first one comes.
const TRUST: f64 = 400.;
/// Codes between two looks at how large those of this unit are.
const FEW: usize = 16;
/// What one code counts, so that a distribution can also hold less than one of them.
const UNIT: u32 = 16;

#[derive(Clone, Copy)]
struct Table {
    ends: [u16; 17],
    /// Codes until `ends` is worked out again.
    left: u16,
    seen: [u32; 16],
}

impl Table {
    fn spread(&mut self) {
        let mut total: u32 = self.seen.iter().sum();
        if total > 1 << 30 {
            // Far more codes than any matrix has. Without this the counts would run over.
            self.seen = self.seen.map(|n| n / 2);
            total = self.seen.iter().sum();
        }
        let part = f64::from(ONE - 16) / f64::from(total);
        let mut shares = self.seen.map(|n| (f64::from(n) * part) as u32 + 1);
        let most = (0..16).max_by_key(|&i| shares[i]).unwrap_or(0);
        shares[most] += ONE - shares.iter().sum::<u32>();
        let mut end = 0;
        for (e, share) in self.ends[1..].iter_mut().zip(shares) {
            end += share;
            *e = end as u16;
        }
        self.left = (total / (16 * UNIT)).clamp(16, 1024) as u16;
    }

    #[inline]
    fn count(&mut self, value: usize) {
        self.seen[value] += UNIT;
        self.left -= 1;
        if self.left == 0 {
            self.spread();
        }
    }
}

/// e^-x for x >= 0, the same on every machine.
fn decay(x: f64) -> f64 {
    if x > 700. {
        return 0.;
    }
    let small = x / 1024.;
    let mut y = 1. - small * (1. - small / 2. * (1. - small / 3. * (1. - small / 4.)));
    (0..10).for_each(|_| y *= y);
    y
}

/// The tables every matrix starts with.
fn normal() -> &'static [Table] {
    static TABLES: OnceLock<Vec<Table>> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut all = Vec::with_capacity(PLACES * SIZES);
        for place in 0..PLACES {
            for size in 0..SIZES {
                let middle = place as f64 / 4. - 8.;
                // The mean distance of a normal distribution is 0.798 of its standard deviation.
                let wide = f64::from(f32::from_bits((size as u32 + SMALLEST) << 20 | 1 << 19)) * 1.2533;
                let at = |x: f64| decay((x - middle) * (x - middle) / (2. * wide * wide));
                let mut seen = [0f64; 16];
                for step in -24 * 8..24 * 8 {
                    let x = f64::from(step) / 8. + 1. / 16.;
                    let code = (x + 0.5).floor().clamp(-8., 7.);
                    seen[(code + 8.) as usize] += at(x);
                }
                let total: f64 = seen.iter().sum::<f64>() + 1e-300;
                let mut table = Table {
                    ends: [0; 17],
                    left: 0,
                    seen: seen.map(|n| (n / total * TRUST * f64::from(UNIT)) as u32 + 1),
                };
                table.spread();
                all.push(table);
            }
        }
        all
    })
}

/// A vector for each of `count` units from `from` on in another matrix, or in this one, for the units from `to` on here.
#[derive(Clone, Copy, Debug)]
struct Likeness {
    /// How many matrices back. 0 is this one.
    back: usize,
    /// The vectors are columns there.
    across: bool,
    from: usize,
    to: usize,
    count: usize,
}

/// A finished 4-bit matrix. A unit is a row, or a column if it is `turned`.
struct Codes {
    rows: usize,
    cols: usize,
    group: usize,
    turned: bool,
    codes: Vec<i8>,
    scales: Vec<f32>,
}

impl Codes {
    fn new([rows, cols, group]: [usize; 3], turned: bool, halves: &[u8]) -> Codes {
        let bits: Vec<u16> = halves
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u16::from_le_bytes(b))
            .collect();
        let mut scales = vec![0.; bits.len()];
        kernels::f16_to_f32(&bits, &mut scales);
        let codes = vec![0; rows * cols];
        Codes {
            rows,
            cols,
            group,
            turned,
            codes,
            scales,
        }
    }

    /// From two codes a byte.
    fn fill(&mut self, packed: &[u8]) {
        let both = packed.iter().flat_map(|&b| [(b << 4) as i8 >> 4, b as i8 >> 4]);
        self.codes.iter_mut().zip(both).for_each(|(c, b)| *c = b);
    }

    fn units(&self, turned: bool) -> (usize, usize) {
        if turned {
            (self.cols, self.rows)
        } else {
            (self.rows, self.cols)
        }
    }

    /// Steps and, if they are known, codes of one row, or of one column.
    fn unit(&self, turned: bool, u: usize, steps: &mut [f32], codes: &mut [i8]) {
        let per_row = self.cols.div_ceil(self.group);
        if turned {
            let scales = self.scales[u / self.group..].iter().step_by(per_row);
            steps.iter_mut().zip(scales).for_each(|(s, scale)| *s = *scale);
            let column = self.codes[u..].iter().step_by(self.cols);
            codes.iter_mut().zip(column).for_each(|(c, code)| *c = *code);
        } else {
            let scales = &self.scales[u * per_row..][..per_row];
            steps
                .chunks_mut(self.group)
                .zip(scales)
                .for_each(|(s, scale)| s.fill(*scale));
            codes.copy_from_slice(&self.codes[u * self.cols..][..self.cols]);
        }
    }

    fn put(&mut self, u: usize, codes: &[i8]) {
        if self.turned {
            let column = self.codes[u..].iter_mut().step_by(self.cols);
            column.zip(codes).for_each(|(c, code)| *c = *code);
        } else {
            self.codes[u * self.cols..][..self.cols].copy_from_slice(codes);
        }
    }
}

/// The codes of `m`, whose scales are known. `others(back)` gives an earlier matrix.
fn codes<'a, const READ: bool>(
    c: &mut Coder<READ>,
    m: &mut Codes,
    like: &[Likeness],
    others: &impl Fn(usize) -> &'a Codes,
) {
    let (units, width) = m.units(m.turned);
    let mut tables = normal().to_vec();
    let mut factors: Vec<Numbers> = like.iter().map(|_| Numbers::new()).collect();
    let mut usual = vec![2.5f32; width]; // mean distance from the expected value in a column, in the unit's mean step
    let (mut steps, mut row) = (vec![0f32; width], vec![0i8; width]);
    let (mut places, mut far, mut near) = (vec![0u8; width], vec![0f32; width], vec![0f32; width]);
    let mut expected = vec![0f32; width];
    let mut vectors = vec![vec![0f32; width]; like.len()];
    let (mut other_steps, mut other_codes) = (vec![0f32; width], vec![0i8; width]);
    for u in 0..units {
        m.unit(m.turned, u, &mut steps, &mut row);
        // A scale of nothing, or of something that is no number, is of no use here.
        steps
            .iter_mut()
            .filter(|s| !(s.abs() > 1e-15 && s.abs() < 1e15))
            .for_each(|s| *s = 1.);
        let mean = (steps.iter().map(|s| s * s).sum::<f32>() / width as f32).sqrt();
        let now: Vec<usize> = (0..like.len())
            .filter(|&k| (like[k].to..like[k].to + like[k].count).contains(&u))
            .collect();
        for &k in &now {
            let from = like[k].from + u - like[k].to;
            let other = if like[k].back == 0 { &*m } else { others(like[k].back) };
            other.unit(like[k].across, from, &mut other_steps, &mut other_codes);
            let v = &mut vectors[k];
            v.iter_mut()
                .zip(&other_steps)
                .zip(&other_codes)
                .for_each(|((v, s), &q)| *v = f32::from(q) * s);
            // Of one size with what is coming: codes are about 2.9 in the mean square.
            let long = v.iter().map(|v| v * v).sum::<f32>().sqrt();
            let to_size = if long > 1e-30 && long < 1e30 {
                2.9 * mean * (width as f32).sqrt() / long
            } else {
                0.
            };
            v.iter_mut().for_each(|v| *v *= to_size);
        }
        let shares = if READ {
            vec![0; now.len()]
        } else {
            shares(&now, &vectors, &row, &steps)
        };
        expected.fill(0.);
        for (&k, share) in now.iter().zip(shares) {
            let share = c.number(&mut factors[k], 0, share) as f32 / 64.;
            expected.iter_mut().zip(&vectors[k]).for_each(|(e, v)| *e += share * v);
        }
        for i in 0..width {
            let place = expected[i] / steps[i];
            expected[i] = place;
            places[i] = ((place.clamp(-8., 8.) + 8.) * 4. + 0.5) as u8;
            let step = steps[i].abs() / mean;
            near[i] = usual[i] / step;
            far[i] = step;
        }
        // How this unit compares with what its columns are used to, looked at again after every few codes.
        let (mut sum, mut count) = (8f32, 8f32);
        for at in (0..width).step_by(FEW) {
            let to = (at + FEW).min(width);
            let (ratio, mut chosen, mut offs) = (sum / count, [0u16; FEW], [0f32; FEW]);
            for ((t, n), &p) in chosen.iter_mut().zip(&near[at..to]).zip(&places[at..to]) {
                let size = ((n * ratio).to_bits() >> 20).clamp(SMALLEST, SMALLEST + SIZES as u32 - 1) - SMALLEST;
                *t = u16::from(p) * SIZES as u16 + size as u16;
            }
            for (&t, code) in chosen.iter().zip(&mut row[at..to]) {
                let table = &mut tables[usize::from(t)];
                let value = c.value(&table.ends, (*code + 8) as usize);
                table.count(value);
                *code = value as i8 - 8;
            }
            for (i, off) in (at..to).zip(&mut offs) {
                let distance = (f32::from(row[i]) - expected[i]).abs();
                *off = distance / near[i];
                far[i] *= distance;
            }
            sum = (sum + offs.iter().sum::<f32>()) * 0.97;
            count = (count + (to - at) as f32) * 0.97;
        }
        let rate = (1. / (u as f32 + 5.)).max(0.01);
        usual
            .iter_mut()
            .zip(&far)
            .for_each(|(n, f)| *n = (*n + (f - *n) * rate).max(1e-3));
        if READ {
            m.put(u, &row);
        }
    }
}

/// How much of each vector is in this unit: least squares, in 64ths.
fn shares(now: &[usize], vectors: &[Vec<f32>], row: &[i8], steps: &[f32]) -> Vec<i64> {
    let n = now.len();
    let weights: Vec<f32> = row.iter().zip(steps).map(|(&q, s)| f32::from(q) * s).collect();
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| f64::from(a * b)).sum::<f64>();
    let mut g = vec![vec![0f64; n + 1]; n];
    for i in 0..n {
        for j in 0..n {
            g[i][j] = dot(&vectors[now[i]], &vectors[now[j]]);
        }
        g[i][i] = g[i][i] * 1.001 + 1e-30;
        g[i][n] = dot(&vectors[now[i]], &weights);
    }
    for i in 0..n {
        let top = g[i].clone();
        for (k, line) in g.iter_mut().enumerate() {
            let by = if k == i { 1. - 1. / top[i] } else { line[i] / top[i] };
            line.iter_mut().zip(&top).for_each(|(l, t)| *l -= by * t);
        }
    }
    g.iter()
        .map(|line| (line[n] * 64.).round().clamp(-500., 500.) as i64)
        .collect()
}

/// Which earlier vectors look like those of `m`: tried on some units, for halves and thirds of the matrix and for all of it.
fn find(m: &Codes, before: &[Arc<Codes>]) -> Vec<Likeness> {
    let (units, width) = m.units(m.turned);
    let vector = |m: &Codes, across: bool, u: usize| {
        let (mut steps, mut codes) = (vec![0f32; width], vec![0i8; width]);
        m.unit(across, u, &mut steps, &mut codes);
        steps
            .iter()
            .zip(codes)
            .map(|(s, q)| s * f32::from(q))
            .collect::<Vec<f32>>()
    };
    let mut found: Vec<(f64, Likeness)> = Vec::new();
    let mut test = |back: usize, across: bool, from: usize, to: usize, count: usize| {
        let other = if back == 0 { m } else { &*before[before.len() - back] };
        let tried = count.min(48);
        let alike = |i: usize| {
            let a = vector(m, m.turned, to + i * count / tried);
            let b = vector(other, across, from + i * count / tried);
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| f64::from(a * b)).sum::<f64>();
            dot(&a, &b).powi(2) / (dot(&a, &a) * dot(&b, &b)).max(1e-60)
        };
        let mean = (0..tried).map(alike).sum::<f64>() / tried as f64 - 1. / width as f64;
        // A factor costs about 6 bits a unit.
        if mean * width as f64 > 12. {
            let like = Likeness {
                back,
                across,
                from,
                to,
                count,
            };
            found.push((mean * count as f64, like));
        }
    };
    for back in 1..=before.len().min(KEPT) {
        for across in [false, true] {
            let (there, other_width) = before[before.len() - back].units(across);
            for k in 0..(there / units).min(4) {
                if other_width == width {
                    test(back, across, k * units, 0, units);
                }
            }
        }
    }
    for part in [units / 2, units / 3, width, units * 8 / 17] {
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            if part > 7 && (b + 1) * part <= units {
                test(0, m.turned, a * part, b * part, part);
            }
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut best: Vec<Likeness> = Vec::new();
    for (_, l) in found {
        let same = |b: &Likeness| (b.back, b.across, b.from, b.to) == (l.back, l.across, l.from, l.to);
        if best.len() < 4 && !best.iter().any(same) {
            best.push(l);
        }
    }
    best
}

/// A 4-bit matrix with scales in f16, both in the plain file's form.
fn nibbles<const READ: bool>(
    c: &mut Coder<READ>,
    shape: [usize; 3],
    (turned, like): (bool, &[Likeness]),
    (packed, halves): (&mut [u8], &mut [u8]),
    before: &[Arc<Codes>],
) -> Codes {
    let per_row = shape[1].div_ceil(shape[2]);
    let steady = !READ && is_steady(halves, per_row);
    scales(c, halves, per_row, steady);
    let mut m = Codes::new(shape, turned, halves);
    if !READ {
        m.fill(packed);
    }
    codes(c, &mut m, like, &|back| &before[before.len() - back]);
    for (b, two) in packed.iter_mut().zip(m.codes.as_chunks::<2>().0) {
        *b = two[0] as u8 & 15 | (two[1] as u8) << 4;
    }
    m
}

// ---------------------------------------------------------------------------------------------------------------------------
// The file
// ---------------------------------------------------------------------------------------------------------------------------

/// What a part holds.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Text,
    Floats,
    Growing,
    /// Codes, then scales.
    Fours,
    /// Codes in 8 bits. Their scales are floats.
    Eights,
}

const KINDS: [Kind; 5] = [Kind::Text, Kind::Floats, Kind::Growing, Kind::Fours, Kind::Eights];

struct Part {
    kind: Kind,
    /// Where its pieces are in the plain file.
    pieces: Vec<Range<usize>>,
    /// Where it is in this file.
    place: Range<usize>,
    checksum: u32,
}

impl Part {
    /// Where the pieces are once it is unpacked, and its size.
    fn inside(&self) -> (Vec<usize>, usize) {
        let mut size = 0;
        let starts = self.pieces.iter().map(|p| {
            let start = size;
            size += p.len().next_multiple_of(ALIGN);
            start
        });
        (starts.collect(), size)
    }
}

/// A finished matrix and its number among the 4-bit ones.
type Kept = (usize, Arc<Codes>);

/// How much larger the plain file can be: honest ones are 1.1 to 3 times as large, and a small header can shrink to nothing.
const MOST: usize = 64;
const SPARE: usize = 1 << 20;
/// Parts of a file at most; the largest model has 448. A ceiling for the work that a made-up file can ask for.
const PARTS: usize = 1 << 16;

fn wrong(i: usize) -> String {
    format!("the file is damaged: part {i} describes itself wrongly")
}

/// What stands in front of a 4-bit matrix: rows, columns and group, whether columns are its units, and what they look like.
fn describe(c: &mut Coder<true>) -> ([usize; 3], bool, Vec<Likeness>) {
    let shape = [0; 3].map(|_| c.plain(0));
    let turned = c.bit_with(ONE / 2, 0) == 1;
    let like = (0..c.plain(0).min(8)).map(|_| Likeness {
        back: c.plain(0),
        across: c.plain(0) == 1,
        from: c.plain(0),
        to: c.plain(0),
        count: c.plain(0),
    });
    let like = like.collect();
    (shape, turned, like)
}

/// An open small file.
pub struct Shrunk {
    data: Bytes,
    /// Length of the plain file.
    length: usize,
    parts: Vec<Part>,
    /// Which parts are 4-bit matrices.
    fours: Vec<usize>,
    unpacked: RefCell<Vec<(usize, Bytes)>>,
    matrices: RefCell<Vec<Kept>>,
}

impl Shrunk {
    pub fn is_one(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC)
    }

    pub fn open(data: Bytes) -> Result<Shrunk> {
        let bytes = data.as_slice();
        let short = "the file is cut short";
        let front = bytes.get(..FRONT).ok_or(short)?;
        let length = usize::try_from(u64::from_le_bytes(*front[8..].first_chunk().ok_or(short)?))?;
        let word = |at: usize| front[at..].first_chunk().map_or(0, |b| u32::from_le_bytes(*b));
        let (size, sum) = (word(16) as usize, word(20));
        let directory = bytes.get(FRONT..FRONT.saturating_add(size)).ok_or(short)?;
        if checksum(&[&front[..20], directory]) != sum {
            return Err("the file is damaged: its directory does not match its checksum".into());
        }
        // The directory is whole, so it says what the writer said. Its numbers are checked all the same.
        let bad = "the file is damaged: an impossible directory";
        // So that a few bytes cannot ask for all the memory there is.
        if length > bytes.len().saturating_mul(MOST).saturating_add(SPARE) {
            return Err(bad.into());
        }
        let mut numbers = Directory(directory);
        let (mut parts, mut at, mut all) = (Vec::new(), FRONT + size, 0);
        let count = numbers.next().filter(|&n| n <= PARTS).ok_or(bad)?;
        for _ in 0..count {
            let kind = *KINDS.get(numbers.next().ok_or(bad)?).ok_or(bad)?;
            let (mut pieces, mut end) = (Vec::new(), 0usize);
            for _ in 0..numbers.next().ok_or(bad)? {
                let start = end.checked_add(numbers.next().ok_or(bad)?).ok_or(bad)?;
                end = start
                    .checked_add(numbers.next().ok_or(bad)?)
                    .filter(|&e| e <= length)
                    .ok_or(bad)?;
                pieces.push(start..end);
                all += end - start;
                if all > length {
                    return Err(bad.into());
                }
            }
            let end = at.checked_add(numbers.next().ok_or(bad)?).ok_or(bad)?;
            let checksum = numbers.word().ok_or(bad)?;
            parts.push(Part {
                kind,
                pieces,
                place: at..end,
                checksum,
            });
            at = end;
        }
        if at != bytes.len()
            || parts
                .first()
                .is_none_or(|p| p.pieces.first().is_none_or(|p| p.start != 0))
        {
            return Err(if at > bytes.len() { short } else { bad }.into());
        }
        let fours = (0..parts.len()).filter(|&i| parts[i].kind == Kind::Fours).collect();
        Ok(Shrunk {
            data,
            length,
            parts,
            fours,
            unpacked: RefCell::default(),
            matrices: RefCell::default(),
        })
    }

    /// The front of the plain file with its header.
    pub fn head(&self) -> Result<Bytes> {
        self.unpack(0)
    }

    /// A part of the plain file: a tensor, or something inside one.
    pub fn part(&self, range: Range<usize>) -> Result<Option<Bytes>> {
        for (i, part) in self.parts.iter().enumerate() {
            let holds = |p: &Range<usize>| p.start <= range.start && range.end <= p.end;
            if let Some(k) = part.pieces.iter().position(holds) {
                let start = part.inside().0[k] + range.start - part.pieces[k].start;
                return Ok(self.unpack(i)?.part(start..start + range.len()));
            }
        }
        Ok(None)
    }

    fn unpack(&self, i: usize) -> Result<Bytes> {
        if let Some((_, bytes)) = self.unpacked.borrow().iter().find(|(n, _)| *n == i) {
            return Ok(bytes.clone());
        }
        let out = match self.fours.binary_search(&i) {
            Ok(at) => self.fours(at)?,
            Err(_) => self.others(i)?,
        };
        // The codes and the scales of a matrix are asked for one after the other, the small tensors all the time.
        let mut unpacked = self.unpacked.borrow_mut();
        let large = |n: usize| matches!(self.parts[n].kind, Kind::Fours | Kind::Eights);
        unpacked.retain(|(n, _)| !large(*n) || !large(i));
        unpacked.push((i, out.clone()));
        Ok(out)
    }

    /// The bytes of part `i` in this file, if they are whole.
    fn whole(&self, i: usize) -> Result<Bytes> {
        let part = &self.parts[i];
        let bytes = self.data.part(part.place.clone()).ok_or("the file is cut short")?;
        if checksum(&[bytes.as_slice()]) != part.checksum {
            return Err(format!("the file is damaged: part {i} does not match its checksum").into());
        }
        Ok(bytes)
    }

    fn others(&self, i: usize) -> Result<Bytes> {
        let (part, bytes) = (&self.parts[i], self.whole(i)?);
        let (starts, size) = part.inside();
        let mut out = vec![0; size];
        let mut c = Coder::<true>::new(bytes.as_slice());
        for (start, piece) in starts.iter().zip(&part.pieces) {
            let to = &mut out[*start..start + piece.len()];
            match part.kind {
                Kind::Text => text(&mut c, to),
                Kind::Floats => floats(&mut c, to),
                Kind::Growing => growing(&mut c, to),
                Kind::Eights => {
                    let cols = c.plain(0);
                    if cols == 0 || cols > to.len() || !to.len().is_multiple_of(cols) {
                        return Err(wrong(i).into());
                    }
                    eights(&mut c, to, cols);
                }
                Kind::Fours => return Err(wrong(i).into()),
            }
        }
        Ok(Bytes::from_slice(&out))
    }

    /// 4-bit matrix number `at`. Those that it refers to come first, and before them those that they refer to. A made-up file can have
    /// a chain through all of its matrices, so this goes forward in a loop and never calls itself.
    fn fours(&self, at: usize) -> Result<Bytes> {
        // One look at what is there, for both loops: unpacking pushes matrices out of the store that the first loop has counted on.
        let held = self.matrices.borrow().clone();
        let kept = |n: usize| held.iter().find(|(k, _)| *k == n).map(|(_, m)| m.clone());
        let (mut first, mut n) = (at, at);
        loop {
            if n == at || kept(n).is_none() {
                first = first.min(n.checked_sub(self.reach(n)?).ok_or_else(|| wrong(self.fours[n]))?);
            }
            if n == first {
                break;
            }
            n -= 1;
        }
        let mut before: Vec<Arc<Codes>> = Vec::new();
        for n in first..at {
            let m = match kept(n) {
                Some(m) => m,
                None => self.matrix(n, &before)?.1,
            };
            if before.len() == KEPT {
                before.remove(0);
            }
            before.push(m);
        }
        Ok(self.matrix(at, &before)?.0)
    }

    /// How many matrices back number `n` refers at most.
    fn reach(&self, n: usize) -> Result<usize> {
        let place = &self.parts[self.fours[n]].place;
        // The description stands in front and is never longer than this.
        let start = self.data.part(place.start..place.end.min(place.start + 600));
        let start = start.ok_or("the file is cut short")?;
        let (_, _, like) = describe(&mut Coder::<true>::new(start.as_slice()));
        let most = like.iter().map(|l| l.back).max().unwrap_or(0);
        if most > KEPT {
            Err(wrong(self.fours[n]).into())
        } else {
            Ok(most)
        }
    }

    /// Unpacks number `n` with the ones before it, and keeps it for those that come.
    fn matrix(&self, n: usize, before: &[Arc<Codes>]) -> Result<(Bytes, Arc<Codes>)> {
        let i = self.fours[n];
        let (part, bytes) = (&self.parts[i], self.whole(i)?);
        let [codes, scales] = &part.pieces[..] else {
            return Err(wrong(i).into());
        };
        let mut c = Coder::<true>::new(bytes.as_slice());
        let (shape, turned, like) = describe(&mut c);
        let [rows, cols, group] = shape;
        let fits = group > 0 && rows > 0 && cols > 0 && rows.checked_mul(cols) == codes.len().checked_mul(2);
        if !fits || rows.checked_mul(2 * cols.div_ceil(group)) != Some(scales.len()) {
            return Err(wrong(i).into());
        }
        let (units, width) = if turned { (cols, rows) } else { (rows, cols) };
        for l in &like {
            let (there, other_width) = match l.back {
                0 if l.across != turned => (0, 0),
                0 => (l.to, width),
                back => match before.len().checked_sub(back) {
                    Some(k) => before[k].units(l.across),
                    None => (0, 0),
                },
            };
            let within = |start: usize, all: usize| start.checked_add(l.count).is_some_and(|e| e <= all);
            if other_width != width || !within(l.from, there) || !within(l.to, units) {
                return Err(wrong(i).into());
            }
        }
        let (starts, size) = part.inside();
        let mut out = vec![0; size];
        let (packed, halves) = out.split_at_mut(starts[1]);
        let places = (&mut packed[..codes.len()], &mut halves[..scales.len()]);
        let m = Arc::new(nibbles(&mut c, shape, (turned, &like), places, before));
        let mut kept = self.matrices.borrow_mut();
        if kept.len() == KEPT {
            kept.remove(0);
        }
        kept.push((n, m.clone()));
        Ok((Bytes::from_slice(&out), m))
    }

    /// Writes the plain file.
    pub fn restore(&self, to: &mut (impl std::io::Write + std::io::Seek)) -> Result<()> {
        for (i, part) in self.parts.iter().enumerate() {
            let bytes = self.unpack(i)?;
            for (start, piece) in part.inside().0.into_iter().zip(&part.pieces) {
                to.seek(std::io::SeekFrom::Start(piece.start as u64))?;
                to.write_all(&bytes.as_slice()[start..start + piece.len()])?;
            }
        }
        // A gap at the very end would be missing.
        if self.length > 0 && to.seek(std::io::SeekFrom::End(0))? < self.length as u64 {
            to.seek(std::io::SeekFrom::Start(self.length as u64 - 1))?;
            to.write_all(&[0])?;
        }
        Ok(())
    }
}

/// Numbers of the directory: seven bits a byte, the lowest first.
struct Directory<'a>(&'a [u8]);

impl Directory<'_> {
    fn next(&mut self) -> Option<usize> {
        let mut n = 0u64;
        for i in 0..9 {
            let (&byte, rest) = self.0.split_first()?;
            self.0 = rest;
            n |= u64::from(byte & 127) << (7 * i);
            if byte < 128 {
                return usize::try_from(n).ok();
            }
        }
        None
    }

    fn word(&mut self) -> Option<u32> {
        let (word, rest) = self.0.split_first_chunk()?;
        self.0 = rest;
        Some(u32::from_le_bytes(*word))
    }

    fn put(to: &mut Vec<u8>, mut n: usize) {
        while n > 127 {
            to.push(n as u8 | 128);
            n >>= 7;
        }
        to.push(n as u8);
    }
}

/// A part to be written: its name for `say`, what it holds, where that is in the plain file, and rows, columns and group of a matrix.
type Planned = (String, Kind, Vec<Range<usize>>, [usize; 3]);

/// Makes the small file from a plain portable one, given as a whole. `say` hears what every part takes: name, bytes before and after.
pub fn shrink(plain: &[u8], mut say: impl FnMut(&str, usize, usize)) -> Result<Vec<u8>> {
    let cut = "the file is cut short";
    let length = plain.get(8..16).and_then(|b| b.first_chunk()).ok_or(cut)?;
    let end = usize::try_from(u64::from_le_bytes(*length))?.saturating_add(16);
    let index: Value = serde_json::from_slice(plain.get(16..end).ok_or(cut)?)?;
    if index["layout"] != "portable" {
        return Err("only a portable file can be made smaller; this one is packed for a kind of CPU".into());
    }
    let place = |entry: &Value| -> Result<Range<usize>> {
        let number = |key: &str| entry[key].as_u64().map(|n| n as usize);
        let (start, length) = number("offset")
            .zip(number("length"))
            .ok_or("a tensor without a place")?;
        let range = start..start.checked_add(length).ok_or(cut)?;
        plain.get(range.clone()).ok_or(cut)?;
        Ok(range)
    };
    let mut tensors = Vec::new();
    for (name, entry) in index["tensors"].as_object().ok_or("no tensors in the header")? {
        tensors.push((place(entry)?, name, entry));
    }
    tensors.sort_by_key(|t| t.0.start);
    // The small tensors first, all of a kind together, then the matrices one by one.
    let first = tensors.first().map_or(plain.len(), |t| t.0.start);
    let header = std::iter::once(0..first).collect();
    let mut parts: Vec<Planned> = vec![("header".into(), Kind::Text, header, [0; 3])];
    let mut small = [Kind::Text, Kind::Growing, Kind::Floats].map(|kind| (kind, Vec::new()));
    let mut large = Vec::new();
    for (range, name, entry) in tensors {
        let number = |key: &str| entry[key].as_u64().unwrap_or(0) as usize;
        let shape = ["rows", "cols", "group"].map(number);
        let [rows, cols, group] = shape;
        let scales = entry["scales"]
            .is_object()
            .then(|| place(&entry["scales"]))
            .transpose()?;
        let kind = entry["type"].as_str().unwrap_or("");
        let whole = |s: &Range<usize>| {
            group > 0 && 2 * range.len() == rows * cols && s.len() == 2 * rows * cols.div_ceil(group)
        };
        match scales {
            Some(s) if kind == "Q4" && entry["scales"]["type"] == "f16" && whole(&s) => {
                large.push((name.clone(), Kind::Fours, vec![range, s], shape));
            }
            scales => {
                small[2].1.extend(scales);
                match kind {
                    "Q8" => large.push((name.clone(), Kind::Eights, vec![range], shape)),
                    "f32" | "F32" => small[2].1.push(range),
                    "u32" => small[1].1.push(range),
                    _ => small[0].1.push(range),
                }
            }
        }
    }
    for (kind, mut pieces) in small {
        pieces.sort_by_key(|p| p.start);
        if !pieces.is_empty() {
            parts.push((format!("{kind:?}"), kind, pieces, [0; 3]));
        }
    }
    parts.extend(large);

    let mut directory = Vec::new();
    Directory::put(&mut directory, parts.len());
    let (mut body, mut before) = (Vec::new(), Vec::<Arc<Codes>>::new());
    for (name, kind, pieces, shape) in &parts {
        let mut copies: Vec<Vec<u8>> = pieces.iter().map(|p| plain[p.clone()].to_vec()).collect();
        let bytes = if *kind == Kind::Fours {
            let [packed, halves] = &mut copies[..] else {
                return Err(cut.into());
            };
            let (bytes, m) = smallest(*shape, packed, halves, &before);
            if before.len() == KEPT {
                before.remove(0);
            }
            before.push(m);
            bytes
        } else {
            let mut c = Coder::<false>::new(&[]);
            for bytes in &mut copies {
                match kind {
                    Kind::Text => text(&mut c, bytes),
                    Kind::Floats => floats(&mut c, bytes),
                    Kind::Growing => growing(&mut c, bytes),
                    _ => {
                        let cols = c.plain(shape[1].max(1));
                        eights(&mut c, bytes, cols);
                    }
                }
            }
            c.finish()
        };
        let kind = KINDS.iter().position(|k| k == kind).unwrap_or(0);
        Directory::put(&mut directory, kind);
        Directory::put(&mut directory, pieces.len());
        let mut end = 0;
        for p in pieces {
            // Pieces are in the order of the file, except that a matrix may have its scales in front of it.
            Directory::put(
                &mut directory,
                p.start.checked_sub(end).ok_or("scales in front of their codes")?,
            );
            Directory::put(&mut directory, p.len());
            end = p.end;
        }
        Directory::put(&mut directory, bytes.len());
        directory.extend(checksum(&[&bytes]).to_le_bytes());
        say(name, pieces.iter().map(|p| p.len()).sum(), bytes.len());
        body.extend(bytes);
    }
    let mut out = MAGIC.to_vec();
    out.extend((plain.len() as u64).to_le_bytes());
    out.extend(u32::try_from(directory.len())?.to_le_bytes());
    let sum = checksum(&[&out, &directory]);
    out.extend(sum.to_le_bytes());
    out.extend(directory);
    out.extend(body);
    Ok(out)
}

/// Tries rows and columns as units, each with everything that looks like them, and keeps the shorter one.
fn smallest(shape: [usize; 3], packed: &[u8], halves: &[u8], before: &[Arc<Codes>]) -> (Vec<u8>, Arc<Codes>) {
    let write = |turned: bool| {
        let (mut packed, mut halves) = (packed.to_vec(), halves.to_vec());
        let mut plain = Codes::new(shape, turned, &halves);
        plain.fill(&packed);
        let like = find(&plain, before);
        let mut c = Coder::<false>::new(&[]);
        shape.iter().for_each(|&n| {
            c.plain(n);
        });
        c.bit_with(ONE / 2, u32::from(turned));
        c.plain(like.len());
        for l in &like {
            [l.back, usize::from(l.across), l.from, l.to, l.count]
                .iter()
                .for_each(|&n| {
                    c.plain(n);
                });
        }
        let m = nibbles(&mut c, shape, (turned, &like), (&mut packed, &mut halves), before);
        (c.finish(), Arc::new(m))
    };
    let (rows, columns) = std::thread::scope(|s| {
        let columns = s.spawn(|| write(true));
        (write(false), columns.join().expect("a thread that writes"))
    });
    if columns.0.len() < rows.0.len() { columns } else { rows }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            self.0 >> 33
        }

        /// About normal, from -8 to 7.
        fn code(&mut self) -> i8 {
            let sum: u64 = (0..6).map(|_| self.next() % 7).sum();
            ((sum as i64 - 18) / 2).clamp(-8, 7) as i8
        }
    }

    /// Units 24, stream 160 wide: a matrix that reads the stream, one that writes into it with nearly the same vectors, and one of
    /// everything else.
    fn plain() -> Vec<u8> {
        let mut random = Random(7);
        let (units, width) = (24, 160);
        let input: Vec<i8> = (0..2 * units * width).map(|_| random.code()).collect();
        let mut output = vec![0i8; units * width];
        for (i, code) in output.iter_mut().enumerate() {
            let same = input[i % units * width + i / units];
            *code = (same + (random.next() % 3) as i8 - 1).clamp(-8, 7);
        }
        let pack = |codes: &[i8]| -> Vec<u8> {
            let two = codes.as_chunks::<2>().0.iter();
            two.map(|c| c[0] as u8 & 15 | (c[1] as u8) << 4).collect()
        };
        let mut scales = |count: usize| -> Vec<u8> {
            let one = |i| (0x1c00 + (random.next() % 300) as u16) | (u16::from(i == 0) << 15);
            (0..count).map(one).flat_map(u16::to_le_bytes).collect()
        };
        // Groups of 128: the last one of a row of 160 has 32.
        let (input_scales, output_scales) = (scales(2 * units * 2), scales(width));
        let mut data = Vec::new();
        let mut put = |bytes: &[u8], mut entry: Value| {
            data.resize(usize::next_multiple_of(data.len(), 64), 0);
            entry["offset"] = (data.len() + 4096).into();
            entry["length"] = bytes.len().into();
            data.extend_from_slice(bytes);
            entry
        };
        let mut matrix = |kind: &str, [rows, cols]: [usize; 2], codes: &[u8], scales: &[u8], half: bool| {
            let mut entry = put(codes, json!({"type": kind, "rows": rows, "cols": cols, "group": 128}));
            entry["scales"] = put(scales, json!({"type": if half { "f16" } else { "f32" }}));
            entry
        };
        let a = matrix("Q4", [2 * units, width], &pack(&input), &input_scales, true);
        let b = matrix("Q4", [width, units], &pack(&output), &output_scales, true);
        let bytes: Vec<u8> = input.iter().map(|&c| (c * 9) as u8).collect();
        let c = matrix(
            "Q8",
            [2 * units, width],
            &bytes,
            &1f32.to_le_bytes().repeat(2 * units * 2),
            false,
        );
        let floats: Vec<u8> = (0..500).flat_map(|i| (i as f32 * 0.37 - 9.).to_le_bytes()).collect();
        let tensors = json!({
            "a": a, "b": b, "c": c,
            "bias": put(&floats, json!({"type": "f32"})),
            "vocab.text": put("one two three four one two three".as_bytes(), json!({"type": "bytes"})),
            "vocab.ends": put(&[1u32, 3, 4, 900, 7].map(u32::to_le_bytes).concat(), json!({"type": "u32"})),
        });
        let index = json!({"layout": "portable", "tensors": tensors}).to_string();
        let mut head = [
            &b"QUILL\0\0\x01"[..],
            &(index.len() as u64).to_le_bytes(),
            index.as_bytes(),
        ]
        .concat();
        head.resize(4096, 0);
        [head, data].concat()
    }

    fn small() -> Vec<u8> {
        shrink(&plain(), |_, _, _| ()).unwrap()
    }

    fn back(small: &[u8]) -> Result<Vec<u8>> {
        let mut plain = std::io::Cursor::new(Vec::new());
        Shrunk::open(Bytes::from_slice(small))?.restore(&mut plain)?;
        Ok(plain.into_inner())
    }

    #[test]
    fn every_byte_comes_back() {
        let (plain, mut sizes) = (plain(), HashMap::new());
        let small = shrink(&plain, |name, before, after| {
            sizes.insert(name.to_owned(), (before, after));
        });
        let small = small.unwrap();
        assert!(back(&small).unwrap() == plain);
        // The second matrix is the first one turned, but for noise of 1.6 bits. Alone it would need more than 3 bits.
        assert!(sizes["b"].1 * 100 < sizes["b"].0 * 75, "{sizes:?}");
        assert!(small.len() * 10 < plain.len() * 8, "{} of {}", small.len(), plain.len());
    }

    #[test]
    fn tensors_come_in_any_order() {
        let plain = plain();
        let index: Value = {
            let end = 16 + u64::from_le_bytes(*plain[8..].first_chunk().unwrap()) as usize;
            serde_json::from_slice(&plain[16..end]).unwrap()
        };
        let file = Shrunk::open(Bytes::from_slice(&small())).unwrap();
        for name in ["b", "vocab.ends", "c", "a", "bias", "b", "a", "vocab.text"] {
            for entry in [&index["tensors"][name], &index["tensors"][name]["scales"]] {
                let Some(start) = entry["offset"].as_u64().map(|n| n as usize) else {
                    continue;
                };
                let range = start..start + entry["length"].as_u64().unwrap() as usize;
                let part = file.part(range.clone()).unwrap().unwrap();
                assert!(part.as_slice() == &plain[range], "{name}");
                assert!((part.as_slice().as_ptr() as usize).is_multiple_of(ALIGN), "{name}");
            }
        }
        assert!(file.part(plain.len() - 1..plain.len() + 1).unwrap().is_none());
    }

    #[test]
    fn damage_is_noticed() {
        let small = small();
        for i in (0..small.len()).filter(|i| *i < 300 || i % 7 == 0) {
            let mut broken = small.clone();
            broken[i] ^= 1 << (i % 8);
            assert!(back(&broken).is_err(), "byte {i}");
        }
        for end in (0..small.len()).filter(|i| *i < 300 || i % 97 == 0) {
            assert!(back(&small[..end]).is_err(), "cut at {end}");
        }
        assert!(back(&[&small[..], &[0]].concat()).is_err());
    }

    /// Somebody who also repairs the checksums gets wrong numbers or an error, but never a crash.
    #[test]
    fn made_up_files_do_no_harm() {
        let small = small();
        let size = u32::from_le_bytes(*small[16..].first_chunk().unwrap()) as usize;
        let mut random = Random(3);
        for round in 0..3000 {
            let mut broken = small.clone();
            let at = if round % 3 == 0 {
                FRONT + random.next() as usize % size
            } else {
                FRONT + size + random.next() as usize % (small.len() - FRONT - size)
            };
            broken[at] = random.next() as u8;
            // Every part gets the checksum of what it now holds, where the directory can still be read.
            if let Some(places) = places(&broken[FRONT..FRONT + size]) {
                let mut start = FRONT + size;
                for (word, length) in places {
                    let Some(part) = broken.get(start..start.saturating_add(length)) else {
                        break;
                    };
                    let sum = checksum(&[part]).to_le_bytes();
                    broken[FRONT + word..FRONT + word + 4].copy_from_slice(&sum);
                    start += length;
                }
            }
            let sum = checksum(&[&broken[..20], &broken[FRONT..FRONT + size]]).to_le_bytes();
            broken[20..24].copy_from_slice(&sum);
            let _ = back(&broken);
        }
    }

    /// Where the checksums are in the directory, and how long the parts are.
    fn places(directory: &[u8]) -> Option<Vec<(usize, usize)>> {
        let mut numbers = Directory(directory);
        let mut found = Vec::new();
        for _ in 0..numbers.next()?.min(1000) {
            numbers.next()?;
            for _ in 0..2 * numbers.next()?.min(1000) {
                numbers.next()?;
            }
            let length = numbers.next()?;
            found.push((directory.len() - numbers.0.len(), length));
            numbers.word()?;
        }
        Some(found)
    }

    /// Kind, pieces as (gap, length), bytes.
    type MadeUp = (usize, Vec<(usize, usize)>, Vec<u8>);

    /// A file as somebody would make it who knows the format: all checksums are right.
    fn made_up(length: usize, parts: &[MadeUp]) -> Vec<u8> {
        let (mut directory, mut body) = (Vec::new(), Vec::new());
        Directory::put(&mut directory, parts.len());
        for (kind, pieces, bytes) in parts {
            Directory::put(&mut directory, *kind);
            Directory::put(&mut directory, pieces.len());
            for (gap, length) in pieces {
                Directory::put(&mut directory, *gap);
                Directory::put(&mut directory, *length);
            }
            Directory::put(&mut directory, bytes.len());
            directory.extend(checksum(&[bytes]).to_le_bytes());
            body.extend(bytes);
        }
        let mut out = MAGIC.to_vec();
        out.extend((length as u64).to_le_bytes());
        out.extend((directory.len() as u32).to_le_bytes());
        let sum = checksum(&[&out, &directory]);
        [out, sum.to_le_bytes().to_vec(), directory, body].concat()
    }

    /// The description of a 4-bit matrix, and then nothing.
    fn description(shape: [usize; 3], like: &[[usize; 5]]) -> Vec<u8> {
        let mut c = Coder::<false>::new(&[]);
        shape.iter().for_each(|&n| assert_eq!(c.plain(n), n));
        c.bit_with(ONE / 2, 0);
        c.plain(like.len());
        like.iter().flatten().for_each(|&n| assert_eq!(c.plain(n), n));
        c.finish()
    }

    #[test]
    fn a_width_of_terabytes_is_refused() {
        let mut c = Coder::<false>::new(&[]);
        c.plain((1 << 42) - 1);
        let file = made_up(1064, &[(0, vec![(0, 64)], vec![]), (4, vec![(0, 1000)], c.finish())]);
        assert!(back(&file).is_err());
    }

    #[test]
    fn sizes_out_of_proportion_are_refused() {
        let half = usize::MAX / 2;
        let many = |length: usize, pieces: Vec<(usize, usize)>| made_up(length, &[(0, pieces, vec![])]);
        for file in [
            many(half, vec![(0, half)]),
            many(half, vec![(0, half - 1), (0, 1)]),
            many(1 << 30, vec![(0, 1 << 30)]),
            many(64, vec![(0, 65)]),
        ] {
            assert!(Shrunk::open(Bytes::from_slice(&file)).is_err());
        }
        // Many parts that all claim the whole file.
        let part = (0, vec![(0, 1 << 20)], vec![]);
        assert!(Shrunk::open(Bytes::from_slice(&made_up(1 << 20, &vec![part; 1000]))).is_err());
    }

    /// Every matrix refers to the one before it, and the last one is asked for first, in a thread with a small stack.
    #[test]
    fn a_long_chain_does_not_fill_the_stack() {
        let count = 20_000;
        let mut parts = vec![(0, vec![(0, 64)], vec![])];
        for n in 0..count {
            let like: &[[usize; 5]] = if n == 0 { &[] } else { &[[1, 0, 0, 0, 1]] };
            parts.push((3, vec![(64 + 64 * n, 8), (0, 2)], description([1, 16, 16], like)));
        }
        let length = 64 + 64 * count;
        let file = made_up(length, &parts);
        let small_stack = std::thread::Builder::new().stack_size(256 << 10);
        let last = small_stack.spawn(move || {
            let file = Shrunk::open(Bytes::from_slice(&file)).unwrap();
            let start = length - 64;
            file.part(start..start + 8).unwrap().unwrap().len()
        });
        assert_eq!(last.unwrap().join().unwrap(), 8);
    }

    /// Matrices that others have pushed out in the meantime are unpacked again, together with what they refer to.
    #[test]
    fn any_order_gives_the_same_matrices() {
        let count = 16;
        let mut parts = vec![(0, vec![(0, 64)], vec![])];
        for n in 0..count {
            let like: &[[usize; 5]] = if n > 9 { &[[2, 0, 0, 0, 1]] } else { &[] };
            let mut bytes = description([1, 16, 16], like);
            // The end of a description is cut off where only zeros follow. They have to be back before anything else comes.
            bytes.resize(bytes.len() + 8, 0);
            bytes.extend((0..24).map(|i| (i * 37 + n * 101) as u8));
            parts.push((3, vec![(64 + 64 * n, 8), (0, 2)], bytes));
        }
        let file = made_up(64 + 64 * count, &parts);
        let open = || Shrunk::open(Bytes::from_slice(&file)).unwrap();
        let get = |file: &Shrunk, n: usize| {
            file.part(64 + 64 * n..72 + 64 * n)
                .unwrap()
                .unwrap()
                .as_slice()
                .to_vec()
        };
        let alone: Vec<Vec<u8>> = (0..count).map(|n| get(&open(), n)).collect();
        // Number 12 is kept but its own past is not, when 13 asks for 11.
        let file = open();
        for n in [12, 3, 4, 5, 13] {
            assert!(get(&file, n) == alone[n], "{n}");
        }
        let mut random = Random(11);
        for _ in 0..500 {
            let n = random.next() as usize % count;
            assert!(get(&file, n) == alone[n], "{n}");
        }
    }

    #[test]
    fn only_portable_files_are_made_smaller() {
        let mut packed = plain();
        let at = packed.windows(8).position(|w| w == b"portable").unwrap();
        packed[at..at + 8].copy_from_slice(b"avx2-xyz");
        assert!(shrink(&packed, |_, _, _| ()).is_err());
    }
}
