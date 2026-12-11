//! BCPack: lossless packing of BC1-BC7 block streams, as the console's
//! DirectStorage hardware unpacks them. Decode only; BC2 is left out (no
//! title data uses it).
//!
//! A packed stream has no header. It is 12 or 16 interleaved rANS *lanes*;
//! each lane is a run of fragments (header byte, length, payload) coded with
//! one of 128 static models, and a fixed schedule decides which lane takes
//! the next input byte. The lanes' symbols form one record per block: two
//! back references (to one of the last 256 blocks, or to a per-format
//! dictionary that stands in for blocks -1 to -255) and the residuals of the
//! endpoints and indices against them. The models, the index rank tables,
//! the BC7 control codes and the dictionaries are constants of the format,
//! kept in `bcpack-tables.bin` beside this file ([`Tables::builtin`]).

use std::cell::RefCell;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

impl std::error::Error for Error {}

const MODELS: usize = 128;
const BUCKETS: usize = 9;
const HISTORY: usize = 256;
const DICTIONARY: usize = 255;
/// rANS: decode while the state is above this, read while below.
const LOW: u32 = 1 << 24;
/// Input bytes per schedule round.
const ROUND_BYTES: usize = 8;

/// The tables larp ships with (see [`Tables::parse`]).
const BUILTIN: &[u8] = include_bytes!("bcpack-tables.bin");

/// What decides this decoder's output: its source and its tables. The
/// storage module's store of decoded results is valid only for the decoder
/// that filled it, and is emptied when either changes.
pub const IDENTITY: [&[u8]; 2] = [include_bytes!("bcpack.rs"), BUILTIN];

/// Bytes of the table file (see [`Tables::parse`]).
pub const TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

#[derive(Clone, Copy, Default)]
struct Bc6Ep {
    /// Endpoint 0 R G B, then endpoints 1-3, left-aligned and biased.
    e: [[u16; 3]; 4],
}

#[derive(Clone, Copy, Default)]
struct Bc6Ix {
    mode: u8,
    ix: [i16; 16],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ep {
    ctrl: u16,
    /// Per subset: R0 R1 G0 G1 B0 B1 A0 A1, left-aligned.
    rows: [[u16; 8]; 3],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ix {
    bits: [u8; 2],
    ix: [[i16; 16]; 2],
}

/// The format's constant tables.
pub struct Tables {
    freq: [[u32; BUCKETS]; MODELS],
    /// Each bucket's first slot; 65536 past the model's last, and one more
    /// 65536 at the end so a bucket always has a next start.
    start: [[u32; BUCKETS + 1]; MODELS],
    /// Per model, the bucket of the first slot of each 256-slot window: the
    /// search for a slot's bucket starts there and seldom moves on.
    bucket: Box<[[u8; 256]; MODELS]>,
    /// ceil(2^32 / freq): exact division for the offsets inside a bucket.
    recip: [[u64; BUCKETS]; MODELS],
    /// Per model, `(start[m][1..9] - 1) ^ 0x8000` for signed 16-bit SIMD
    /// bucket comparisons across all 16 lanes at once.
    #[cfg(target_arch = "x86_64")]
    simd_start_m1_bias: [[u16; 8]; MODELS],
    /// Indexed by `(model << 4) | bucket`: low 16 bits = effective start
    /// (`1` for bucket 0, `start[m][b]` for `b > 0`), high 16 bits = effective
    /// frequency (`freq[m][0] - 1` for bucket 0, `freq[m][b]` for `b > 0`).
    #[cfg(target_arch = "x86_64")]
    simd_start_freq: Box<[u32; MODELS * 16]>,
    /// Indexed by `(model << 4) | bucket`: `0` for bucket 0, `1` sentinel when
    /// `b > 0 && freq[m][b] == 1` (since `ceil(2^32 / freq) >= 65538` for all
    /// `freq >= 2`), otherwise `recip[m][b] as u32`.
    #[cfg(target_arch = "x86_64")]
    simd_recip: Box<[u32; MODELS * 16]>,
    /// The quad rank tables (BC1, BC3 colour) with pixels 4 and 5 at bits 8-11.
    rank1_quad: [u16; 256],
    rank3c_quad: [u16; 256],
    /// The pair rank tables (BC3 alpha, BC4, BC5) as two 3-bit indices in 6 bits.
    rank3a_pair: [u8; 64],
    rank4_pair: [u8; 64],
    rank5_pair: [u8; 64],
    /// Per BC7 control code, its word and what it decides (word 0: unused).
    ctrl7_meta: Box<[Ctrl7Meta; 512]>,
    bc1: Vec<Bc1Entry>,
    bc3: Vec<Bc3Entry>,
    bc4: Vec<Bc4Entry>,
    bc5: Vec<Bc5Entry>,
    bc6: Vec<(Bc6Ep, Bc6Ix)>,
    bc7: Vec<(Bc7Ep, Bc7Ix)>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        let (head, rest) = self
            .0
            .split_first_chunk::<N>()
            .ok_or(Error("table file ends early"))?;
        self.0 = rest;
        Ok(*head)
    }
    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.bytes::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.bytes()?))
    }
}

impl Tables {
    /// The tables larp ships with.
    pub fn builtin() -> Result<Tables, Error> {
        Tables::parse(BUILTIN)
    }

    /// Reads the table file: 128 x 9 u16 model frequencies (per bucket, the
    /// frequency of each of its symbols), the rank tables (BC1 256 B, BC3
    /// alpha 64 B and colour 256 B, BC4 64 B, BC5 64 B), 512 u16 BC7 control
    /// words, then 255 dictionary entries per format in format order: BC1
    /// 6 + 16 B, BC3 8 + 32 B, BC4 2 + 16 B, BC5 4 + 32 B, BC6H (u8 mode,
    /// 12 u16, u8 mode, 16 i16), BC7 (u16 control, 24 u16, 2 u8, 32 i16).
    /// Little-endian, no padding. Every model must tile 65536.
    pub fn parse(bytes: &[u8]) -> Result<Tables, Error> {
        Tables::parse_with(bytes, old_bc7_reading())
    }

    /// [`Tables::parse`], with the BC7 dictionary's indices read as before
    /// the fix when `old_bc7` is set (see [`old_bc7_reading`]).
    pub fn parse_with(bytes: &[u8], old_bc7: bool) -> Result<Tables, Error> {
        if bytes.len() != TABLES_SIZE {
            return Err(Error("table file has the wrong size"));
        }
        let mut r = Reader(bytes);
        let mut freq = [[0u32; BUCKETS]; MODELS];
        let mut start = [[0u32; BUCKETS + 1]; MODELS];
        let mut bucket = Box::new([[0u8; 256]; MODELS]);
        let mut recip = [[0u64; BUCKETS]; MODELS];
        #[cfg(target_arch = "x86_64")]
        let mut simd_start_m1_bias = [[0u16; 8]; MODELS];
        #[cfg(target_arch = "x86_64")]
        let mut simd_start_freq = Box::new([0u32; MODELS * 16]);
        #[cfg(target_arch = "x86_64")]
        let mut simd_recip = Box::new([0u32; MODELS * 16]);
        for m in 0..MODELS {
            for f in &mut freq[m] {
                *f = u32::from(r.u16()?);
            }
            // Model 16 g + shape has g + 2 buckets; bucket b > 0 holds 2^(b-1) symbols.
            let used = m / 16 + 2;
            let mut at = 0u32;
            for b in 0..used {
                if freq[m][b] == 0 {
                    return Err(Error("a model has an empty bucket"));
                }
                start[m][b] = at;
                recip[m][b] = (1u64 << 32).div_ceil(u64::from(freq[m][b]));
                at += freq[m][b] << b.saturating_sub(1);
            }
            if at != 1 << 16 {
                return Err(Error("a model does not tile 65536"));
            }
            start[m][used..].fill(1 << 16);
            for (window, b) in bucket[m].iter_mut().enumerate() {
                let first = (window as u32) << 8;
                *b = start[m][1..].iter().filter(|&&s| s <= first).count() as u8;
            }
            #[cfg(target_arch = "x86_64")]
            {
                for k in 0..8 {
                    simd_start_m1_bias[m][k] = ((start[m][k + 1] - 1) as u16) ^ 0x8000;
                }
                let base = m << 4;
                // Bucket 0: effective start = 1, effective freq = freq[0] - 1, recip = 0.
                simd_start_freq[base] = 1 | ((freq[m][0] - 1) << 16);
                simd_recip[base] = 0;
                for b in 1..used {
                    simd_start_freq[base + b] = start[m][b] | (freq[m][b] << 16);
                    simd_recip[base + b] = if freq[m][b] == 1 {
                        1
                    } else {
                        recip[m][b] as u32
                    };
                }
            }
        }
        let rank1_quad = pack_quad_table(&r.bytes()?);
        let rank3a_pair = pack_pair_table(&r.bytes()?);
        let rank3c_quad = pack_quad_table(&r.bytes()?);
        let rank4_pair = pack_pair_table(&r.bytes()?);
        let rank5_pair = pack_pair_table(&r.bytes()?);
        let mut ctrl7_meta = alloc_boxed_array::<Ctrl7Meta, 512>();
        for meta in ctrl7_meta.iter_mut() {
            *meta = build_ctrl7_meta(r.u16()?);
        }
        let mut entries = |ep: usize, ix: usize| {
            (0..DICTIONARY)
                .map(|_| {
                    let mut e = [0u8; 8];
                    let mut i = [0u8; 32];
                    for v in &mut e[..ep] {
                        *v = r.u8()?;
                    }
                    for v in &mut i[..ix] {
                        *v = r.u8()?;
                    }
                    Ok((e, i))
                })
                .collect::<Result<Vec<_>, Error>>()
        };
        let bc1 = entries(6, 16)?
            .iter()
            .map(|(e, i)| Bc1Entry {
                ep: [e[0], e[1], e[2], e[3], e[4], e[5]],
                ix: pack_ix2(i),
            })
            .collect();
        let bc3 = entries(8, 32)?
            .iter()
            .map(|(e, i)| Bc3Entry {
                ep: *e,
                ix_a: pack_ix3(&i[..16]),
                ix_c: pack_ix2(&i[16..]),
            })
            .collect();
        let bc4 = entries(2, 16)?
            .iter()
            .map(|(e, i)| Bc4Entry {
                ep: [e[0], e[1]],
                ix: pack_ix3(i),
            })
            .collect();
        let bc5 = entries(4, 32)?
            .iter()
            .map(|(e, i)| Bc5Entry {
                ep: [e[0], e[1], e[2], e[3]],
                ix0: pack_ix3(&i[..16]),
                ix1: pack_ix3(&i[16..]),
            })
            .collect();
        let bc6 = (0..DICTIONARY)
            .map(|_| {
                // The endpoint entry's mode byte plays no part in decoding.
                r.u8()?;
                let mut ep = Bc6Ep::default();
                for v in ep.e.as_flattened_mut() {
                    *v = r.u16()?;
                }
                let mut ix = Bc6Ix {
                    mode: r.u8()?,
                    ..Default::default()
                };
                for v in &mut ix.ix {
                    *v = r.u16()? as i16;
                }
                Ok((ep, ix))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let bc7 = (0..DICTIONARY)
            .map(|_| {
                let mut ep = Bc7Ep {
                    ctrl: r.u16()?,
                    ..Default::default()
                };
                for v in ep.rows.as_flattened_mut() {
                    *v = r.u16()?;
                }
                let mut ix = Bc7Ix {
                    bits: [r.u8()?, r.u8()?],
                    ..Default::default()
                };
                // The 32 index slots follow the widths. The first word holds
                // the widths again in all entries but the first, yet the
                // console's decoder (GDK BCPack.dll, compared byte for byte on
                // the title's streams) takes it as pixel 0's index: read the
                // old way, the stored indices land one pixel early and BC7
                // blocks built from the dictionary come out wrong. The last
                // word spills into set 1, which no entry uses (0 bits).
                if old_bc7 {
                    // The reading before the fix: skip the word, 31 indices.
                    r.u16()?;
                    for v in &mut ix.ix.as_flattened_mut()[..31] {
                        *v = r.u16()? as i16;
                    }
                } else {
                    for v in ix.ix.as_flattened_mut() {
                        *v = r.u16()? as i16;
                    }
                }
                Ok((ep, ix))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Tables {
            freq,
            start,
            bucket,
            recip,
            #[cfg(target_arch = "x86_64")]
            simd_start_m1_bias,
            #[cfg(target_arch = "x86_64")]
            simd_start_freq,
            #[cfg(target_arch = "x86_64")]
            simd_recip,
            rank1_quad,
            rank3c_quad,
            rank3a_pair,
            rank4_pair,
            rank5_pair,
            ctrl7_meta,
            bc1,
            bc3,
            bc4,
            bc5,
            bc6,
            bc7,
        })
    }
}

/// `LARP_BCPACK_OLD_BC7=1`: read the BC7 dictionary's indices as before the
/// fix (skip the word after the widths, 31 indices), for an A/B. Off by
/// default: that reading differs from the console's decoder.
pub fn old_bc7_reading() -> bool {
    std::env::var_os("LARP_BCPACK_OLD_BC7").is_some_and(|v| v == "1")
}

const MAX_RETAINED_RECORDS: usize = 8 << 20;

thread_local! {
    static RECORDS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Unpacks `src` (BC number `bc`, 1 and 3-7) into `dst`, whose length gives
/// the block count. The stream carries no size: bytes after the last one the
/// lanes need are ignored, a stream that runs out is an error.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<(), Error> {
    decode_impl(bc, src, dst, tables, true)
}

fn decode_impl(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    tables: &Tables,
    simd: bool,
) -> Result<(), Error> {
    let block = match bc {
        1 | 4 => 8,
        3 | 5 | 6 | 7 => 16,
        _ => return Err(Error("unsupported BC format")),
    };
    if dst.is_empty() || !dst.len().is_multiple_of(block) {
        return Err(Error("destination is not a whole number of blocks"));
    }
    let blocks = dst.len() / block;
    let (widths, per): (&[u8], usize) = match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        _ => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
    };
    let stride = widths.len() * per;
    RECORDS.with(|scratch| {
        let mut records = scratch.borrow_mut();
        records.clear();
        records.resize(blocks * stride, 0);
        let res = (|| {
            if simd {
                lanes_decode(tables, widths, per, blocks, src, &mut records)?;
            } else {
                let mut next = src.iter().copied();
                lanes(tables, widths, per, blocks, |_| next.next(), &mut records)?;
            }
            let t = tables;
            match bc {
                1 => rebuild_bc1(&records, dst, t),
                3 => rebuild_bc3(&records, dst, t),
                4 => rebuild_bc4(&records, dst, t),
                5 => rebuild_bc5(&records, dst, t),
                6 => rebuild_bc6(&records, dst, t),
                _ => rebuild_bc7(&records, dst, t),
            }
        })();
        if records.capacity() > MAX_RETAINED_RECORDS {
            records.clear();
            records.shrink_to(MAX_RETAINED_RECORDS);
        }
        res
    })
}

// Lanes.

#[derive(Clone, Copy, Default)]
struct Lane {
    /// Symbol bits - 1 at the full alphabet.
    width: u8,
    /// 0 header, 1 length (low byte), 2 length high byte, 3 payload.
    phase: u8,
    long: bool,
    reset: bool,
    model: u8,
    need: bool,
    latch: Option<u8>,
    out: Option<u8>,
    stalled: bool,
    x: u32,
    left: u32,
}

impl Lane {
    /// One step: take the latched byte (header, length or payload) and
    /// decode at most one symbol.
    fn step(&mut self, t: &Tables) -> Result<(), Error> {
        if self.phase != 3 {
            let Some(b) = self.latch.take() else {
                return Ok(());
            };
            self.need = true;
            match self.phase {
                0 => {
                    // The top two bits shrink the alphabet; width >= 3.
                    let group = self.width - (b >> 6);
                    self.model = group * 16 + (b & 15);
                    self.reset = b & 0x10 != 0;
                    self.long = b & 0x20 != 0;
                    self.left = 0;
                    self.phase = 1;
                }
                1 if self.long => {
                    self.left = b.into();
                    self.phase = 2;
                }
                1 => {
                    self.left = u32::from(b) + 1;
                    self.phase = 3;
                }
                _ => {
                    self.left = (u32::from(b) << 8 | self.left) + 257;
                    self.phase = 3;
                }
            }
            return Ok(());
        }
        let mut x = self.x;
        if x < LOW
            && let Some(b) = self.latch.take()
        {
            self.left = self.left.wrapping_sub(1);
            x = x << 8 | u32::from(b);
        }
        self.need = self.left != 0 && self.latch.is_none();
        if x > LOW {
            let freq = &t.freq[usize::from(self.model)];
            let start = &t.start[usize::from(self.model)];
            let slot = x & 0xffff;
            // The bucket: starts are ascending, and 65536 past the model's last.
            let b = bucket_of(t, self.model, slot);
            // Bucket 0 holds symbol 0, which owns slots 1 .. f[0] - 1 (slot 0
            // is never used). Bucket b > 0 holds 2^(b-1) symbols of frequency
            // f[b] from start[b] on; offset and frequency are below 2^16, where
            // the reciprocal divides exactly.
            let (sym, f, rem) = if b == 0 {
                (0, freq[0] - 1, slot.wrapping_sub(1))
            } else {
                let offset = slot - start[b];
                let q = ((u64::from(offset) * t.recip[usize::from(self.model)][b]) >> 32) as u32;
                ((1u32 << (b - 1)) + q, freq[b], offset - q * freq[b])
            };
            self.x = (x >> 16).wrapping_mul(f).wrapping_add(rem);
            self.out = Some(sym as u8);
        } else if self.left != 0 {
            // At exactly 2^24 the lane neither reads nor decodes again; only a
            // lane that has delivered its symbols may end up there.
            self.x = x;
        } else {
            // The fragment ends; a byte read in this step does not reach the carried state.
            self.phase = 0;
            self.need = self.latch.is_none();
            if self.reset {
                self.x = 0;
            }
        }
        Ok(())
    }
}

/// The bucket holding `slot` (below 65536): the last whose start is at or
/// below it. The window table gives the bucket of the window's first slot;
/// later buckets that start inside the window are stepped over.
#[inline]
fn bucket_of(t: &Tables, model: u8, slot: u32) -> usize {
    let start = &t.start[usize::from(model)];
    let mut b = usize::from(t.bucket[usize::from(model)][(slot >> 8) as usize]);
    while start[b + 1] <= slot {
        b += 1;
    }
    b
}

/// Decodes `per` symbols per block on every lane into `records` (one record
/// of `widths.len() * per` symbols per block), taking input from `fetch`
/// (given the lane that takes the byte) in the order of the schedule: each
/// round the lanes step in order and take at most 8 bytes between them.
// shortcut: one lane step at a time (BC1 roughly 30-60 MB/s, BC7 15-20 MB/s
// on one core); if texture streaming needs more, run the schedule only to
// split the input per lane and decode the lanes apart.
fn lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    mut fetch: impl FnMut(usize) -> Option<u8>,
    records: &mut [u8],
) -> Result<(), Error> {
    let mut lanes = [Lane::default(); 16];
    let lanes = &mut lanes[..widths.len()];
    for (lane, &width) in lanes.iter_mut().zip(widths) {
        lane.width = width;
        lane.need = true;
    }
    let stride = widths.len() * per;
    let full = (1u32 << widths.len()) - 1;
    let (mut pos, mut done, mut idle) = (0, 0u32, 0);
    // Where symbol `pos` of lane 0 goes; lane j's is `per * j` further on.
    let mut at = 0;
    while pos < blocks * per {
        let (mut taken, mut moved) = (0, false);
        for (j, lane) in lanes.iter_mut().enumerate() {
            let bit = 1 << j;
            let before = taken;
            if !lane.stalled {
                lane.step(t)?;
            }
            let waiting = lane.out.is_some() && done & bit != 0;
            if lane.need && !waiting && taken < ROUND_BYTES {
                // Past the end nothing arrives; in a valid stream only finished lanes ask there.
                if let Some(b) = fetch(j) {
                    lane.latch = Some(b);
                    taken += 1;
                }
            }
            lane.stalled = (lane.need && before >= ROUND_BYTES) || waiting;
            if !lane.stalled
                && let Some(sym) = lane.out.take()
            {
                records[at + j * per] = sym;
                done |= bit;
                moved = true;
            }
        }
        if done == full {
            pos += 1;
            at += if pos.is_multiple_of(per) {
                stride - per + 1
            } else {
                1
            };
            done = 0;
            moved = true;
        }
        // Nothing read and nothing delivered for a few rounds: no lane can go on.
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}

/// Decodes `src` into `records` using runtime-dispatched AVX2 SIMD when
/// available, falling back to [`lanes`] on other CPUs.
fn lanes_decode(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was checked immediately above.
        return unsafe { simd::lanes_avx2(t, widths, per, blocks, src, records) };
    }
    let mut next = src.iter().copied();
    lanes(t, widths, per, blocks, |_| next.next(), records)
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;

    use super::{Error, LOW, ROUND_BYTES, Tables};

    #[repr(C, align(64))]
    struct Align64<T>(T);

    /// Base symbol of each bucket: `[0, 1, 2, 4, 8, 16, 32, 64, 128, ...]`.
    const BASE_SYM_LUT: [u8; 16] = [0, 1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0];

    /// For each 8-bit mask `m`, `EXPAND_SHUF[m][i]` gives the contiguous source
    /// byte index `popcnt(m & ((1 << i) - 1))` when bit `i` is set, else `0x80`.
    const EXPAND_SHUF: [[u8; 8]; 256] = {
        let mut table = [[0x80u8; 8]; 256];
        let mut m = 0usize;
        while m < 256 {
            let mut idx = 0u8;
            let mut i = 0usize;
            while i < 8 {
                if (m >> i) & 1 != 0 {
                    table[m][i] = idx;
                    idx += 1;
                }
                i += 1;
            }
            m += 1;
        }
        table
    };

    /// For each 8-bit mask `m`, `EXPAND_BLEND[m][i]` is `0xFF` when bit `i` is
    /// set and `0x00` when clear (for `vblendvb` / byte masking).
    const EXPAND_BLEND: [[u8; 8]; 256] = {
        let mut table = [[0u8; 8]; 256];
        let mut m = 0usize;
        while m < 256 {
            let mut i = 0usize;
            while i < 8 {
                if (m >> i) & 1 != 0 {
                    table[m][i] = 0xff;
                }
                i += 1;
            }
            m += 1;
        }
        table
    };

    #[inline(always)]
    fn schedule_take(want: u16, src_rem: usize) -> (usize, u16, u16) {
        let total_wants = want.count_ones() as usize;
        if total_wants <= ROUND_BYTES && total_wants <= src_rem {
            return (total_wants, want, 0);
        }
        let can_take = total_wants.min(ROUND_BYTES).min(src_rem);
        let mut take = 0u16;
        let mut rem = want;
        for _ in 0..can_take {
            let lowbit = rem & rem.wrapping_neg();
            take |= lowbit;
            rem ^= lowbit;
        }
        let overflow = if can_take == ROUND_BYTES && total_wants > ROUND_BYTES {
            want ^ take
        } else {
            0
        };
        (can_take, take, overflow)
    }

    #[inline(always)]
    fn read_u64_tail(src: &[u8], src_pos: usize) -> u64 {
        if src_pos + 8 <= src.len() {
            // SAFETY: checked `src_pos + 8 <= src.len()`.
            unsafe { src.as_ptr().add(src_pos).cast::<u64>().read_unaligned() }
        } else {
            let mut tmp = [0u8; 8];
            let rem = src.len() - src_pos;
            tmp[..rem].copy_from_slice(&src[src_pos..]);
            u64::from_le_bytes(tmp)
        }
    }

    #[inline(always)]
    unsafe fn flush_row(
        records: &mut [u8],
        n_lanes: usize,
        per: usize,
        stride: usize,
        pos: usize,
        row0: &mut __m128i,
        row_syms: __m128i,
    ) {
        if per == 1 {
            // 12 lanes, 1 symbol/block => 12 bytes exact at `pos * 12`.
            let base = pos * stride;
            debug_assert!(base + 12 <= records.len());
            // SAFETY: `pos < blocks`, `stride == 12`, `records.len() == blocks * 12`.
            unsafe {
                let dst = records.as_mut_ptr().add(base);
                _mm_storel_epi64(dst.cast(), row_syms);
                let hi = _mm_extract_epi32::<2>(row_syms) as u32;
                dst.add(8).cast::<u32>().write_unaligned(hi);
            }
        } else if pos & 1 == 0 {
            *row0 = row_syms;
        } else {
            let base = (pos >> 1) * stride;
            debug_assert!(base + stride <= records.len());
            // SAFETY: `pos >> 1 < blocks`, `stride == n_lanes * 2` (24 or 32).
            unsafe {
                let lo16 = _mm_unpacklo_epi8(*row0, row_syms);
                let hi16 = _mm_unpackhi_epi8(*row0, row_syms);
                let dst = records.as_mut_ptr().add(base);
                _mm_storeu_si128(dst.cast(), lo16);
                if n_lanes == 16 {
                    _mm_storeu_si128(dst.add(16).cast(), hi16);
                } else {
                    _mm_storel_epi64(dst.add(16).cast(), hi16);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn avx2_mask_blend_u8(m: u16) -> __m128i {
        _mm_set_epi64x(
            u64::from_le_bytes(EXPAND_BLEND[(m >> 8) as usize]) as i64,
            u64::from_le_bytes(EXPAND_BLEND[(m & 0xff) as usize]) as i64,
        )
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn avx2_mask_u32_lo_hi(m: u16) -> (__m256i, __m256i) {
        let b = unsafe { avx2_mask_blend_u8(m) };
        let lo = _mm256_cvtepi8_epi32(b);
        let hi = _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(b));
        (lo, hi)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn avx2_decode_half(
        x_cur: __m256i,
        b32: __m256i,
        model_shl4: __m256i,
        sf_ptr: *const i32,
        rc_ptr: *const i32,
        v_0xffff: __m256i,
        v_one: __m256i,
    ) -> (__m256i, __m256i) {
        let idx = _mm256_or_si256(model_shl4, b32);
        let (sf, rc) = unsafe {
            (
                _mm256_i32gather_epi32::<4>(sf_ptr, idx),
                _mm256_i32gather_epi32::<4>(rc_ptr, idx),
            )
        };

        let slot = _mm256_and_si256(x_cur, v_0xffff);
        let eff_start = _mm256_and_si256(sf, v_0xffff);
        let eff_freq = _mm256_srli_epi32(sf, 16);
        let offset = _mm256_sub_epi32(slot, eff_start);

        let prod_even = _mm256_mul_epu32(offset, rc);
        let prod_odd = _mm256_mul_epu32(_mm256_srli_epi64(offset, 32), _mm256_srli_epi64(rc, 32));
        let q_even = _mm256_srli_epi64(prod_even, 32);
        let q_mul = _mm256_blend_epi32::<0xAA>(q_even, prod_odd);
        let unit_m = _mm256_cmpeq_epi32(rc, v_one);
        let q = _mm256_blendv_epi8(q_mul, offset, unit_m);

        // Algebraic identity mod 2^32:
        // `(x >> 16) * f + (offset - q * f) == ((x >> 16) - q) * f + offset`.
        let x_dec = _mm256_add_epi32(
            _mm256_mullo_epi32(_mm256_sub_epi32(_mm256_srli_epi32(x_cur, 16), q), eff_freq),
            offset,
        );
        (x_dec, q)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn lanes_avx2(
        t: &Tables,
        widths: &[u8],
        per: usize,
        blocks: usize,
        src: &[u8],
        records: &mut [u8],
    ) -> Result<(), Error> {
        let n_lanes = widths.len();
        debug_assert!(n_lanes == 12 || n_lanes == 16);
        debug_assert!(per == 1 || per == 2);
        let stride = n_lanes * per;
        let active_mask: u16 = if n_lanes == 16 { 0xffff } else { 0x0fff };

        let mut width_arr = [0u8; 16];
        width_arr[..n_lanes].copy_from_slice(widths);

        let mut phase = [0u8; 16];
        let mut lane_s = Align64([[0u16; 16]; 8]);

        let mut stalled: u16 = 0;
        let mut need: u16 = active_mask;
        let mut has_latch: u16 = 0;
        let mut out_valid: u16 = 0;
        let mut in_phase3: u16 = 0;
        let mut reset_mask: u16 = 0;
        let mut long_mask: u16 = 0;

        let mut x_lo = _mm256_setzero_si256();
        let mut x_hi = _mm256_setzero_si256();
        let mut left_lo = _mm256_setzero_si256();
        let mut left_hi = _mm256_setzero_si256();
        let mut model_lo = _mm256_setzero_si256();
        let mut model_hi = _mm256_setzero_si256();
        let mut latch_bytes = _mm_setzero_si128();
        let mut out_bytes = _mm_setzero_si128();
        let mut row_syms = _mm_setzero_si128();
        let mut row0 = _mm_setzero_si128();

        let v_zero = _mm256_setzero_si256();
        let v_one = _mm256_set1_epi32(1);
        let v_sign = _mm256_set1_epi32(0x8000_0000u32 as i32);
        let v_low_bias = _mm256_set1_epi32((LOW ^ 0x8000_0000) as i32);
        let v_0xffff = _mm256_set1_epi32(0xffff);
        let v_8000 = _mm256_set1_epi16(0x8000u16 as i16);
        let base_sym_lut = unsafe { _mm_loadu_si128(BASE_SYM_LUT.as_ptr().cast()) };

        let sf_ptr: *const i32 = t.simd_start_freq.as_ptr().cast();
        let rc_ptr: *const i32 = t.simd_recip.as_ptr().cast();

        let total_pos = blocks * per;
        let mut pos = 0usize;
        let mut done: u16 = 0;
        let mut idle = 0u32;
        let mut src_pos = 0usize;

        while pos < total_pos {
            let step_mask = active_mask & !stalled;
            let p3_mask = step_mask & in_phase3;
            let non_p3 = step_mask & !in_phase3;

            // 1. Header / length transitions (rare).
            if non_p3 != 0 {
                let mut m = non_p3 & has_latch;
                if m != 0 {
                    let mut latch_arr = [0u8; 16];
                    let mut left_arr = [0u32; 16];
                    let mut model_arr = [0u32; 16];
                    unsafe {
                        _mm_storeu_si128(latch_arr.as_mut_ptr().cast(), latch_bytes);
                        _mm256_storeu_si256(left_arr.as_mut_ptr().cast(), left_lo);
                        _mm256_storeu_si256(left_arr.as_mut_ptr().add(8).cast(), left_hi);
                        _mm256_storeu_si256(model_arr.as_mut_ptr().cast(), model_lo);
                        _mm256_storeu_si256(model_arr.as_mut_ptr().add(8).cast(), model_hi);
                    }
                    while m != 0 {
                        let j = m.trailing_zeros() as usize;
                        let bit = 1u16 << j;
                        m ^= bit;
                        let b = latch_arr[j];
                        has_latch &= !bit;
                        need |= bit;
                        match phase[j] {
                            0 => {
                                let group = width_arr[j] - (b >> 6);
                                let model = usize::from(group * 16 + (b & 15));
                                model_arr[j] = (model as u32) << 4;
                                let s = &t.simd_start_m1_bias[model];
                                for k in 0..8 {
                                    lane_s.0[k][j] = s[k];
                                }
                                if b & 0x10 != 0 {
                                    reset_mask |= bit;
                                } else {
                                    reset_mask &= !bit;
                                }
                                if b & 0x20 != 0 {
                                    long_mask |= bit;
                                } else {
                                    long_mask &= !bit;
                                }
                                left_arr[j] = 0;
                                phase[j] = 1;
                            }
                            1 if long_mask & bit != 0 => {
                                left_arr[j] = u32::from(b);
                                phase[j] = 2;
                            }
                            1 => {
                                left_arr[j] = u32::from(b) + 1;
                                phase[j] = 3;
                                in_phase3 |= bit;
                            }
                            _ => {
                                left_arr[j] = (u32::from(b) << 8 | left_arr[j]) + 257;
                                phase[j] = 3;
                                in_phase3 |= bit;
                            }
                        }
                    }
                    unsafe {
                        left_lo = _mm256_loadu_si256(left_arr.as_ptr().cast());
                        left_hi = _mm256_loadu_si256(left_arr.as_ptr().add(8).cast());
                        model_lo = _mm256_loadu_si256(model_arr.as_ptr().cast());
                        model_hi = _mm256_loadu_si256(model_arr.as_ptr().add(8).cast());
                    }
                }
            }

            // 2. Hot rANS step across all active phase-3 lanes in parallel (2 x 8-wide AVX2).
            if p3_mask != 0 {
                unsafe {
                    let lt_lo = _mm256_cmpgt_epi32(v_low_bias, _mm256_xor_si256(x_lo, v_sign));
                    let lt_hi = _mm256_cmpgt_epi32(v_low_bias, _mm256_xor_si256(x_hi, v_sign));
                    let lt_low = (_mm256_movemask_ps(_mm256_castsi256_ps(lt_lo)) as u16)
                        | ((_mm256_movemask_ps(_mm256_castsi256_ps(lt_hi)) as u16) << 8);

                    let consume = p3_mask & lt_low & has_latch;
                    let (x_cur_lo, x_cur_hi) = if consume != 0 {
                        let (cm_lo, cm_hi) = avx2_mask_u32_lo_hi(consume);
                        left_lo = _mm256_add_epi32(left_lo, cm_lo); // cm is -1 where set
                        left_hi = _mm256_add_epi32(left_hi, cm_hi);
                        let l_lo = _mm256_cvtepu8_epi32(latch_bytes);
                        let l_hi = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(latch_bytes));
                        let sh_lo = _mm256_or_si256(_mm256_slli_epi32(x_lo, 8), l_lo);
                        let sh_hi = _mm256_or_si256(_mm256_slli_epi32(x_hi, 8), l_hi);
                        has_latch &= !consume;
                        (
                            _mm256_blendv_epi8(x_lo, sh_lo, cm_lo),
                            _mm256_blendv_epi8(x_hi, sh_hi, cm_hi),
                        )
                    } else {
                        (x_lo, x_hi)
                    };

                    let lz_lo = _mm256_cmpeq_epi32(left_lo, v_zero);
                    let lz_hi = _mm256_cmpeq_epi32(left_hi, v_zero);
                    let left_zero = (_mm256_movemask_ps(_mm256_castsi256_ps(lz_lo)) as u16)
                        | ((_mm256_movemask_ps(_mm256_castsi256_ps(lz_hi)) as u16) << 8);
                    let left_nz = !left_zero;

                    let gt_lo = _mm256_cmpgt_epi32(_mm256_xor_si256(x_cur_lo, v_sign), v_low_bias);
                    let gt_hi = _mm256_cmpgt_epi32(_mm256_xor_si256(x_cur_hi, v_sign), v_low_bias);
                    let gt_low = (_mm256_movemask_ps(_mm256_castsi256_ps(gt_lo)) as u16)
                        | ((_mm256_movemask_ps(_mm256_castsi256_ps(gt_hi)) as u16) << 8);

                    let decode_mask = p3_mask & gt_low;
                    let carry_mask = p3_mask & !gt_low & left_nz;
                    let end_frag = p3_mask & !gt_low & left_zero;

                    need = (need & !p3_mask) | (p3_mask & (left_nz | end_frag) & !has_latch);

                    if decode_mask != 0 {
                        // Pack all 16 slots into one __m256i (16 x u16) for single-pass bucket search.
                        let sl_lo = _mm256_and_si256(x_cur_lo, v_0xffff);
                        let sl_hi = _mm256_and_si256(x_cur_hi, v_0xffff);
                        let slot16 =
                            _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(sl_lo, sl_hi));
                        let slot_b = _mm256_xor_si256(slot16, v_8000);
                        let c0 = _mm256_cmpgt_epi16(
                            slot_b,
                            _mm256_load_si256(lane_s.0[0].as_ptr().cast()),
                        );
                        let c1 = _mm256_cmpgt_epi16(
                            slot_b,
                            _mm256_load_si256(lane_s.0[1].as_ptr().cast()),
                        );
                        let c2 = _mm256_cmpgt_epi16(
                            slot_b,
                            _mm256_load_si256(lane_s.0[2].as_ptr().cast()),
                        );
                        let c3 = _mm256_cmpgt_epi16(
                            slot_b,
                            _mm256_load_si256(lane_s.0[3].as_ptr().cast()),
                        );
                        let c4 = _mm256_cmpgt_epi16(
                            slot_b,
                            _mm256_load_si256(lane_s.0[4].as_ptr().cast()),
                        );
                        let c5 = _mm256_cmpgt_epi16(
                            slot_b,
                            _mm256_load_si256(lane_s.0[5].as_ptr().cast()),
                        );
                        let c6 = _mm256_cmpgt_epi16(
                            slot_b,
                            _mm256_load_si256(lane_s.0[6].as_ptr().cast()),
                        );
                        let c7 = _mm256_cmpgt_epi16(
                            slot_b,
                            _mm256_load_si256(lane_s.0[7].as_ptr().cast()),
                        );
                        let s01 = _mm256_add_epi16(c0, c1);
                        let s23 = _mm256_add_epi16(c2, c3);
                        let s45 = _mm256_add_epi16(c4, c5);
                        let s67 = _mm256_add_epi16(c6, c7);
                        let neg_b16 = _mm256_add_epi16(
                            _mm256_add_epi16(s01, s23),
                            _mm256_add_epi16(s45, s67),
                        );
                        let b16 = _mm256_sub_epi16(v_zero, neg_b16);

                        let b32_lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(b16));
                        let b32_hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(b16));

                        let (x_dec_lo, q_lo) = avx2_decode_half(
                            x_cur_lo, b32_lo, model_lo, sf_ptr, rc_ptr, v_0xffff, v_one,
                        );
                        let (x_dec_hi, q_hi) = avx2_decode_half(
                            x_cur_hi, b32_hi, model_hi, sf_ptr, rc_ptr, v_0xffff, v_one,
                        );

                        // Pack 16 q values (0..128) and 16 b values (0..8) to bytes.
                        let q16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(q_lo, q_hi));
                        let q_bytes = _mm_packus_epi16(
                            _mm256_castsi256_si128(q16),
                            _mm256_extracti128_si256::<1>(q16),
                        );
                        let b_bytes = _mm_packus_epi16(
                            _mm256_castsi256_si128(b16),
                            _mm256_extracti128_si256::<1>(b16),
                        );
                        let base_sym = _mm_shuffle_epi8(base_sym_lut, b_bytes);
                        let sym_bytes = _mm_add_epi8(base_sym, q_bytes);
                        if decode_mask == active_mask {
                            out_bytes = sym_bytes;
                            out_valid = active_mask;
                            x_lo = x_dec_lo;
                            x_hi = x_dec_hi;
                        } else {
                            let dec_b = avx2_mask_blend_u8(decode_mask);
                            out_bytes = _mm_blendv_epi8(out_bytes, sym_bytes, dec_b);
                            out_valid |= decode_mask;

                            if carry_mask != 0 {
                                let (cy_lo, cy_hi) = avx2_mask_u32_lo_hi(carry_mask);
                                x_lo = _mm256_blendv_epi8(x_lo, x_cur_lo, cy_lo);
                                x_hi = _mm256_blendv_epi8(x_hi, x_cur_hi, cy_hi);
                            }
                            let (dm_lo, dm_hi) = avx2_mask_u32_lo_hi(decode_mask);
                            x_lo = _mm256_blendv_epi8(x_lo, x_dec_lo, dm_lo);
                            x_hi = _mm256_blendv_epi8(x_hi, x_dec_hi, dm_hi);
                        }
                    } else if carry_mask != 0 {
                        let (cy_lo, cy_hi) = avx2_mask_u32_lo_hi(carry_mask);
                        x_lo = _mm256_blendv_epi8(x_lo, x_cur_lo, cy_lo);
                        x_hi = _mm256_blendv_epi8(x_hi, x_cur_hi, cy_hi);
                    }

                    if end_frag != 0 {
                        let zero_x = end_frag & reset_mask;
                        if zero_x != 0 {
                            let (zx_lo, zx_hi) = avx2_mask_u32_lo_hi(zero_x);
                            x_lo = _mm256_andnot_si256(zx_lo, x_lo);
                            x_hi = _mm256_andnot_si256(zx_hi, x_hi);
                        }
                        in_phase3 &= !end_frag;
                        let mut em = end_frag;
                        while em != 0 {
                            let j = em.trailing_zeros() as usize;
                            phase[j] = 0;
                            em &= em - 1;
                        }
                    }
                }
            }

            // 3. Round-robin byte schedule with branchless vpshufb scatter.
            let waiting = out_valid & done;
            let want = need & !waiting;
            let (can_take, take_mask, overflow) = schedule_take(want, src.len() - src_pos);

            if can_take > 0 {
                let raw = read_u64_tail(src, src_pos);
                let lo_m = (take_mask & 0xff) as usize;
                let hi_m = (take_mask >> 8) as usize;
                let lo_cnt = (lo_m as u32).count_ones();
                let raw_hi = raw.checked_shr(lo_cnt * 8).unwrap_or(0);
                unsafe {
                    let src_vec = _mm_set_epi64x(raw_hi as i64, raw as i64);
                    let shuf_lo = u64::from_le_bytes(EXPAND_SHUF[lo_m]);
                    let shuf_hi = u64::from_le_bytes(EXPAND_SHUF[hi_m]) | 0x0808_0808_0808_0808;
                    let shuf = _mm_set_epi64x(shuf_hi as i64, shuf_lo as i64);
                    let expanded = _mm_shuffle_epi8(src_vec, shuf);
                    let blend = avx2_mask_blend_u8(take_mask);
                    latch_bytes = _mm_blendv_epi8(latch_bytes, expanded, blend);
                }
                has_latch |= take_mask;
                src_pos += can_take;
            }

            stalled = waiting | overflow;

            // 4. Deliver decoded symbols into current row; flush when all lanes finish `pos`.
            let deliver = out_valid & !stalled;
            if deliver != 0 {
                unsafe {
                    let deliv_b = avx2_mask_blend_u8(deliver);
                    row_syms = _mm_blendv_epi8(row_syms, out_bytes, deliv_b);
                }
                out_valid &= !deliver;
                done |= deliver;
                if done == active_mask {
                    unsafe {
                        flush_row(records, n_lanes, per, stride, pos, &mut row0, row_syms);
                    }
                    pos += 1;
                    done = 0;
                }
                idle = 0;
            } else if can_take > 0 {
                idle = 0;
            } else {
                idle += 1;
                if idle > 3 {
                    return Err(Error("the stream ends early or is corrupt"));
                }
            }
        }
        Ok(())
    }
}

// Blocks.
//
// Each format rebuilds its blocks from the lanes' records in order: two
// references (to one of the last 256 blocks, or into the dictionary) and the
// residuals against them. The plain formats keep their indices packed (16 x
// 2 or 3 bits in one word) and add them lane-wise in one register (SWAR);
// BC6H and BC7 keep their history in a per-thread ring and pack each block
// with a two-word bit writer.

/// Spreads 4 bits into even bit positions (0, 2, 4, 6).
const SPREAD4: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut v = 0usize;
    while v < 16 {
        let mut out = 0u8;
        let mut k = 0;
        while k < 4 {
            out |= (((v >> k) & 1) as u8) << (2 * k);
            k += 1;
        }
        t[v] = out;
        v += 1;
    }
    t
};

/// Spreads 8 bits into even bit positions (0, 2, ..., 14).
const SPREAD8: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut v = 0usize;
    while v < 256 {
        t[v] = SPREAD4[v & 15] as u16 | (SPREAD4[v >> 4] as u16) << 8;
        v += 1;
    }
    t
};

/// For each byte, its even and odd bits as two zigzag-coded 4-bit residuals
/// (`-8..=7`).
const NIBBLES: [[i8; 2]; 256] = {
    let mut t = [[0i8; 2]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut even = 0u8;
        let mut odd = 0u8;
        let mut k = 0;
        while k < 4 {
            even |= (((b >> (2 * k)) & 1) as u8) << k;
            odd |= (((b >> (2 * k + 1)) & 1) as u8) << k;
            k += 1;
        }
        t[b] = [
            ((even >> 1) as i8) ^ -((even & 1) as i8),
            ((odd >> 1) as i8) ^ -((odd & 1) as i8),
        ];
        b += 1;
    }
    t
};

/// SWAR masks for 16 packed 3-bit lanes in bits `0..48` of a `u64`.
const M3_LO2: u64 = 0o3333_3333_3333_3333;
const M3_HI1: u64 = 0o4444_4444_4444_4444;
const M3_LSB: u64 = 0o1111_1111_1111_1111;

/// BC1 dictionary and history entry: endpoints, and 16 2-bit indices packed
/// at bits `2 p`.
#[derive(Clone, Copy, Default)]
struct Bc1Entry {
    ep: [u8; 6],
    ix: u32,
}

/// BC3: endpoints (colour, then alpha), 16 3-bit alpha indices at bits
/// `3 p`, 16 2-bit colour indices at bits `2 p`.
#[derive(Clone, Copy, Default)]
struct Bc3Entry {
    ep: [u8; 8],
    ix_a: u64,
    ix_c: u32,
}

/// BC4: endpoints and 16 3-bit indices at bits `3 p`.
#[derive(Clone, Copy, Default)]
struct Bc4Entry {
    ep: [u8; 2],
    ix: u64,
}

/// BC5: endpoints and two sets of 16 3-bit indices at bits `3 p`.
#[derive(Clone, Copy, Default)]
struct Bc5Entry {
    ep: [u8; 4],
    ix0: u64,
    ix1: u64,
}

/// What a BC7 control word decides, worked out once per word.
#[derive(Clone, Copy, Default)]
struct Ctrl7Meta {
    ctrl: u16,
    /// The mode bits and the fields after them, `header_len` bits.
    header_bits: u16,
    /// Bit `p`: pixel `p` is an anchor (one index bit fewer).
    anchor_mask: u16,
    header_len: u8,
    mode: u8,
    subsets: u8,
    columns: u8,
    has_pbits: bool,
    idx_bits: [u8; 2],
    prec: [u8; 4],
    /// Channel order in the block (rotation swaps alpha with a channel).
    order: [u8; 4],
}

/// Allocates a boxed fixed-size array on the heap without placing it on the
/// stack first.
fn alloc_boxed_array<T: Default, const N: usize>() -> Box<[T; N]> {
    let mut v = Vec::with_capacity(N);
    v.resize_with(N, T::default);
    match v.into_boxed_slice().try_into() {
        Ok(boxed) => boxed,
        Err(_) => unreachable!(),
    }
}

/// A quad rank byte (pixels 0, 1 in the low nibble, 4, 5 in the high one)
/// with the high nibble moved to bits 8-11, where pixels 4 and 5 go.
fn pack_quad_table(rank: &[u8; 256]) -> [u16; 256] {
    rank.map(|v| u16::from(v & 0x0f) | u16::from(v & 0xf0) << 4)
}

/// A pair rank byte (two 3-bit indices at bits 0 and 4) as 6 bits.
fn pack_pair_table(rank: &[u8; 64]) -> [u8; 64] {
    rank.map(|v| (v & 7) | (v >> 4 & 7) << 3)
}

fn pack_ix2(ix: &[u8]) -> u32 {
    ix.iter()
        .take(16)
        .enumerate()
        .fold(0, |acc, (p, &v)| acc | u32::from(v & 3) << (2 * p))
}

fn pack_ix3(ix: &[u8]) -> u64 {
    ix.iter()
        .take(16)
        .enumerate()
        .fold(0, |acc, (p, &v)| acc | u64::from(v & 7) << (3 * p))
}

fn build_ctrl7_meta(ctrl: u16) -> Ctrl7Meta {
    if ctrl == 0 {
        return Ctrl7Meta::default();
    }
    let mode = ctrl & 7;
    let subsets = (ctrl & 0xff) >> 6;
    let part = usize::from(ctrl >> 8 & 63);
    let rot = usize::from(ctrl >> 3 & 3);
    let prec = bc7_precision(ctrl);
    let mut order = [0u8, 1, 2, 3];
    if rot != 0 {
        order.swap(3, rot - 1);
    }
    let anchor_mask = match subsets {
        2 => 1u16 | 1 << ANCHOR2[part],
        3 => 1u16 | 1 << ANCHOR3A[part] | 1 << ANCHOR3B[part],
        _ => 1u16,
    };
    let mut header_bits = 1u16 << mode;
    let mut header_len = mode as u8 + 1;
    let mut field = |v: u16, n: u8| {
        header_bits |= (v & ((1 << n) - 1)) << header_len;
        header_len += n;
    };
    match mode {
        0 => field(part as u16, 4),
        1 | 2 | 3 | 7 => field(part as u16, 6),
        4 => {
            field(rot as u16, 2);
            field(ctrl >> 5 & 1, 1);
        }
        5 => field(rot as u16, 2),
        _ => {}
    }
    Ctrl7Meta {
        ctrl,
        header_bits,
        anchor_mask,
        header_len,
        mode: mode as u8,
        subsets: subsets as u8,
        columns: if prec[3] > 0 { 8 } else { 6 },
        has_pbits: pbits(mode),
        idx_bits: BC7_INDEX[usize::from(mode)],
        prec,
        order,
    }
}

/// Two 4-bit symbols, the first on the even bits.
#[inline(always)]
fn interleave(a: u8, b: u8) -> u8 {
    SPREAD4[usize::from(a & 15)] | SPREAD4[usize::from(b & 15)] << 1
}

/// Two 8-bit symbols, the first on the even bits.
#[inline(always)]
fn wide(a: u8, b: u8) -> u16 {
    SPREAD8[usize::from(a)] | SPREAD8[usize::from(b)] << 1
}

/// The record's endpoint and index references, from one symbol each.
#[inline(always)]
fn references_unpaired(s: &[u8]) -> (usize, usize) {
    let (d, ix) = (s[0], s[1]);
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// The record's endpoint and index references, from two symbols each.
#[inline(always)]
fn references_paired(s: &[u8]) -> (usize, usize) {
    let d = interleave(s[0], s[1]);
    let ix = interleave(s[2], s[3]);
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// Block `i`'s reference `r`: 0 none, else `r` blocks back, before the first
/// block into the dictionary.
#[inline(always)]
fn pick<'a, T>(
    i: usize,
    r: usize,
    history: &'a [T; HISTORY],
    dictionary: &'a [T],
    zero: &'a T,
) -> Option<&'a T> {
    if r == 0 {
        Some(zero)
    } else if r <= i {
        Some(&history[(i - r) & (HISTORY - 1)])
    } else {
        dictionary.get(r - i - 1)
    }
}

/// Zigzag residual (0, -1, 1, -2, ...) as a two's complement byte.
#[inline(always)]
fn zz_u8(v: u8) -> u8 {
    (v >> 1) ^ (v & 1).wrapping_neg()
}

/// Zigzag residual as a two's complement `u16`.
#[inline(always)]
fn zz_u16(v: u8) -> u16 {
    u16::from(v >> 1) ^ u16::from(v & 1).wrapping_neg()
}

/// 16 packed 2-bit lanes added modulo 4.
#[inline(always)]
fn swar_add2(a: u32, b: u32) -> u32 {
    ((a & 0x5555_5555) + (b & 0x5555_5555)) ^ ((a ^ b) & 0xaaaa_aaaa)
}

/// 16 packed 2-bit indices along the endpoint line (0-3) as BC1 codes
/// (0, 2, 3, 1).
#[inline(always)]
fn swar_bc1_code(ix: u32) -> u32 {
    (ix >> 1) & 0x5555_5555 | (ix ^ ix << 1) & 0xaaaa_aaaa
}

/// 16 packed 3-bit lanes added modulo 8.
#[inline(always)]
fn swar_add3(a: u64, b: u64) -> u64 {
    ((a & M3_LO2) + (b & M3_LO2)) ^ ((a ^ b) & M3_HI1)
}

/// 16 packed 3-bit indices along the endpoint line (0-7) as BC4 codes
/// (0, 2, 3, 4, 5, 6, 7, 1).
#[inline(always)]
fn swar_bc4_code(ix: u64) -> u64 {
    let nonzero = (ix | ix >> 1 | ix >> 2) & M3_LSB;
    let seven = (ix & ix >> 1 & ix >> 2) & M3_LSB;
    swar_add3(ix, nonzero + seven)
}

/// 2-bit index residuals, one symbol per 2x2 quad, packed at bits `2 p`.
#[inline(always)]
fn quads_packed(rank: &[u16; 256], s: &[u8]) -> u32 {
    u32::from(rank[usize::from(s[0])])
        | u32::from(rank[usize::from(s[1])]) << 4
        | u32::from(rank[usize::from(s[2])]) << 16
        | u32::from(rank[usize::from(s[3])]) << 20
}

/// 3-bit index residuals, one symbol per two pixels, packed at bits `3 p`.
#[inline(always)]
fn pairs_packed(rank: &[u8; 64], s: &[u8]) -> u64 {
    s[..8].iter().enumerate().fold(0, |acc, (k, &sym)| {
        acc | u64::from(rank[usize::from(sym & 63)]) << (6 * k)
    })
}

#[inline(always)]
fn write_bc1_color(ep: &[u8], ix: u32, out: &mut [u8]) {
    let c0 = u16::from(ep[0]) << 11 | u16::from(ep[1]) << 5 | u16::from(ep[2]);
    let c1 = u16::from(ep[3]) << 11 | u16::from(ep[4]) << 5 | u16::from(ep[5]);
    let block = u64::from(c0) | u64::from(c1) << 16 | u64::from(swar_bc1_code(ix)) << 32;
    out[..8].copy_from_slice(&block.to_le_bytes());
}

/// BC4 half: endpoints are kept 128 below their stored value.
#[inline(always)]
fn write_bc4_alpha(e0: u8, e1: u8, ix: u64, out: &mut [u8]) {
    let block = u64::from(e0 ^ 0x80) | u64::from(e1 ^ 0x80) << 8 | swar_bc4_code(ix) << 16;
    out[..8].copy_from_slice(&block.to_le_bytes());
}

fn rebuild_bc1(records: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    let mut history = [Bc1Entry::default(); HISTORY];
    let zero = Bc1Entry::default();
    for (i, (s, out)) in records
        .chunks_exact(12)
        .zip(dst.chunks_exact_mut(8))
        .enumerate()
    {
        let (ep_ref, ix_ref) = references_unpaired(s);
        let er = &pick(i, ep_ref, &history, &t.bc1, &zero).ok_or(Error("endpoint reference past the dictionary"))?.ep;
        let ir = pick(i, ix_ref, &history, &t.bc1, &zero).ok_or(Error("index reference past the dictionary"))?.ix;
        let ep = [
            er[0].wrapping_add(zz_u8(s[2])) & 0x1f,
            er[1].wrapping_add(zz_u8(s[3])) & 0x3f,
            er[2].wrapping_add(zz_u8(s[4])) & 0x1f,
            er[3].wrapping_add(zz_u8(s[5])) & 0x1f,
            er[4].wrapping_add(zz_u8(s[6])) & 0x3f,
            er[5].wrapping_add(zz_u8(s[7])) & 0x1f,
        ];
        let ix = swar_add2(ir, quads_packed(&t.rank1_quad, &s[8..12]));
        history[i & (HISTORY - 1)] = Bc1Entry { ep, ix };
        write_bc1_color(&ep, ix, out);
    }
    Ok(())
}

fn rebuild_bc3(records: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    let mut history = [Bc3Entry::default(); HISTORY];
    let zero = Bc3Entry::default();
    for (i, (s, out)) in records
        .chunks_exact(24)
        .zip(dst.chunks_exact_mut(16))
        .enumerate()
    {
        let (ep_ref, ix_ref) = references_paired(s);
        let er = &pick(i, ep_ref, &history, &t.bc3, &zero).ok_or(Error("endpoint reference past the dictionary"))?.ep;
        let ir = pick(i, ix_ref, &history, &t.bc3, &zero).ok_or(Error("index reference past the dictionary"))?;
        // Colour lanes carry each channel's two endpoints together.
        let ep = [
            er[0].wrapping_add(zz_u8(s[14])) & 0x1f,
            er[1].wrapping_add(zz_u8(s[16])) & 0x3f,
            er[2].wrapping_add(zz_u8(s[18])) & 0x1f,
            er[3].wrapping_add(zz_u8(s[15])) & 0x1f,
            er[4].wrapping_add(zz_u8(s[17])) & 0x3f,
            er[5].wrapping_add(zz_u8(s[19])) & 0x1f,
            er[6].wrapping_add(zz_u8(s[4])),
            er[7].wrapping_add(zz_u8(s[5])),
        ];
        let ix_a = swar_add3(ir.ix_a, pairs_packed(&t.rank3a_pair, &s[6..14]));
        let ix_c = swar_add2(ir.ix_c, quads_packed(&t.rank3c_quad, &s[20..24]));
        history[i & (HISTORY - 1)] = Bc3Entry { ep, ix_a, ix_c };
        write_bc4_alpha(ep[6], ep[7], ix_a, &mut out[..8]);
        write_bc1_color(&ep[..6], ix_c, &mut out[8..]);
    }
    Ok(())
}

fn rebuild_bc4(records: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    let mut history = [Bc4Entry::default(); HISTORY];
    let zero = Bc4Entry::default();
    for (i, (s, out)) in records
        .chunks_exact(12)
        .zip(dst.chunks_exact_mut(8))
        .enumerate()
    {
        let (ep_ref, ix_ref) = references_unpaired(s);
        let er = &pick(i, ep_ref, &history, &t.bc4, &zero).ok_or(Error("endpoint reference past the dictionary"))?.ep;
        let ir = pick(i, ix_ref, &history, &t.bc4, &zero).ok_or(Error("index reference past the dictionary"))?.ix;
        let ep = [
            er[0].wrapping_add(zz_u8(s[2])),
            er[1].wrapping_add(zz_u8(s[3])),
        ];
        let ix = swar_add3(ir, pairs_packed(&t.rank4_pair, &s[4..12]));
        history[i & (HISTORY - 1)] = Bc4Entry { ep, ix };
        write_bc4_alpha(ep[0], ep[1], ix, out);
    }
    Ok(())
}

fn rebuild_bc5(records: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    let mut history = [Bc5Entry::default(); HISTORY];
    let zero = Bc5Entry::default();
    for (i, (s, out)) in records
        .chunks_exact(24)
        .zip(dst.chunks_exact_mut(16))
        .enumerate()
    {
        let (ep_ref, ix_ref) = references_paired(s);
        let er = &pick(i, ep_ref, &history, &t.bc5, &zero).ok_or(Error("endpoint reference past the dictionary"))?.ep;
        let ir = pick(i, ix_ref, &history, &t.bc5, &zero).ok_or(Error("index reference past the dictionary"))?;
        let ep = [
            er[0].wrapping_add(zz_u8(s[4])),
            er[1].wrapping_add(zz_u8(s[5])),
            er[2].wrapping_add(zz_u8(s[6])),
            er[3].wrapping_add(zz_u8(s[7])),
        ];
        let ix0 = swar_add3(ir.ix0, pairs_packed(&t.rank5_pair, &s[8..16]));
        let ix1 = swar_add3(ir.ix1, pairs_packed(&t.rank5_pair, &s[16..24]));
        history[i & (HISTORY - 1)] = Bc5Entry { ep, ix0, ix1 };
        write_bc4_alpha(ep[0], ep[1], ix0, &mut out[..8]);
        write_bc4_alpha(ep[2], ep[3], ix1, &mut out[8..]);
    }
    Ok(())
}

/// Little-endian bit writer for one 128-bit block, in two words. Bits past
/// the 128th are dropped.
#[derive(Default)]
struct Bits {
    lo: u64,
    hi: u64,
    at: u32,
}

impl Bits {
    #[inline(always)]
    fn put(&mut self, value: u64, n: u32) {
        if n > 0 {
            self.put_unmasked(value & ((1u64 << n) - 1), n);
        }
    }

    /// Writes `value`, whose bits at and above `n` (below 64) are zero.
    #[inline(always)]
    fn put_unmasked(&mut self, value: u64, n: u32) {
        let at = self.at;
        if at < 64 {
            self.lo |= value << at;
            self.hi |= (value >> 1) >> (63 - at);
        } else if at < 128 {
            self.hi |= value << (at - 64);
        }
        self.at = at + n;
    }

    #[inline(always)]
    fn write_to(&self, out: &mut [u8]) {
        out[..8].copy_from_slice(&self.lo.to_le_bytes());
        out[8..16].copy_from_slice(&self.hi.to_le_bytes());
    }
}

/// 16 signed indices from 8 bytes of nibble pairs (the first 6 bytes odd
/// bits first, the last 2 even bits first) plus the reference's, both
/// left-aligned to 16 bits at their own widths, back to `bits` bits. `bits`
/// is 1 to 16.
#[inline(always)]
fn decode_index_set(
    bytes: [u8; 8],
    bits: u8,
    ref_ix: &[i16; 16],
    ref_bits: u8,
    dst: &mut [i16; 16],
) {
    let sh = 16 - u32::from(bits);
    let mut raw = [0i16; 16];
    for (k, &b) in bytes.iter().enumerate() {
        let [even, odd] = NIBBLES[usize::from(b)];
        let (first, second) = if k < 6 { (odd, even) } else { (even, odd) };
        raw[2 * k] = i16::from(first);
        raw[2 * k + 1] = i16::from(second);
    }
    if ref_bits == 0 || ref_bits > 16 {
        for p in 0..16 {
            dst[p] = ((raw[p] as u16) << sh) as i16 >> sh;
        }
    } else if ref_bits == bits {
        for p in 0..16 {
            dst[p] = (((raw[p] as u16).wrapping_add(ref_ix[p] as u16) << sh) as i16) >> sh;
        }
    } else {
        let ref_sh = 16 - u32::from(ref_bits);
        for p in 0..16 {
            let sum = ((raw[p] as u16) << sh).wrapping_add((ref_ix[p] as u16) << ref_sh);
            dst[p] = (sum as i16) >> sh;
        }
    }
}

// BC7.

/// Public BC7 anchor indices: second subset of two; second and third of three.
const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// Endpoint bits of R G B A per mode (public), before p-bits and rotation.
const BC7_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];
/// Index bits of the primary and secondary sets per mode.
const BC7_INDEX: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];

fn pbits(mode: u16) -> bool {
    matches!(mode, 0 | 1 | 3 | 6 | 7)
}

/// Channel precisions: the p-bit is red's lowest bit; rotation swaps alpha
/// with the rotated channel.
fn bc7_precision(ctrl: u16) -> [u8; 4] {
    let (mode, rot) = (ctrl & 7, usize::from(ctrl >> 3 & 3));
    let mut p = BC7_BITS[usize::from(mode)];
    if rot != 0 {
        p.swap(3, rot - 1);
    } else if pbits(mode) {
        p[0] += 1;
    }
    p
}

thread_local! {
    /// Per-thread BC7 history ring, kept across calls so a texture request
    /// pays no allocation or zeroing for it. [`pick`] reads only slots
    /// written earlier in the same call (`1 <= r <= i`).
    static BC7_HISTORY: RefCell<Box<[(Bc7Ep, Bc7Ix); HISTORY]>> = RefCell::new(alloc_boxed_array());
    /// The same for BC6H.
    static BC6_HISTORY: RefCell<Box<[(Bc6Ep, Bc6Ix); HISTORY]>> = RefCell::new(alloc_boxed_array());
}

fn rebuild_bc7(records: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    BC7_HISTORY.with_borrow_mut(|history| rebuild_bc7_with(records, dst, t, history))
}

fn rebuild_bc7_with(
    records: &[u8],
    dst: &mut [u8],
    t: &Tables,
    history: &mut [(Bc7Ep, Bc7Ix); HISTORY],
) -> Result<(), Error> {
    let zero = (Bc7Ep::default(), Bc7Ix::default());
    let dict = &t.bc7;
    for (i, (s, block)) in records
        .chunks_exact(32)
        .zip(dst.chunks_exact_mut(16))
        .enumerate()
    {
        let (ep_ref, ix_ref) = references_paired(s);
        let meta = &t.ctrl7_meta[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if meta.ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let subsets = usize::from(meta.subsets);
        let prec = meta.prec;
        let columns = usize::from(meta.columns);
        let r = &pick(i, ep_ref, history, dict, &zero).ok_or(Error("endpoint reference past the dictionary"))?.0;
        let mut ep = Bc7Ep {
            ctrl: meta.ctrl,
            rows: [[0; 8]; 3],
        };
        // Rows the reference lacks build on its first row.
        let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
        let r1 = usize::from(common >= 2);
        let r2 = if common >= 3 { 2 } else { 0 };
        // The third subset's red and green share lanes with the alpha
        // columns of the first two, which three subsets do not have.
        let three = subsets == 3;
        let or0 = |v: u8| if three { 0 } else { v };
        let stored = [
            [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
            [
                s[12],
                s[13],
                s[14],
                s[15],
                s[16],
                s[17],
                or0(s[18]),
                or0(s[19]),
            ],
            [s[20], s[21], s[10], s[11], s[18], s[19], 0, 0],
        ];
        let base = [0, r1, r2];
        for c in 0..columns {
            let p = prec[c / 2];
            if p == 0 {
                continue;
            }
            let sh = 16 - u32::from(p);
            let mask = 0xffffu16 << sh;
            for row in 0..subsets {
                ep.rows[row][c] =
                    (r.rows[base[row]][c] & mask).wrapping_add(zz_u16(stored[row][c]) << sh);
            }
        }
        let bits = meta.idx_bits;
        let rx = &pick(i, ix_ref, history, dict, &zero).ok_or(Error("index reference past the dictionary"))?.1;
        let mut ix = Bc7Ix {
            bits,
            ix: [[0; 16]; 2],
        };
        if bits[0] != 0 {
            decode_index_set(
                [s[22], s[23], s[24], s[25], s[26], s[27], s[28], s[29]],
                bits[0],
                &rx.ix[0],
                rx.bits[0],
                &mut ix.ix[0],
            );
        }
        if bits[1] != 0 {
            decode_index_set(
                [s[12], s[13], s[14], s[15], s[16], s[17], s[20], s[21]],
                bits[1],
                &rx.ix[1],
                rx.bits[1],
                &mut ix.ix[1],
            );
        }
        // A set of 0 bits is never read back: a reference's 0 bits add nothing.
        let slot = &mut history[i & (HISTORY - 1)];
        slot.0 = ep;
        slot.1.bits = bits;
        for set in 0..2 {
            if bits[set] != 0 {
                slot.1.ix[set] = ix.ix[set];
            }
        }
        bc7_pack(&ep, &ix, meta, block);
    }
    Ok(())
}

#[inline(always)]
fn bc7_pack_indices(w: &mut Bits, ix: &[i16; 16], bits: u32, anchor_mask: u16) {
    let full = (1u64 << bits) - 1;
    for (p, &v) in ix.iter().enumerate() {
        let short = u32::from(anchor_mask >> p & 1);
        w.put_unmasked(u64::from(v as u16) & (full >> short), bits - short);
    }
}

#[inline(always)]
fn bc7_pack(ep: &Bc7Ep, ix: &Bc7Ix, meta: &Ctrl7Meta, out: &mut [u8]) {
    let subsets = usize::from(meta.subsets);
    let mut w = Bits {
        lo: u64::from(meta.header_bits),
        hi: 0,
        at: u32::from(meta.header_len),
    };
    for &ch in &meta.order {
        let ch = usize::from(ch);
        let p = u32::from(meta.prec[ch]);
        if p == 0 {
            continue;
        }
        let drop = u32::from(ch == 0 && meta.has_pbits);
        let shift = 16 - p + drop;
        for row in &ep.rows[..subsets] {
            w.put_unmasked(u64::from(row[2 * ch] >> shift), p - drop);
            w.put_unmasked(u64::from(row[2 * ch + 1] >> shift), p - drop);
        }
    }
    let sh0 = 16 - u32::from(meta.prec[0]);
    if meta.mode == 1 {
        for row in &ep.rows[..subsets] {
            w.put_unmasked(u64::from(row[0] >> sh0 & 1), 1);
        }
    } else if meta.has_pbits {
        for row in &ep.rows[..subsets] {
            w.put_unmasked(u64::from(row[0] >> sh0 & 1), 1);
            w.put_unmasked(u64::from(row[1] >> sh0 & 1), 1);
        }
    }
    let anchors = meta.anchor_mask;
    let [b0, b1] = ix.bits.map(u32::from);
    match meta.mode {
        4 => {
            bc7_pack_indices(&mut w, &ix.ix[1], b1, anchors);
            bc7_pack_indices(&mut w, &ix.ix[0], b0, anchors);
        }
        5 => {
            bc7_pack_indices(&mut w, &ix.ix[0], b0, anchors);
            bc7_pack_indices(&mut w, &ix.ix[1], b1, anchors);
        }
        _ => bc7_pack_indices(&mut w, &ix.ix[0], b0, anchors),
    }
    w.write_to(out);
}

// BC6H.

/// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14.
const BC6_BITS: [[u8; 4]; 15] = [
    [0; 4],
    [10, 5, 5, 5],
    [7, 6, 6, 6],
    [11, 5, 4, 4],
    [11, 4, 5, 4],
    [11, 4, 4, 5],
    [9, 5, 5, 5],
    [8, 6, 5, 5],
    [8, 5, 6, 5],
    [8, 5, 5, 6],
    [6, 6, 6, 6],
    [10, 10, 10, 10],
    [11, 9, 9, 9],
    [12, 8, 8, 8],
    [16, 4, 4, 4],
];
/// Mode code and its width, modes 1-14.
const BC6_CODE: [(u64, u32); 15] = [
    (0, 0),
    (0, 2),
    (1, 2),
    (2, 5),
    (6, 5),
    (10, 5),
    (14, 5),
    (18, 5),
    (22, 5),
    (26, 5),
    (30, 5),
    (3, 5),
    (7, 5),
    (11, 5),
    (15, 5),
];

/// A run of the public BC6H layout: `len` bits of channel `ch` (0-2; 3 is
/// the partition) of endpoint `ep`, from bit `first` up.
#[derive(Clone, Copy)]
struct Run {
    ch: u8,
    ep: u8,
    first: u8,
    len: u8,
}

const fn r(ch: u8, ep: u8, first: u8, len: u8) -> Run {
    Run { ch, ep, first, len }
}

const R: u8 = 0;
const G: u8 = 1;
const B: u8 = 2;
const D: Run = r(3, 0, 0, 5);

/// The header after the mode bits, per mode 1-14. Modes 13 and 14 write the
/// high base bits in ascending order (what the console's packer does).
#[rustfmt::skip]
const BC6_LAYOUT: [&[Run]; 15] = [
    &[],
    &[
        r(G, 2, 4, 1), r(B, 2, 4, 1), r(B, 3, 4, 1), r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(G, 2, 5, 1), r(G, 3, 4, 1), r(G, 3, 5, 1), r(R, 0, 0, 7), r(B, 3, 0, 1), r(B, 3, 1, 1),
        r(B, 2, 4, 1), r(G, 0, 0, 7), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 7),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 5), r(R, 0, 10, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(G, 3, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 5), r(G, 0, 10, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 0, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(G, 2, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(B, 2, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5),
        r(B, 0, 10, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 1, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(B, 3, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 9), r(B, 2, 4, 1), r(G, 0, 0, 9), r(G, 2, 4, 1), r(B, 0, 0, 9), r(B, 3, 4, 1),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(G, 3, 4, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 3, 2, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 3, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 5),
        r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 6),
        r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 0, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(G, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(G, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 6), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 6), r(G, 3, 4, 1), r(B, 3, 0, 1), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 6),
        r(G, 2, 5, 1), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 6), r(G, 3, 5, 1),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 10), r(G, 1, 0, 10), r(B, 1, 0, 10)],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 9), r(R, 0, 10, 1), r(G, 1, 0, 9),
        r(G, 0, 10, 1), r(B, 1, 0, 9), r(B, 0, 10, 1),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 8), r(R, 0, 10, 2), r(G, 1, 0, 8),
        r(G, 0, 10, 2), r(B, 1, 0, 8), r(B, 0, 10, 2),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 6), r(G, 1, 0, 4),
        r(G, 0, 10, 6), r(B, 1, 0, 4), r(B, 0, 10, 6),
    ],
];

fn bc6_index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

fn rebuild_bc6(records: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    BC6_HISTORY.with_borrow_mut(|history| rebuild_bc6_with(records, dst, t, history))
}

fn rebuild_bc6_with(
    records: &[u8],
    dst: &mut [u8],
    t: &Tables,
    history: &mut [(Bc6Ep, Bc6Ix); HISTORY],
) -> Result<(), Error> {
    let zero = (
        Bc6Ep::default(),
        Bc6Ix {
            mode: 11,
            ix: [0; 16],
        },
    );
    let dict = &t.bc6;
    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    for (i, (s, block)) in records
        .chunks_exact(32)
        .zip(dst.chunks_exact_mut(16))
        .enumerate()
    {
        let (ep_ref, ix_ref) = references_paired(s);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
        let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
        let r = &pick(i, ep_ref, history, dict, &zero).ok_or(Error("endpoint reference past the dictionary"))?.0;
        let mut ep = Bc6Ep::default();
        // Endpoint 0 at the base precision, the others per channel; the
        // reference is cut by the mask after the sum.
        let m0 = 0xffffu16 << shift[0];
        let m1 = [1, 2, 3].map(|k| 0xffffu16 << shift[k]);
        for c in 0..3 {
            ep.e[0][c] = r.e[0][c].wrapping_add(e0[c] << shift[0]) & m0;
            ep.e[1][c] = r.e[1][c].wrapping_add(e1[c] << shift[1 + c]) & m1[c];
        }
        if two {
            for c in 0..3 {
                let (e2, e3) = (z(s[16 + 2 * c].into()), z(s[17 + 2 * c].into()));
                ep.e[2][c] = r.e[2][c].wrapping_add(e2 << shift[1 + c]) & m1[c];
                ep.e[3][c] = r.e[3][c].wrapping_add(e3 << shift[1 + c]) & m1[c];
            }
        } else {
            for c in 0..3 {
                ep.e[2][c] = (ep.e[0][c] >> shift[0]) << shift[1];
            }
            ep.e[3] = ep.e[1];
        }
        let rx = &pick(i, ix_ref, history, dict, &zero).ok_or(Error("index reference past the dictionary"))?.1;
        let bits = bc6_index_bits(mode);
        let mut ix = Bc6Ix { mode, ix: [0; 16] };
        decode_index_set(
            [s[22], s[23], s[24], s[25], s[26], s[27], s[28], s[29]],
            bits,
            &rx.ix,
            bc6_index_bits(rx.mode),
            &mut ix.ix,
        );
        history[i & (HISTORY - 1)] = (ep, ix);
        // Fields: the working value has its top bit flipped.
        let field = |k: usize, c: usize| {
            let sh = if k == 0 { shift[0] } else { shift[1 + c] };
            u64::from((ep.e[k][c] ^ 0x8000) >> sh)
        };
        let (code, n) = BC6_CODE[usize::from(mode)];
        let mut w = Bits {
            lo: code,
            hi: 0,
            at: n,
        };
        let part = s[31] & 31;
        for run in BC6_LAYOUT[usize::from(mode)] {
            if run.ch == 3 {
                w.put_unmasked(part.into(), 5);
            } else {
                w.put(
                    field(run.ep.into(), run.ch.into()) >> run.first,
                    run.len.into(),
                );
            }
        }
        let anchors = if two {
            1u16 | 1 << ANCHOR2[usize::from(part)]
        } else {
            1
        };
        let bias = 1u16 << (bits - 1);
        for (p, &v) in ix.ix.iter().enumerate() {
            let n = u32::from(bits) - u32::from(anchors >> p & 1);
            w.put(u64::from((v as u16).wrapping_add(bias)), n);
        }
        w.write_to(block);
    }
    Ok(())
}

#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;
