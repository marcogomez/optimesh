//! A DEFLATE (RFC 1951) compressor whose output is byte-identical to the sdefl
//! library, so the vertex-cache tuner's compression-fitness scores match the
//! sizes that library would produce.
//!
//! The compressor emits dynamic-Huffman or stored blocks (never fixed-Huffman),
//! chooses matches with a hash-chain search plus one-step lazy evaluation at
//! levels 5 and up, builds its Huffman codes with the classic two-queue merge,
//! and caps their length with a demotion pass. All arithmetic is integer, so
//! the compressor is fully deterministic.

/// Fastest level: shortest hash chains, no lazy matching.
pub const LEVEL_MIN: u32 = 0;
/// The default level, and the one the vertex-cache tuner uses.
pub const LEVEL_DEFAULT: u32 = 5;
/// Slowest level: longest hash chains.
pub const LEVEL_MAX: u32 = 8;

const NIL: i32 = -1;
const MIN_MATCH: i32 = 4;
const MAX_MATCH: i32 = 258;
const WIN_SIZ: i32 = 1 << 15;
const WIN_MSK: i32 = WIN_SIZ - 1;
const HASH_BITS: u32 = 15;
const HASH_SIZ: usize = 1 << HASH_BITS;
const BLK_MAX: i32 = 256 * 1024;
const SEQ_SIZ: usize = (BLK_MAX as usize).div_ceil(3);
const SYM_MAX: usize = 288;
const OFF_MAX: usize = 32;
const PRE_MAX: usize = 19;
const SYM_BITS: u32 = 10;
const SYM_MSK: u32 = (1 << SYM_BITS) - 1;
const MAX_CODE_LEN: usize = 15;
const RAW_BLK_SIZE: i32 = 65535;
const LIT_LEN_CODES: usize = 14;
const OFF_CODES: usize = 15;
const PRE_CODES: usize = 7;
const EOB: usize = 256;

/// The compressed-size guarantee: output for `len` input bytes never exceeds
/// this many bytes.
pub fn bound(len: usize) -> usize {
    let len = len as i32;
    let max_blocks = 1 + (len + RAW_BLK_SIZE - 1) / RAW_BLK_SIZE;
    (5 * max_blocks + len + 1 + 4 + 8 + 3) as usize
}

/// One recorded block element: a literal run (`off >= 0`, `len` bytes starting
/// at `off`) or a match (`-off` is the distance, `len` the match length).
#[derive(Clone, Copy, Default)]
struct Seq {
    off: i32,
    len: i32,
}

/// Symbol frequencies, code words, and code lengths for one block's literal
/// and offset alphabets.
struct Codes {
    lit_freq: [u32; SYM_MAX],
    off_freq: [u32; OFF_MAX],
    lit_word: [u32; SYM_MAX],
    off_word: [u32; OFF_MAX],
    lit_len: [u8; SYM_MAX],
    off_len: [u8; OFF_MAX],
}

/// The compressor state: bit accumulator, hash chains, and per-block symbol
/// statistics.
struct Deflater {
    bits: u32,
    bitcnt: u32,
    tbl: Vec<i32>,
    prv: Vec<i32>,
    seq: Vec<Seq>,
    cod: Codes,
    out: Vec<u8>,
}

/// Floor of the base-2 logarithm, with `ilog2(0)` defined as 0.
fn ilog2(n: i32) -> i32 {
    if n == 0 {
        0
    } else {
        31 - (n as u32).leading_zeros() as i32
    }
}

/// The next power of two strictly greater than `n - 1`.
fn npow2(n: i32) -> i32 {
    1 << (ilog2(n - 1) + 1)
}

/// Reads the four bytes at `at` as a little-endian `u32`.
fn load32(input: &[u8], at: i32) -> u32 {
    let at = at as usize;
    u32::from_le_bytes(input[at..at + 4].try_into().expect("4 bytes in range"))
}

/// A 15-bit multiplicative hash of the four bytes at `at`, keying the
/// match-finder's hash chains.
fn hash32(input: &[u8], at: i32) -> u32 {
    load32(input, at).wrapping_mul(0x9E37_7989) >> (32 - HASH_BITS)
}

impl Deflater {
    /// A fresh compressor: empty bit accumulator, cleared hash table, and
    /// zeroed per-block symbol statistics.
    fn new() -> Deflater {
        Deflater {
            bits: 0,
            bitcnt: 0,
            tbl: vec![NIL; HASH_SIZ],
            prv: vec![0; WIN_SIZ as usize],
            seq: Vec::with_capacity(64),
            cod: Codes {
                lit_freq: [0; SYM_MAX],
                off_freq: [0; OFF_MAX],
                lit_word: [0; SYM_MAX],
                off_word: [0; OFF_MAX],
                lit_len: [0; SYM_MAX],
                off_len: [0; OFF_MAX],
            },
            out: Vec::new(),
        }
    }

    /// Appends `bitcnt` bits of `code` to the output stream, low bits first.
    fn put(&mut self, code: u32, bitcnt: u32) {
        self.bits |= code << self.bitcnt;
        self.bitcnt += bitcnt;
        while self.bitcnt >= 8 {
            self.out.push((self.bits & 0xFF) as u8);
            self.bits >>= 8;
            self.bitcnt -= 8;
        }
    }

    /// Appends `value` to the output as two little-endian bytes. Only used on a
    /// byte-aligned accumulator, so it writes whole bytes directly.
    fn put16(&mut self, value: u16) {
        self.out.push((value & 0xff) as u8);
        self.out.push((value >> 8) as u8);
    }
}

/// Sift-down over a 1-based heap stored in `heap[base..]`.
fn heap_sub(heap: &mut [u32], base: usize, len: usize, sub: usize) {
    let mut parent = sub;
    let value = heap[base + parent - 1];
    loop {
        let mut child = parent << 1;
        if child > len {
            break;
        }
        if child < len && heap[base + child] > heap[base + child - 1] {
            child += 1;
        }
        if value >= heap[base + child - 1] {
            break;
        }
        heap[base + parent - 1] = heap[base + child - 1];
        parent = child;
    }
    heap[base + parent - 1] = value;
}

/// Sorts `heap[base..base + n]` ascending: builds a max-heap, then repeatedly
/// swaps the root to the end and re-sifts the shrinking heap.
fn heap_sort(heap: &mut [u32], base: usize, n: usize) {
    let mut n = n;
    for sub in (1..=n >> 1).rev() {
        heap_sub(heap, base, n, sub);
    }
    while n >= 2 {
        heap.swap(base, base + n - 1);
        n -= 1;
        heap_sub(heap, base, n, 1);
    }
}

/// Buckets symbols by frequency (counting sort, heap-sorting the top bucket)
/// into `codes` as `sym | freq << 10` keys; zero-frequency symbols get length
/// 0. Returns the number of used symbols.
fn sort_symbols(sym_cnt: usize, freqs: &[u32], lens: &mut [u8], codes: &mut [u32]) -> usize {
    // Number of frequency buckets: sym_cnt rounded up to a multiple of four.
    let cnt_num = (sym_cnt + 3) & !3;
    let mut cnts = vec![0u32; cnt_num];

    for &freq in &freqs[..sym_cnt] {
        let idx = (freq as usize).min(cnt_num - 1);
        cnts[idx] += 1;
    }
    let mut used_sym = 0u32;
    for cnt in cnts.iter_mut().skip(1) {
        let n = *cnt;
        *cnt = used_sym;
        used_sym += n;
    }
    for sym in 0..sym_cnt {
        let freq = freqs[sym];
        if freq != 0 {
            let idx = (freq as usize).min(cnt_num - 1);
            codes[cnts[idx] as usize] = sym as u32 | (freq << SYM_BITS);
            cnts[idx] += 1;
        } else {
            lens[sym] = 0;
        }
    }
    let top = cnts[cnt_num - 2] as usize;
    let top_len = (cnts[cnt_num - 1] - cnts[cnt_num - 2]) as usize;
    heap_sort(codes, top, top_len);
    used_sym as usize
}

/// Merges the frequency-sorted leaves into a Huffman tree in place, linking
/// each node to its parent's slot index in the high bits.
fn build_tree(work: &mut [u32], sym_cnt: usize) {
    let mut i = 0usize;
    let mut b = 0usize;
    let mut e = 0usize;
    loop {
        let m = if i != sym_cnt && (b == e || (work[i] >> SYM_BITS) <= (work[b] >> SYM_BITS)) {
            i += 1;
            i - 1
        } else {
            b += 1;
            b - 1
        };
        let n = if i != sym_cnt && (b == e || (work[i] >> SYM_BITS) <= (work[b] >> SYM_BITS)) {
            i += 1;
            i - 1
        } else {
            b += 1;
            b - 1
        };

        let freq_shift = (work[m] & !SYM_MSK).wrapping_add(work[n] & !SYM_MSK);
        work[m] = (work[m] & SYM_MSK) | ((e as u32) << SYM_BITS);
        work[n] = (work[n] & SYM_MSK) | ((e as u32) << SYM_BITS);
        work[e] = (work[e] & SYM_MSK) | freq_shift;

        e += 1;
        if sym_cnt - e <= 1 {
            break;
        }
    }
}

/// Counts codes per length from the tree depths, demoting overlong codes to
/// respect `max_code_len`.
fn gen_len_counts(work: &mut [u32], root: usize, len_cnt: &mut [u32], max_code_len: usize) {
    for slot in len_cnt.iter_mut().take(max_code_len + 1) {
        *slot = 0;
    }
    len_cnt[1] = 2;

    work[root] &= SYM_MSK;
    for n in (0..root).rev() {
        let parent = (work[n] >> SYM_BITS) as usize;
        let depth = (work[parent] >> SYM_BITS) + 1;
        let mut len = depth as usize;

        work[n] = (work[n] & SYM_MSK) | (depth << SYM_BITS);
        if len >= max_code_len {
            len = max_code_len;
            loop {
                len -= 1;
                if len_cnt[len] != 0 {
                    break;
                }
            }
        }
        len_cnt[len] -= 1;
        len_cnt[len + 1] += 2;
    }
}

/// Assigns canonical code words from the per-length counts. Zero-length
/// symbols share the `nxt[0]` counter; their "codes" are never emitted (a
/// zero-length reverse shifts them out entirely).
fn gen_codes(
    work: &mut [u32],
    lens: &mut [u8],
    len_cnt: &[u32],
    max_code_word_len: usize,
    sym_cnt: usize,
) {
    let mut i = 0usize;
    for len in (1..=max_code_word_len).rev() {
        for _ in 0..len_cnt[len] {
            lens[(work[i] & SYM_MSK) as usize] = len as u8;
            i += 1;
        }
    }
    let mut nxt = [0u32; MAX_CODE_LEN + 1];
    for len in 2..=max_code_word_len {
        nxt[len] = (nxt[len - 1] + len_cnt[len - 1]) << 1;
    }
    for sym in 0..sym_cnt {
        let len = lens[sym] as usize;
        work[sym] = nxt[len];
        nxt[len] += 1;
    }
}

/// Reverses the low `n` bits of a code word (DEFLATE stores codes msb-first).
fn reverse_bits(c: u32, n: u8) -> u32 {
    let mut c = c;
    c = ((c & 0x5555) << 1) | ((c & 0xAAAA) >> 1);
    c = ((c & 0x3333) << 2) | ((c & 0xCCCC) >> 2);
    c = ((c & 0x0F0F) << 4) | ((c & 0xF0F0) >> 4);
    c = ((c & 0x00FF) << 8) | ((c & 0xFF00) >> 8);
    c >> (16 - n as u32)
}

/// Builds a length-limited canonical Huffman code for `num_syms` symbols in
/// place (the `codes` array doubles as the tree work area).
fn huff(lens: &mut [u8], codes: &mut [u32], freqs: &[u32], num_syms: usize, max_code_len: usize) {
    let used_syms = sort_symbols(num_syms, freqs, lens, codes);
    if used_syms == 0 {
        return;
    }
    if used_syms == 1 {
        // DEFLATE needs at least two codes, so a single-symbol alphabet emits
        // two length-1 codes: the used symbol and symbol 0 (or symbol 1 when the
        // used symbol is itself 0).
        let s = (codes[0] & SYM_MSK) as usize;
        let i = if s != 0 { s } else { 1 };
        codes[0] = 0;
        lens[0] = 1;
        codes[i] = 1;
        lens[i] = 1;
        return;
    }
    build_tree(codes, used_syms);
    let mut len_cnt = [0u32; MAX_CODE_LEN + 1];
    gen_len_counts(codes, used_syms - 2, &mut len_cnt, max_code_len);
    gen_codes(codes, lens, &len_cnt, max_code_len, num_syms);
    for c in 0..num_syms {
        codes[c] = reverse_bits(codes[c], lens[c]);
    }
}

/// The run-length encoding of the literal and offset code lengths, as items of
/// `symbol | extra << 5`, plus the trimmed alphabet sizes.
struct Precode {
    items: Vec<u32>,
    lit: usize,
    off: usize,
}

/// Run-length encodes the trimmed literal/length and offset code-length arrays
/// into precode items (symbol 16 repeats the previous length, 17 and 18 repeat
/// zero), tallying each item's frequency. Returns the items and alphabet sizes.
fn precode(freqs: &mut [u32; PRE_MAX], litlen: &[u8; SYM_MAX], offlen: &[u8; OFF_MAX]) -> Precode {
    let mut lit = SYM_MAX;
    while lit > 257 && litlen[lit - 1] == 0 {
        lit -= 1;
    }
    let mut off = OFF_MAX;
    while off > 1 && offlen[off - 1] == 0 {
        off -= 1;
    }

    let mut lens = Vec::with_capacity(lit + off);
    lens.extend_from_slice(&litlen[..lit]);
    lens.extend_from_slice(&offlen[..off]);
    let total = lens.len();

    let mut items = Vec::with_capacity(SYM_MAX + OFF_MAX);
    let mut run_start = 0usize;
    loop {
        let len = lens[run_start] as u32;
        let mut run_end = run_start;
        loop {
            run_end += 1;
            if run_end == total || len != lens[run_end] as u32 {
                break;
            }
        }
        if len == 0 {
            while run_end - run_start >= 11 {
                let n = (run_end - run_start - 11) as u32;
                let xbits = n.min(0x7f);
                freqs[18] += 1;
                items.push(18 | (xbits << 5));
                run_start += 11 + xbits as usize;
            }
            if run_end - run_start >= 3 {
                let n = (run_end - run_start - 3) as u32;
                let xbits = n.min(0x7);
                freqs[17] += 1;
                items.push(17 | (xbits << 5));
                run_start += 3 + xbits as usize;
            }
        } else if run_end - run_start >= 4 {
            freqs[len as usize] += 1;
            items.push(len);
            run_start += 1;
            loop {
                let xbits = ((run_end - run_start - 3) as u32).min(0x03);
                items.push(16 | (xbits << 5));
                run_start += 3 + xbits as usize;
                freqs[16] += 1;
                if run_end - run_start < 3 {
                    break;
                }
            }
        }
        while run_start != run_end {
            freqs[len as usize] += 1;
            items.push(len);
            run_start += 1;
        }
        if run_start == total {
            break;
        }
    }

    Precode { items, lit, off }
}

/// The length and distance slot assignment for one match.
struct MatchCodes {
    ls: usize,
    lc: usize,
    dc: usize,
    dx: u32,
}

/// Maps a match length (0 to 258) to its DEFLATE length slot; the
/// literal/length symbol is `257 + slot`.
#[rustfmt::skip]
const LSLOT: [u8; 259] = [
    0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12,
    12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 16,
    16, 16, 16, 17, 17, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18,
    18, 19, 19, 19, 19, 19, 19, 19, 19, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    20, 20, 20, 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22,
    22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23,
    23, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24,
    24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25,
    25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25,
    25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 26, 26, 26, 26, 26, 26, 26,
    26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26,
    26, 26, 26, 26, 26, 26, 26, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27,
    27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27,
    27, 27, 28,
];

/// Per distance extra-bit count, the largest distance still in the lower of the
/// two distance slots that share that count.
const DXMAX: [i32; 14] = [
    0, 6, 12, 24, 48, 96, 192, 384, 768, 1536, 3072, 6144, 12288, 24576,
];

/// Maps a match's `dist` and `len` to their DEFLATE slots: `ls` the length
/// slot, `lc` the literal/length symbol, `dc` the distance symbol, and `dx` the
/// number of distance extra bits.
fn match_codes(dist: i32, len: i32) -> MatchCodes {
    debug_assert!(len <= MAX_MATCH && dist <= WIN_SIZ);
    let ls = LSLOT[len as usize] as usize;
    let dx = ilog2(npow2(dist) >> 2) as u32;
    let dc = if dx != 0 {
        (((dx + 1) << 1) as i32 + i32::from(dist > DXMAX[dx as usize])) as usize
    } else {
        (dist - 1) as usize
    };
    MatchCodes {
        ls,
        lc: 257 + ls,
        dc,
        dx,
    }
}

/// Whether the block is cheaper as dynamic Huffman or stored bytes.
fn dynamic_beats_stored(
    cod: &Codes,
    blk_len: i32,
    pre_item_len: usize,
    pre_freq: &[u32; PRE_MAX],
    pre_len: &[u8; PRE_MAX],
) -> bool {
    const X_PRE_BITS: [u32; PRE_MAX] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 7];
    #[rustfmt::skip]
    const X_LEN_BITS: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    #[rustfmt::skip]
    const X_OFF_BITS: [u32; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

    let mut dyn_cost: u32 = 5 + 5 + 4 + 3 * pre_item_len as u32;
    for sym in 0..PRE_MAX {
        dyn_cost += pre_freq[sym] * (X_PRE_BITS[sym] + pre_len[sym] as u32);
    }
    for sym in 0..256 {
        dyn_cost += cod.lit_freq[sym] * cod.lit_len[sym] as u32;
    }
    dyn_cost += cod.lit_len[EOB] as u32;
    for sym in 257..286 {
        dyn_cost += cod.lit_freq[sym] * (X_LEN_BITS[sym - 257] + cod.lit_len[sym] as u32);
    }
    for (sym, &xbits) in X_OFF_BITS.iter().enumerate() {
        dyn_cost += cod.off_freq[sym] * (xbits + cod.off_len[sym] as u32);
    }

    let fix_cost =
        8 * (5 * ((blk_len + RAW_BLK_SIZE - 1) / RAW_BLK_SIZE) as u32 + blk_len as u32 + 1 + 2);
    dyn_cost < fix_cost
}

impl Deflater {
    /// Writes one match: the length symbol and its extra bits, then the distance
    /// symbol and its extra bits.
    fn emit_match(&mut self, dist: i32, len: i32) {
        #[rustfmt::skip]
        const LXN: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
            4, 4, 4, 4, 5, 5, 5, 5, 0];
        #[rustfmt::skip]
        const LMIN: [i32; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43,
            51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
        #[rustfmt::skip]
        const DMIN: [i32; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257,
            385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];

        let cod = match_codes(dist, len);
        self.put(self.cod.lit_word[cod.lc], self.cod.lit_len[cod.lc] as u32);
        self.put((len - LMIN[cod.ls]) as u32, LXN[cod.ls]);
        self.put(self.cod.off_word[cod.dc], self.cod.off_len[cod.dc] as u32);
        self.put((dist - DMIN[cod.dc]) as u32, cod.dx);
    }

    /// Emits one block (stored or dynamic Huffman) covering
    /// `input[blk_begin..blk_end]` from the recorded sequences, then resets the
    /// per-block statistics.
    fn flush(&mut self, is_last: bool, input: &[u8], blk_begin: i32, blk_end: i32) {
        const PERM: [usize; PRE_MAX] = [
            16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
        ];

        let mut blk_len = blk_end - blk_begin;
        let mut pre_codes = [0u32; PRE_MAX];
        let mut pre_lens = [0u8; PRE_MAX];
        let mut pre_freqs = [0u32; PRE_MAX];

        self.cod.lit_freq[EOB] += 1;
        huff(
            &mut self.cod.lit_len,
            &mut self.cod.lit_word,
            &self.cod.lit_freq,
            SYM_MAX,
            LIT_LEN_CODES,
        );
        huff(
            &mut self.cod.off_len,
            &mut self.cod.off_word,
            &self.cod.off_freq,
            OFF_MAX,
            OFF_CODES,
        );
        let pre = precode(&mut pre_freqs, &self.cod.lit_len, &self.cod.off_len);
        huff(
            &mut pre_lens,
            &mut pre_codes,
            &pre_freqs,
            PRE_MAX,
            PRE_CODES,
        );
        let mut item_cnt = PRE_MAX;
        while item_cnt > 4 && pre_lens[PERM[item_cnt - 1]] == 0 {
            item_cnt -= 1;
        }

        if dynamic_beats_stored(&self.cod, blk_len, item_cnt, &pre_freqs, &pre_lens) {
            self.put(u32::from(is_last), 1);
            self.put(0x02, 2);
            self.put((pre.lit - 257) as u32, 5);
            self.put((pre.off - 1) as u32, 5);
            self.put((item_cnt - 4) as u32, 4);
            for i in 0..item_cnt {
                self.put(pre_lens[PERM[i]] as u32, 3);
            }
            for &item in &pre.items {
                let sym = (item & 0x1F) as usize;
                self.put(pre_codes[sym], pre_lens[sym] as u32);
                match sym {
                    0..=15 => {}
                    16 => self.put(item >> 5, 2),
                    17 => self.put(item >> 5, 3),
                    _ => self.put(item >> 5, 7),
                }
            }
            let seqs = std::mem::take(&mut self.seq);
            for seq in &seqs {
                if seq.off >= 0 {
                    for j in 0..seq.len {
                        let c = input[(seq.off + j) as usize] as usize;
                        self.put(self.cod.lit_word[c], self.cod.lit_len[c] as u32);
                    }
                } else {
                    self.emit_match(-seq.off, seq.len);
                }
            }
            self.seq = seqs;
            self.put(self.cod.lit_word[EOB], self.cod.lit_len[EOB] as u32);
        } else {
            let n = (blk_len + RAW_BLK_SIZE - 1) / RAW_BLK_SIZE;
            for i in 0..n {
                let fin = is_last && i + 1 == n;
                let amount = blk_len.min(RAW_BLK_SIZE);
                self.put(u32::from(fin), 1);
                self.put(0x00, 2);
                if self.bitcnt != 0 {
                    self.put(0x00, 8 - self.bitcnt);
                }
                self.put16(amount as u16);
                self.put16(!(amount as u16));
                let from = (blk_begin + i * RAW_BLK_SIZE) as usize;
                self.out
                    .extend_from_slice(&input[from..from + amount as usize]);
                blk_len -= amount;
            }
        }

        self.cod.lit_freq = [0; SYM_MAX];
        self.cod.off_freq = [0; OFF_MAX];
        self.seq.clear();
    }

    /// Records a literal run of `len` bytes starting at `off` in the input.
    fn record_literals(&mut self, off: i32, len: i32) {
        debug_assert!(self.seq.len() + 2 < SEQ_SIZ);
        self.seq.push(Seq { off, len });
    }

    /// Records a match (distance `off`, length `len`) and tallies its length and
    /// distance symbols into the block's frequency counts.
    fn record_match(&mut self, off: i32, len: i32) {
        self.seq.push(Seq { off: -off, len });
        let cod = match_codes(off, len);
        self.cod.lit_freq[cod.lc] += 1;
        self.cod.off_freq[cod.dc] += 1;
    }
}

/// The best match found so far: distance `off` and length `len` (both 0 when
/// none has been found).
#[derive(Default)]
struct Match {
    off: i32,
    len: i32,
}

/// Walks the hash chain at `p` looking for the longest match up to
/// `max_match`, stopping after `chain_len` links.
fn find_match(
    m: &mut Match,
    s: &Deflater,
    mut chain_len: i32,
    max_match: i32,
    input: &[u8],
    p: i32,
) {
    let mut i = s.tbl[hash32(input, p) as usize];
    let limit = if p - WIN_SIZ < NIL { NIL } else { p - WIN_SIZ };

    while i > limit {
        if input[(i + m.len) as usize] == input[(p + m.len) as usize]
            && load32(input, i) == load32(input, p)
        {
            let mut n = MIN_MATCH;
            while n < max_match && input[(i + n) as usize] == input[(p + n) as usize] {
                n += 1;
            }
            if n > m.len {
                m.len = n;
                m.off = p - i;
                if n == max_match {
                    break;
                }
            }
        }
        chain_len -= 1;
        if chain_len == 0 {
            break;
        }
        i = s.prv[(i & WIN_MSK) as usize];
    }
}

/// Compresses `input` as a raw DEFLATE stream. `level` selects the hash-chain
/// depth and lazy matching (see [`LEVEL_MIN`]..=[`LEVEL_MAX`]).
pub fn deflate(input: &[u8], level: u32) -> Vec<u8> {
    let mut s = Deflater::new();
    compress_into(&mut s, input, level);
    s.out
}

/// Compresses `input` as a zlib (RFC 1950) stream: a two-byte header, the raw
/// DEFLATE stream, and the big-endian Adler-32 of the input.
pub fn zlib_deflate(input: &[u8], level: u32) -> Vec<u8> {
    let mut s = Deflater::new();
    s.put(0x78, 8);
    s.put(0x01, 8);
    compress_into(&mut s, input, level);

    let a = adler32(1, input);
    for p in 0..4 {
        s.out.push((a >> (24 - p * 8)) as u8);
    }
    s.out
}

/// Runs the block-splitting compression loop over `input`: finds matches, emits
/// literals and matches into per-block sequences, flushes each block, and pads
/// the final partial byte.
fn compress_into(s: &mut Deflater, input: &[u8], level: u32) {
    assert!(level <= LEVEL_MAX, "sdefl level must be 0..=8");
    const PREF: [i32; 9] = [8, 10, 14, 24, 30, 48, 65, 96, 130];
    let max_chain = if level < 8 { 1 << (level + 1) } else { 1 << 13 };
    let in_len = input.len() as i32;
    let lvl = level as usize;

    let mut i = 0i32;
    let mut litlen = 0i32;
    loop {
        let blk_begin = i;
        let blk_end = (i + BLK_MAX).min(in_len);
        while i < blk_end {
            let mut m = Match::default();
            let left = blk_end - i;
            let max_match = left.min(MAX_MATCH);
            let nice_match = PREF[lvl].min(max_match);
            let mut run = 1i32;
            let mut inc = 1i32;

            if max_match > MIN_MATCH {
                find_match(&mut m, s, max_chain, max_match, input, i);
            }
            if lvl >= 5 && m.len >= MIN_MATCH && m.len + 1 < nice_match {
                // Lazy evaluation: a longer match one byte ahead wins, and the
                // current position is emitted as a literal instead.
                let mut m2 = Match::default();
                find_match(&mut m2, s, max_chain, m.len + 1, input, i + 1);
                if m2.len > m.len {
                    m.len = 0;
                }
            }
            if m.len >= MIN_MATCH {
                if litlen != 0 {
                    s.record_literals(i - litlen, litlen);
                    litlen = 0;
                }
                s.record_match(m.off, m.len);
                if lvl < 2 && m.len >= nice_match {
                    inc = m.len;
                } else {
                    run = m.len;
                }
            } else {
                s.cod.lit_freq[input[i as usize] as usize] += 1;
                litlen += 1;
            }
            let run_inc = run * inc;
            if in_len - (i + run_inc) > MIN_MATCH {
                while run > 0 {
                    let h = hash32(input, i) as usize;
                    s.prv[(i & WIN_MSK) as usize] = s.tbl[h];
                    s.tbl[h] = i;
                    i += inc;
                    run -= 1;
                }
            } else {
                i += run_inc;
            }
        }
        if litlen != 0 {
            s.record_literals(i - litlen, litlen);
            litlen = 0;
        }
        s.flush(blk_end == in_len, input, blk_begin, blk_end);
        if i >= in_len {
            break;
        }
    }
    if s.bitcnt != 0 {
        s.put(0x00, 8 - s.bitcnt);
    }
}

/// The Adler-32 checksum of `input`, continued from `seed`, for the zlib
/// trailer. The inner loop defers the modulo until each 5552-byte chunk, the
/// largest run that cannot overflow the 32-bit accumulators.
fn adler32(seed: u32, input: &[u8]) -> u32 {
    const ADLER_MOD: u32 = 65521;
    let mut s1 = seed & 0xffff;
    let mut s2 = seed >> 16;
    for chunk in input.chunks(5552) {
        for &byte in chunk {
            s1 += byte as u32;
            s2 += s1;
        }
        s1 %= ADLER_MOD;
        s2 %= ADLER_MOD;
    }
    (s2 << 16) + s1
}

#[cfg(all(test, feature = "oracle"))]
#[allow(unsafe_code)]
mod oracle_tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    // The C reference's sdefl entry points, linked in as the oracle: the
    // compressed-size bound, then raw DEFLATE and the zlib-wrapped variant,
    // which write into `out` and return the byte count written.
    extern "C" {
        fn tools_sdefl_bound(len: i32) -> i32;
        fn tools_sdeflate(out: *mut u8, input: *const u8, n: i32, lvl: i32) -> i32;
        fn tools_zsdeflate(out: *mut u8, input: *const u8, n: i32, lvl: i32) -> i32;
    }

    /// Buffers with varied redundancy: random bytes, byte runs, repeated
    /// phrases, small-alphabet noise, and encoded meshopt index streams.
    fn test_buffer(rng: &mut ChaCha8Rng, kind: u32, len: usize) -> Vec<u8> {
        match kind {
            0 => (0..len).map(|_| rng.gen()).collect(),
            1 => {
                let mut v = Vec::with_capacity(len);
                while v.len() < len {
                    let run = rng.gen_range(1..300).min(len - v.len());
                    let byte: u8 = rng.gen();
                    v.extend(std::iter::repeat_n(byte, run));
                }
                v
            }
            2 => {
                let phrase: Vec<u8> = (0..rng.gen_range(4..40)).map(|_| rng.gen()).collect();
                let mut v = Vec::with_capacity(len);
                while v.len() < len {
                    if rng.gen_bool(0.7) {
                        let take = phrase.len().min(len - v.len());
                        v.extend_from_slice(&phrase[..take]);
                    } else {
                        v.push(rng.gen());
                    }
                }
                v
            }
            3 => (0..len).map(|_| rng.gen_range(b'a'..=b'h')).collect(),
            _ => {
                let tris = (len / 12).max(1);
                let indices: Vec<u32> = (0..tris * 3)
                    .map(|k| (k as u32 / 3 + rng.gen_range(0..4)) % (tris as u32 + 1))
                    .collect();
                let mut out =
                    vec![
                        0u8;
                        optimesh::indexcodec::encode_index_buffer_bound(indices.len(), tris + 4)
                    ];
                let n = optimesh::indexcodec::encode_index_buffer(&mut out, &indices);
                out.truncate(n);
                out
            }
        }
    }

    /// The compressed-size bound agrees with the oracle over a spread of lengths.
    #[test]
    fn bound_matches_oracle() {
        for len in [0usize, 1, 100, 65535, 65536, 262144, 1 << 20] {
            let want = unsafe { tools_sdefl_bound(len as i32) };
            assert_eq!(bound(len), want as usize, "bound({len})");
        }
    }

    /// Raw DEFLATE output is byte-identical to the oracle across buffer kinds,
    /// sizes, and levels.
    #[test]
    fn deflate_matches_oracle() {
        let _guard = crate::oracle_lock();
        let mut rng = ChaCha8Rng::seed_from_u64(5000);
        for iter in 0..600 {
            let kind = rng.gen_range(0..5);
            let len = match rng.gen_range(0..4) {
                0 => rng.gen_range(0..64),
                1 => rng.gen_range(64..4096),
                2 => rng.gen_range(4096..70000),
                _ => rng.gen_range(200_000..300_000),
            };
            let data = test_buffer(&mut rng, kind, len);
            let level = rng.gen_range(0..=8);

            let got = deflate(&data, level);
            let mut want = vec![0u8; bound(data.len())];
            let n = unsafe {
                tools_sdeflate(
                    want.as_mut_ptr(),
                    data.as_ptr(),
                    data.len() as i32,
                    level as i32,
                )
            };
            assert_eq!(
                got,
                want[..n as usize],
                "deflate kind={kind} len={len} level={level} (iter {iter})"
            );
        }
    }

    /// The zlib wrapper (header, stream, and Adler-32 trailer) is byte-identical
    /// to the oracle.
    #[test]
    fn zlib_deflate_matches_oracle() {
        let _guard = crate::oracle_lock();
        let mut rng = ChaCha8Rng::seed_from_u64(5001);
        for _ in 0..200 {
            let kind = rng.gen_range(0..5);
            let len = rng.gen_range(0..20000);
            let data = test_buffer(&mut rng, kind, len);
            let level = rng.gen_range(0..=8);

            let got = zlib_deflate(&data, level);
            let mut want = vec![0u8; bound(data.len())];
            let n = unsafe {
                tools_zsdeflate(
                    want.as_mut_ptr(),
                    data.as_ptr(),
                    data.len() as i32,
                    level as i32,
                )
            };
            assert_eq!(
                got,
                want[..n as usize],
                "zlib kind={kind} len={len} level={level}"
            );
        }
    }
}
