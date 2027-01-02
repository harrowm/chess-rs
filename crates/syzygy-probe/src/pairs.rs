//! Safe-Rust Syzygy compressed stream (`PairsData`) parser and partial Huffman/Re-Pair decoder.
//!
//! Supports both lock-free positioned disk reads (`FileExt::read_at` / `seek_read`) and in-memory
//! byte slices (`Arc<[u8]>`) with zero `unsafe` code and complete bounds/cycle validation.

use std::fs::File;
use std::sync::Arc;

use crate::types::SyzygyError;

/// Backing byte source for a loaded Syzygy `.rtbw` or `.rtbz` table.
#[derive(Debug, Clone)]
pub(crate) enum TableSource {
    /// Entire file held in memory.
    Memory(Arc<[u8]>),
    /// Open file handle read via safe, lock-free positioned I/O.
    Disk { file: Arc<File>, len: u64 },
}

impl TableSource {
    /// Total length of the tablebase file in bytes.
    #[inline]
    pub(crate) fn len(&self) -> u64 {
        match self {
            Self::Memory(buf) => buf.len() as u64,
            Self::Disk { len, .. } => *len,
        }
    }

    /// Reads exactly `buf.len()` bytes starting at `offset` (fails with `CorruptTable` if out of bounds).
    pub(crate) fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), SyzygyError> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| SyzygyError::CorruptTable("file offset overflow".into()))?;
        if end > self.len() {
            return Err(SyzygyError::CorruptTable(format!(
                "unexpected EOF reading {} bytes at offset {offset} (file len {})",
                buf.len(),
                self.len()
            )));
        }
        match self {
            Self::Memory(data) => {
                let start = usize::try_from(offset)
                    .map_err(|_| SyzygyError::CorruptTable("offset exceeds usize".into()))?;
                let stop = start
                    .checked_add(buf.len())
                    .ok_or_else(|| SyzygyError::CorruptTable("slice overflow".into()))?;
                buf.copy_from_slice(&data[start..stop]);
                Ok(())
            }
            Self::Disk { file, .. } => read_file_exact_at(file, offset, buf),
        }
    }

    /// Reads up to `buf.len()` bytes starting at `offset`, zero-padding any tail past EOF.
    ///
    /// Returns an error if `offset >= self.len()`.
    pub(crate) fn read_clamped_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), SyzygyError> {
        let total = self.len();
        if offset >= total {
            return Err(SyzygyError::CorruptTable(format!(
                "block offset {offset} past EOF ({total})"
            )));
        }
        let avail = (total - offset).min(buf.len() as u64) as usize;
        self.read_exact_at(offset, &mut buf[..avail])?;
        buf[avail..].fill(0);
        Ok(())
    }

    /// Reads a single byte at `offset`.
    #[inline]
    pub(crate) fn read_u8(&self, offset: u64) -> Result<u8, SyzygyError> {
        let mut b = [0u8; 1];
        self.read_exact_at(offset, &mut b)?;
        Ok(b[0])
    }

    /// Reads a little-endian `u16` at `offset`.
    #[inline]
    pub(crate) fn read_le_u16(&self, offset: u64) -> Result<u16, SyzygyError> {
        let mut b = [0u8; 2];
        self.read_exact_at(offset, &mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    /// Reads a little-endian `u32` at `offset`.
    #[inline]
    pub(crate) fn read_le_u32(&self, offset: u64) -> Result<u32, SyzygyError> {
        let mut b = [0u8; 4];
        self.read_exact_at(offset, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }
}

#[cfg(unix)]
fn read_file_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<(), SyzygyError> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(SyzygyError::CorruptTable(
                "unexpected EOF in read_at".into(),
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(windows)]
fn read_file_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<(), SyzygyError> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(SyzygyError::CorruptTable(
                "unexpected EOF in seek_read".into(),
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

/// Decoded metadata for one compressed Syzygy subtable (either constant or Huffman + Re-Pair).
#[derive(Debug, Clone)]
pub(crate) enum PairsData {
    /// Constant subtable where every position yields the same value (`flags & 0x80 != 0`).
    Constant(u16),
    /// Compressed Huffman + Re-Pair subtable.
    Compressed(Box<CompressedPairs>),
}

/// Parsed Huffman + Re-Pair symbol tables and block-index offsets for a compressed subtable.
#[derive(Debug, Clone)]
pub(crate) struct CompressedPairs {
    /// Log2 of compressed block byte size (`block_bytes = 1 << block_size`).
    pub(crate) block_size: u8,
    /// Log2 of sparse index stride (`1 << idx_bits` positions per index entry).
    pub(crate) idx_bits: u8,
    /// Minimum Huffman code length in bits (`1..=32`).
    pub(crate) min_len: u8,
    /// Canonical Huffman first symbol index for each bit length `min_len ..= max_len`.
    pub(crate) offsets: Vec<u16>,
    /// Left-justified 64-bit canonical Huffman base codes for each bit length.
    pub(crate) base: Vec<u64>,
    /// Re-Pair grammar expansion length minus 1 (`0` = terminal symbol).
    pub(crate) sym_len: Vec<u8>,
    /// Raw 3-byte-per-symbol Re-Pair pattern table (`3 * num_syms` bytes).
    pub(crate) sym_pat: Vec<u8>,
    /// Number of symbols (`<= 4095`).
    pub(crate) num_syms: u32,
    /// Total number of compressed blocks (including padding entries in `size_table`).
    pub(crate) num_blocks: u32,
    /// Actual number of compressed blocks present in the data section.
    pub(crate) real_num_blocks: u32,
    /// File byte offset of the sparse 6-byte-per-entry `index_table`.
    pub(crate) index_table_offset: u64,
    /// Number of 6-byte entries in `index_table`.
    pub(crate) num_indices: u64,
    /// File byte offset of the 2-byte-per-block `size_table`.
    pub(crate) size_table_offset: u64,
    /// File byte offset of the 64-byte-aligned compressed `data` section.
    pub(crate) data_offset: u64,
}

/// Section byte sizes returned alongside a parsed [`PairsData`] header.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PairsSectionSizes {
    /// Byte length of `index_table` (`6 * num_indices`).
    pub(crate) index_bytes: u64,
    /// Byte length of `size_table` (`2 * num_blocks`).
    pub(crate) size_bytes: u64,
    /// Byte length of compressed block `data` (`real_num_blocks << block_size`).
    pub(crate) data_bytes: u64,
}

/// Maximum allowed `block_size` (`1 << 16 = 64 KiB` — standard Syzygy uses `5..=10`).
const MAX_BLOCK_SIZE: u8 = 16;

/// Parses one `PairsData` header starting at `*cursor`, advancing `*cursor` past the symbol table.
pub(crate) fn parse_pairs_header(
    src: &TableSource,
    cursor: &mut u64,
    tb_size: u64,
    is_wdl: bool,
) -> Result<(PairsData, PairsSectionSizes, u8), SyzygyError> {
    let flags = src.read_u8(*cursor)?;
    if (flags & 0x80) != 0 {
        let val = if is_wdl {
            u16::from(src.read_u8(*cursor + 1)?)
        } else {
            0
        };
        *cursor += 2;
        return Ok((
            PairsData::Constant(val),
            PairsSectionSizes::default(),
            flags,
        ));
    }

    let mut hdr = [0u8; 10];
    src.read_exact_at(*cursor, &mut hdr)?;
    let block_size = hdr[1];
    let idx_bits = hdr[2];
    let extra_blocks = u32::from(hdr[3]);
    let real_num_blocks = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let max_len = hdr[8];
    let min_len = hdr[9];

    if block_size > MAX_BLOCK_SIZE {
        return Err(SyzygyError::CorruptTable(format!(
            "invalid Syzygy block_size {block_size}"
        )));
    }
    if idx_bits == 0 || idx_bits >= 63 {
        return Err(SyzygyError::CorruptTable(format!(
            "invalid Syzygy idx_bits {idx_bits}"
        )));
    }
    if min_len == 0 || max_len > 32 || min_len > max_len {
        return Err(SyzygyError::CorruptTable(format!(
            "invalid Huffman length range {min_len}..={max_len}"
        )));
    }

    let num_blocks = real_num_blocks
        .checked_add(extra_blocks)
        .ok_or_else(|| SyzygyError::CorruptTable("num_blocks overflow".into()))?;
    if num_blocks == 0 || real_num_blocks == 0 {
        return Err(SyzygyError::CorruptTable(
            "zero blocks in compressed table".into(),
        ));
    }

    let h = usize::from(max_len - min_len) + 1;
    let offsets_off = *cursor + 10;
    let mut offsets_raw = vec![0u8; 2 * h];
    src.read_exact_at(offsets_off, &mut offsets_raw)?;
    let mut offsets = Vec::with_capacity(h);
    for chunk in offsets_raw.as_chunks::<2>().0 {
        offsets.push(u16::from_le_bytes(*chunk));
    }

    let num_syms = u32::from(src.read_le_u16(offsets_off + (2 * h) as u64)?);
    if num_syms == 0 || num_syms >= 4096 {
        return Err(SyzygyError::CorruptTable(format!(
            "invalid Syzygy num_syms {num_syms}"
        )));
    }

    let sym_pat_off = offsets_off + (2 * h + 2) as u64;
    let sym_pat_len = (3 * num_syms) as usize;
    let mut sym_pat = vec![0u8; sym_pat_len];
    src.read_exact_at(sym_pat_off, &mut sym_pat)?;

    // Advance cursor past sym_pat + optional 1-byte padding to keep 2-byte alignment.
    let pad = u64::from(num_syms & 1);
    *cursor = sym_pat_off + sym_pat_len as u64 + pad;

    // Compute Re-Pair expansion lengths with full cycle and bounds detection.
    let sym_len = compute_sym_lens(&sym_pat, num_syms as usize)?;

    // Build canonical Huffman left-justified 64-bit base table.
    let mut base = vec![0u64; h];
    for i in (0..h.saturating_sub(1)).rev() {
        base[i] = base[i + 1]
            .wrapping_add(u64::from(offsets[i]))
            .wrapping_sub(u64::from(offsets[i + 1]))
            / 2;
    }
    for (i, b) in base.iter_mut().enumerate() {
        let bit_len = usize::from(min_len) + i;
        *b = b.wrapping_shl((64 - bit_len) as u32);
    }

    let stride = 1u64 << idx_bits;
    let num_indices = tb_size
        .checked_add(stride - 1)
        .ok_or_else(|| SyzygyError::CorruptTable("tb_size overflow".into()))?
        >> idx_bits;

    let sizes = PairsSectionSizes {
        index_bytes: num_indices
            .checked_mul(6)
            .ok_or_else(|| SyzygyError::CorruptTable("index_table size overflow".into()))?,
        size_bytes: u64::from(num_blocks)
            .checked_mul(2)
            .ok_or_else(|| SyzygyError::CorruptTable("size_table size overflow".into()))?,
        data_bytes: u64::from(real_num_blocks)
            .checked_shl(u32::from(block_size))
            .ok_or_else(|| SyzygyError::CorruptTable("data section size overflow".into()))?,
    };

    let pairs = CompressedPairs {
        block_size,
        idx_bits,
        min_len,
        offsets,
        base,
        sym_len,
        sym_pat,
        num_syms,
        num_blocks,
        real_num_blocks,
        index_table_offset: 0,
        num_indices,
        size_table_offset: 0,
        data_offset: 0,
    };

    Ok((PairsData::Compressed(Box::new(pairs)), sizes, flags))
}

/// Computes `sym_len[s]` for all symbols in `0..num_syms`, rejecting out-of-range edges and cycles.
fn compute_sym_lens(sym_pat: &[u8], num_syms: usize) -> Result<Vec<u8>, SyzygyError> {
    // state: 0 = unvisited, 1 = visiting (cycle detection), 2 = done
    let mut state = vec![0u8; num_syms];
    let mut sym_len = vec![0u8; num_syms];
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(64);

    for root in 0..num_syms {
        if state[root] == 2 {
            continue;
        }
        stack.clear();
        stack.push((root, false));
        while let Some((s, expanded)) = stack.pop() {
            if expanded {
                let w = &sym_pat[3 * s..3 * s + 3];
                let s1 = ((usize::from(w[1]) & 0x0f) << 8) | usize::from(w[0]);
                let s2 = (usize::from(w[2]) << 4) | (usize::from(w[1]) >> 4);
                sym_len[s] = sym_len[s1].wrapping_add(sym_len[s2]).wrapping_add(1);
                state[s] = 2;
                continue;
            }
            if state[s] == 2 {
                continue;
            }
            if state[s] == 1 {
                return Err(SyzygyError::CorruptTable(
                    "cycle in Re-Pair symbol table".into(),
                ));
            }
            let w = &sym_pat[3 * s..3 * s + 3];
            let s2 = (usize::from(w[2]) << 4) | (usize::from(w[1]) >> 4);
            if s2 == 0xfff {
                sym_len[s] = 0;
                state[s] = 2;
            } else {
                let s1 = ((usize::from(w[1]) & 0x0f) << 8) | usize::from(w[0]);
                if s1 >= num_syms || s2 >= num_syms {
                    return Err(SyzygyError::CorruptTable(format!(
                        "Re-Pair child symbol out of range ({s1}, {s2} >= {num_syms})"
                    )));
                }
                state[s] = 1;
                stack.push((s, true));
                if state[s2] != 2 {
                    stack.push((s2, false));
                }
                if state[s1] != 2 {
                    stack.push((s1, false));
                }
            }
        }
    }

    Ok(sym_len)
}

impl PairsData {
    /// Decompresses the single WDL (`0..=4`) or 12-bit DTZ value at table index `idx`.
    pub(crate) fn decompress(&self, src: &TableSource, idx: u64) -> Result<u16, SyzygyError> {
        match self {
            Self::Constant(val) => Ok(*val),
            Self::Compressed(p) => p.decompress(src, idx),
        }
    }
}

impl CompressedPairs {
    /// Decompresses the value at `idx` using zero-copy slice access in `Memory` mode or a single
    /// positioned block read in `Disk` mode.
    fn decompress(&self, src: &TableSource, idx: u64) -> Result<u16, SyzygyError> {
        let main_idx = idx >> self.idx_bits;
        if main_idx >= self.num_indices {
            return Err(SyzygyError::CorruptTable(format!(
                "index {idx} out of sparse table bounds"
            )));
        }
        let mask = (1u64 << self.idx_bits) - 1;
        let half = 1i64 << (self.idx_bits - 1);
        let mut lit_idx: i64 = (idx & mask) as i64 - half;

        // Zero-copy fast path when the table is resident in memory!
        if let TableSource::Memory(ref data) = *src {
            let idx_off = (self.index_table_offset + 6 * main_idx) as usize;
            let entry = data
                .get(idx_off..idx_off + 6)
                .ok_or_else(|| SyzygyError::CorruptTable("index_table out of bounds".into()))?;
            let mut block = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
            let idx_offset = u16::from_le_bytes([entry[4], entry[5]]);
            lit_idx += i64::from(idx_offset);

            let sz_base = self.size_table_offset as usize;
            if lit_idx < 0 {
                while lit_idx < 0 {
                    block = block.checked_sub(1).ok_or_else(|| {
                        SyzygyError::CorruptTable("block underflow scanning size_table".into())
                    })?;
                    let off = sz_base + 2 * (block as usize);
                    let sb = data
                        .get(off..off + 2)
                        .ok_or_else(|| SyzygyError::CorruptTable("size_table OOB".into()))?;
                    lit_idx += i64::from(u16::from_le_bytes([sb[0], sb[1]])) + 1;
                }
            } else {
                loop {
                    if block >= self.num_blocks {
                        return Err(SyzygyError::CorruptTable(
                            "block index out of bounds".into(),
                        ));
                    }
                    let off = sz_base + 2 * (block as usize);
                    let sb = data
                        .get(off..off + 2)
                        .ok_or_else(|| SyzygyError::CorruptTable("size_table OOB".into()))?;
                    let block_lits = u16::from_le_bytes([sb[0], sb[1]]);
                    if lit_idx <= i64::from(block_lits) {
                        break;
                    }
                    lit_idx -= i64::from(block_lits) + 1;
                    block = block.checked_add(1).ok_or_else(|| {
                        SyzygyError::CorruptTable("block overflow scanning size_table".into())
                    })?;
                }
            }

            if block >= self.real_num_blocks {
                return Err(SyzygyError::CorruptTable(format!(
                    "resolved block {block} >= real_num_blocks {}",
                    self.real_num_blocks
                )));
            }
            let block_off = (self.data_offset + (u64::from(block) << self.block_size)) as usize;
            let slice = data
                .get(block_off..)
                .ok_or_else(|| SyzygyError::CorruptTable("block offset past EOF".into()))?;
            if slice.len() >= 8 {
                return self.decode_block(slice, lit_idx);
            }
            let mut tail = [0u8; 8];
            tail[..slice.len()].copy_from_slice(slice);
            return self.decode_block(&tail, lit_idx);
        }

        // Disk path: read 6-byte sparse index entry: [u32 block_le, u16 offset_le].
        let mut entry = [0u8; 6];
        src.read_exact_at(self.index_table_offset + 6 * main_idx, &mut entry)?;
        let mut block = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let idx_offset = u16::from_le_bytes([entry[4], entry[5]]);
        lit_idx += i64::from(idx_offset);

        // Adjust block backwards or forwards using the 16-bit per-block literal counts.
        if lit_idx < 0 {
            while lit_idx < 0 {
                block = block.checked_sub(1).ok_or_else(|| {
                    SyzygyError::CorruptTable("block underflow scanning size_table".into())
                })?;
                if block >= self.num_blocks {
                    return Err(SyzygyError::CorruptTable(
                        "block index out of bounds".into(),
                    ));
                }
                let block_lits = src.read_le_u16(self.size_table_offset + 2 * u64::from(block))?;
                lit_idx += i64::from(block_lits) + 1;
            }
        } else {
            loop {
                if block >= self.num_blocks {
                    return Err(SyzygyError::CorruptTable(
                        "block index out of bounds".into(),
                    ));
                }
                let block_lits = src.read_le_u16(self.size_table_offset + 2 * u64::from(block))?;
                if lit_idx <= i64::from(block_lits) {
                    break;
                }
                lit_idx -= i64::from(block_lits) + 1;
                block = block.checked_add(1).ok_or_else(|| {
                    SyzygyError::CorruptTable("block overflow scanning size_table".into())
                })?;
            }
        }

        if block >= self.real_num_blocks {
            return Err(SyzygyError::CorruptTable(format!(
                "resolved block {block} >= real_num_blocks {}",
                self.real_num_blocks
            )));
        }

        let block_bytes = 1usize << self.block_size;
        let read_len = block_bytes + 8;
        let block_off = self.data_offset + (u64::from(block) << self.block_size);

        // Fast zero-allocation path for standard blocks <= 1024 bytes.
        let mut stack_buf = [0u8; 1032];
        let mut heap_buf = Vec::new();
        let buf: &mut [u8] = if read_len <= stack_buf.len() {
            &mut stack_buf[..read_len]
        } else {
            heap_buf.resize(read_len, 0);
            &mut heap_buf
        };
        src.read_clamped_at(block_off, buf)?;
        self.decode_block(buf, lit_idx)
    }

    #[inline]
    fn decode_block(&self, buf: &[u8], mut lit_idx: i64) -> Result<u16, SyzygyError> {
        // Partial canonical Huffman decoding until we land on the symbol containing `lit_idx`.
        let mut word_pos = 8usize;
        let mut code = u64::from_be_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]);
        let mut bit_cnt: u32 = 0;
        let h = self.base.len();
        let min_len = u32::from(self.min_len);

        let mut sym: usize;
        loop {
            let mut l_idx = 0usize;
            while l_idx < h && code < self.base[l_idx] {
                l_idx += 1;
            }
            if l_idx >= h {
                return Err(SyzygyError::CorruptTable(
                    "invalid canonical Huffman code".into(),
                ));
            }
            let bit_len = min_len + l_idx as u32;
            let raw_sym = u32::from(self.offsets[l_idx])
                .wrapping_add((code.wrapping_sub(self.base[l_idx]) >> (64 - bit_len)) as u32);
            if raw_sym >= self.num_syms {
                return Err(SyzygyError::CorruptTable(format!(
                    "decoded symbol {raw_sym} >= num_syms {}",
                    self.num_syms
                )));
            }
            sym = raw_sym as usize;
            let span = i64::from(self.sym_len[sym]) + 1;
            if lit_idx < span {
                break;
            }
            lit_idx -= span;
            code = code.wrapping_shl(bit_len);
            bit_cnt += bit_len;
            if bit_cnt >= 32 {
                bit_cnt -= 32;
                if word_pos + 4 > buf.len() {
                    return Err(SyzygyError::CorruptTable(
                        "Huffman stream overran block".into(),
                    ));
                }
                let next_word = u32::from_be_bytes([
                    buf[word_pos],
                    buf[word_pos + 1],
                    buf[word_pos + 2],
                    buf[word_pos + 3],
                ]);
                word_pos += 4;
                code |= u64::from(next_word) << bit_cnt;
            }
        }

        // Descend the Re-Pair binary tree until we reach a terminal symbol (`sym_len == 0`).
        let mut guard = 0usize;
        while self.sym_len[sym] != 0 {
            guard += 1;
            if guard > 4096 {
                return Err(SyzygyError::CorruptTable(
                    "Re-Pair traversal depth exceeded".into(),
                ));
            }
            let w = &self.sym_pat[3 * sym..3 * sym + 3];
            let s1 = ((usize::from(w[1]) & 0x0f) << 8) | usize::from(w[0]);
            let left_span = i64::from(self.sym_len[s1]) + 1;
            if lit_idx < left_span {
                sym = s1;
            } else {
                lit_idx -= left_span;
                sym = (usize::from(w[2]) << 4) | (usize::from(w[1]) >> 4);
            }
            if sym >= self.num_syms as usize {
                return Err(SyzygyError::CorruptTable(
                    "Re-Pair child out of bounds".into(),
                ));
            }
        }

        let w = &self.sym_pat[3 * sym..3 * sym + 3];
        Ok(u16::from(w[0]) | ((u16::from(w[1]) & 0x0f) << 8))
    }
}
