//! Syzygy `.rtbw` / `.rtbz` table loader, lazy `OnceLock` initialization, and directory registry.

use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Files up to 16 MiB are cached in memory under `StorageMode::Auto`; larger 6–7 piece files stream from disk.
const AUTO_MEMORY_LIMIT_BYTES: u64 = 16 * 1024 * 1024;

/// Fast non-cryptographic hasher for internal `MaterialKey` lookups (zero external dependencies).
#[derive(Default)]
struct MaterialHasher(u64);

impl Hasher for MaterialHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<MaterialHasher>>;

use crate::encoding::{EncInfo, TableLayout, encode_position, leading_pawn_file};
use crate::movegen::pop_lsb;
use crate::pairs::{PairsData, PairsSectionSizes, TableSource, parse_pairs_header};
use crate::types::{Color, MaterialKey, Piece, Position, StorageMode, SyzygyError};

/// Little-endian magic bytes at offset 0 of `.rtbw` WDL table files.
pub(crate) const WDL_MAGIC: u32 = 0x5d23_e871;
/// Little-endian magic bytes at offset 0 of `.rtbz` DTZ table files.
pub(crate) const DTZ_MAGIC: u32 = 0xa50c_66d7;

/// Maps `wdl + 2` (`0..5`: Loss, BlessedLoss, Draw, CursedWin, Win) to DTZ map bucket index (`0..4`).
const WDL_TO_MAP: [usize; 5] = [1, 3, 0, 2, 0];
/// Ply-accuracy flag bit per `wdl + 2` (`0..5`).
const PA_FLAGS: [u8; 5] = [8, 0, 0, 0, 4];

/// One parsed WDL or DTZ subtable (encoding info + compressed stream metadata).
#[derive(Debug)]
struct SubTable {
    enc: EncInfo,
    pairs: PairsData,
}

/// Fully initialized `.rtbw` WDL table ready for lock-free concurrent probing.
#[derive(Debug)]
pub(crate) struct LoadedWdlTable {
    src: TableSource,
    split: bool,
    /// `1` (piece-only symmetric), `2` (piece-only split), `4` (pawn symmetric), or `8` (pawn split).
    subtables: Vec<SubTable>,
}

/// Fully initialized `.rtbz` DTZ table ready for lock-free concurrent probing.
#[derive(Debug)]
pub(crate) struct LoadedDtzTable {
    src: TableSource,
    /// `1` (piece-only) or `4` (pawnful, indexed by leading pawn file `0..4`).
    subtables: Vec<SubTable>,
    /// Per-file-slice DTZ flags (`bit 0`: side stored, `bit 1`: uses map, `bit 2/3`: ply-accurate, `bit 4`: 16-bit map).
    flags: Vec<u8>,
    /// Optional 4-bucket value map per file slice (normalized to `u16` for both 8-bit and 16-bit maps).
    maps: Vec<Option<[Vec<u16>; 4]>>,
}

/// Backing reference to a `.rtbw` or `.rtbz` file before lazy parsing.
#[derive(Debug, Clone)]
enum TableBacking {
    File { path: PathBuf, mode: StorageMode },
    Bytes(Arc<[u8]>),
}

impl TableBacking {
    fn open(&self) -> Result<TableSource, SyzygyError> {
        match self {
            Self::Bytes(buf) => Ok(TableSource::Memory(Arc::clone(buf))),
            Self::File { path, mode } => {
                let effective = match mode {
                    StorageMode::Auto => {
                        let len = std::fs::metadata(path)?.len();
                        if len <= AUTO_MEMORY_LIMIT_BYTES {
                            StorageMode::Memory
                        } else {
                            StorageMode::Disk
                        }
                    }
                    other => *other,
                };
                match effective {
                    StorageMode::Memory => {
                        let bytes = std::fs::read(path)?;
                        Ok(TableSource::Memory(Arc::from(bytes)))
                    }
                    StorageMode::Disk | StorageMode::Auto => {
                        let file = File::open(path)?;
                        let len = file.metadata()?.len();
                        Ok(TableSource::Disk {
                            file: Arc::new(file),
                            len,
                        })
                    }
                }
            }
        }
    }
}

/// Metadata and lazy `OnceLock` state for one canonical material configuration (e.g. `KQvKR`).
#[derive(Debug)]
pub(crate) struct TableEntry {
    /// Canonical material signature matching the table filename (e.g. `KQvKR`).
    pub(crate) key: MaterialKey,
    /// True if White and Black have identical material (`key == key.flipped()`).
    pub(crate) symmetric: bool,
    /// Combinatorial geometry (`num_pieces`, `has_pawns`, `kk_enc`, `pawns`).
    pub(crate) layout: TableLayout,
    wdl_backing: Option<TableBacking>,
    dtz_backing: Option<TableBacking>,
    wdl_loaded: OnceLock<Result<LoadedWdlTable, SyzygyError>>,
    dtz_loaded: OnceLock<Result<LoadedDtzTable, SyzygyError>>,
}

impl TableEntry {
    fn new(key: MaterialKey) -> Self {
        let has_pawns = key.has_pawns();
        let layout = if !has_pawns {
            let singleton_types = key.counts.iter().filter(|&&c| c == 1).count();
            TableLayout {
                num_pieces: usize::from(key.piece_count()),
                has_pawns: false,
                kk_enc: singleton_types == 2,
                pawns: [0, 0],
            }
        } else {
            let wp = usize::from(key.counts[0]);
            let bp = usize::from(key.counts[6]);
            let pawns = if bp != 0 && (wp == 0 || wp > bp) {
                [bp, wp]
            } else {
                [wp, bp]
            };
            TableLayout {
                num_pieces: usize::from(key.piece_count()),
                has_pawns: true,
                kk_enc: false,
                pawns,
            }
        };

        Self {
            key,
            symmetric: key.is_symmetric(),
            layout,
            wdl_backing: None,
            dtz_backing: None,
            wdl_loaded: OnceLock::new(),
            dtz_loaded: OnceLock::new(),
        }
    }

    /// Returns the lazily loaded WDL table.
    pub(crate) fn wdl(&self) -> Result<&LoadedWdlTable, SyzygyError> {
        let res = self.wdl_loaded.get_or_init(|| {
            let backing = self
                .wdl_backing
                .as_ref()
                .ok_or(SyzygyError::TableNotFound)?;
            let src = backing.open()?;
            parse_wdl_table(src, self.layout)
        });
        res.as_ref().map_err(Clone::clone)
    }

    /// Returns the lazily loaded DTZ table.
    pub(crate) fn dtz(&self) -> Result<&LoadedDtzTable, SyzygyError> {
        let res = self.dtz_loaded.get_or_init(|| {
            let backing = self
                .dtz_backing
                .as_ref()
                .ok_or(SyzygyError::TableNotFound)?;
            let src = backing.open()?;
            parse_dtz_table(src, self.layout)
        });
        res.as_ref().map_err(Clone::clone)
    }
}

/// Parses a `.rtbw` WDL table header and validates all section offsets against `src.len()`.
fn parse_wdl_table(src: TableSource, layout: TableLayout) -> Result<LoadedWdlTable, SyzygyError> {
    if src.len() < 16 {
        return Err(SyzygyError::CorruptTable("WDL file too small".into()));
    }
    let magic = src.read_le_u32(0)?;
    if magic != WDL_MAGIC {
        return Err(SyzygyError::CorruptTable(format!(
            "bad WDL magic 0x{magic:08x} (expected 0x{WDL_MAGIC:08x})"
        )));
    }
    let split = (src.read_u8(4)? & 0x01) != 0;
    let num = if layout.has_pawns { 4usize } else { 1usize };
    let total_subs = if split { num * 2 } else { num };
    let more_pawns = layout.has_pawns && layout.pawns[1] > 0;
    let enc_stride = layout.num_pieces + 1 + usize::from(more_pawns);

    let mut cursor = 5u64;
    let mut encs = vec![EncInfo::default(); total_subs];
    let mut tb_sizes = vec![0u64; total_subs];
    let mut enc_buf = vec![0u8; enc_stride];

    for t in 0..num {
        src.read_exact_at(cursor, &mut enc_buf)?;
        let (ei0, sz0) = EncInfo::init(layout, &enc_buf, 0, t)?;
        encs[t] = ei0;
        tb_sizes[t] = sz0;
        if split {
            let (ei1, sz1) = EncInfo::init(layout, &enc_buf, 4, t)?;
            encs[num + t] = ei1;
            tb_sizes[num + t] = sz1;
        }
        cursor += enc_stride as u64;
    }

    // Align to 2-byte boundary before PairsData headers.
    cursor += cursor & 1;

    let mut pairs_list: Vec<PairsData> = Vec::with_capacity(total_subs);
    let mut sec_sizes: Vec<PairsSectionSizes> = Vec::with_capacity(total_subs);
    // Reserve slots in [0..num] then [num..2*num] order, matching file layout interleaved per t!
    let mut ordered_pairs: Vec<Option<PairsData>> = vec![None; total_subs];
    let mut ordered_sizes: Vec<PairsSectionSizes> = vec![PairsSectionSizes::default(); total_subs];

    for t in 0..num {
        let (p0, s0, _flags0) = parse_pairs_header(&src, &mut cursor, tb_sizes[t], true)?;
        ordered_pairs[t] = Some(p0);
        ordered_sizes[t] = s0;
        if split {
            let (p1, s1, _flags1) = parse_pairs_header(&src, &mut cursor, tb_sizes[num + t], true)?;
            ordered_pairs[num + t] = Some(p1);
            ordered_sizes[num + t] = s1;
        }
    }

    for p in ordered_pairs {
        pairs_list.push(p.ok_or_else(|| SyzygyError::CorruptTable("missing subtable".into()))?);
    }
    sec_sizes.extend_from_slice(&ordered_sizes);

    // Assign sparse index_table offsets.
    for t in 0..num {
        if let PairsData::Compressed(ref mut cp) = pairs_list[t] {
            cp.index_table_offset = cursor;
        }
        cursor = cursor
            .checked_add(sec_sizes[t].index_bytes)
            .ok_or_else(|| SyzygyError::CorruptTable("offset overflow".into()))?;
        if split {
            if let PairsData::Compressed(ref mut cp) = pairs_list[num + t] {
                cp.index_table_offset = cursor;
            }
            cursor = cursor
                .checked_add(sec_sizes[num + t].index_bytes)
                .ok_or_else(|| SyzygyError::CorruptTable("offset overflow".into()))?;
        }
    }

    // Assign size_table offsets.
    for t in 0..num {
        if let PairsData::Compressed(ref mut cp) = pairs_list[t] {
            cp.size_table_offset = cursor;
        }
        cursor = cursor
            .checked_add(sec_sizes[t].size_bytes)
            .ok_or_else(|| SyzygyError::CorruptTable("offset overflow".into()))?;
        if split {
            if let PairsData::Compressed(ref mut cp) = pairs_list[num + t] {
                cp.size_table_offset = cursor;
            }
            cursor = cursor
                .checked_add(sec_sizes[num + t].size_bytes)
                .ok_or_else(|| SyzygyError::CorruptTable("offset overflow".into()))?;
        }
    }

    // Assign 64-byte-aligned compressed data offsets.
    for t in 0..num {
        cursor = align_up_64(cursor)?;
        if let PairsData::Compressed(ref mut cp) = pairs_list[t] {
            cp.data_offset = cursor;
        }
        cursor = cursor
            .checked_add(sec_sizes[t].data_bytes)
            .ok_or_else(|| SyzygyError::CorruptTable("offset overflow".into()))?;
        if split {
            cursor = align_up_64(cursor)?;
            if let PairsData::Compressed(ref mut cp) = pairs_list[num + t] {
                cp.data_offset = cursor;
            }
            cursor = cursor
                .checked_add(sec_sizes[num + t].data_bytes)
                .ok_or_else(|| SyzygyError::CorruptTable("offset overflow".into()))?;
        }
    }

    if cursor > src.len() {
        return Err(SyzygyError::CorruptTable(format!(
            "WDL file truncated (needed {cursor} bytes, file has {})",
            src.len()
        )));
    }

    let subtables = encs
        .into_iter()
        .zip(pairs_list)
        .map(|(enc, pairs)| SubTable { enc, pairs })
        .collect();

    Ok(LoadedWdlTable {
        src,
        split,
        subtables,
    })
}

/// Parses a `.rtbz` DTZ table header, map tables, and section offsets.
fn parse_dtz_table(src: TableSource, layout: TableLayout) -> Result<LoadedDtzTable, SyzygyError> {
    if src.len() < 16 {
        return Err(SyzygyError::CorruptTable("DTZ file too small".into()));
    }
    let magic = src.read_le_u32(0)?;
    if magic != DTZ_MAGIC {
        return Err(SyzygyError::CorruptTable(format!(
            "bad DTZ magic 0x{magic:08x} (expected 0x{DTZ_MAGIC:08x})"
        )));
    }
    let num = if layout.has_pawns { 4usize } else { 1usize };
    let more_pawns = layout.has_pawns && layout.pawns[1] > 0;
    let enc_stride = layout.num_pieces + 1 + usize::from(more_pawns);

    let mut cursor = 5u64;
    let mut encs = Vec::with_capacity(num);
    let mut tb_sizes = Vec::with_capacity(num);
    let mut enc_buf = vec![0u8; enc_stride];

    for t in 0..num {
        src.read_exact_at(cursor, &mut enc_buf)?;
        let (ei, sz) = EncInfo::init(layout, &enc_buf, 0, t)?;
        encs.push(ei);
        tb_sizes.push(sz);
        cursor += enc_stride as u64;
    }

    cursor += cursor & 1;

    let mut pairs_list = Vec::with_capacity(num);
    let mut sec_sizes = Vec::with_capacity(num);
    let mut flags = Vec::with_capacity(num);

    for &tb_size in tb_sizes.iter().take(num) {
        let (p, s, fl) = parse_pairs_header(&src, &mut cursor, tb_size, false)?;
        pairs_list.push(p);
        sec_sizes.push(s);
        flags.push(fl);
    }

    // Parse optional DTZ value maps (4 buckets per file slice when `flags & 2 != 0`).
    let mut maps: Vec<Option<[Vec<u16>; 4]>> = Vec::with_capacity(num);
    for &fl in &flags {
        if (fl & 2) == 0 {
            maps.push(None);
            continue;
        }
        let mut buckets: [Vec<u16>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        if (fl & 16) == 0 {
            for bucket in &mut buckets {
                let len = usize::from(src.read_u8(cursor)?);
                cursor += 1;
                let mut raw = vec![0u8; len];
                src.read_exact_at(cursor, &mut raw)?;
                cursor += len as u64;
                *bucket = raw.into_iter().map(u16::from).collect();
            }
        } else {
            cursor += cursor & 1;
            for bucket in &mut buckets {
                let len = usize::from(src.read_le_u16(cursor)?);
                cursor += 2;
                let mut raw = vec![0u8; len * 2];
                src.read_exact_at(cursor, &mut raw)?;
                cursor += (len * 2) as u64;
                *bucket = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
            }
        }
        maps.push(Some(buckets));
    }

    cursor += cursor & 1;

    // Assign sparse index_table offsets.
    for t in 0..num {
        if let PairsData::Compressed(ref mut cp) = pairs_list[t] {
            cp.index_table_offset = cursor;
        }
        cursor = cursor
            .checked_add(sec_sizes[t].index_bytes)
            .ok_or_else(|| SyzygyError::CorruptTable("offset overflow".into()))?;
    }

    // Assign size_table offsets.
    for t in 0..num {
        if let PairsData::Compressed(ref mut cp) = pairs_list[t] {
            cp.size_table_offset = cursor;
        }
        cursor = cursor
            .checked_add(sec_sizes[t].size_bytes)
            .ok_or_else(|| SyzygyError::CorruptTable("offset overflow".into()))?;
    }

    // Assign 64-byte-aligned compressed data offsets.
    for t in 0..num {
        cursor = align_up_64(cursor)?;
        if let PairsData::Compressed(ref mut cp) = pairs_list[t] {
            cp.data_offset = cursor;
        }
        cursor = cursor
            .checked_add(sec_sizes[t].data_bytes)
            .ok_or_else(|| SyzygyError::CorruptTable("offset overflow".into()))?;
    }

    if cursor > src.len() {
        return Err(SyzygyError::CorruptTable(format!(
            "DTZ file truncated (needed {cursor} bytes, file has {})",
            src.len()
        )));
    }

    let subtables = encs
        .into_iter()
        .zip(pairs_list)
        .map(|(enc, pairs)| SubTable { enc, pairs })
        .collect();

    Ok(LoadedDtzTable {
        src,
        subtables,
        flags,
        maps,
    })
}

#[inline]
fn align_up_64(v: u64) -> Result<u64, SyzygyError> {
    v.checked_add(63)
        .map(|x| x & !63)
        .ok_or_else(|| SyzygyError::CorruptTable("alignment overflow".into()))
}

/// Fills `p[start..]` with all squares matching the piece code `pieces[start]` (applying `flip` & `mirror`).
fn fill_squares(
    pos: &Position,
    pieces: &[u8; 7],
    flip: bool,
    mirror: u8,
    p: &mut [u8; 7],
    mut i: usize,
) -> Result<usize, SyzygyError> {
    let (mut color, piece) = Piece::from_syzygy_code(pieces[i])
        .ok_or_else(|| SyzygyError::CorruptTable("invalid piece code in EncInfo".into()))?;
    if flip {
        color = color.flip();
    }
    let mut bb = pos.pieces(color, piece);
    if bb == 0 {
        return Err(SyzygyError::InvalidPosition(
            "piece missing during table encoding".into(),
        ));
    }
    while bb != 0 {
        let sq = pop_lsb(&mut bb);
        if i >= 7 {
            return Err(SyzygyError::InvalidPosition(
                "more than 7 pieces during encoding".into(),
            ));
        }
        p[i] = sq.index() ^ mirror;
        i += 1;
    }
    Ok(i)
}

/// Outcome of a raw DTZ table lookup (which may return `WrongSide` if the `.rtbz` stores the opposite STM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DtzTableProbe {
    /// Decoded DTZ half-moves (already doubled when not ply-accurate).
    Value(i32),
    /// This `.rtbz` subtable only stores the opposite side-to-move; caller must step 1 ply.
    WrongSide,
}

impl TableEntry {
    /// Probes the raw WDL byte (`-2..=2`) for `pos` directly from this entry's `.rtbw` table.
    pub(crate) fn probe_wdl_raw(
        &self,
        pos: &Position,
        pos_key: MaterialKey,
    ) -> Result<i32, SyzygyError> {
        let wdl_tb = self.wdl()?;
        let (flip, bside) = self.orientation(pos, pos_key);
        let mut p = [0u8; 7];

        let (sub, idx) = if !self.layout.has_pawns {
            let sub_idx = usize::from(bside && wdl_tb.split);
            let sub = &wdl_tb.subtables[sub_idx];
            let mut i = 0;
            while i < self.layout.num_pieces {
                i = fill_squares(pos, &sub.enc.pieces, flip, 0, &mut p, i)?;
            }
            let idx = encode_position(&mut p, &sub.enc, self.layout)?;
            (sub, idx)
        } else {
            let mirror = if flip { 0x38 } else { 0 };
            let mut i = fill_squares(
                pos,
                &wdl_tb.subtables[0].enc.pieces,
                flip,
                mirror,
                &mut p,
                0,
            )?;
            let t = leading_pawn_file(&mut p, self.layout.pawns[0]);
            let sub_idx = t + if bside && wdl_tb.split { 4 } else { 0 };
            let sub = &wdl_tb.subtables[sub_idx];
            while i < self.layout.num_pieces {
                i = fill_squares(pos, &sub.enc.pieces, flip, mirror, &mut p, i)?;
            }
            let idx = encode_position(&mut p, &sub.enc, self.layout)?;
            (sub, idx)
        };

        let raw = sub.pairs.decompress(&wdl_tb.src, idx)? & 0xff;
        if raw > 4 {
            return Err(SyzygyError::CorruptTable(format!(
                "invalid WDL value {raw} (expected 0..=4)"
            )));
        }
        Ok(i32::from(raw) - 2)
    }

    /// Probes the raw DTZ value for `pos` given its known `wdl` (`-2..=2`, non-zero).
    pub(crate) fn probe_dtz_raw(
        &self,
        pos: &Position,
        pos_key: MaterialKey,
        wdl: i32,
    ) -> Result<DtzTableProbe, SyzygyError> {
        let dtz_tb = self.dtz()?;
        let (flip, bside) = self.orientation(pos, pos_key);
        let mut p = [0u8; 7];

        let (t, idx) = if !self.layout.has_pawns {
            let fl = dtz_tb.flags[0];
            if !self.symmetric && (fl & 1) != u8::from(bside) {
                return Ok(DtzTableProbe::WrongSide);
            }
            let sub = &dtz_tb.subtables[0];
            let mut i = 0;
            while i < self.layout.num_pieces {
                i = fill_squares(pos, &sub.enc.pieces, flip, 0, &mut p, i)?;
            }
            let idx = encode_position(&mut p, &sub.enc, self.layout)?;
            (0usize, idx)
        } else {
            let mirror = if flip { 0x38 } else { 0 };
            let mut i = fill_squares(
                pos,
                &dtz_tb.subtables[0].enc.pieces,
                flip,
                mirror,
                &mut p,
                0,
            )?;
            let t = leading_pawn_file(&mut p, self.layout.pawns[0]);
            let fl = dtz_tb.flags[t];
            if !self.symmetric && (fl & 1) != u8::from(bside) {
                return Ok(DtzTableProbe::WrongSide);
            }
            let sub = &dtz_tb.subtables[t];
            while i < self.layout.num_pieces {
                i = fill_squares(pos, &sub.enc.pieces, flip, mirror, &mut p, i)?;
            }
            let idx = encode_position(&mut p, &sub.enc, self.layout)?;
            (t, idx)
        };

        let sub = &dtz_tb.subtables[t];
        let raw = sub.pairs.decompress(&dtz_tb.src, idx)? & 0x0fff;
        let fl = dtz_tb.flags[t];
        let wdl_slot = (wdl + 2) as usize;

        let mut v = if let Some(ref map_buckets) = dtz_tb.maps[t] {
            let bucket = &map_buckets[WDL_TO_MAP[wdl_slot]];
            let mapped = *bucket.get(usize::from(raw)).ok_or_else(|| {
                SyzygyError::CorruptTable(format!(
                    "DTZ map index {raw} out of bounds (len {})",
                    bucket.len()
                ))
            })?;
            i32::from(mapped)
        } else {
            i32::from(raw)
        };

        // Multiply by 2 unless ply-accurate for this WDL class (cursed wins/blessed losses are always doubled).
        if (fl & PA_FLAGS[wdl_slot]) == 0 || (wdl & 1) != 0 {
            v *= 2;
        }
        Ok(DtzTableProbe::Value(v))
    }

    #[inline]
    fn orientation(&self, pos: &Position, pos_key: MaterialKey) -> (bool, bool) {
        if !self.symmetric {
            let flip = pos_key != self.key;
            let bside = (pos.turn == Color::White) == flip;
            (flip, bside)
        } else {
            (pos.turn != Color::White, false)
        }
    }
}

/// Registry mapping canonical and color-flipped material signatures to [`TableEntry`] handles.
#[derive(Debug, Default)]
pub(crate) struct TableRegistry {
    entries: FastMap<MaterialKey, Arc<TableEntry>>,
    max_pieces: u32,
    wdl_count: usize,
    dtz_count: usize,
}

impl TableRegistry {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn max_pieces(&self) -> u32 {
        self.max_pieces
    }

    pub(crate) fn wdl_count(&self) -> usize {
        self.wdl_count
    }

    pub(crate) fn dtz_count(&self) -> usize {
        self.dtz_count
    }

    pub(crate) fn get(&self, key: MaterialKey) -> Option<&TableEntry> {
        self.entries.get(&key).map(Arc::as_ref)
    }

    /// Scans `dir` (non-recursively) for `.rtbw` and `.rtbz` Syzygy files and registers them.
    pub(crate) fn add_directory(
        &mut self,
        dir: &Path,
        mode: StorageMode,
    ) -> Result<usize, SyzygyError> {
        let mut added = 0usize;
        let mut pending: HashMap<MaterialKey, (Option<PathBuf>, Option<PathBuf>)> = HashMap::new();

        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            let is_wdl = ext.eq_ignore_ascii_case("rtbw");
            let is_dtz = ext.eq_ignore_ascii_case("rtbz");
            if !is_wdl && !is_dtz {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(key) = MaterialKey::from_table_name(stem) else {
                continue;
            };
            // Standard Syzygy file size invariant: `len >= 16 && len % 64 == 16`.
            let len = path.metadata()?.len();
            if len < 16 || (len & 63) != 16 {
                continue;
            }
            let slot = pending.entry(key).or_insert((None, None));
            if is_wdl {
                slot.0 = Some(path);
            } else {
                slot.1 = Some(path);
            }
        }

        for (key, (wdl_path, dtz_path)) in pending {
            if let Some(p) = wdl_path {
                self.register_backing(key, true, TableBacking::File { path: p, mode });
                added += 1;
            }
            if let Some(p) = dtz_path {
                self.register_backing(key, false, TableBacking::File { path: p, mode });
                added += 1;
            }
        }

        Ok(added)
    }

    /// Registers an in-memory `.rtbw` WDL table under `table_name` (e.g. `"KQvKR"`).
    pub(crate) fn add_wdl_bytes(
        &mut self,
        table_name: &str,
        bytes: Vec<u8>,
    ) -> Result<(), SyzygyError> {
        let key = MaterialKey::from_table_name(table_name).ok_or_else(|| {
            SyzygyError::InvalidPosition(format!("invalid table name '{table_name}'"))
        })?;
        self.register_backing(key, true, TableBacking::Bytes(Arc::from(bytes)));
        Ok(())
    }

    /// Registers an in-memory `.rtbz` DTZ table under `table_name` (e.g. `"KQvKR"`).
    pub(crate) fn add_dtz_bytes(
        &mut self,
        table_name: &str,
        bytes: Vec<u8>,
    ) -> Result<(), SyzygyError> {
        let key = MaterialKey::from_table_name(table_name).ok_or_else(|| {
            SyzygyError::InvalidPosition(format!("invalid table name '{table_name}'"))
        })?;
        self.register_backing(key, false, TableBacking::Bytes(Arc::from(bytes)));
        Ok(())
    }

    fn register_backing(&mut self, key: MaterialKey, is_wdl: bool, backing: TableBacking) {
        let flipped = key.flipped();
        let mut entry = if let Some(existing) = self.entries.remove(&key) {
            if !key.is_symmetric() {
                self.entries.remove(&flipped);
            }
            // Extract existing backing config cleanly (rebuild fresh OnceLock).
            let mut rebuilt = TableEntry::new(existing.key);
            rebuilt.wdl_backing = existing.wdl_backing.clone();
            rebuilt.dtz_backing = existing.dtz_backing.clone();
            rebuilt
        } else {
            TableEntry::new(key)
        };

        if is_wdl {
            if entry.wdl_backing.is_none() {
                self.wdl_count += 1;
            }
            entry.wdl_backing = Some(backing);
            self.max_pieces = self.max_pieces.max(u32::from(key.piece_count()));
        } else {
            if entry.dtz_backing.is_none() {
                self.dtz_count += 1;
            }
            entry.dtz_backing = Some(backing);
        }

        let arc = Arc::new(entry);
        self.entries.insert(key, Arc::clone(&arc));
        if !key.is_symmetric() {
            self.entries.insert(flipped, arc);
        }
    }
}
