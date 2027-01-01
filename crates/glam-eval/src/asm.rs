//! Direct-style RV64I + RVC fragment emitter and Knaster-Tarski monotone
//! branch-relaxation fixpoint (built purely as a library layer atop `Monoid`,
//! `LinearBuilder`, `WriteOncePool`, and `BlobRope`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use glam_hash::ArtifactHash;

use crate::algebra::{Monoid, WriteOncePool};
use crate::artifact::BlobRope;

/// Deterministic, worker-independent internal label identifier `(scope_id, local_id)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LabelId(pub u64);

impl LabelId {
    #[inline]
    pub const fn new(scope_id: u32, local_id: u32) -> Self {
        Self(((scope_id as u64) << 32) | (local_id as u64))
    }
}

/// Compact inline fragment element (zero heap allocation for instructions, labels, and branches).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FragmentItem {
    /// Fixed 32-bit RV64I instruction word (4 bytes).
    Insn32(u32),
    /// Fixed 16-bit RVC compressed instruction (2 bytes).
    Insn16(u16),
    /// Arbitrary raw payload bytes (e.g., `.rodata` blob).
    RawBytes(Vec<u8>),
    /// Alignment padding up to power-of-two `align` bytes.
    Align(u32),
    /// Bound-at-cursor immutable label boundary marker.
    DefLabel(LabelId),
    /// Variable-width relaxable conditional branch `beqz rs1, target`:
    /// - Tier 0 (2 B): `c.beqz` if `rs1 in 8..=15` and `-256..=254` (even)
    /// - Tier 1 (4 B): `beq rs1, x0, off` if `-4096..=4094` (even)
    /// - Tier 2 (8 B): `bne rs1, x0, +8; jal x0, off` if `-1_048_576..=1_048_574` (even)
    RelaxBeqz { rs1: u8, target: LabelId },
    /// Variable-width relaxable unconditional jump `j target`:
    /// - Tier 0 (2 B): `c.j` if `-2048..=2046` (even)
    /// - Tier 1 (4 B): `jal x0, off` if `-1_048_576..=1_048_574` (even)
    RelaxJ { target: LabelId },
    /// PC-relative address load `auipc rd, hi20; addi rd, rd, lo12` (8 bytes).
    LoadLabelAddr { rd: u8, target: LabelId },
    /// PC-relative address load targeting a deduplicated `.rodata` pool key (8 bytes).
    LoadPoolAddr { rd: u8, pool_key: u64 },
}

/// Ordered monoid buffer of symbolic assembly fragments and published symbols.
///
/// Designed for zero-overhead in-place writes inside a `LinearBuilder<FragmentBuf>`.
#[derive(Clone, Debug, Default)]
pub struct FragmentBuf {
    pub items: Vec<FragmentItem>,
    /// Separate published symbols (`.publish Name Label`), kept distinct from anonymous labels.
    pub published: BTreeMap<String, LabelId>,
    pub duplicate_symbols: BTreeSet<String>,
}

impl FragmentBuf {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            published: BTreeMap::new(),
            duplicate_symbols: BTreeSet::new(),
        }
    }

    #[inline]
    pub fn emit_insn32(&mut self, word: u32) {
        self.items.push(FragmentItem::Insn32(word));
    }

    #[inline]
    pub fn emit_add(&mut self, rd: u8, rs1: u8, rs2: u8) {
        self.emit_insn32(encode_r(0x33, rd, 0x0, rs1, rs2, 0x00));
    }

    #[inline]
    pub fn emit_addi(&mut self, rd: u8, rs1: u8, imm12: i32) {
        self.emit_insn32(encode_i(0x13, rd, 0x0, rs1, imm12));
    }

    #[inline]
    pub fn emit_mv(&mut self, rd: u8, rs1: u8) {
        self.emit_addi(rd, rs1, 0);
    }

    #[inline]
    pub fn emit_li(&mut self, rd: u8, imm12: i32) {
        self.emit_addi(rd, 0, imm12);
    }

    #[inline]
    pub fn emit_sd(&mut self, rs2: u8, rs1: u8, imm12: i32) {
        self.emit_insn32(encode_s(0x23, 0x3, rs1, rs2, imm12));
    }

    #[inline]
    pub fn emit_ld(&mut self, rd: u8, rs1: u8, imm12: i32) {
        self.emit_insn32(encode_i(0x03, rd, 0x3, rs1, imm12));
    }

    #[inline]
    pub fn emit_ret(&mut self) {
        // jalr x0, ra(x1), 0
        self.emit_insn32(encode_i(0x67, 0, 0x0, 1, 0));
    }

    #[inline]
    pub fn emit_align(&mut self, align: u32) {
        self.items.push(FragmentItem::Align(align));
    }

    #[inline]
    pub fn emit_raw(&mut self, bytes: Vec<u8>) {
        self.items.push(FragmentItem::RawBytes(bytes));
    }

    /// Place an immediately bound immutable label marker at the current cursor tail.
    #[inline]
    pub fn define_label(&mut self, id: LabelId) {
        self.items.push(FragmentItem::DefLabel(id));
    }

    /// Publish an external symbol name pointing to an existing internal label.
    pub fn publish(&mut self, name: impl Into<String>, label: LabelId) {
        let name = name.into();
        if let Some(&prev) = self.published.get(&name) {
            if prev != label {
                self.duplicate_symbols.insert(name);
            }
        } else {
            self.published.insert(name, label);
        }
    }

    #[inline]
    pub fn emit_relax_beqz(&mut self, rs1: u8, target: LabelId) {
        self.items.push(FragmentItem::RelaxBeqz { rs1, target });
    }

    #[inline]
    pub fn emit_relax_j(&mut self, target: LabelId) {
        self.items.push(FragmentItem::RelaxJ { target });
    }

    #[inline]
    pub fn emit_load_label(&mut self, rd: u8, target: LabelId) {
        self.items.push(FragmentItem::LoadLabelAddr { rd, target });
    }

    #[inline]
    pub fn emit_load_pool(&mut self, rd: u8, pool_key: u64) {
        self.items.push(FragmentItem::LoadPoolAddr { rd, pool_key });
    }
}

impl Monoid for FragmentBuf {
    fn empty() -> Self {
        Self::new()
    }

    fn combine(mut self, mut other: Self) -> Self {
        if self.items.is_empty() {
            self.items = other.items;
        } else {
            self.items.append(&mut other.items);
        }
        self.duplicate_symbols.extend(other.duplicate_symbols);
        for (name, lbl) in other.published {
            if let Some(&prev) = self.published.get(&name) {
                if prev != lbl {
                    self.duplicate_symbols.insert(name);
                }
            } else {
                self.published.insert(name, lbl);
            }
        }
        self
    }
}

/// Monotone relaxation lattice tier for relaxable branch/jump instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum BranchTier {
    Compact = 0,
    Branch = 1,
    Long = 2,
}

/// Errors raised during post-emission layout & relaxation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutError {
    DuplicatePublishedSymbol(String),
    DuplicateLabel(LabelId),
    UndefinedLabel(LabelId),
    UndefinedPoolKey(u64),
    PoolConflict(u64),
    BranchOutOfRange { target: LabelId, offset: i64 },
    AddrOutOfRange { offset: i64 },
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LayoutError {}

/// Result of deterministic layout & branch-relaxation fixpoint.
#[derive(Clone)]
pub struct LinkedBinary {
    pub blob: BlobRope,
    pub hash: ArtifactHash,
    pub symbols: BTreeMap<String, usize>,
    pub relaxation_passes: usize,
    pub relaxed_branches: usize,
}

/// Lower symbolic `FragmentBuf` + deduplicated `.rodata` `WriteOncePool` into concrete
/// RV64I machine code via a deterministic Knaster-Tarski monotone branch-relaxation fixpoint.
pub fn layout_and_relax(
    text: &FragmentBuf,
    rodata_pool: &WriteOncePool<u64, Vec<u8>>,
) -> Result<LinkedBinary, LayoutError> {
    if let Some(dup) = text.duplicate_symbols.iter().next() {
        return Err(LayoutError::DuplicatePublishedSymbol(dup.clone()));
    }
    let rodata_entries = rodata_pool
        .finalize()
        .map_err(|keys| LayoutError::PoolConflict(*keys[0]))?;

    let n = text.items.len();
    // Monotone tier lattice per item:
    // - RelaxBeqz: Compact (2B c.beqz if rs1 in 8..=15) -> Branch (4B beq) -> Long (8B bne+jal)
    // - RelaxJ:    Compact (2B c.j) -> Branch (4B jal)
    let mut tiers: Vec<BranchTier> = text
        .items
        .iter()
        .map(|item| match item {
            FragmentItem::RelaxBeqz { rs1, .. } if !(8..=15).contains(rs1) => BranchTier::Branch,
            _ => BranchTier::Compact,
        })
        .collect();

    let mut item_offsets: Vec<usize> = vec![0; n];
    let mut label_offsets: HashMap<LabelId, usize> = HashMap::new();
    let mut pool_offsets: HashMap<u64, usize> = HashMap::with_capacity(rodata_entries.len());
    let mut passes = 0usize;
    let mut text_end;

    // Knaster-Tarski least-fixpoint loop (monotone on {Compact, Branch, Long}^N: guaranteed <= 2*N + 1 iterations).
    loop {
        passes += 1;
        label_offsets.clear();
        let mut pc = 0usize;

        for (i, item) in text.items.iter().enumerate() {
            item_offsets[i] = pc;
            match item {
                FragmentItem::Insn32(_) => pc += 4,
                FragmentItem::Insn16(_) => pc += 2,
                FragmentItem::RawBytes(b) => pc += b.len(),
                FragmentItem::Align(a) => {
                    let a = (*a as usize).max(1);
                    let rem = pc % a;
                    if rem != 0 {
                        pc += a - rem;
                    }
                }
                FragmentItem::DefLabel(id) => {
                    if passes == 1 && label_offsets.insert(*id, pc).is_some() {
                        return Err(LayoutError::DuplicateLabel(*id));
                    }
                    label_offsets.insert(*id, pc);
                }
                FragmentItem::RelaxBeqz { .. } => {
                    pc += match tiers[i] {
                        BranchTier::Compact => 2,
                        BranchTier::Branch => 4,
                        BranchTier::Long => 8,
                    };
                }
                FragmentItem::RelaxJ { .. } => {
                    pc += match tiers[i] {
                        BranchTier::Compact => 2,
                        BranchTier::Branch | BranchTier::Long => 4,
                    };
                }
                FragmentItem::LoadLabelAddr { .. } | FragmentItem::LoadPoolAddr { .. } => {
                    pc += 8;
                }
            }
        }
        // Align `.rodata` section to 8 bytes after `.text`.
        let rem = pc % 8;
        if rem != 0 {
            pc += 8 - rem;
        }
        text_end = pc;

        pool_offsets.clear();
        for &(key, bytes) in &rodata_entries {
            pool_offsets.insert(*key, pc);
            pc += bytes.len();
            let r = pc % 4;
            if r != 0 {
                pc += 4 - r;
            }
        }

        // Monotonically relax any branch whose offset exceeds its current tier's reach.
        let mut changed = false;
        for (i, item) in text.items.iter().enumerate() {
            match *item {
                FragmentItem::RelaxBeqz { rs1, target } => {
                    let &t_off = label_offsets
                        .get(&target)
                        .ok_or(LayoutError::UndefinedLabel(target))?;
                    let delta = t_off as i64 - item_offsets[i] as i64;
                    let needed = needed_beqz_tier(rs1, delta, target)?;
                    if needed > tiers[i] {
                        tiers[i] = needed;
                        changed = true;
                    }
                }
                FragmentItem::RelaxJ { target } => {
                    let &t_off = label_offsets
                        .get(&target)
                        .ok_or(LayoutError::UndefinedLabel(target))?;
                    let delta = t_off as i64 - item_offsets[i] as i64;
                    let needed = needed_j_tier(delta, target)?;
                    if needed > tiers[i] {
                        tiers[i] = needed;
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }

    // Final concrete byte emission pass (with post-layout range verification).
    let mut total_bytes = text_end;
    for (_, bytes) in &rodata_entries {
        total_bytes += bytes.len();
        let r = total_bytes % 4;
        if r != 0 {
            total_bytes += 4 - r;
        }
    }
    let mut out = Vec::with_capacity(total_bytes);
    let mut relaxed_branches = 0usize;

    for (i, item) in text.items.iter().enumerate() {
        let here = out.len();
        debug_assert_eq!(here, item_offsets[i]);
        match item {
            FragmentItem::Insn32(w) => out.extend_from_slice(&w.to_le_bytes()),
            FragmentItem::Insn16(h) => out.extend_from_slice(&h.to_le_bytes()),
            FragmentItem::RawBytes(b) => out.extend_from_slice(b),
            FragmentItem::Align(a) => {
                let a = (*a as usize).max(1);
                let rem = out.len() % a;
                if rem != 0 {
                    out.resize(out.len() + (a - rem), 0);
                }
            }
            FragmentItem::DefLabel(_) => {}
            FragmentItem::RelaxBeqz { rs1, target } => {
                let t_off = label_offsets[target];
                let delta = t_off as i64 - here as i64;
                if tiers[i] > BranchTier::Compact {
                    relaxed_branches += 1;
                }
                match tiers[i] {
                    BranchTier::Compact => {
                        debug_assert!((-256..=254).contains(&delta) && (delta & 1) == 0);
                        out.extend_from_slice(&encode_c_beqz(*rs1, delta as i32).to_le_bytes());
                    }
                    BranchTier::Branch => {
                        debug_assert!((-4096..=4094).contains(&delta) && (delta & 1) == 0);
                        out.extend_from_slice(
                            &encode_b(0x63, 0x0, *rs1, 0, delta as i32).to_le_bytes(),
                        );
                    }
                    BranchTier::Long => {
                        // `bne rs1, x0, +8; jal x0, (delta - 4)`
                        let jal_delta = delta - 4;
                        debug_assert!((-1_048_576..=1_048_574).contains(&jal_delta));
                        out.extend_from_slice(&encode_b(0x63, 0x1, *rs1, 0, 8).to_le_bytes());
                        out.extend_from_slice(&encode_j(0x6f, 0, jal_delta as i32).to_le_bytes());
                    }
                }
            }
            FragmentItem::RelaxJ { target } => {
                let t_off = label_offsets[target];
                let delta = t_off as i64 - here as i64;
                if tiers[i] > BranchTier::Compact {
                    relaxed_branches += 1;
                }
                match tiers[i] {
                    BranchTier::Compact => {
                        debug_assert!((-2048..=2046).contains(&delta) && (delta & 1) == 0);
                        out.extend_from_slice(&encode_c_j(delta as i32).to_le_bytes());
                    }
                    BranchTier::Branch | BranchTier::Long => {
                        debug_assert!(
                            (-1_048_576..=1_048_574).contains(&delta) && (delta & 1) == 0
                        );
                        out.extend_from_slice(&encode_j(0x6f, 0, delta as i32).to_le_bytes());
                    }
                }
            }
            FragmentItem::LoadLabelAddr { rd, target } => {
                let &t_off = label_offsets
                    .get(target)
                    .ok_or(LayoutError::UndefinedLabel(*target))?;
                emit_auipc_addi(&mut out, *rd, t_off as i64 - here as i64)?;
            }
            FragmentItem::LoadPoolAddr { rd, pool_key } => {
                let &p_off = pool_offsets
                    .get(pool_key)
                    .ok_or(LayoutError::UndefinedPoolKey(*pool_key))?;
                emit_auipc_addi(&mut out, *rd, p_off as i64 - here as i64)?;
            }
        }
    }

    // Pad to `text_end` and emit `.rodata` in canonical sorted key order.
    if out.len() < text_end {
        out.resize(text_end, 0);
    }
    for (_, bytes) in &rodata_entries {
        out.extend_from_slice(bytes);
        let r = out.len() % 4;
        if r != 0 {
            out.resize(out.len() + (4 - r), 0);
        }
    }

    let mut symbols = BTreeMap::new();
    for (name, lbl) in &text.published {
        let &off = label_offsets
            .get(lbl)
            .ok_or(LayoutError::UndefinedLabel(*lbl))?;
        symbols.insert(name.clone(), off);
    }

    let blob = BlobRope::from_bytes(out);
    let hash = blob.content_hash();
    Ok(LinkedBinary {
        blob,
        hash,
        symbols,
        relaxation_passes: passes,
        relaxed_branches,
    })
}

#[inline]
fn needed_beqz_tier(rs1: u8, delta: i64, target: LabelId) -> Result<BranchTier, LayoutError> {
    if (8..=15).contains(&rs1) && (-256..=254).contains(&delta) && (delta & 1) == 0 {
        Ok(BranchTier::Compact)
    } else if (-4096..=4094).contains(&delta) && (delta & 1) == 0 {
        Ok(BranchTier::Branch)
    } else if (-1_048_572..=1_048_574).contains(&delta) && (delta & 1) == 0 {
        Ok(BranchTier::Long)
    } else {
        Err(LayoutError::BranchOutOfRange {
            target,
            offset: delta,
        })
    }
}

#[inline]
fn needed_j_tier(delta: i64, target: LabelId) -> Result<BranchTier, LayoutError> {
    if (-2048..=2046).contains(&delta) && (delta & 1) == 0 {
        Ok(BranchTier::Compact)
    } else if (-1_048_576..=1_048_574).contains(&delta) && (delta & 1) == 0 {
        Ok(BranchTier::Branch)
    } else {
        Err(LayoutError::BranchOutOfRange {
            target,
            offset: delta,
        })
    }
}

// --- Bit-accurate RV64I / RVC encoders ---

#[inline]
fn encode_r(opcode: u32, rd: u8, funct3: u32, rs1: u8, rs2: u8, funct7: u32) -> u32 {
    (funct7 << 25)
        | ((rs2 as u32 & 0x1f) << 20)
        | ((rs1 as u32 & 0x1f) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd as u32 & 0x1f) << 7)
        | (opcode & 0x7f)
}

#[inline]
fn encode_i(opcode: u32, rd: u8, funct3: u32, rs1: u8, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20)
        | ((rs1 as u32 & 0x1f) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd as u32 & 0x1f) << 7)
        | (opcode & 0x7f)
}

#[inline]
fn encode_s(opcode: u32, funct3: u32, rs1: u8, rs2: u8, imm: i32) -> u32 {
    let u = imm as u32;
    let hi = (u >> 5) & 0x7f;
    let lo = u & 0x1f;
    (hi << 25)
        | ((rs2 as u32 & 0x1f) << 20)
        | ((rs1 as u32 & 0x1f) << 15)
        | ((funct3 & 0x7) << 12)
        | (lo << 7)
        | (opcode & 0x7f)
}

#[inline]
fn encode_b(opcode: u32, funct3: u32, rs1: u8, rs2: u8, imm: i32) -> u32 {
    let u = imm as u32;
    let b12 = (u >> 12) & 1;
    let b11 = (u >> 11) & 1;
    let b10_5 = (u >> 5) & 0x3f;
    let b4_1 = (u >> 1) & 0xf;
    (b12 << 31)
        | (b10_5 << 25)
        | ((rs2 as u32 & 0x1f) << 20)
        | ((rs1 as u32 & 0x1f) << 15)
        | ((funct3 & 0x7) << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | (opcode & 0x7f)
}

#[inline]
fn encode_j(opcode: u32, rd: u8, imm: i32) -> u32 {
    let u = imm as u32;
    let b20 = (u >> 20) & 1;
    let b10_1 = (u >> 1) & 0x3ff;
    let b11 = (u >> 11) & 1;
    let b19_12 = (u >> 12) & 0xff;
    (b20 << 31)
        | (b10_1 << 21)
        | (b11 << 20)
        | (b19_12 << 12)
        | ((rd as u32 & 0x1f) << 7)
        | (opcode & 0x7f)
}

#[inline]
fn encode_u(opcode: u32, rd: u8, imm20: u32) -> u32 {
    (imm20 & 0xffff_f000) | ((rd as u32 & 0x1f) << 7) | (opcode & 0x7f)
}

#[inline]
fn emit_auipc_addi(out: &mut Vec<u8>, rd: u8, delta: i64) -> Result<(), LayoutError> {
    // Exact signed 32-bit PC-relative reach of `auipc` (hi20) + sign-extended `addi` (lo12) (`R6-S3-L4`):
    // `[-2^31 - 2048, 2^31 - 2049]` = `[-0x8000_0800, 0x7fff_f7ff]`.
    const MIN_AUIPC_ADDI_DELTA: i64 = -0x8000_0800;
    const MAX_AUIPC_ADDI_DELTA: i64 = 0x7fff_f7ff;
    if !(MIN_AUIPC_ADDI_DELTA..=MAX_AUIPC_ADDI_DELTA).contains(&delta) {
        return Err(LayoutError::AddrOutOfRange { offset: delta });
    }
    let lo = ((delta as i32) << 20) >> 20;
    let hi = (delta - lo as i64) as i32 as u32;
    out.extend_from_slice(&encode_u(0x17, rd, hi).to_le_bytes());
    out.extend_from_slice(&encode_i(0x13, rd, 0x0, rd, lo).to_le_bytes());
    Ok(())
}

#[inline]
fn encode_c_beqz(rs1: u8, imm: i32) -> u16 {
    let u = imm as u32;
    let r = (rs1 - 8) as u32 & 0x7;
    let b8 = (u >> 8) & 1;
    let b4_3 = (u >> 3) & 0x3;
    let b7_6 = (u >> 6) & 0x3;
    let b2_1 = (u >> 1) & 0x3;
    let b5 = (u >> 5) & 1;
    ((0b110 << 13)
        | (b8 << 12)
        | (b4_3 << 10)
        | (r << 7)
        | (b7_6 << 5)
        | (b2_1 << 3)
        | (b5 << 2)
        | 0b01) as u16
}

#[inline]
fn encode_c_j(imm: i32) -> u16 {
    let u = imm as u32;
    let b11 = (u >> 11) & 1;
    let b4 = (u >> 4) & 1;
    let b9_8 = (u >> 8) & 0x3;
    let b10 = (u >> 10) & 1;
    let b6 = (u >> 6) & 1;
    let b7 = (u >> 7) & 1;
    let b3_1 = (u >> 1) & 0x7;
    let b5 = (u >> 5) & 1;
    ((0b101 << 13)
        | (b11 << 12)
        | (b4 << 11)
        | (b9_8 << 9)
        | (b10 << 8)
        | (b6 << 7)
        | (b7 << 6)
        | (b3_1 << 3)
        | (b5 << 2)
        | 0b01) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r6_s3_l4_auipc_addi_enforces_signed_32bit_reach() {
        let mut out = Vec::new();
        assert!(emit_auipc_addi(&mut out, 10, -0x8000_0800).is_ok());
        assert!(emit_auipc_addi(&mut out, 10, 0x7fff_f7ff).is_ok());
        assert_eq!(out.len(), 16);
        assert_eq!(
            emit_auipc_addi(&mut out, 10, -0x8000_0801),
            Err(LayoutError::AddrOutOfRange {
                offset: -0x8000_0801
            })
        );
        assert_eq!(
            emit_auipc_addi(&mut out, 10, 0x7fff_f800),
            Err(LayoutError::AddrOutOfRange {
                offset: 0x7fff_f800
            })
        );
    }
}
