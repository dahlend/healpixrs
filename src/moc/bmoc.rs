//! Boolean Multi-Order Coverage map (BMOC).
//!
//! A [`Bmoc`] is like a [`Moc`](crate::Moc) but each cell carries an extra
//! bit indicating whether the cell is **fully** or **partially** covered by
//! the region of interest.  This is the natural return type for spatial
//! queries: interior cells are marked *full*, boundary cells *partial*.
//!
//! ## Packed representation
//!
//! Each entry is a `u64` encoding `(depth, hash, is_full)`:
//!
//! ```text
//!   raw = hash << (2*(depth_max - depth) + 1) | is_full_flag
//! ```
//!
//! This layout preserves Z-order: sorting by raw value groups cells
//! hierarchically, which makes merge-join set operations natural.

use crate::coords::Pointing;
use crate::nest::ang2pix_nest;

use super::Moc;
use super::uniq::{self, DEPTH_MAX};

// For simplicity and clarity, we store entries as small structs packed into
// a Vec, avoiding the bit-packing complexity entirely. This matches the
// zero-dependency ethos -- clear code over micro-optimization.

/// A single cell in a [`Bmoc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BmocCell {
    /// Depth (order) of this cell, in `0..=29`.
    pub depth: u8,
    /// NESTED hash at `depth`.
    pub hash: u64,
    /// `true` if the cell is fully covered; `false` if partially covered.
    pub is_full: bool,
}

impl BmocCell {
    /// Create a new cell.
    #[inline]
    pub(crate) fn new(depth: u8, hash: u64, is_full: bool) -> Self {
        Self {
            depth,
            hash,
            is_full,
        }
    }

    /// Pack into a `u64` for compact sorted storage.
    ///
    /// Layout (MSB to LSB):
    ///   - bits 63..59: depth (5 bits, 0-29)
    ///   - bit 58: is_full flag
    ///   - bits 57..0: hash left-shifted to fill remaining space
    ///
    /// This preserves natural ordering by depth-first, hash-second.
    #[inline]
    fn to_raw(self, depth_max: u8) -> u64 {
        // Shift hash so that cells sort in Z-order at the finest level.
        let shift = 2 * (depth_max - self.depth) as u32;
        let hash_shifted = self.hash << shift;
        // Pack: [depth:5][is_full:1][hash_shifted:58]
        ((self.depth as u64) << 59) | ((self.is_full as u64) << 58) | hash_shifted
    }

    /// Unpack from a `u64`.
    #[inline]
    fn from_raw(raw: u64, depth_max: u8) -> Self {
        let depth = (raw >> 59) as u8;
        let is_full = ((raw >> 58) & 1) != 0;
        let shift = 2 * (depth_max - depth) as u32;
        let hash = (raw & ((1u64 << 58) - 1)) >> shift;
        Self {
            depth,
            hash,
            is_full,
        }
    }
}

impl std::fmt::Display for BmocCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let flag = if self.is_full { "full" } else { "partial" };
        write!(f, "d{}h{}[{}]", self.depth, self.hash, flag)
    }
}

// ----------------- Bmoc -----------------

/// A Boolean Multi-Order Coverage map.
///
/// Each cell carries a flag indicating full or partial coverage.
/// Cells are stored sorted in Z-order (by their packed raw value).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bmoc {
    depth_max: u8,
    /// Sorted packed entries.
    entries: Vec<u64>,
}

impl Bmoc {
    /// Create an empty BMOC.
    #[inline]
    pub fn new(depth_max: u8) -> Self {
        debug_assert!(depth_max <= DEPTH_MAX);
        Self {
            depth_max,
            entries: Vec::new(),
        }
    }

    /// Build from a pre-sorted slice of raw packed entries.
    #[allow(dead_code)]
    pub(crate) fn from_raw_sorted(depth_max: u8, entries: Vec<u64>) -> Self {
        Self { depth_max, entries }
    }

    /// Maximum depth of this BMOC.
    #[inline]
    pub fn depth_max(&self) -> u8 {
        self.depth_max
    }

    /// Number of cells (full + partial).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if the BMOC contains no cells.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate over all cells with their coverage flags.
    pub fn iter(&self) -> impl Iterator<Item = BmocCell> + '_ {
        let dm = self.depth_max;
        self.entries
            .iter()
            .map(move |&raw| BmocCell::from_raw(raw, dm))
    }

    /// Iterate over only the fully-covered cells.
    pub fn full_cells(&self) -> impl Iterator<Item = (u8, u64)> + '_ {
        self.iter().filter(|c| c.is_full).map(|c| (c.depth, c.hash))
    }

    /// Iterate over only the partially-covered cells.
    pub fn partial_cells(&self) -> impl Iterator<Item = (u8, u64)> + '_ {
        self.iter()
            .filter(|c| !c.is_full)
            .map(|c| (c.depth, c.hash))
    }

    /// Number of fully-covered cells.
    pub fn n_full(&self) -> usize {
        self.iter().filter(|c| c.is_full).count()
    }

    /// Number of partially-covered cells.
    pub fn n_partial(&self) -> usize {
        self.len() - self.n_full()
    }

    /// Expand to a flat sorted `Vec` of pixel indices at `depth_max`.
    /// Only **fully**-covered cells are included.
    pub fn to_flat_full(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for cell in self.iter() {
            if cell.is_full {
                out.extend(uniq::expand_hash(cell.hash, cell.depth, self.depth_max));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Expand to a flat sorted `Vec` of pixel indices at `depth_max`.
    /// Both full and partial cells are included.
    pub fn to_flat_all(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for cell in self.iter() {
            out.extend(uniq::expand_hash(cell.hash, cell.depth, self.depth_max));
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Convert to a plain [`Moc`], discarding the full/partial distinction.
    pub fn to_moc(&self) -> Moc {
        let cells: Vec<(u8, u64)> = self.iter().map(|c| (c.depth, c.hash)).collect();
        Moc::from_cells(self.depth_max, &cells)
    }

    /// True if the point is in a **fully**-covered cell.
    pub fn contains_full(&self, dir: Pointing) -> bool {
        let nside = uniq::depth_to_nside(self.depth_max);
        let hash = ang2pix_nest(nside, self.depth_max, dir);
        self.point_status(hash) == Some(true)
    }

    /// True if the point is in **any** cell (full or partial).
    pub fn contains_any(&self, dir: Pointing) -> bool {
        let nside = uniq::depth_to_nside(self.depth_max);
        let hash = ang2pix_nest(nside, self.depth_max, dir);
        self.point_status(hash).is_some()
    }

    /// Sky fraction covered by **fully**-covered cells.
    pub fn sky_fraction_full(&self) -> f64 {
        uniq::sky_fraction(
            self.depth_max,
            self.iter().filter(|c| c.is_full).map(|c| c.depth),
        )
    }

    /// Sky fraction covered by **all** cells (full + partial).
    pub fn sky_fraction_any(&self) -> f64 {
        uniq::sky_fraction(self.depth_max, self.iter().map(|c| c.depth))
    }

    // ----------- Set operations -----------

    /// Complement: full cells become empty, empty become full,
    /// partial cells become partial.
    pub fn not(&self) -> Bmoc {
        let moc = self.to_moc();
        let complement = moc.not();
        // All cells in the complement are fully covered (by the complement region).
        let entries: Vec<u64> = complement
            .iter()
            .map(|(d, h)| BmocCell::new(d, h, true).to_raw(self.depth_max))
            .collect();
        Bmoc {
            depth_max: self.depth_max,
            entries,
        }
    }

    /// Intersection: cells must be in both BMOCs. A cell is full only if
    /// full in both inputs.
    pub fn and(&self, other: &Bmoc) -> Bmoc {
        let depth_max = self.depth_max.max(other.depth_max);
        let a = self.to_flagged_flat(depth_max);
        let b = other.to_flagged_flat(depth_max);
        let mut entries = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            match a[i].0.cmp(&b[j].0) {
                std::cmp::Ordering::Equal => {
                    entries
                        .push(BmocCell::new(depth_max, a[i].0, a[i].1 && b[j].1).to_raw(depth_max));
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        let mut bmoc = Bmoc { depth_max, entries };
        bmoc.canonicalize();
        bmoc
    }

    /// Union: cells in either BMOC. A cell is full if full in either input.
    pub fn or(&self, other: &Bmoc) -> Bmoc {
        let depth_max = self.depth_max.max(other.depth_max);
        let a = self.to_flagged_flat(depth_max);
        let b = other.to_flagged_flat(depth_max);
        let to_raw = |&(h, f): &(u64, bool)| BmocCell::new(depth_max, h, f).to_raw(depth_max);
        let mut entries = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            match a[i].0.cmp(&b[j].0) {
                std::cmp::Ordering::Equal => {
                    entries.push(to_raw(&(a[i].0, a[i].1 || b[j].1)));
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => {
                    entries.push(to_raw(&a[i]));
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    entries.push(to_raw(&b[j]));
                    j += 1;
                }
            }
        }
        entries.extend(a[i..].iter().map(to_raw));
        entries.extend(b[j..].iter().map(to_raw));
        let mut bmoc = Bmoc { depth_max, entries };
        bmoc.canonicalize();
        bmoc
    }

    /// Symmetric difference.
    pub fn xor(&self, other: &Bmoc) -> Bmoc {
        let depth_max = self.depth_max.max(other.depth_max);
        let a = self.to_flagged_flat(depth_max);
        let b = other.to_flagged_flat(depth_max);
        let to_raw = |&(h, f): &(u64, bool)| BmocCell::new(depth_max, h, f).to_raw(depth_max);
        let mut entries = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            match a[i].0.cmp(&b[j].0) {
                std::cmp::Ordering::Equal => {
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => {
                    entries.push(to_raw(&a[i]));
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    entries.push(to_raw(&b[j]));
                    j += 1;
                }
            }
        }
        entries.extend(a[i..].iter().map(to_raw));
        entries.extend(b[j..].iter().map(to_raw));
        let mut bmoc = Bmoc { depth_max, entries };
        bmoc.canonicalize();
        bmoc
    }

    // ----------- Internal helpers -----------

    /// Expand all cells to `depth` and return sorted `(hash, is_full)` pairs.
    fn to_flagged_flat(&self, depth: u8) -> Vec<(u64, bool)> {
        let mut out = Vec::new();
        for cell in self.iter() {
            if cell.depth <= depth {
                for h in uniq::expand_hash(cell.hash, cell.depth, depth) {
                    out.push((h, cell.is_full));
                }
            } else {
                let dd = cell.depth - depth;
                out.push((cell.hash >> (2 * dd as u32), cell.is_full));
            }
        }
        out.sort_unstable_by_key(|&(h, _)| h);
        out.dedup_by_key(|e| e.0);
        out
    }

    /// Check if a hash at depth_max is in the BMOC. Returns `Some(is_full)` or `None`.
    ///
    /// Uses binary search at each candidate depth, giving O(depth_max x log n)
    /// instead of the naive O(n) linear scan.
    fn point_status(&self, hash_at_max: u64) -> Option<bool> {
        // Check from deepest (depth_max) to shallowest (0). At each depth
        // we compute the ancestor hash and binary-search for matching cells.
        for d in (0..=self.depth_max).rev() {
            let dd = self.depth_max - d;
            let ancestor_hash = hash_at_max >> (2 * dd as u32);
            // Search for exact raw values (is_full = false, then true).
            let raw_false = BmocCell::new(d, ancestor_hash, false).to_raw(self.depth_max);
            if self.entries.binary_search(&raw_false).is_ok() {
                return Some(false);
            }
            let raw_true = BmocCell::new(d, ancestor_hash, true).to_raw(self.depth_max);
            if self.entries.binary_search(&raw_true).is_ok() {
                return Some(true);
            }
        }
        None
    }

    /// Merge sibling groups where all 4 siblings have the same flag.
    fn canonicalize(&mut self) {
        let dm = self.depth_max;
        super::merge_siblings(
            &mut self.entries,
            |e| {
                let c = BmocCell::from_raw(e, dm);
                (c.depth, c.hash, c.is_full as u64)
            },
            |d, h, k| {
                BmocCell {
                    depth: d,
                    hash: h,
                    is_full: k != 0,
                }
                .to_raw(dm)
            },
        );
    }
}

// ----------- std::ops trait impls -----------

impl std::ops::BitAnd for &Bmoc {
    type Output = Bmoc;
    fn bitand(self, rhs: Self) -> Bmoc {
        self.and(rhs)
    }
}

impl std::ops::BitOr for &Bmoc {
    type Output = Bmoc;
    fn bitor(self, rhs: Self) -> Bmoc {
        self.or(rhs)
    }
}

impl std::ops::BitXor for &Bmoc {
    type Output = Bmoc;
    fn bitxor(self, rhs: Self) -> Bmoc {
        self.xor(rhs)
    }
}

impl std::ops::Not for &Bmoc {
    type Output = Bmoc;
    fn not(self) -> Bmoc {
        Bmoc::not(self)
    }
}

// ----------- IntoIterator -----------

impl<'a> IntoIterator for &'a Bmoc {
    type Item = BmocCell;
    type IntoIter = BmocIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        BmocIter {
            inner: self.entries.iter(),
            depth_max: self.depth_max,
        }
    }
}

/// Iterator over [`BmocCell`] entries of a [`Bmoc`].
pub struct BmocIter<'a> {
    inner: std::slice::Iter<'a, u64>,
    depth_max: u8,
}

impl Iterator for BmocIter<'_> {
    type Item = BmocCell;
    fn next(&mut self) -> Option<Self::Item> {
        self.inner
            .next()
            .map(|&raw| BmocCell::from_raw(raw, self.depth_max))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl ExactSizeIterator for BmocIter<'_> {}

impl std::fmt::Display for Bmoc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Bmoc(depth_max={}, cells={}, full={}, partial={})",
            self.depth_max,
            self.len(),
            self.n_full(),
            self.n_partial()
        )
    }
}

// ----------------- BmocBuilder -----------------

/// Accumulates cells during a recursive query traversal and produces a
/// sorted, canonicalized [`Bmoc`].
pub(crate) struct BmocBuilder {
    depth_max: u8,
    cells: Vec<BmocCell>,
}

impl BmocBuilder {
    /// Create a new builder with an estimated capacity.
    pub fn new(depth_max: u8, capacity: usize) -> Self {
        Self {
            depth_max,
            cells: Vec::with_capacity(capacity),
        }
    }

    /// Push a fully-covered cell.
    #[inline]
    pub fn push_full(&mut self, depth: u8, hash: u64) {
        self.cells.push(BmocCell::new(depth, hash, true));
    }

    /// Push a partially-covered cell (boundary cell at max depth).
    #[inline]
    pub fn push_partial(&mut self, depth: u8, hash: u64) {
        self.cells.push(BmocCell::new(depth, hash, false));
    }

    /// Finalize into a sorted, canonicalized [`Bmoc`].
    pub fn build(mut self) -> Bmoc {
        // Sort by packed raw value (which preserves Z-order)
        self.cells
            .sort_unstable_by_key(|c| c.to_raw(self.depth_max));
        let entries: Vec<u64> = self
            .cells
            .iter()
            .map(|c| c.to_raw(self.depth_max))
            .collect();
        let mut bmoc = Bmoc {
            depth_max: self.depth_max,
            entries,
        };
        bmoc.canonicalize();
        bmoc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_bmoc() {
        let b = Bmoc::new(3);
        assert!(b.is_empty());
        assert_eq!(b.n_full(), 0);
        assert_eq!(b.n_partial(), 0);
        assert_eq!(b.sky_fraction_full(), 0.0);
        assert_eq!(b.sky_fraction_any(), 0.0);
    }

    #[test]
    fn builder_basic() {
        let mut builder = BmocBuilder::new(3, 4);
        builder.push_full(0, 0);
        builder.push_partial(3, 100);
        let bmoc = builder.build();
        assert_eq!(bmoc.len(), 2);
        assert_eq!(bmoc.n_full(), 1);
        assert_eq!(bmoc.n_partial(), 1);
    }

    #[test]
    fn cell_raw_round_trip() {
        for depth in 0..=10u8 {
            for &hash in &[0u64, 1, 7, 42] {
                if hash >= uniq::n_hash(depth) {
                    continue;
                }
                for is_full in [true, false] {
                    let cell = BmocCell {
                        depth,
                        hash,
                        is_full,
                    };
                    let raw = cell.to_raw(10);
                    let back = BmocCell::from_raw(raw, 10);
                    assert_eq!(cell, back, "round-trip failed: {cell:?}");
                }
            }
        }
    }

    #[test]
    fn to_moc_conversion() {
        let mut builder = BmocBuilder::new(2, 4);
        builder.push_full(0, 0);
        builder.push_partial(2, 20);
        let bmoc = builder.build();
        let moc = bmoc.to_moc();
        assert!(moc.contains(0, 0));
        assert!(moc.contains(2, 20));
    }

    #[test]
    fn canonicalize_siblings() {
        let mut builder = BmocBuilder::new(3, 4);
        builder.push_full(2, 0);
        builder.push_full(2, 1);
        builder.push_full(2, 2);
        builder.push_full(2, 3);
        let bmoc = builder.build();
        // 4 full siblings should merge into 1 full parent
        assert_eq!(bmoc.len(), 1);
        let cell = bmoc.iter().next().unwrap();
        assert_eq!(cell.depth, 1);
        assert_eq!(cell.hash, 0);
        assert!(cell.is_full);
    }

    #[test]
    fn no_merge_mixed_flags() {
        let mut builder = BmocBuilder::new(3, 4);
        builder.push_full(2, 0);
        builder.push_full(2, 1);
        builder.push_partial(2, 2);
        builder.push_full(2, 3);
        let bmoc = builder.build();
        // Siblings with mixed flags should NOT merge
        assert_eq!(bmoc.len(), 4);
    }

    #[test]
    fn sky_fraction() {
        let mut builder = BmocBuilder::new(0, 12);
        for h in 0..12 {
            builder.push_full(0, h);
        }
        let bmoc = builder.build();
        assert!((bmoc.sky_fraction_full() - 1.0).abs() < 1e-12);
        assert!((bmoc.sky_fraction_any() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn to_flat_full_only() {
        let mut builder = BmocBuilder::new(2, 4);
        builder.push_full(2, 0);
        builder.push_partial(2, 1);
        let bmoc = builder.build();
        let full_flat = bmoc.to_flat_full();
        let all_flat = bmoc.to_flat_all();
        assert_eq!(full_flat, vec![0]);
        assert_eq!(all_flat, vec![0, 1]);
    }

    #[test]
    fn and_operation() {
        let mut b1 = BmocBuilder::new(2, 4);
        b1.push_full(2, 0);
        b1.push_full(2, 1);
        let bm1 = b1.build();

        let mut b2 = BmocBuilder::new(2, 4);
        b2.push_full(2, 1);
        b2.push_full(2, 2);
        let bm2 = b2.build();

        let result = bm1.and(&bm2);
        let cells: Vec<_> = result.iter().collect();
        assert_eq!(cells.len(), 1);
        assert_eq!(cells[0].hash, 1);
        assert!(cells[0].is_full);
    }

    #[test]
    fn or_operation() {
        let mut b1 = BmocBuilder::new(2, 4);
        b1.push_full(2, 0);
        let bm1 = b1.build();

        let mut b2 = BmocBuilder::new(2, 4);
        b2.push_full(2, 1);
        let bm2 = b2.build();

        let result = bm1.or(&bm2);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn xor_operation() {
        let mut b1 = BmocBuilder::new(2, 4);
        b1.push_full(2, 0);
        b1.push_full(2, 1);
        let bm1 = b1.build();

        let mut b2 = BmocBuilder::new(2, 4);
        b2.push_full(2, 1);
        b2.push_full(2, 2);
        let bm2 = b2.build();

        let result = bm1.xor(&bm2);
        let cells: Vec<_> = result.iter().collect();
        assert_eq!(cells.len(), 2);
        // Should contain 0 and 2, not 1
        let hashes: Vec<u64> = cells.iter().map(|c| c.hash).collect();
        assert!(hashes.contains(&0));
        assert!(hashes.contains(&2));
    }

    #[test]
    fn not_operation() {
        // Create BMOC covering base cell 0
        let mut b = BmocBuilder::new(0, 1);
        b.push_full(0, 0);
        let bmoc = b.build();
        let complement = bmoc.not();
        // Should have 11 full base cells
        assert_eq!(complement.n_full(), 11);
    }
}
