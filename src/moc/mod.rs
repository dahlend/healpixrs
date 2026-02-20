//! Multi-Order Coverage map (MOC).
//!
//! A [`Moc`] represents a region on the sphere as a sorted, non-overlapping
//! set of HEALPix cells at varying depths. Cells are kept in **canonical
//! form**: no cell is a descendant of another cell in the set, and whenever
//! all four siblings of a parent are present they are merged upward.
//!
//! All set operations (`and`, `or`, `not`, `xor`) run in *O(n + m)* time
//! via a merge-join on the sorted uniq arrays.

pub mod bmoc;
pub mod mom;
pub mod uniq;

pub use bmoc::{Bmoc, BmocCell};
pub use uniq::{DEPTH_MAX, from_uniq, to_uniq};

use crate::coords::Pointing;
use crate::nest::ang2pix_nest;

// ----------------------------- Moc ------------------------------

/// A Multi-Order Coverage map: a set of HEALPix NESTED cells at varying
/// depths, stored as a sorted array of uniq-encoded cell indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Moc {
    depth_max: u8,
    /// Sorted, non-overlapping, canonical uniq values.
    entries: Vec<u64>,
}

impl Moc {
    /// Create an empty MOC.
    #[inline]
    pub fn new(depth_max: u8) -> Self {
        debug_assert!(depth_max <= DEPTH_MAX);
        Self {
            depth_max,
            entries: Vec::new(),
        }
    }

    /// Build a MOC from a flat list of pixel indices all at the same depth.
    ///
    /// The pixels need not be sorted or deduplicated.
    pub fn from_fixed_depth(depth: u8, pixels: &[u64]) -> Self {
        let mut uniqs: Vec<u64> = pixels.iter().map(|&h| uniq::to_uniq(depth, h)).collect();
        uniqs.sort_unstable();
        uniqs.dedup();
        let mut moc = Self {
            depth_max: depth,
            entries: uniqs,
        };
        moc.canonicalize();
        moc
    }

    /// Build a MOC from an unsorted list of `(depth, hash)` pairs.
    ///
    /// Automatically sorts, deduplicates, removes nested children, and
    /// merges complete sibling groups upward.
    pub fn from_cells(depth_max: u8, cells: &[(u8, u64)]) -> Self {
        let mut uniqs: Vec<u64> = cells.iter().map(|&(d, h)| uniq::to_uniq(d, h)).collect();
        uniqs.sort_unstable();
        uniqs.dedup();
        let mut moc = Self {
            depth_max,
            entries: uniqs,
        };
        moc.remove_overlaps();
        moc.canonicalize();
        moc
    }

    /// Maximum depth of this MOC.
    #[inline]
    pub fn depth_max(&self) -> u8 {
        self.depth_max
    }

    /// Number of cells (at all depths combined).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if the MOC contains no cells.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate over `(depth, hash)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (u8, u64)> + '_ {
        self.entries.iter().map(|&u| uniq::from_uniq(u))
    }

    /// Expand all cells to `target_depth` and return a sorted `Vec` of
    /// hashes at that depth.
    pub fn to_flat(&self, target_depth: u8) -> Vec<u64> {
        let mut out = Vec::new();
        for &u in &self.entries {
            let (d, h) = uniq::from_uniq(u);
            if d <= target_depth {
                out.extend(uniq::expand_hash(h, d, target_depth));
            } else {
                let dd = d - target_depth;
                out.push(h >> (2 * dd as u32));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// True if the given `(depth, hash)` cell is fully contained in this MOC.
    pub fn contains(&self, depth: u8, hash: u64) -> bool {
        let u = uniq::to_uniq(depth, hash);
        if self.entries.binary_search(&u).is_ok() {
            return true;
        }
        uniq::ancestors(depth, hash)
            .any(|(d, h)| self.entries.binary_search(&uniq::to_uniq(d, h)).is_ok())
    }

    /// True if the given direction falls inside the MOC.
    pub fn contains_point(&self, dir: Pointing) -> bool {
        // Hash at depth_max, then check containment.
        let nside = uniq::depth_to_nside(self.depth_max);
        let hash = ang2pix_nest(nside, self.depth_max, dir);
        self.contains(self.depth_max, hash)
    }

    /// Fraction of the sphere covered, in `[0.0, 1.0]`.
    pub fn sky_fraction(&self) -> f64 {
        uniq::sky_fraction(
            self.depth_max,
            self.entries.iter().map(|&u| uniq::from_uniq(u).0),
        )
    }

    // ----------- Set operations (merge-join) -----------

    /// Complement: all cells NOT in this MOC, at `depth_max` resolution.
    pub fn not(&self) -> Moc {
        let all_at_max = uniq::n_hash(self.depth_max);
        let flat = self.to_flat(self.depth_max);
        let mut complement = Vec::new();
        let mut idx = 0usize;
        for h in 0..all_at_max {
            if idx < flat.len() && flat[idx] == h {
                idx += 1;
            } else {
                complement.push(uniq::to_uniq(self.depth_max, h));
            }
        }
        let mut moc = Self {
            depth_max: self.depth_max,
            entries: complement,
        };
        moc.canonicalize();
        moc
    }

    /// Intersection of two MOCs.
    pub fn and(&self, other: &Moc) -> Moc {
        self.binary_op(other, sorted_intersect)
    }

    /// Union of two MOCs.
    pub fn or(&self, other: &Moc) -> Moc {
        self.binary_op(other, sorted_union)
    }

    /// Symmetric difference of two MOCs.
    pub fn xor(&self, other: &Moc) -> Moc {
        self.binary_op(other, sorted_xor)
    }

    /// Degrade to a lower `depth_max`, merging cells upward.
    pub fn degraded(&self, new_depth_max: u8) -> Moc {
        if new_depth_max >= self.depth_max {
            return self.clone();
        }
        let flat = self.to_flat(new_depth_max);
        let entries = flat
            .into_iter()
            .map(|h| uniq::to_uniq(new_depth_max, h))
            .collect();
        let mut moc = Self {
            depth_max: new_depth_max,
            entries,
        };
        moc.canonicalize();
        moc
    }

    // ----------- Internal helpers -----------

    /// Apply a sorted-array set operation to two MOCs.
    fn binary_op(&self, other: &Moc, op: fn(&[u64], &[u64]) -> Vec<u64>) -> Moc {
        let depth_max = self.depth_max.max(other.depth_max);
        let a = self.to_flat(depth_max);
        let b = other.to_flat(depth_max);
        let entries = op(&a, &b)
            .into_iter()
            .map(|h| uniq::to_uniq(depth_max, h))
            .collect();
        let mut moc = Self { depth_max, entries };
        moc.canonicalize();
        moc
    }

    /// Remove children that are already covered by an ancestor.
    fn remove_overlaps(&mut self) {
        remove_overlaps_by_key(&mut self.entries, |&u| u);
    }

    /// Merge complete sibling groups upward until no more merges are possible.
    fn canonicalize(&mut self) {
        merge_siblings(
            &mut self.entries,
            |e| {
                let (d, h) = uniq::from_uniq(e);
                (d, h, 0)
            },
            |d, h, _| uniq::to_uniq(d, h),
        );
    }
}

// ----------- Shared sibling merge -----------

/// Merge groups of four sibling cells upward until no more merges are
/// possible.
///
/// This is the core canonicalization loop shared by [`Moc`] and
/// [`Bmoc`](crate::Bmoc).
///
/// * `decode` -- unpack one entry into `(depth, hash, extra_key)`.
///   For `Moc` the extra key is `0`. For `Bmoc` it encodes the
///   `is_full` flag so that only siblings with the *same* flag merge.
/// * `encode` -- repack a merged parent as `(depth-1, hash>>2, extra_key)`.
pub(crate) fn merge_siblings<D, E>(entries: &mut Vec<u64>, decode: D, encode: E)
where
    D: Fn(u64) -> (u8, u64, u64),
    E: Fn(u8, u64, u64) -> u64,
{
    loop {
        let mut merged = false;
        let mut new = Vec::with_capacity(entries.len());
        let mut i = 0;
        while i < entries.len() {
            if i + 3 < entries.len() {
                let (d0, h0, k0) = decode(entries[i]);
                let (d1, h1, k1) = decode(entries[i + 1]);
                let (d2, h2, k2) = decode(entries[i + 2]);
                let (d3, h3, k3) = decode(entries[i + 3]);
                if d0 > 0
                    && d0 == d1
                    && d1 == d2
                    && d2 == d3
                    && k0 == k1
                    && k1 == k2
                    && k2 == k3
                    && h0 >> 2 == h1 >> 2
                    && h1 >> 2 == h2 >> 2
                    && h2 >> 2 == h3 >> 2
                    && h0 & 3 == 0
                    && h1 & 3 == 1
                    && h2 & 3 == 2
                    && h3 & 3 == 3
                {
                    new.push(encode(d0 - 1, h0 >> 2, k0));
                    merged = true;
                    i += 4;
                    continue;
                }
            }
            new.push(entries[i]);
            i += 1;
        }
        // Re-sort after merges to maintain sorted order for binary search.
        if merged {
            new.sort_unstable();
        }
        *entries = new;
        if !merged {
            break;
        }
    }
}

// ----------- Overlap removal -----------

/// Remove entries whose cells are covered by an ancestor in the same list.
///
/// `key_fn` extracts the uniq value from each entry. The list must be
/// sorted by key. Shared by [`Moc`] and [`Mom`](crate::mom::Mom).
pub(crate) fn remove_overlaps_by_key<T>(entries: &mut Vec<T>, key_fn: impl Fn(&T) -> u64) {
    if entries.len() <= 1 {
        return;
    }
    let uniqs: Vec<u64> = entries.iter().map(&key_fn).collect();
    let mut keep = vec![true; entries.len()];
    for (idx, &u) in uniqs.iter().enumerate() {
        let (d, h) = uniq::from_uniq(u);
        if uniq::ancestors(d, h).any(|(ad, ah)| uniqs.binary_search(&uniq::to_uniq(ad, ah)).is_ok())
        {
            keep[idx] = false;
        }
    }
    let mut i = 0;
    entries.retain(|_| {
        let k = keep[i];
        i += 1;
        k
    });
}

// ----------- Sorted-array set helpers -----------

fn sorted_intersect(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    out
}

fn sorted_union(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

fn sorted_xor(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

// ----------- std::ops trait impls -----------

impl std::ops::BitAnd for &Moc {
    type Output = Moc;
    fn bitand(self, rhs: Self) -> Moc {
        self.and(rhs)
    }
}

impl std::ops::BitOr for &Moc {
    type Output = Moc;
    fn bitor(self, rhs: Self) -> Moc {
        self.or(rhs)
    }
}

impl std::ops::BitXor for &Moc {
    type Output = Moc;
    fn bitxor(self, rhs: Self) -> Moc {
        self.xor(rhs)
    }
}

impl std::ops::Not for &Moc {
    type Output = Moc;
    fn not(self) -> Moc {
        Moc::not(self)
    }
}

// ----------- IntoIterator -----------

impl<'a> IntoIterator for &'a Moc {
    type Item = (u8, u64);
    type IntoIter = MocIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        MocIter {
            inner: self.entries.iter(),
        }
    }
}

/// Iterator over `(depth, hash)` pairs of a [`Moc`].
pub struct MocIter<'a> {
    inner: std::slice::Iter<'a, u64>,
}

impl Iterator for MocIter<'_> {
    type Item = (u8, u64);
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|&u| uniq::from_uniq(u))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl ExactSizeIterator for MocIter<'_> {}

// ----------- Display -----------

impl std::fmt::Display for Moc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Moc(depth_max={}, cells={})", self.depth_max, self.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_moc() {
        let m = Moc::new(3);
        assert!(m.is_empty());
        assert_eq!(m.sky_fraction(), 0.0);
    }

    #[test]
    fn from_fixed_depth() {
        let m = Moc::from_fixed_depth(2, &[0, 1, 2, 3, 4, 5]);
        assert!(!m.is_empty());
    }

    #[test]
    fn sibling_merge() {
        // Four siblings at depth 2 should merge into one cell at depth 1.
        let m = Moc::from_fixed_depth(2, &[0, 1, 2, 3]);
        assert_eq!(m.len(), 1);
        let (d, h) = m.iter().next().unwrap();
        assert_eq!(d, 1);
        assert_eq!(h, 0);
    }

    #[test]
    fn full_sphere_fraction() {
        // All 12 base cells
        let cells: Vec<(u8, u64)> = (0..12).map(|h| (0u8, h)).collect();
        let m = Moc::from_cells(3, &cells);
        assert!((m.sky_fraction() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn contains_ancestor() {
        let m = Moc::from_cells(3, &[(0, 0)]); // base cell 0
        // Any child of base cell 0 should be contained
        assert!(m.contains(1, 0));
        assert!(m.contains(1, 1));
        assert!(m.contains(1, 2));
        assert!(m.contains(1, 3));
        assert!(m.contains(2, 0));
        // But base cell 1 should not
        assert!(!m.contains(0, 1));
    }

    #[test]
    fn not_complement() {
        let m = Moc::from_cells(0, &[(0, 0)]);
        let c = m.not();
        assert_eq!(c.len(), 11); // 12 - 1 base cells
        // Union should be full sphere
        let u = m.or(&c);
        assert!((u.sky_fraction() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn and_self_is_self() {
        let m = Moc::from_fixed_depth(2, &[0, 5, 10, 15]);
        let a = m.and(&m);
        assert_eq!(a, m);
    }

    #[test]
    fn or_self_is_self() {
        let m = Moc::from_fixed_depth(2, &[0, 5, 10, 15]);
        let o = m.or(&m);
        assert_eq!(o, m);
    }

    #[test]
    fn xor_self_is_empty() {
        let m = Moc::from_fixed_depth(2, &[0, 5, 10, 15]);
        let x = m.xor(&m);
        assert!(x.is_empty());
    }

    #[test]
    fn and_disjoint_is_empty() {
        let a = Moc::from_cells(0, &[(0, 0)]);
        let b = Moc::from_cells(0, &[(0, 1)]);
        assert!(a.and(&b).is_empty());
    }

    #[test]
    fn or_union_size() {
        let a = Moc::from_cells(0, &[(0, 0), (0, 1)]);
        let b = Moc::from_cells(0, &[(0, 1), (0, 2)]);
        let u = a.or(&b);
        assert_eq!(u.len(), 3); // {0, 1, 2}
    }

    #[test]
    fn degraded_merges() {
        // 4 siblings at depth 2, degrade to depth 1 -> should be 1 cell
        let m = Moc::from_fixed_depth(2, &[0, 1, 2, 3]);
        let d = m.degraded(1);
        assert_eq!(d.depth_max(), 1);
        assert_eq!(d.len(), 1);
    }

    #[test]
    fn contains_point_basic() {
        // Create a MOC covering base cell 0
        let m = Moc::from_cells(3, &[(0, 0)]);
        // The center of base cell 0 should be contained
        let center = crate::nest::pix2ang_nest(1, 0, 0);
        assert!(m.contains_point(center));
    }

    #[test]
    fn to_flat_expansion() {
        let m = Moc::from_cells(2, &[(0, 0)]); // depth-0 cell 0
        let flat = m.to_flat(2);
        // depth-0 cell 0 expands to 16 depth-2 cells (4^2)
        assert_eq!(flat.len(), 16);
    }

    #[test]
    fn remove_overlaps_child_covered_by_parent() {
        // If we add cell (0, 0) and its child (1, 0), the child should be removed
        let m = Moc::from_cells(2, &[(0, 0), (1, 0), (1, 1)]);
        // (1, 0) and (1, 1) are children of (0, 0), so only (0, 0) remains
        assert_eq!(m.len(), 1);
    }
}
