//! Multi-Order Map (MOM): a valued MOC.
//!
//! A [`Mom`] is a sorted list of non-overlapping HEALPix cells at varying
//! depths, each carrying an associated **value**. Think of it as a
//! [`Moc`](crate::Moc) where every cell holds a measurement -- a count,
//! density, temperature, or any user-defined quantity.
//!
//! ## Adaptive resolution
//!
//! The key advantage over a fixed-depth skymap is adaptive resolution.
//! [`Mom::from_skymap`] builds a MOM from a full-resolution map by merging
//! sibling cells bottom-up whenever a [`MergeCriterion`] decides they are
//! "similar enough."  The result is compact: high resolution where the sky
//! has spatial structure, coarse resolution where it is uniform.
//!
//! ## Value semantics
//!
//! The [`MomValue`] trait defines how four sibling values combine into a
//! parent (`merge_siblings`) and how a parent distributes to children
//! (`split_to_children`).  Two ready-made types are provided:
//!
//! | Type | Merge | Split | Use for |
//! |------|-------|-------|---------|
//! | [`Count`] | sum   | / 4   | Event counts, source counts |
//! | [`Density`] | mean  | clone | Densities, intensities, temperatures |
//!
//! Implement [`MomValue`] on your own types for custom semantics.
//!
//! ## Example
//!
//! ```
//! use healpixrs::mom::{Mom, Count, AlwaysMerge, MomValue};
//!
//! // Build a MOM from cells at a single depth.
//! let pairs = vec![(0u64, Count(10)), (1, Count(10)), (2, Count(10)), (3, Count(10))];
//! let mom = Mom::from_fixed_depth(2, &pairs, &AlwaysMerge);
//! // Four identical siblings merge into one parent.
//! assert_eq!(mom.len(), 1);
//! assert_eq!(mom.iter().next().unwrap().2, &Count(40));
//! ```

use crate::coords::Pointing;
use crate::nest::ang2pix_nest;

use super::Moc;
use super::uniq::{self, DEPTH_MAX};

// ===================================================================
//  Traits
// ===================================================================

/// A value that can be stored in a [`Mom`].
///
/// Implementors define how values combine when sibling cells merge
/// (bottom-up) and how they split when a parent cell is refined (top-down).
pub trait MomValue: Clone + std::fmt::Debug + PartialEq {
    /// Combine four sibling values into a single parent value.
    ///
    /// The default delegates to [`aggregate`](Self::aggregate), which is
    /// correct when merging siblings is the same operation as combining
    /// arbitrary values (e.g. summing counts, averaging densities).
    /// Override for custom semantics.
    fn merge_siblings(children: [&Self; 4]) -> Self {
        let owned = [
            children[0].clone(),
            children[1].clone(),
            children[2].clone(),
            children[3].clone(),
        ];
        Self::aggregate(&owned)
    }

    /// Split a parent value into four child values.
    ///
    /// The default clones the parent to each child, which is correct for
    /// *intensive* quantities (density, temperature).  *Extensive*
    /// quantities (counts) should override this to divide.
    fn split_to_children(&self) -> [Self; 4] {
        [self.clone(), self.clone(), self.clone(), self.clone()]
    }

    /// Combine an arbitrary number of values at the same cell position.
    ///
    /// Called when cells finer than a target depth are mapped to their
    /// ancestor during [`Mom::degrade`] or [`Mom::to_flat`].  For counts
    /// this is a sum; for densities a mean.
    fn aggregate(values: &[Self]) -> Self;
}

/// Decides whether four sibling cells should merge into their parent.
///
/// Implement this trait to plug in custom statistical tests (chi-square,
/// variance thresholds, etc.).
pub trait MergeCriterion<V> {
    /// Return `true` if the four siblings should merge.
    ///
    /// `depth` is the depth of the siblings (the parent would be `depth - 1`).
    fn should_merge(&self, children: [&V; 4], depth: u8) -> bool;
}

// ===================================================================
//  Built-in value types
// ===================================================================

/// An event or source count.  Merge = sum, split = / 4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Count(pub u64);

impl MomValue for Count {
    fn split_to_children(&self) -> [Self; 4] {
        let q = self.0 / 4;
        let r = self.0 % 4;
        // Distribute remainder across the first `r` children.
        [
            Count(q + u64::from(r > 0)),
            Count(q + u64::from(r > 1)),
            Count(q + u64::from(r > 2)),
            Count(q),
        ]
    }

    fn aggregate(values: &[Self]) -> Self {
        Count(values.iter().map(|c| c.0).sum())
    }
}

impl std::fmt::Display for Count {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// A density or intensity (counts per steradian, temperature, etc.).
/// Merge = mean, split = clone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Density(pub f64);

impl MomValue for Density {
    // merge_siblings: default (aggregate = mean) is correct.
    // split_to_children: default (clone) is correct for densities.

    fn aggregate(values: &[Self]) -> Self {
        Density(values.iter().map(|d| d.0).sum::<f64>() / values.len() as f64)
    }
}

impl std::fmt::Display for Density {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:.6}", self.0)
    }
}

impl From<Count> for Density {
    /// Convert a count to a density by dividing by the pixel solid angle.
    ///
    /// Note: this raw conversion doesn't know the depth, so it just casts
    /// the count to f64.  To get a true density (count / steradian), use
    /// [`Mom::map_values`] with the pixel area at each depth.
    fn from(c: Count) -> Self {
        Density(c.0 as f64)
    }
}

// ===================================================================
//  Built-in merge criteria
// ===================================================================

/// Always merge siblings, regardless of their values.
///
/// Produces the most compact representation -- useful when you want minimum
/// resolution everywhere, or after a `merge` when all values have already
/// been combined by the user's operator.
pub struct AlwaysMerge;

impl<V> MergeCriterion<V> for AlwaysMerge {
    #[inline]
    fn should_merge(&self, _children: [&V; 4], _depth: u8) -> bool {
        true
    }
}

/// Never merge siblings.
///
/// Preserves the input resolution exactly.
pub struct NeverMerge;

impl<V> MergeCriterion<V> for NeverMerge {
    #[inline]
    fn should_merge(&self, _children: [&V; 4], _depth: u8) -> bool {
        false
    }
}

/// Merge sibling counts if their chi-square statistic is below a threshold.
///
/// Under the null hypothesis that all four siblings are drawn from the same
/// Poisson distribution with rate $\lambda = (c_0 + c_1 + c_2 + c_3)/4$,
/// the statistic
///
/// $$\chi^2 = \sum_{i=0}^{3} \frac{(c_i - \lambda)^2}{\lambda}$$
///
/// follows a $\chi^2_3$ distribution.  If $\chi^2 < \text{threshold}$, the
/// siblings are statistically consistent and are merged.
///
/// # Common thresholds (3 degrees of freedom)
///
/// | p-value | threshold |
/// |---------|-----------|
/// | 0.05    | 7.815     |
/// | 0.01    | 11.345    |
/// | 0.001   | 16.266    |
pub struct Chi2Merge {
    /// The critical chi-squared value.  Siblings merge when their
    /// chi-squared statistic is below this.
    pub threshold: f64,
}

impl Chi2Merge {
    /// Threshold for p = 0.05 with 3 degrees of freedom.
    pub const P005: Self = Self { threshold: 7.815 };
    /// Threshold for p = 0.01 with 3 degrees of freedom.
    pub const P001: Self = Self { threshold: 11.345 };
}

impl MergeCriterion<Count> for Chi2Merge {
    fn should_merge(&self, children: [&Count; 4], _depth: u8) -> bool {
        let total: f64 = children.iter().map(|c| c.0 as f64).sum();
        if total == 0.0 {
            // All zeros -- merge unconditionally.
            return true;
        }
        let expected = total / 4.0;
        let chi2: f64 = children
            .iter()
            .map(|c| {
                let diff = c.0 as f64 - expected;
                diff * diff / expected
            })
            .sum();
        chi2 < self.threshold
    }
}

/// Merge siblings when their relative spread is below a threshold.
///
/// Relative spread = (max - min) / mean.  Merges when this ratio is less
/// than `max_spread`.
pub struct RelativeSpreadMerge {
    pub max_spread: f64,
}

impl RelativeSpreadMerge {
    fn check_spread(&self, values: [f64; 4]) -> bool {
        let mean = values.iter().sum::<f64>() / 4.0;
        if mean == 0.0 {
            return true;
        }
        let min = values.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        (max - min) / mean < self.max_spread
    }
}

impl MergeCriterion<Count> for RelativeSpreadMerge {
    fn should_merge(&self, children: [&Count; 4], _depth: u8) -> bool {
        self.check_spread(children.map(|c| c.0 as f64))
    }
}

impl MergeCriterion<Density> for RelativeSpreadMerge {
    fn should_merge(&self, children: [&Density; 4], _depth: u8) -> bool {
        self.check_spread(children.map(|c| c.0))
    }
}

// ===================================================================
//  Mom<V>
// ===================================================================

/// A Multi-Order Map: a sorted, non-overlapping set of HEALPix cells at
/// varying depths, each carrying a value of type `V`.
#[derive(Debug, Clone)]
pub struct Mom<V> {
    depth_max: u8,
    /// Sorted by uniq value.  Non-overlapping, canonical.
    entries: Vec<(u64, V)>,
}

impl<V: MomValue> Mom<V> {
    // ----------- Construction -----------

    /// Create an empty MOM.
    #[inline]
    pub fn new(depth_max: u8) -> Self {
        debug_assert!(depth_max <= DEPTH_MAX);
        Self {
            depth_max,
            entries: Vec::new(),
        }
    }

    /// Build from `(hash, value)` pairs all at the same `depth`.
    ///
    /// Duplicate hashes are aggregated via [`MomValue::aggregate`].
    /// Sibling groups are then merged according to `criterion`.
    pub fn from_fixed_depth<C: MergeCriterion<V>>(
        depth: u8,
        pairs: &[(u64, V)],
        criterion: &C,
    ) -> Self {
        let mut entries: Vec<(u64, V)> = pairs
            .iter()
            .map(|(h, v)| (uniq::to_uniq(depth, *h), v.clone()))
            .collect();
        entries.sort_by_key(|(u, _)| *u);
        // Deduplicate: group consecutive entries at the same cell and aggregate.
        let mut deduped = Vec::with_capacity(entries.len());
        let mut i = 0;
        while i < entries.len() {
            let key = entries[i].0;
            let start = i;
            while i < entries.len() && entries[i].0 == key {
                i += 1;
            }
            let vals: Vec<V> = entries[start..i].iter().map(|(_, v)| v.clone()).collect();
            deduped.push((key, V::aggregate(&vals)));
        }
        entries = deduped;
        adaptive_merge(&mut entries, criterion);
        Self {
            depth_max: depth,
            entries,
        }
    }

    /// Build from `(depth, hash, value)` triples.
    ///
    /// Automatically removes overlaps (children covered by ancestors),
    /// then merges siblings according to `criterion`.
    pub fn from_cells<C: MergeCriterion<V>>(
        depth_max: u8,
        cells: &[(u8, u64, V)],
        criterion: &C,
    ) -> Self {
        let mut entries: Vec<(u64, V)> = cells
            .iter()
            .map(|(d, h, v)| (uniq::to_uniq(*d, *h), v.clone()))
            .collect();
        entries.sort_by_key(|(u, _)| *u);
        entries.dedup_by_key(|(u, _)| *u);
        super::remove_overlaps_by_key(&mut entries, |(u, _)| *u);
        adaptive_merge(&mut entries, criterion);
        Self { depth_max, entries }
    }

    /// Build from a complete skymap at `depth`, then adaptively merge.
    ///
    /// `values` must have length `12 x 4^depth` (one value per pixel in
    /// NESTED order).  Sibling groups are merged bottom-up whenever
    /// `criterion` approves.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != 12 * 4^depth`.
    ///
    /// # Example
    ///
    /// ```
    /// use healpixrs::mom::{Mom, Count, AlwaysMerge};
    ///
    /// // Depth 0: 12 base cells, all with the same count -> merges impossible
    /// // (base cells are not siblings of each other).
    /// let values: Vec<Count> = (0..12).map(|_| Count(42)).collect();
    /// let mom = Mom::from_skymap(0, &values, &AlwaysMerge);
    /// assert_eq!(mom.len(), 12);
    /// ```
    pub fn from_skymap<C: MergeCriterion<V>>(depth: u8, values: &[V], criterion: &C) -> Self {
        let expected = uniq::n_hash(depth) as usize;
        assert_eq!(
            values.len(),
            expected,
            "from_skymap: expected {} values for depth {}, got {}",
            expected,
            depth,
            values.len()
        );
        let mut entries: Vec<(u64, V)> = values
            .iter()
            .enumerate()
            .map(|(i, v)| (uniq::to_uniq(depth, i as u64), v.clone()))
            .collect();
        adaptive_merge(&mut entries, criterion);
        Self {
            depth_max: depth,
            entries,
        }
    }

    /// Build from a sparse set of `(hash, value)` pairs at `depth`,
    /// keeping only the provided cells (no full-sky assumption).
    pub fn from_sparse<C: MergeCriterion<V>>(
        depth: u8,
        pairs: impl IntoIterator<Item = (u64, V)>,
        criterion: &C,
    ) -> Self {
        let mut entries: Vec<(u64, V)> = pairs
            .into_iter()
            .map(|(h, v)| (uniq::to_uniq(depth, h), v))
            .collect();
        entries.sort_by_key(|(u, _)| *u);
        entries.dedup_by_key(|(u, _)| *u);
        adaptive_merge(&mut entries, criterion);
        Self {
            depth_max: depth,
            entries,
        }
    }

    // ----------- Accessors -----------

    /// Maximum depth of this MOM.
    #[inline]
    pub fn depth_max(&self) -> u8 {
        self.depth_max
    }

    /// Number of cells (at all depths combined).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if the MOM has no cells.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up the value at `(depth, hash)`.
    ///
    /// Returns `Some(&value)` if the exact cell is present, or if an
    /// ancestor cell covers this position.  Returns `None` if the position
    /// is not in the MOM.
    pub fn get(&self, depth: u8, hash: u64) -> Option<&V> {
        let u = uniq::to_uniq(depth, hash);
        if let Ok(idx) = self.entries.binary_search_by_key(&u, |(k, _)| *k) {
            return Some(&self.entries[idx].1);
        }
        for (d, h) in uniq::ancestors(depth, hash) {
            let ancestor = uniq::to_uniq(d, h);
            if let Ok(idx) = self.entries.binary_search_by_key(&ancestor, |(k, _)| *k) {
                return Some(&self.entries[idx].1);
            }
        }
        None
    }

    /// Look up the value for a sky direction.
    pub fn get_at_point(&self, dir: Pointing) -> Option<&V> {
        let nside = uniq::depth_to_nside(self.depth_max);
        let hash = ang2pix_nest(nside, self.depth_max, dir);
        self.get(self.depth_max, hash)
    }

    /// Iterate over `(depth, hash, &value)` triples.
    pub fn iter(&self) -> impl Iterator<Item = (u8, u64, &V)> + '_ {
        self.entries.iter().map(|(u, v)| {
            let (d, h) = uniq::from_uniq(*u);
            (d, h, v)
        })
    }

    // ----------- Conversion -----------

    /// Extract the coverage as a plain [`Moc`], discarding values.
    pub fn to_moc(&self) -> Moc {
        let cells: Vec<(u8, u64)> = self
            .entries
            .iter()
            .map(|(u, _)| uniq::from_uniq(*u))
            .collect();
        Moc::from_cells(self.depth_max, &cells)
    }

    /// Fraction of the sphere covered by this MOM.
    pub fn sky_fraction(&self) -> f64 {
        uniq::sky_fraction(
            self.depth_max,
            self.entries.iter().map(|(u, _)| uniq::from_uniq(*u).0),
        )
    }

    /// Expand to a flat `Vec<(hash, V)>` at `target_depth`.
    ///
    /// Cells coarser than `target_depth` are split via
    /// [`MomValue::split_to_children`].  Cells finer than `target_depth`
    /// are aggregated to their ancestor.
    pub fn to_flat(&self, target_depth: u8) -> Vec<(u64, V)> {
        let mut out = Vec::new();
        for (u, v) in &self.entries {
            let (d, h) = uniq::from_uniq(*u);
            if d == target_depth {
                out.push((h, v.clone()));
            } else if d < target_depth {
                // Split into children recursively.
                split_recursive(d, h, v, target_depth, &mut out);
            } else {
                // Aggregate up: map to ancestor hash.
                let dd = d - target_depth;
                let ancestor_hash = h >> (2 * dd as u32);
                out.push((ancestor_hash, v.clone()));
            }
        }
        out.sort_by_key(|(h, _)| *h);
        out
    }

    // ----------- Transforms -----------

    /// Degrade to a coarser resolution, merging according to `criterion`.
    ///
    /// Cells finer than `new_depth` are expanded and re-merged.
    pub fn degrade<C: MergeCriterion<V>>(&self, new_depth: u8, criterion: &C) -> Self {
        if new_depth >= self.depth_max {
            return self.clone();
        }
        // Expand everything to new_depth (may produce duplicate hashes
        // when finer cells map to the same ancestor).
        let flat = self.to_flat(new_depth);

        // Group consecutive entries at the same hash and aggregate.
        let mut entries: Vec<(u64, V)> = Vec::new();
        let mut i = 0;
        while i < flat.len() {
            let h = flat[i].0;
            let mut j = i + 1;
            while j < flat.len() && flat[j].0 == h {
                j += 1;
            }
            let group: Vec<V> = flat[i..j].iter().map(|(_, v)| v.clone()).collect();
            entries.push((uniq::to_uniq(new_depth, h), V::aggregate(&group)));
            i = j;
        }

        adaptive_merge(&mut entries, criterion);
        Self {
            depth_max: new_depth,
            entries,
        }
    }

    /// Transform every value with a mapping function.
    ///
    /// The cell structure is preserved.
    pub fn map_values<U: MomValue, F: Fn(&V) -> U>(&self, f: F) -> Mom<U> {
        let entries = self.entries.iter().map(|(u, v)| (*u, f(v))).collect();
        Mom {
            depth_max: self.depth_max,
            entries,
        }
    }

    /// Merge two MOMs by expanding both to their finest common resolution,
    /// then combining cell-by-cell with `op`.
    ///
    /// `op` receives `(Option<&V>, Option<&W>)` -- `None` means the cell is
    /// absent from that MOM.  Return `None` to exclude the cell from the
    /// result.
    ///
    /// The result is re-compacted with `criterion`.
    ///
    /// # Performance
    ///
    /// This expands both MOMs to flat arrays at `max(depth_max_a, depth_max_b)`,
    /// which can be memory-intensive at high depths.  For depths <= 12 this
    /// is fine (~200 M cells); for higher depths, consider operating on
    /// matching regions only.
    pub fn merge<W: MomValue, U: MomValue, F, C>(
        &self,
        other: &Mom<W>,
        op: F,
        criterion: &C,
    ) -> Mom<U>
    where
        F: Fn(Option<&V>, Option<&W>) -> Option<U>,
        C: MergeCriterion<U>,
    {
        let depth = self.depth_max.max(other.depth_max);
        let a = self.to_flat(depth);
        let b = other.to_flat(depth);

        // Merge-join on sorted hash arrays.
        let mut entries = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            match a[i].0.cmp(&b[j].0) {
                std::cmp::Ordering::Equal => {
                    if let Some(val) = op(Some(&a[i].1), Some(&b[j].1)) {
                        entries.push((uniq::to_uniq(depth, a[i].0), val));
                    }
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => {
                    if let Some(val) = op(Some(&a[i].1), None) {
                        entries.push((uniq::to_uniq(depth, a[i].0), val));
                    }
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    if let Some(val) = op(None, Some(&b[j].1)) {
                        entries.push((uniq::to_uniq(depth, b[j].0), val));
                    }
                    j += 1;
                }
            }
        }
        for item in &a[i..] {
            if let Some(val) = op(Some(&item.1), None) {
                entries.push((uniq::to_uniq(depth, item.0), val));
            }
        }
        for item in &b[j..] {
            if let Some(val) = op(None, Some(&item.1)) {
                entries.push((uniq::to_uniq(depth, item.0), val));
            }
        }

        adaptive_merge(&mut entries, criterion);
        Mom {
            depth_max: depth,
            entries,
        }
    }

    /// Filter cells, keeping only those for which `predicate` returns `true`.
    pub fn filter<F: Fn(u8, u64, &V) -> bool>(&self, predicate: F) -> Self {
        let entries = self
            .entries
            .iter()
            .filter(|(u, v)| {
                let (d, h) = uniq::from_uniq(*u);
                predicate(d, h, v)
            })
            .cloned()
            .collect();
        Self {
            depth_max: self.depth_max,
            entries,
        }
    }
}

// ===================================================================
//  Internal helpers
// ===================================================================

/// Recursively split a cell into children down to `target_depth`.
fn split_recursive<V: MomValue>(
    depth: u8,
    hash: u64,
    value: &V,
    target_depth: u8,
    out: &mut Vec<(u64, V)>,
) {
    if depth == target_depth {
        out.push((hash, value.clone()));
        return;
    }
    let children = value.split_to_children();
    for (i, child_val) in children.into_iter().enumerate() {
        let child_hash = (hash << 2) | i as u64;
        split_recursive(depth + 1, child_hash, &child_val, target_depth, out);
    }
}

/// Merge groups of four sibling cells upward when the criterion approves,
/// carrying values through via [`MomValue::merge_siblings`].
///
/// This is the valued analogue of [`super::merge_siblings`].
fn adaptive_merge<V: MomValue, C: MergeCriterion<V>>(entries: &mut Vec<(u64, V)>, criterion: &C) {
    loop {
        let mut merged = false;
        let mut new: Vec<(u64, V)> = Vec::with_capacity(entries.len());
        let mut i = 0;
        while i < entries.len() {
            if i + 3 < entries.len() {
                let (d0, h0) = uniq::from_uniq(entries[i].0);
                let (d1, h1) = uniq::from_uniq(entries[i + 1].0);
                let (d2, h2) = uniq::from_uniq(entries[i + 2].0);
                let (d3, h3) = uniq::from_uniq(entries[i + 3].0);
                if d0 > 0
                    && d0 == d1
                    && d1 == d2
                    && d2 == d3
                    && h0 >> 2 == h1 >> 2
                    && h1 >> 2 == h2 >> 2
                    && h2 >> 2 == h3 >> 2
                    && h0 & 3 == 0
                    && h1 & 3 == 1
                    && h2 & 3 == 2
                    && h3 & 3 == 3
                    && criterion.should_merge(
                        [
                            &entries[i].1,
                            &entries[i + 1].1,
                            &entries[i + 2].1,
                            &entries[i + 3].1,
                        ],
                        d0,
                    )
                {
                    let parent_val = V::merge_siblings([
                        &entries[i].1,
                        &entries[i + 1].1,
                        &entries[i + 2].1,
                        &entries[i + 3].1,
                    ]);
                    new.push((uniq::to_uniq(d0 - 1, h0 >> 2), parent_val));
                    merged = true;
                    i += 4;
                    continue;
                }
            }
            new.push(entries[i].clone());
            i += 1;
        }
        if merged {
            new.sort_by_key(|(u, _)| *u);
        }
        *entries = new;
        if !merged {
            break;
        }
    }
}

// ===================================================================
//  Trait impls
// ===================================================================

impl<V: MomValue> PartialEq for Mom<V> {
    fn eq(&self, other: &Self) -> bool {
        self.depth_max == other.depth_max && self.entries == other.entries
    }
}

impl<V: MomValue + Eq> Eq for Mom<V> {}

impl<V: MomValue + std::fmt::Display> std::fmt::Display for Mom<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Mom(depth_max={}, cells={})", self.depth_max, self.len())
    }
}

/// Iterator over `(depth, hash, value)` triples of a [`Mom`].
pub struct MomEntryIter<'a, V> {
    inner: std::slice::Iter<'a, (u64, V)>,
}

impl<'a, V: MomValue> Iterator for MomEntryIter<'a, V> {
    type Item = (u8, u64, &'a V);
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|(u, v)| {
            let (d, h) = uniq::from_uniq(*u);
            (d, h, v)
        })
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<V: MomValue> ExactSizeIterator for MomEntryIter<'_, V> {}

impl<'a, V: MomValue> IntoIterator for &'a Mom<V> {
    type Item = (u8, u64, &'a V);
    type IntoIter = MomEntryIter<'a, V>;
    fn into_iter(self) -> Self::IntoIter {
        MomEntryIter {
            inner: self.entries.iter(),
        }
    }
}

// ===================================================================
//  Tests
// ===================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // -- Count basics --

    #[test]
    fn count_merge_siblings() {
        let v = Count::merge_siblings([&Count(10), &Count(20), &Count(30), &Count(40)]);
        assert_eq!(v, Count(100));
    }

    #[test]
    fn count_split() {
        let c = Count(100);
        let children = c.split_to_children();
        assert_eq!(children, [Count(25), Count(25), Count(25), Count(25)]);

        // Remainder distribution.
        let c = Count(5);
        let children = c.split_to_children();
        let total: u64 = children.iter().map(|c| c.0).sum();
        assert_eq!(total, 5);
    }

    // -- Density basics --

    #[test]
    fn density_merge_siblings() {
        let d =
            Density::merge_siblings([&Density(1.0), &Density(2.0), &Density(3.0), &Density(4.0)]);
        assert!((d.0 - 2.5).abs() < 1e-12);
    }

    #[test]
    fn density_split_clones() {
        let d = Density(42.0);
        let children = d.split_to_children();
        for c in &children {
            assert_eq!(c.0, 42.0);
        }
    }

    // -- Empty MOM --

    #[test]
    fn empty() {
        let m: Mom<Count> = Mom::new(3);
        assert!(m.is_empty());
        assert_eq!(m.sky_fraction(), 0.0);
    }

    // -- from_fixed_depth --

    #[test]
    fn from_fixed_depth_simple() {
        let pairs: Vec<(u64, Count)> = (0..4).map(|h| (h, Count(10))).collect();
        let mom = Mom::from_fixed_depth(2, &pairs, &AlwaysMerge);
        // 4 siblings with AlwaysMerge -> merged into 1 parent.
        assert_eq!(mom.len(), 1);
        let (d, h, v) = mom.iter().next().unwrap();
        assert_eq!(d, 1);
        assert_eq!(h, 0);
        assert_eq!(v, &Count(40));
    }

    #[test]
    fn from_fixed_depth_no_merge() {
        let pairs: Vec<(u64, Count)> = (0..4).map(|h| (h, Count(10))).collect();
        let mom = Mom::from_fixed_depth(2, &pairs, &NeverMerge);
        assert_eq!(mom.len(), 4);
    }

    // -- from_skymap --

    #[test]
    fn from_skymap_depth0() {
        // 12 base cells, uniform -> no merging possible (base cells aren't siblings).
        let values: Vec<Count> = (0..12).map(|_| Count(100)).collect();
        let mom = Mom::from_skymap(0, &values, &AlwaysMerge);
        assert_eq!(mom.len(), 12);
        assert!((mom.sky_fraction() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn from_skymap_depth1_uniform() {
        // Depth 1: 48 cells.  With AlwaysMerge, all groups of 4 siblings
        // merge -> 12 cells at depth 0.
        let values: Vec<Count> = (0..48).map(|_| Count(50)).collect();
        let mom = Mom::from_skymap(1, &values, &AlwaysMerge);
        assert_eq!(mom.len(), 12);
        for (d, _, v) in &mom {
            assert_eq!(d, 0);
            assert_eq!(v, &Count(200)); // 4 x 50
        }
    }

    #[test]
    fn from_skymap_depth1_varied() {
        // 48 cells with varied values.  NeverMerge preserves all.
        let values: Vec<Count> = (0..48).map(|i| Count(i as u64)).collect();
        let mom = Mom::from_skymap(1, &values, &NeverMerge);
        assert_eq!(mom.len(), 48);
    }

    // -- Lookup --

    #[test]
    fn get_exact() {
        let pairs = vec![(5u64, Count(42))];
        let mom = Mom::from_fixed_depth(2, &pairs, &NeverMerge);
        assert_eq!(mom.get(2, 5), Some(&Count(42)));
        assert_eq!(mom.get(2, 6), None);
    }

    #[test]
    fn get_ancestor() {
        // Cell (0, 0) covers everything under it.
        let cells = vec![(0u8, 0u64, Count(100))];
        let mom = Mom::from_cells(3, &cells, &NeverMerge);
        assert_eq!(mom.get(0, 0), Some(&Count(100)));
        assert_eq!(mom.get(1, 0), Some(&Count(100))); // child of (0,0)
        assert_eq!(mom.get(2, 0), Some(&Count(100))); // grandchild
        assert_eq!(mom.get(0, 1), None); // different base cell
    }

    #[test]
    fn get_at_point() {
        use crate::nest::pix2ang_nest;
        // Create a MOM covering base cell 0.
        let cells = vec![(0u8, 0u64, Count(99))];
        let mom = Mom::from_cells(3, &cells, &NeverMerge);
        let center = pix2ang_nest(1, 0, 0);
        assert_eq!(mom.get_at_point(center), Some(&Count(99)));
    }

    // -- to_moc --

    #[test]
    fn to_moc_strips_values() {
        let pairs: Vec<(u64, Count)> = (0..4).map(|h| (h, Count(10))).collect();
        let mom = Mom::from_fixed_depth(2, &pairs, &NeverMerge);
        let moc = mom.to_moc();
        // Moc::from_cells canonicalizes: 4 siblings merge into 1 parent.
        assert_eq!(moc.len(), 1);
        // All children of the merged parent are still contained.
        for h in 0..4 {
            assert!(moc.contains(2, h));
        }
    }

    // -- to_flat --

    #[test]
    fn to_flat_split() {
        // A depth-0 cell with Count(100) expanded to depth 2 -> 16 cells.
        let cells = vec![(0u8, 0u64, Count(100))];
        let mom = Mom::from_cells(2, &cells, &NeverMerge);
        let flat = mom.to_flat(2);
        assert_eq!(flat.len(), 16);
        // Each child gets 25 (100 / 4 = 25 at depth 1, then 25 / 4 ~= 6 at depth 2).
        let total: u64 = flat.iter().map(|(_, v)| v.0).sum();
        assert_eq!(total, 100); // Total count is preserved.
    }

    // -- sky_fraction --

    #[test]
    fn sky_fraction_full() {
        let cells: Vec<(u8, u64, Count)> = (0..12).map(|h| (0, h, Count(1))).collect();
        let mom = Mom::from_cells(3, &cells, &NeverMerge);
        assert!((mom.sky_fraction() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn sky_fraction_partial() {
        let cells = vec![(0u8, 0u64, Count(1))]; // 1 of 12 base cells
        let mom = Mom::from_cells(3, &cells, &NeverMerge);
        assert!((mom.sky_fraction() - 1.0 / 12.0).abs() < 1e-12);
    }

    // -- map_values --

    #[test]
    fn map_values_count_to_density() {
        let pairs = vec![(0u64, Count(100)), (1, Count(200))];
        let mom = Mom::from_fixed_depth(2, &pairs, &NeverMerge);
        let density_mom = mom.map_values(|c| Density(c.0 as f64));
        let vals: Vec<f64> = density_mom.iter().map(|(_, _, v)| v.0).collect();
        assert_eq!(vals, vec![100.0, 200.0]);
    }

    // -- degrade --

    #[test]
    fn degrade_merges() {
        let pairs: Vec<(u64, Count)> = (0..16).map(|h| (h, Count(10))).collect();
        let mom = Mom::from_fixed_depth(2, &pairs, &NeverMerge);
        assert_eq!(mom.len(), 16);
        let degraded = mom.degrade(1, &AlwaysMerge);
        assert_eq!(degraded.depth_max(), 1);
        // 16 cells -> 4 at depth 1, then AlwaysMerge cascades:
        // hashes 0-3 at depth 1 are siblings -> 1 cell at depth 0.
        assert_eq!(degraded.len(), 1);
        assert_eq!(degraded.iter().next().unwrap().2, &Count(160));
    }

    // -- merge --

    #[test]
    fn merge_overlap() {
        let a_pairs = vec![(0u64, Count(10)), (1, Count(20))];
        let a = Mom::from_fixed_depth(2, &a_pairs, &NeverMerge);

        let b_pairs = vec![(1u64, Count(5)), (2, Count(15))];
        let b = Mom::from_fixed_depth(2, &b_pairs, &NeverMerge);

        // Sum where both present, keep single values otherwise.
        let merged: Mom<Count> = a.merge(
            &b,
            |left, right| match (left, right) {
                (Some(l), Some(r)) => Some(Count(l.0 + r.0)),
                (Some(l), None) => Some(*l),
                (None, Some(r)) => Some(*r),
                (None, None) => None,
            },
            &NeverMerge,
        );

        assert_eq!(merged.get(2, 0), Some(&Count(10)));
        assert_eq!(merged.get(2, 1), Some(&Count(25)));
        assert_eq!(merged.get(2, 2), Some(&Count(15)));
    }

    #[test]
    fn merge_inner_join() {
        let a_pairs = vec![(0u64, Count(10)), (1, Count(20))];
        let a = Mom::from_fixed_depth(2, &a_pairs, &NeverMerge);

        let b_pairs = vec![(1u64, Count(5)), (2, Count(15))];
        let b = Mom::from_fixed_depth(2, &b_pairs, &NeverMerge);

        // Inner join: only keep cells present in both.
        let merged: Mom<Count> = a.merge(
            &b,
            |left, right| match (left, right) {
                (Some(l), Some(r)) => Some(Count(l.0 + r.0)),
                _ => None,
            },
            &NeverMerge,
        );

        assert_eq!(merged.len(), 1);
        assert_eq!(merged.get(2, 1), Some(&Count(25)));
    }

    // -- Chi2Merge --

    #[test]
    fn chi2_merge_uniform() {
        let c = Chi2Merge::P005;
        // Identical counts -> chi2 = 0 -> merge.
        assert!(c.should_merge([&Count(100), &Count(100), &Count(100), &Count(100)], 2));
    }

    #[test]
    fn chi2_merge_varied() {
        let c = Chi2Merge::P005;
        // Very different counts -> high chi2 -> no merge.
        assert!(!c.should_merge([&Count(1), &Count(100), &Count(1), &Count(100)], 2));
    }

    #[test]
    fn chi2_merge_all_zero() {
        let c = Chi2Merge::P005;
        assert!(c.should_merge([&Count(0), &Count(0), &Count(0), &Count(0)], 2));
    }

    // -- RelativeSpreadMerge --

    #[test]
    fn relative_spread_merge() {
        let c = RelativeSpreadMerge { max_spread: 0.1 };
        // Tight spread: 100 +/- 2 -> spread = 4/100 = 0.04 -> merge.
        assert!(c.should_merge([&Count(98), &Count(100), &Count(100), &Count(102)], 2));
        // Wide spread: 50 and 150 -> spread = 100/100 = 1.0 -> no merge.
        assert!(!c.should_merge([&Count(50), &Count(100), &Count(100), &Count(150)], 2));
    }

    // -- filter --

    #[test]
    fn filter_by_value() {
        let pairs: Vec<(u64, Count)> = (0..10).map(|h| (h, Count(h))).collect();
        let mom = Mom::from_fixed_depth(3, &pairs, &NeverMerge);
        let filtered = mom.filter(|_, _, v| v.0 >= 5);
        assert_eq!(filtered.len(), 5);
    }

    // -- IntoIterator --

    #[test]
    fn into_iterator() {
        let pairs = vec![(0u64, Count(1)), (1, Count(2)), (2, Count(3))];
        let mom = Mom::from_fixed_depth(2, &pairs, &NeverMerge);
        let sum: u64 = (&mom).into_iter().map(|(_, _, v)| v.0).sum();
        assert_eq!(sum, 6);
    }

    // -- from_sparse --

    #[test]
    fn from_sparse_basic() {
        let data = vec![(0u64, Count(10)), (5, Count(20)), (10, Count(30))];
        let mom = Mom::from_sparse(3, data, &NeverMerge);
        assert_eq!(mom.len(), 3);
        assert_eq!(mom.get(3, 5), Some(&Count(20)));
        assert_eq!(mom.get(3, 1), None);
    }

    // -- Display --

    #[test]
    fn display() {
        let mom: Mom<Count> = Mom::new(5);
        let s = format!("{mom}");
        assert!(s.contains("Mom"));
        assert!(s.contains("depth_max=5"));
    }
}
