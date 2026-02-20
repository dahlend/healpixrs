//! Uniq encoding: pack a (depth, hash) pair into a single `u64`.
//!
//! The IVOA sentinel-bit convention places a `1` bit above the hash bits:
//!
//! ```text
//!   uniq = 4 * 4^depth + hash
//! ```
//!
//! This means the sentinel bit sits at position `2*depth + 2`, and the hash
//! occupies the lower `2*depth + 2` bits minus the base-cell offset.
//!
//! The encoding is order-preserving along the Z-order curve, which makes
//! sorted arrays of uniq values directly usable for binary search and
//! merge-join operations.

use crate::base::MAX_NSIDE;

/// Maximum supported depth (order), matching `Nested::order()` range.
pub const DEPTH_MAX: u8 = 29;

/// Encode a `(depth, hash)` pair into a single `u64` using the IVOA
/// sentinel-bit convention.
///
/// # Panics
///
/// Debug-asserts that `depth <= 29` and `hash < 12 * 4^depth`.
///
/// # Example
/// ```
/// use healpixrs::to_uniq;
/// let u = to_uniq(0, 4);
/// assert_eq!(u, 8);  // 4 * 1 + 4
/// ```
#[inline]
pub fn to_uniq(depth: u8, hash: u64) -> u64 {
    debug_assert!(depth <= DEPTH_MAX);
    debug_assert!(hash < 12 * (1u64 << (2 * depth as u32)));
    (1u64 << (2 * depth as u32 + 2)) + hash
}

/// Decode a uniq value back into `(depth, hash)`.
///
/// # Example
/// ```
/// use healpixrs::{to_uniq, from_uniq};
/// let u = to_uniq(3, 100);
/// assert_eq!(from_uniq(u), (3, 100));
/// ```
#[inline]
pub fn from_uniq(uniq: u64) -> (u8, u64) {
    debug_assert!(uniq >= 4, "uniq values below 4 are invalid");
    let msb = 63 - uniq.leading_zeros(); // position of highest set bit
    let depth = ((msb - 2) / 2) as u8;
    let hash = uniq - (1u64 << (2 * depth as u32 + 2));
    (depth, hash)
}

/// Number of cells at a given depth: `12 * 4^depth`.
#[inline]
pub fn n_hash(depth: u8) -> u64 {
    12 * (1u64 << (2 * depth as u32))
}

/// The nside corresponding to a depth: `2^depth`.
#[inline]
pub fn depth_to_nside(depth: u8) -> u64 {
    1u64 << depth as u32
}

/// The depth corresponding to an nside (must be a power of 2).
#[inline]
#[allow(dead_code)]
pub fn nside_to_depth(nside: u64) -> u8 {
    debug_assert!(nside.is_power_of_two() && nside <= MAX_NSIDE);
    nside.trailing_zeros() as u8
}

/// Iterate over ancestor cells from `(depth-1, hash>>2)` up to `(0, base_cell)`.
///
/// Useful for containment checks: a cell is covered if any of its
/// ancestors is present in a MOC.
///
/// # Example
/// ```
/// use healpixrs::ancestors;
/// let anc: Vec<_> = ancestors(3, 42).collect();
/// assert_eq!(anc, vec![(2, 10), (1, 2), (0, 0)]);
/// ```
pub fn ancestors(depth: u8, hash: u64) -> impl Iterator<Item = (u8, u64)> {
    let mut d = depth;
    let mut h = hash;
    std::iter::from_fn(move || {
        if d == 0 {
            return None;
        }
        d -= 1;
        h >>= 2;
        Some((d, h))
    })
}

/// Expand a cell into all descendant hashes at a finer depth.
///
/// Yields `4^(to_depth - from_depth)` hashes in ascending order.
///
/// # Panics
///
/// Debug-asserts that `to_depth >= from_depth`.
pub fn expand_hash(hash: u64, from_depth: u8, to_depth: u8) -> impl Iterator<Item = u64> {
    debug_assert!(to_depth >= from_depth);
    let dd = (to_depth - from_depth) as u32;
    let n = 1u64 << (2 * dd);
    let base = hash << (2 * dd);
    (0..n).map(move |i| base + i)
}

/// Compute sky fraction from an iterator of cell depths relative to `depth_max`.
///
/// Each cell at depth `d` covers `4^(depth_max - d)` pixels at the finest
/// level. The total is divided by `12 * 4^depth_max`.
pub fn sky_fraction(depth_max: u8, depths: impl Iterator<Item = u8>) -> f64 {
    let total: f64 = depths
        .map(|d| (1u64 << (2 * (depth_max - d) as u32)) as f64)
        .sum();
    total / n_hash(depth_max) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_depth0() {
        for hash in 0..12 {
            let u = to_uniq(0, hash);
            assert_eq!(from_uniq(u), (0, hash));
        }
    }

    #[test]
    fn round_trip_various_depths() {
        for depth in 0..=DEPTH_MAX {
            let max_hash = n_hash(depth);
            // Test first, last, and a few interior cells
            for &hash in &[0, 1, max_hash / 2, max_hash - 1] {
                let u = to_uniq(depth, hash);
                let (d, h) = from_uniq(u);
                assert_eq!((d, h), (depth, hash), "depth={depth}, hash={hash}");
            }
        }
    }

    #[test]
    fn uniq_ordering() {
        // Uniq values should be ordered: all cells at depth d come before
        // cells at depth d+1 within the same base cell region.
        let u0 = to_uniq(0, 11);
        let u1 = to_uniq(1, 0);
        assert!(u0 < u1, "depth-0 cell 11 should sort before depth-1 cell 0");
    }

    #[test]
    fn n_hash_values() {
        assert_eq!(n_hash(0), 12);
        assert_eq!(n_hash(1), 48);
        assert_eq!(n_hash(2), 192);
        assert_eq!(n_hash(3), 768);
    }

    #[test]
    fn depth_nside_round_trip() {
        for depth in 0..=DEPTH_MAX {
            let nside = depth_to_nside(depth);
            assert_eq!(nside_to_depth(nside), depth);
        }
    }

    #[test]
    fn ancestors_walk() {
        let anc: Vec<_> = super::ancestors(3, 42).collect();
        assert_eq!(anc, vec![(2, 10), (1, 2), (0, 0)]);
    }

    #[test]
    fn ancestors_depth0() {
        let anc: Vec<_> = super::ancestors(0, 5).collect();
        assert!(anc.is_empty());
    }

    #[test]
    fn expand_hash_basic() {
        let expanded: Vec<_> = super::expand_hash(0, 0, 2).collect();
        assert_eq!(expanded.len(), 16);
        assert_eq!(expanded[0], 0);
        assert_eq!(expanded[15], 15);
    }

    #[test]
    fn expand_hash_same_depth() {
        let expanded: Vec<_> = super::expand_hash(5, 2, 2).collect();
        assert_eq!(expanded, vec![5]);
    }

    #[test]
    fn sky_fraction_full() {
        let frac = super::sky_fraction(0, (0..12).map(|_| 0u8));
        assert!((frac - 1.0).abs() < 1e-12);
    }
}
