//! Scheme conversion: convert pixel indices between RING and NESTED ordering.
//!
//! Both functions require nside to be a power of 2 (since NESTED ordering
//! is only defined for power-of-2 nside values).

use crate::error::HealPixError;
use crate::xyf;

/// Convert a RING pixel index to NESTED ordering.
///
/// Returns an error if `nside` is not a power of 2 or is zero.
///
/// # Example
/// ```
/// let nest_pix = healpixrs::ring2nest(8, 0).unwrap();
/// assert_eq!(nest_pix, 63);
/// ```
#[must_use = "returns a Result that should be checked"]
pub fn ring2nest(nside: u64, ipix_ring: u64) -> Result<u64, HealPixError> {
    let order = validate_nside(nside)?;
    let npix = 12 * nside * nside;
    if ipix_ring >= npix {
        return Err(HealPixError::InvalidPixel {
            ipix: ipix_ring,
            npix,
        });
    }
    let (ix, iy, face) = xyf::ring2xyf(ipix_ring, nside);
    Ok(xyf::xyf2nest(ix, iy, face, order))
}

/// Convert a NESTED pixel index to RING ordering.
///
/// Returns an error if `nside` is not a power of 2 or is zero.
///
/// # Example
/// ```
/// let ring_pix = healpixrs::nest2ring(8, 63).unwrap();
/// assert_eq!(ring_pix, 0);
/// ```
#[must_use = "returns a Result that should be checked"]
pub fn nest2ring(nside: u64, ipix_nest: u64) -> Result<u64, HealPixError> {
    let order = validate_nside(nside)?;
    let npix = 12 * nside * nside;
    if ipix_nest >= npix {
        return Err(HealPixError::InvalidPixel {
            ipix: ipix_nest,
            npix,
        });
    }
    let (ix, iy, face) = xyf::nest2xyf(ipix_nest, order);
    Ok(xyf::xyf2ring(ix, iy, face, nside))
}

/// Convert a RING pixel index to NESTED ordering (unchecked).
///
/// Skips nside validation -- caller must guarantee nside is a valid power of 2.
/// Used internally when `Nested` has already validated nside at construction.
pub(crate) fn ring2nest_unchecked(nside: u64, order: u8, ipix_ring: u64) -> u64 {
    debug_assert!(nside.is_power_of_two() && nside > 0);
    debug_assert!(ipix_ring < 12 * nside * nside);
    let (ix, iy, face) = xyf::ring2xyf(ipix_ring, nside);
    xyf::xyf2nest(ix, iy, face, order)
}

/// Convert a NESTED pixel index to RING ordering (unchecked).
///
/// Skips nside validation -- caller must guarantee nside is a valid power of 2.
pub(crate) fn nest2ring_unchecked(nside: u64, order: u8, ipix_nest: u64) -> u64 {
    debug_assert!(nside.is_power_of_two() && nside > 0);
    debug_assert!(ipix_nest < 12 * nside * nside);
    let (ix, iy, face) = xyf::nest2xyf(ipix_nest, order);
    xyf::xyf2ring(ix, iy, face, nside)
}

/// Validate nside is a non-zero power of 2 and return order = log2(nside).
fn validate_nside(nside: u64) -> Result<u8, HealPixError> {
    if nside == 0 {
        return Err(HealPixError::InvalidNside(0));
    }
    if nside & (nside - 1) != 0 {
        return Err(HealPixError::NsideNotPowerOf2(nside));
    }
    Ok(nside.trailing_zeros() as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring2nest_nside1() {
        // nside=1: healpy reference
        // ring pix 0 (north pole) -> nest pix 0
        assert_eq!(ring2nest(1, 0).unwrap(), 0);
        assert_eq!(ring2nest(1, 8).unwrap(), 8);
    }

    #[test]
    fn nest2ring_nside1() {
        assert_eq!(nest2ring(1, 0).unwrap(), 0);
        assert_eq!(nest2ring(1, 8).unwrap(), 8);
    }

    #[test]
    fn round_trip_nside8() {
        let nside = 8u64;
        let npix = 12 * nside * nside;
        for pix in 0..npix {
            let nest = ring2nest(nside, pix).unwrap();
            let back = nest2ring(nside, nest).unwrap();
            assert_eq!(back, pix, "ring->nest->ring failed for pix={pix}");
        }
    }

    #[test]
    fn round_trip_nest_first() {
        let nside = 16u64;
        let npix = 12 * nside * nside;
        for pix in 0..npix {
            let ring = nest2ring(nside, pix).unwrap();
            let back = ring2nest(nside, ring).unwrap();
            assert_eq!(back, pix, "nest->ring->nest failed for pix={pix}");
        }
    }

    #[test]
    fn rejects_non_power_of_2() {
        assert!(ring2nest(3, 0).is_err());
        assert!(nest2ring(5, 0).is_err());
    }

    #[test]
    fn rejects_zero() {
        assert!(ring2nest(0, 0).is_err());
        assert!(nest2ring(0, 0).is_err());
    }

    /// Cross-validate against healpy reference values.
    #[test]
    fn healpy_ring2nest() {
        // From healpy: ang2pix(nside, theta, phi, nest=False/True)
        let cases: &[(u64, u64, u64)] = &[
            // (nside, ring_pix, expected_nest_pix)
            (2, 0, 3),
            (2, 44, 32),
            (2, 12, 19),
            (8, 0, 63),
            (8, 764, 512),
            (8, 336, 304),
            (64, 24192, 19456),
            (64, 7140, 6842),
            (512, 1569792, 1245184),
            (512, 460320, 437930),
        ];
        for &(nside, ring_pix, expected_nest) in cases {
            let got = ring2nest(nside, ring_pix).unwrap();
            assert_eq!(
                got, expected_nest,
                "ring2nest({nside}, {ring_pix}): got {got}, expected {expected_nest}"
            );
        }
    }

    #[test]
    fn healpy_nest2ring() {
        // Reverse of the above
        let cases: &[(u64, u64, u64)] = &[
            (2, 3, 0),
            (2, 32, 44),
            (2, 19, 12),
            (8, 63, 0),
            (8, 512, 764),
            (8, 304, 336),
            (64, 19456, 24192),
            (64, 6842, 7140),
            (512, 1245184, 1569792),
            (512, 437930, 460320),
        ];
        for &(nside, nest_pix, expected_ring) in cases {
            let got = nest2ring(nside, nest_pix).unwrap();
            assert_eq!(
                got, expected_ring,
                "nest2ring({nside}, {nest_pix}): got {got}, expected {expected_ring}"
            );
        }
    }
}
