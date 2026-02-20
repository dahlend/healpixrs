use crate::coords::Pointing;
use crate::error::HealPixError;
use crate::interp::InterpResult;
use crate::nest::max_pixrad_at_depth;
use crate::polygon::SphericalPolygon;

use std::f64::consts::PI;

/// Maximum allowed nside value (2^29, limited by 64-bit pixel indices).
pub const MAX_NSIDE: u64 = 1 << 29;

/// Sentinel value for masked/bad pixels.
///
/// This is the standard `UNSEEN` value used by healpy and the Fortran/C++
/// HEALPix libraries (`-1.6375e30`).  It exists for **interoperability**
/// with data files written by those tools.  In new Rust code, prefer
/// `Option<f64>` to represent missing values.
pub const UNSEEN: f64 = -1.6375e30;

/// Shared validated state held by Ring and Nested.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct HealPixBase {
    pub nside: u64,
    pub npix: u64,
}

impl HealPixBase {
    /// Validate nside and compute npix. Does NOT check power-of-2.
    pub fn new(nside: u64) -> Result<Self, HealPixError> {
        if nside == 0 || nside > MAX_NSIDE {
            return Err(HealPixError::InvalidNside(nside));
        }
        Ok(Self {
            nside,
            npix: 12 * nside * nside,
        })
    }

    /// Construct from npix, deriving nside.
    pub fn from_npix(npix: u64) -> Result<Self, HealPixError> {
        if npix == 0 || !npix.is_multiple_of(12) {
            return Err(HealPixError::InvalidNpix(npix));
        }
        let nside_sq = npix / 12;
        let nside = (nside_sq as f64).sqrt().round() as u64;
        if nside * nside != nside_sq {
            return Err(HealPixError::InvalidNpix(npix));
        }
        Self::new(nside)
    }

    /// Pixel angular resolution in radians.
    pub fn resolution(&self) -> f64 {
        self.pixel_area().sqrt()
    }

    /// Pixel solid angle in steradians.
    pub fn pixel_area(&self) -> f64 {
        4.0 * PI / self.npix as f64
    }
}

/// Trait shared by RING and NESTED HEALPix grids.
pub trait HealPixScheme {
    /// The nside resolution parameter.
    #[must_use]
    fn nside(&self) -> u64;

    /// Total number of pixels: `12 * nside * nside`.
    #[must_use]
    fn npix(&self) -> u64;

    /// Pixel angular resolution in radians (`sqrt(pixel_area)`).
    #[must_use]
    fn resolution(&self) -> f64;

    /// Pixel solid angle in steradians (`4*pi / npix`).
    #[must_use]
    fn pixel_area(&self) -> f64;

    /// Convert a direction on the sphere to the containing pixel index.
    #[must_use]
    fn ang2pix(&self, dir: Pointing) -> u64;

    /// Convert a pixel index to the direction of its center.
    fn pix2ang(&self, ipix: u64) -> Result<Pointing, HealPixError>;

    /// The 8 neighbors of pixel `ipix`. `None` entries indicate missing
    /// neighbors (at the poles, 4 pixels have only 7 neighbors).
    fn neighbors(&self, ipix: u64) -> Result<[Option<u64>; 8], HealPixError>;

    /// Bilinear interpolation: returns the 4 nearest pixels and their weights.
    #[must_use]
    fn interp_weights(&self, dir: Pointing) -> InterpResult;

    /// All pixels whose centers lie within `radius` (radians) of `dir`.
    #[must_use]
    fn query_disc(&self, dir: Pointing, radius: f64) -> Vec<u64>;

    /// All pixels that overlap the given spherical polygon.
    ///
    /// Returns NESTED or RING indices depending on the scheme.
    #[must_use]
    fn query_polygon(&self, polygon: &SphericalPolygon) -> Vec<u64>;

    /// All pixels that overlap the disc of `radius` (radians) around `dir`.
    ///
    /// This widens the search radius by [`max_pixrad`](Self::max_pixrad) so
    /// that every pixel whose boundary intersects the disc is returned.
    /// Some pixels near the edge may be false positives.
    #[must_use]
    fn query_disc_inclusive(&self, dir: Pointing, radius: f64) -> Vec<u64> {
        self.query_disc(dir, radius + self.max_pixrad())
    }

    /// Maximum angular distance (in radians) between any pixel center and
    /// its farthest corner. Useful for inclusive disc queries.
    #[must_use]
    fn max_pixrad(&self) -> f64 {
        // nside must be a power of 2 for this to make sense; for non-power-
        // of-2 nside (Ring scheme), trailing_zeros still gives a usable
        // approximation because the formula is dominated by nside scale.
        max_pixrad_at_depth(self.nside().trailing_zeros() as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_nside() {
        let b = HealPixBase::new(512).unwrap();
        assert_eq!(b.nside, 512);
        assert_eq!(b.npix, 12 * 512 * 512);
    }

    #[test]
    fn nside_zero() {
        assert!(HealPixBase::new(0).is_err());
    }

    #[test]
    fn nside_too_large() {
        assert!(HealPixBase::new(MAX_NSIDE + 1).is_err());
    }

    #[test]
    fn from_npix_valid() {
        let b = HealPixBase::from_npix(12 * 64 * 64).unwrap();
        assert_eq!(b.nside, 64);
    }

    #[test]
    fn from_npix_invalid() {
        assert!(HealPixBase::from_npix(100).is_err());
        assert!(HealPixBase::from_npix(0).is_err());
    }

    #[test]
    fn nside1() {
        let b = HealPixBase::new(1).unwrap();
        assert_eq!(b.npix, 12);
    }

    #[test]
    fn pixel_area_full_sphere() {
        let b = HealPixBase::new(1).unwrap();
        let total = b.pixel_area() * b.npix as f64;
        assert!((total - 4.0 * PI).abs() < 1e-12);
    }

    /// Cross-validate max_pixrad against healpy reference value.
    #[test]
    fn max_pixrad_healpy() {
        use crate::Ring;
        // healpy: max_pixrad(512) == 2.0870552355e-03
        let hp = Ring::new(512).unwrap();
        let got = hp.max_pixrad();
        assert!(
            (got - 2.0870552355e-03).abs() < 1e-12,
            "max_pixrad(512) = {got}, expected ~2.0870552355e-03"
        );
    }

    #[test]
    fn max_pixrad_nside1() {
        use crate::Ring;
        // healpy: max_pixrad(1) == 0.84106867056793
        let hp = Ring::new(1).unwrap();
        let got = hp.max_pixrad();
        assert!(
            (got - 0.84106867056793).abs() < 1e-12,
            "max_pixrad(1) = {got}, expected ~0.84106867056793"
        );
    }
}
