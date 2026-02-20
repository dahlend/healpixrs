//! Shared spherical-math helpers used across multiple modules.
//!
//! All functions are `pub(crate)` -- they are internal implementation details.

use std::f64::consts::PI;

/// Returns the 1-based ring number above a given `z = cos(theta)`.
///
/// Ring numbering: 1..4*nside-1. Returns 0 for z >= 1.
pub(crate) fn ring_above(nside: u64, z: f64) -> i64 {
    let az = z.abs();
    let nside_f = nside as f64;
    if az <= 2.0 / 3.0 {
        // Equatorial region
        (nside_f * (2.0 - 1.5 * z)) as i64
    } else {
        let iring = (nside_f * (3.0 * (1.0 - az)).sqrt()) as i64;
        if z > 0.0 {
            iring
        } else {
            4 * nside as i64 - iring - 1
        }
    }
}

/// Geometry of a single HEALPix ring.
pub(crate) struct RingInfo {
    /// 0-based index of the first pixel in this ring.
    pub startpix: i64,
    /// Number of pixels in this ring.
    pub ringpix: i64,
    /// Co-latitude of the ring center in radians.
    pub theta: f64,
    /// `cos(theta)` for this ring.
    pub z: f64,
    /// Whether the ring is half-pixel shifted relative to phi = 0.
    pub shifted: bool,
}

/// Return the geometry of a single HEALPix ring.
///
/// Ring numbering is 1-based: 1..4*nside-1.
pub(crate) fn ring_info(nside: u64, ring: i64) -> RingInfo {
    let nside_i = nside as i64;
    let npix = 12 * nside_i * nside_i;
    let ncap = 2 * nside_i * (nside_i - 1);
    let fact2 = 4.0 / npix as f64;
    let fact1 = 2.0 * nside as f64 * fact2;

    // Fold southern rings onto their mirror-image northern ring.
    let northring = if ring > 2 * nside_i {
        4 * nside_i - ring
    } else {
        ring
    };

    let (startpix, ringpix, theta, z, shifted) = if northring < nside_i {
        // Polar cap
        let tmp = (northring * northring) as f64 * fact2;
        let costheta = 1.0 - tmp;
        let sintheta = (tmp * (2.0 - tmp)).sqrt();
        (
            2 * northring * (northring - 1),
            4 * northring,
            sintheta.atan2(costheta),
            costheta,
            true,
        )
    } else {
        // Equatorial belt
        let z_eq = (2 * nside_i - northring) as f64 * fact1;
        (
            ncap + (northring - nside_i) * 4 * nside_i,
            4 * nside_i,
            z_eq.acos(),
            z_eq,
            (northring - nside_i) & 1 == 0,
        )
    };

    if northring != ring {
        // Southern hemisphere: mirror startpix and flip theta/z.
        RingInfo {
            startpix: npix - startpix - ringpix,
            ringpix,
            theta: PI - theta,
            z: -z,
            shifted,
        }
    } else {
        RingInfo {
            startpix,
            ringpix,
            theta,
            z,
            shifted,
        }
    }
}
