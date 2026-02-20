//! RING-scheme pixel <-> coordinate conversions and the [`Ring`] grid type.

use std::f64::consts::{FRAC_PI_2, PI};

use crate::base::HealPixBase;
use crate::base::HealPixScheme;
use crate::coords::Pointing;
use crate::error::HealPixError;
use crate::interp::{InterpResult, interp_weights_ring};
use crate::neighbors::neighbors_ring;
use crate::query::query_disc_ring;

/// Convert a direction to a RING pixel index.
pub(crate) fn ang2pix_ring(nside: u64, dir: Pointing) -> u64 {
    let (theta, phi) = dir.ang();
    let z = theta.cos();
    let za = z.abs();
    let tt = (phi % (2.0 * PI)) / FRAC_PI_2; // in [0, 4)

    let nside_i = nside as i64;
    let ncap = 2 * nside_i * (nside_i - 1);
    let nl4 = 4 * nside_i;

    if za <= 2.0 / 3.0 {
        // Equatorial region
        let temp1 = nside as f64 * (0.5 + tt);
        let temp2 = nside as f64 * z * 0.75;
        let jp = temp1 - temp2; // ascending edge
        let jm = temp1 + temp2; // descending edge
        let jp = jp as i64;
        let jm = jm as i64;

        let ir = nside_i + 1 + jp - jm; // ring number from equator, in {1, 2n+1}
        let kshift = 1 - (ir & 1); // 1 if ir even, 0 otherwise

        let t1 = jp + jm - nside_i + kshift + 1 + 2 * nl4;
        let ip = if nside.is_power_of_two() {
            (t1 >> 1) & (nl4 - 1)
        } else {
            (t1 >> 1) % nl4
        };

        (ncap + (ir - 1) * nl4 + ip) as u64
    } else {
        // Polar caps
        let tp = tt - (tt as i64) as f64;
        let tmp = nside as f64 * (3.0 * (1.0 - za)).sqrt();

        let jp = (tp * tmp) as i64; // increasing edge
        let jm = ((1.0 - tp) * tmp) as i64; // decreasing edge

        let ir = jp + jm + 1; // ring number from closest pole
        let ip = (tt * ir as f64) as i64;
        debug_assert!(ip < 4 * ir);

        if z > 0.0 {
            (2 * ir * (ir - 1) + ip) as u64
        } else {
            let npix = 12 * nside_i * nside_i;
            (npix - 2 * ir * (ir + 1) + ip) as u64
        }
    }
}

/// Convert a RING pixel index to a direction.
pub(crate) fn pix2ang_ring(nside: u64, ipix: u64) -> Pointing {
    let nside_i = nside as i64;
    let npix = 12 * nside_i * nside_i;
    let ncap = 2 * nside_i * (nside_i - 1);
    let fact2 = 4.0 / npix as f64;
    let fact1 = 2.0 * nside as f64 * fact2;
    let ipix = ipix as i64;

    let (z, phi);

    if ipix < ncap {
        // North polar cap
        let iring = (1 + ((1 + 2 * ipix) as u64).isqrt() as i64) >> 1;
        let iphi = ipix + 1 - 2 * iring * (iring - 1);
        let tmp = (iring * iring) as f64 * fact2;
        z = 1.0 - tmp;
        phi = (iphi as f64 - 0.5) * FRAC_PI_2 / iring as f64;
    } else if ipix < npix - ncap {
        // Equatorial region
        let nl4 = 4 * nside_i;
        let ip = ipix - ncap;
        let tmp = if nside.is_power_of_two() {
            let order = nside.trailing_zeros();
            ip >> (order + 2)
        } else {
            ip / nl4
        };
        let iring = tmp + nside_i;
        let iphi = ip - nl4 * tmp + 1;
        let fodd = if (iring + nside_i) & 1 != 0 { 1.0 } else { 0.5 };
        z = (2 * nside_i - iring) as f64 * fact1;
        phi = (iphi as f64 - fodd) * PI * 0.75 * fact1;
    } else {
        // South polar cap
        let ip = npix - ipix;
        let iring = (1 + ((2 * ip - 1) as u64).isqrt() as i64) >> 1;
        let iphi = 4 * iring + 1 - (ip - 2 * iring * (iring - 1));
        let tmp = (iring * iring) as f64 * fact2;
        z = tmp - 1.0;
        phi = (iphi as f64 - 0.5) * FRAC_PI_2 / iring as f64;
    }

    Pointing::from_ang_unchecked(z.acos(), phi)
}

// ---------------------------------------------------------------------------
// Ring grid type
// ---------------------------------------------------------------------------

/// A RING-ordered HEALPix grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ring {
    base: HealPixBase,
}

impl Ring {
    /// Create a new RING-ordered grid with the given `nside`.
    #[must_use = "returns a Result that should be checked"]
    pub fn new(nside: u64) -> Result<Self, HealPixError> {
        Ok(Self {
            base: HealPixBase::new(nside)?,
        })
    }

    /// Create a RING-ordered grid from a total pixel count.
    #[must_use = "returns a Result that should be checked"]
    pub fn from_npix(npix: u64) -> Result<Self, HealPixError> {
        Ok(Self {
            base: HealPixBase::from_npix(npix)?,
        })
    }
}

impl HealPixScheme for Ring {
    fn nside(&self) -> u64 {
        self.base.nside
    }
    fn npix(&self) -> u64 {
        self.base.npix
    }
    fn resolution(&self) -> f64 {
        self.base.resolution()
    }
    fn pixel_area(&self) -> f64 {
        self.base.pixel_area()
    }

    fn ang2pix(&self, dir: Pointing) -> u64 {
        ang2pix_ring(self.base.nside, dir)
    }
    fn pix2ang(&self, ipix: u64) -> Result<Pointing, HealPixError> {
        if ipix >= self.base.npix {
            return Err(HealPixError::InvalidPixel {
                ipix,
                npix: self.base.npix,
            });
        }
        Ok(pix2ang_ring(self.base.nside, ipix))
    }
    fn neighbors(&self, ipix: u64) -> Result<[Option<u64>; 8], HealPixError> {
        if ipix >= self.base.npix {
            return Err(HealPixError::InvalidPixel {
                ipix,
                npix: self.base.npix,
            });
        }
        Ok(neighbors_ring(self.base.nside, ipix))
    }
    fn interp_weights(&self, dir: Pointing) -> InterpResult {
        interp_weights_ring(self.base.nside, dir)
    }
    fn query_disc(&self, dir: Pointing, radius: f64) -> Vec<u64> {
        query_disc_ring(self.base.nside, dir, radius)
    }

    fn query_polygon(&self, polygon: &crate::polygon::SphericalPolygon) -> Vec<u64> {
        // Query in NESTED, convert each result to RING.
        // Ring requires nside to be usable but not necessarily power-of-2;
        // however the recursive polygon query needs power-of-2 nside.
        // For non-power-of-2 nside, fall back to brute-force.
        if self.base.nside.is_power_of_two() {
            let order = self.base.nside.trailing_zeros() as u8;
            let mut pixels: Vec<u64> = crate::query::query_polygon_nest(order, polygon)
                .into_iter()
                .map(|np| crate::convert::nest2ring_unchecked(self.base.nside, order, np))
                .collect();
            pixels.sort_unstable();
            pixels
        } else {
            // Brute-force: test every pixel center
            (0..self.base.npix)
                .filter(|&pix| {
                    let dir = pix2ang_ring(self.base.nside, pix);
                    polygon.contains(&dir)
                })
                .collect()
        }
    }
}

impl TryFrom<u64> for Ring {
    type Error = HealPixError;
    /// `npix.try_into()` is equivalent to `Ring::from_npix(npix)`.
    fn try_from(npix: u64) -> Result<Self, Self::Error> {
        Self::from_npix(npix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn ang2pix_north_pole() {
        // theta=0 -> pixel 0 (north pole) for any nside
        let pix = ang2pix_ring(4, Pointing::from_ang(0.0, 0.0).unwrap());
        assert_eq!(pix, 0);
    }

    #[test]
    fn ang2pix_south_pole() {
        // theta=PI, phi=0 -> pixel in the last ring, at phi position 0
        let nside = 4u64;
        let pix = ang2pix_ring(nside, Pointing::from_ang(PI, 0.0).unwrap());
        // Last ring has 4 pixels; the one nearest phi=0 is the first in the ring
        let npix = 12 * nside * nside;
        // South cap starts at npix - ncap = 168
        // Last ring (iring=1 from south): pixels 188,189,190,191
        assert!(
            pix >= npix - 4 && pix < npix,
            "south pole pixel {pix} not in last ring"
        );
    }

    #[test]
    fn pix2ang_ang2pix_round_trip() {
        let nside = 8u64;
        let npix = 12 * nside * nside;
        for ipix in 0..npix {
            let dir = pix2ang_ring(nside, ipix);
            let pix2 = ang2pix_ring(nside, dir);
            assert_eq!(ipix, pix2, "round trip failed for pixel {ipix}");
        }
    }

    #[test]
    fn pix2ang_ang2pix_round_trip_large() {
        // non-power-of-2 nside
        let nside = 7u64;
        let npix = 12 * nside * nside;
        for ipix in 0..npix {
            let dir = pix2ang_ring(nside, ipix);
            let pix2 = ang2pix_ring(nside, dir);
            assert_eq!(
                ipix, pix2,
                "round trip failed for pixel {ipix} (nside={nside})"
            );
        }
    }
}
