//! NESTED-scheme pixel <-> coordinate conversions and the [`Nested`] grid type.

use std::f64::consts::{FRAC_PI_2, PI};

use crate::base::HealPixBase;
use crate::base::HealPixScheme;
use crate::convert::ring2nest_unchecked;
use crate::coords::Pointing;
use crate::error::HealPixError;
use crate::interp::{InterpResult, interp_weights_ring};
use crate::moc::Bmoc;
use crate::neighbors::neighbors_nest;
use crate::polygon::SphericalPolygon;
use crate::query::{query_disc_bmoc, query_disc_ring, query_polygon_nest};
use crate::xyf::{JPLL, JRLL, nest2xyf, xyf2nest};

/// Convert a direction to a NESTED pixel index.
pub(crate) fn ang2pix_nest(nside: u64, order: u8, dir: Pointing) -> u64 {
    let (theta, phi) = dir.ang();
    let z = theta.cos();
    let za = z.abs();
    let tt = (phi % (2.0 * PI)) / FRAC_PI_2; // in [0, 4)

    if za <= 2.0 / 3.0 {
        // Equatorial region
        let temp1 = nside as f64 * (0.5 + tt);
        let temp2 = nside as f64 * z * 0.75;
        let jp = temp1 - temp2; // ascending edge
        let jm = temp1 + temp2; // descending edge
        let jp = jp as i64;
        let jm = jm as i64;

        let ifp = (jp >> order as i64) as i32; // in {0,4}
        let ifm = (jm >> order as i64) as i32;

        let face_num = if ifp == ifm {
            ifp | 4
        } else if ifp < ifm {
            ifp
        } else {
            ifm + 8
        };

        let ix = (jm & (nside as i64 - 1)) as i32;
        let iy = (nside as i32) - (jp as i32 & (nside as i32 - 1)) - 1;

        xyf2nest(ix, iy, face_num, order)
    } else {
        // Polar caps
        let ntt = tt as i32;
        let ntt = ntt.min(3);
        let tp = tt - ntt as f64;
        let tmp = nside as f64 * (3.0 * (1.0 - za)).sqrt();

        let jp = ((tp * tmp) as i32).min(nside as i32 - 1);
        let jm = (((1.0 - tp) * tmp) as i32).min(nside as i32 - 1);

        if z >= 0.0 {
            xyf2nest(nside as i32 - jm - 1, nside as i32 - jp - 1, ntt, order)
        } else {
            xyf2nest(jp, jm, ntt + 8, order)
        }
    }
}

/// Convert a NESTED pixel index to a direction.
pub(crate) fn pix2ang_nest(nside: u64, order: u8, ipix: u64) -> Pointing {
    let npix = 12 * nside * nside;
    let fact2 = 4.0 / npix as f64;
    let fact1 = 2.0 * nside as f64 * fact2;

    let (ix, iy, face_num) = nest2xyf(ipix, order);
    let jr = ((JRLL[face_num as usize] * nside) as i64) - ix as i64 - iy as i64 - 1;

    let (z, phi);

    let nr: u64;
    if jr < nside as i64 {
        // North polar cap
        nr = jr as u64;
        let tmp = (nr * nr) as f64 * fact2;
        z = 1.0 - tmp;
    } else if jr > 3 * nside as i64 {
        // South polar cap
        nr = (4 * nside as i64 - jr) as u64;
        let tmp = (nr * nr) as f64 * fact2;
        z = tmp - 1.0;
    } else {
        // Equatorial
        nr = nside;
        z = (2 * nside as i64 - jr) as f64 * fact1;
    }

    let mut tmp = (JPLL[face_num as usize] * nr) as i64 + ix as i64 - iy as i64;
    if tmp < 0 {
        tmp += 8 * nr as i64;
    }
    debug_assert!((tmp as u64) < 8 * nr);

    phi = if nr == nside {
        0.75 * FRAC_PI_2 * tmp as f64 * fact1
    } else {
        0.5 * FRAC_PI_2 * tmp as f64 / nr as f64
    };

    Pointing::from_ang_unchecked(z.acos(), phi)
}

// ---------------------------------------------------------------------------
// Vertex and cell geometry
// ---------------------------------------------------------------------------

/// Return the 4 vertex directions of a NESTED cell, in order: S, E, N, W.
///
/// Each vertex is the meeting point of this cell with its neighbors. The
/// computation uses the (x, y, face) representation: the four corners of
/// the pixel square in face-local coordinates are projected back to the
/// sphere using the same ring-geometry formulas as `pix2ang`.
pub(crate) fn vertices_nest(nside: u64, order: u8, ipix: u64) -> [Pointing; 4] {
    let (ix, iy, face) = nest2xyf(ipix, order);
    let npix = 12 * nside * nside;
    let fact2 = 4.0 / npix as f64;
    let fact1 = 2.0 * nside as f64 * fact2;
    let nside_i = nside as i64;

    // The four vertex coordinates in face-local space.
    // The pixel (ix, iy) occupies the unit square from (ix,iy) to (ix+1,iy+1).
    // Vertices: S=(ix, iy), E=(ix+1, iy), N=(ix+1, iy+1), W=(ix, iy+1).
    let corners: [(i64, i64); 4] = [
        (ix as i64, iy as i64),
        (ix as i64 + 1, iy as i64),
        (ix as i64 + 1, iy as i64 + 1),
        (ix as i64, iy as i64 + 1),
    ];

    let mut result = [Pointing::from_ang_unchecked(0.0, 0.0); 4];
    for (i, &(cx, cy)) in corners.iter().enumerate() {
        // jr = ring index (1-based from north pole) for this corner
        let jr = (JRLL[face as usize] as i64) * nside_i - cx - cy;

        if jr <= 0 {
            // North pole
            result[i] = Pointing::from_ang_unchecked(0.0, 0.0);
            continue;
        }
        if jr >= 4 * nside_i {
            // South pole
            result[i] = Pointing::from_ang_unchecked(PI, 0.0);
            continue;
        }

        let nr: i64;
        let z: f64;

        if jr < nside_i {
            // North polar cap
            nr = jr;
            z = 1.0 - (nr * nr) as f64 * fact2;
        } else if jr > 3 * nside_i {
            // South polar cap
            nr = 4 * nside_i - jr;
            z = -1.0 + (nr * nr) as f64 * fact2;
        } else {
            // Equatorial belt
            nr = nside_i;
            z = (2 * nside_i - jr) as f64 * fact1;
        }

        let mut tmp = (JPLL[face as usize] as i64) * nr + cx - cy;
        if tmp < 0 {
            tmp += 8 * nr;
        }
        if tmp >= 8 * nr {
            tmp -= 8 * nr;
        }

        let phi = if nr == nside_i {
            // Equatorial: same formula as pix2ang
            0.75 * FRAC_PI_2 * tmp as f64 * fact1
        } else {
            // Polar cap
            0.5 * FRAC_PI_2 * tmp as f64 / nr as f64
        };

        result[i] = Pointing::from_ang_unchecked(z.clamp(-1.0, 1.0).acos(), phi);
    }
    result
}

/// Largest angular distance from the center of a NESTED cell to any of its
/// four vertices.
pub(crate) fn cell_radius_nest(nside: u64, order: u8, ipix: u64) -> f64 {
    let center = pix2ang_nest(nside, order, ipix);
    let verts = vertices_nest(nside, order, ipix);
    verts
        .iter()
        .map(|v| center.angular_distance(v))
        .fold(0.0_f64, f64::max)
}

/// Maximum angular distance (in radians) between any pixel center and its
/// farthest corner at a given depth. This is the per-depth upper bound,
/// used by the recursive BMOC query for conservative cell rejection.
pub(crate) fn max_pixrad_at_depth(depth: u8) -> f64 {
    let nside = 1u64 << depth as u32;
    let nside_f = nside as f64;
    let z_a = 2.0 / 3.0;
    let phi_a = PI / (4.0 * nside_f);
    let t1 = 1.0 - 1.0 / nside_f;
    let z_b = 1.0 - t1 * t1 / 3.0;
    let sin_a = (1.0_f64 - z_a * z_a).sqrt();
    let sin_b = (1.0 - z_b * z_b).sqrt();
    let dot = z_a * z_b + sin_a * sin_b * phi_a.cos();
    dot.clamp(-1.0, 1.0).acos()
}

// ---------------------------------------------------------------------------
// Nested grid type
// ---------------------------------------------------------------------------

/// A NESTED-ordered HEALPix grid. Requires nside to be a power of 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Nested {
    pub(crate) base: HealPixBase,
    pub(crate) order: u8,
}

impl Nested {
    /// Create a new NESTED-ordered grid with the given `nside` (must be a power of 2).
    #[must_use = "returns a Result that should be checked"]
    pub fn new(nside: u64) -> Result<Self, HealPixError> {
        let base = HealPixBase::new(nside)?;
        if !nside.is_power_of_two() {
            return Err(HealPixError::NsideNotPowerOf2(nside));
        }
        Ok(Self {
            base,
            order: nside.trailing_zeros() as u8,
        })
    }

    /// Create a NESTED-ordered grid from a total pixel count.
    #[must_use = "returns a Result that should be checked"]
    pub fn from_npix(npix: u64) -> Result<Self, HealPixError> {
        let base = HealPixBase::from_npix(npix)?;
        if !base.nside.is_power_of_two() {
            return Err(HealPixError::NsideNotPowerOf2(base.nside));
        }
        Ok(Self {
            base,
            order: base.nside.trailing_zeros() as u8,
        })
    }

    /// Create a NESTED-ordered grid from a depth (order) value.
    ///
    /// Equivalent to `Nested::new(1 << depth)` but more ergonomic for
    /// hierarchical workflows (MOC, BMOC, recursive queries).
    ///
    /// ```
    /// use healpixrs::{Nested, HealPixScheme};
    /// let hp = Nested::at_depth(5).unwrap();
    /// assert_eq!(hp.nside(), 32);
    /// assert_eq!(hp.order(), 5);
    /// ```
    #[must_use = "returns a Result that should be checked"]
    pub fn at_depth(depth: u8) -> Result<Self, HealPixError> {
        Self::new(1u64 << depth as u32)
    }

    /// The order (hierarchy level) = log2(nside).
    pub fn order(&self) -> u8 {
        self.order
    }

    /// Return the 4 vertex directions (S, E, N, W) of a pixel.
    pub fn vertices(&self, ipix: u64) -> Result<[Pointing; 4], HealPixError> {
        if ipix >= self.base.npix {
            return Err(HealPixError::InvalidPixel {
                ipix,
                npix: self.base.npix,
            });
        }
        Ok(vertices_nest(self.base.nside, self.order, ipix))
    }

    /// Largest angular distance from a pixel center to any of its vertices.
    pub fn cell_radius(&self, ipix: u64) -> Result<f64, HealPixError> {
        if ipix >= self.base.npix {
            return Err(HealPixError::InvalidPixel {
                ipix,
                npix: self.base.npix,
            });
        }
        Ok(cell_radius_nest(self.base.nside, self.order, ipix))
    }

    /// Cone query returning a [`Bmoc`] at the given `depth`.
    ///
    /// Interior cells are marked **full**, boundary cells **partial**.
    /// If `depth` is `None`, the grid's own order is used.
    pub fn cone_coverage(&self, dir: Pointing, radius: f64, depth: Option<u8>) -> Bmoc {
        let d = depth.unwrap_or(self.order);
        query_disc_bmoc(d, dir, radius)
    }
}

impl HealPixScheme for Nested {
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
        ang2pix_nest(self.base.nside, self.order, dir)
    }
    fn pix2ang(&self, ipix: u64) -> Result<Pointing, HealPixError> {
        if ipix >= self.base.npix {
            return Err(HealPixError::InvalidPixel {
                ipix,
                npix: self.base.npix,
            });
        }
        Ok(pix2ang_nest(self.base.nside, self.order, ipix))
    }
    fn neighbors(&self, ipix: u64) -> Result<[Option<u64>; 8], HealPixError> {
        if ipix >= self.base.npix {
            return Err(HealPixError::InvalidPixel {
                ipix,
                npix: self.base.npix,
            });
        }
        Ok(neighbors_nest(self.base.nside, self.order, ipix))
    }

    fn interp_weights(&self, dir: Pointing) -> InterpResult {
        // Interpolation works in RING space; convert the 4 pixel indices to NESTED.
        let res = interp_weights_ring(self.base.nside, dir);
        let pix = res
            .pix
            .map(|rp| ring2nest_unchecked(self.base.nside, self.order, rp));
        InterpResult { pix, wgt: res.wgt }
    }

    fn query_disc(&self, dir: Pointing, radius: f64) -> Vec<u64> {
        // Query in RING, convert each result pixel to NESTED.
        let mut pixels: Vec<u64> = query_disc_ring(self.base.nside, dir, radius)
            .into_iter()
            .map(|rp| ring2nest_unchecked(self.base.nside, self.order, rp))
            .collect();
        pixels.sort_unstable();
        pixels
    }

    fn query_polygon(&self, polygon: &SphericalPolygon) -> Vec<u64> {
        query_polygon_nest(self.order, polygon)
    }
}

impl TryFrom<u64> for Nested {
    type Error = HealPixError;
    /// `npix.try_into()` is equivalent to `Nested::from_npix(npix)`.
    fn try_from(npix: u64) -> Result<Self, Self::Error> {
        Self::from_npix(npix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ang2pix_north_pole() {
        let pix = ang2pix_nest(4, 2, Pointing::from_ang(0.0, 0.0).unwrap());
        // Pixel should be valid
        assert!(pix < 12 * 16);
    }

    #[test]
    fn pix2ang_ang2pix_round_trip() {
        let order = 3u8;
        let nside = 1u64 << order;
        let npix = 12 * nside * nside;
        for ipix in 0..npix {
            let dir = pix2ang_nest(nside, order, ipix);
            let pix2 = ang2pix_nest(nside, order, dir);
            assert_eq!(ipix, pix2, "round trip failed for pixel {ipix}");
        }
    }

    #[test]
    fn pix2ang_ang2pix_round_trip_nside16() {
        let order = 4u8;
        let nside = 1u64 << order;
        let npix = 12 * nside * nside;
        for ipix in 0..npix {
            let dir = pix2ang_nest(nside, order, ipix);
            let pix2 = ang2pix_nest(nside, order, dir);
            assert_eq!(
                ipix, pix2,
                "round trip failed for pixel {ipix} (nside={nside})"
            );
        }
    }
}
