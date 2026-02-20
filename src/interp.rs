//! Bilinear interpolation weights for a direction on the sphere.
//!
//! Finds the 4 nearest RING pixels and their weights. For NESTED output
//! the pixel indices are converted via (x,y,face).

use std::f64::consts::PI;

use crate::coords::Pointing;
use crate::sphmath::{ring_above, ring_info};

/// Interpolation result: 4 pixel indices (RING-ordered) and 4 weights.
#[derive(Debug, Clone)]
pub struct InterpResult {
    /// The 4 nearest pixel indices.
    pub pix: [u64; 4],
    /// The 4 interpolation weights (sum to 1).
    pub wgt: [f64; 4],
}

/// Compute bilinear interpolation pixels and weights in RING scheme.
///
/// This is the `get_interpol` algorithm from the C++ reference.
pub(crate) fn interp_weights_ring(nside: u64, dir: Pointing) -> InterpResult {
    let (theta, phi) = dir.ang();
    debug_assert!((0.0..=PI).contains(&theta), "invalid theta: {theta}");

    let z = theta.cos();
    let ir1 = ring_above(nside, z);
    let ir2 = ir1 + 1;

    let nside_i = nside as i64;
    let npix = 12 * nside_i * nside_i;

    let mut pix = [0u64; 4];
    let mut wgt = [0.0f64; 4];

    let (mut theta1, mut theta2) = (0.0f64, 0.0f64);

    // Upper ring (ir1)
    if ir1 > 0 {
        let ri = ring_info(nside, ir1);
        theta1 = ri.theta;
        let dphi = 2.0 * PI / ri.ringpix as f64;
        let tmp = phi / dphi - 0.5 * if ri.shifted { 1.0 } else { 0.0 };
        let i1 = if tmp < 0.0 {
            tmp as i64 - 1
        } else {
            tmp as i64
        };
        let w1 = phi / dphi - (i1 as f64 + 0.5 * if ri.shifted { 1.0 } else { 0.0 });
        let i2 = i1 + 1;
        let i1 = if i1 < 0 { i1 + ri.ringpix } else { i1 };
        let i2 = if i2 >= ri.ringpix {
            i2 - ri.ringpix
        } else {
            i2
        };
        pix[0] = (ri.startpix + i1) as u64;
        pix[1] = (ri.startpix + i2) as u64;
        wgt[0] = 1.0 - w1;
        wgt[1] = w1;
    }

    // Lower ring (ir2)
    if ir2 < 4 * nside_i {
        let ri = ring_info(nside, ir2);
        theta2 = ri.theta;
        let dphi = 2.0 * PI / ri.ringpix as f64;
        let tmp = phi / dphi - 0.5 * if ri.shifted { 1.0 } else { 0.0 };
        let i1 = if tmp < 0.0 {
            tmp as i64 - 1
        } else {
            tmp as i64
        };
        let w1 = phi / dphi - (i1 as f64 + 0.5 * if ri.shifted { 1.0 } else { 0.0 });
        let i2 = i1 + 1;
        let i1 = if i1 < 0 { i1 + ri.ringpix } else { i1 };
        let i2 = if i2 >= ri.ringpix {
            i2 - ri.ringpix
        } else {
            i2
        };
        pix[2] = (ri.startpix + i1) as u64;
        pix[3] = (ri.startpix + i2) as u64;
        wgt[2] = 1.0 - w1;
        wgt[3] = w1;
    }

    // Combine the two rings with theta-based weighting
    if ir1 == 0 {
        // North pole -- no upper ring
        let wtheta = theta / theta2;
        wgt[2] *= wtheta;
        wgt[3] *= wtheta;
        let fac = (1.0 - wtheta) * 0.25;
        wgt[0] = fac;
        wgt[1] = fac;
        wgt[2] += fac;
        wgt[3] += fac;
        pix[0] = ((pix[2] as i64 + 2) & 3) as u64;
        pix[1] = ((pix[3] as i64 + 2) & 3) as u64;
    } else if ir2 == 4 * nside_i {
        // South pole -- no lower ring
        let wtheta = (theta - theta1) / (PI - theta1);
        wgt[0] *= 1.0 - wtheta;
        wgt[1] *= 1.0 - wtheta;
        let fac = wtheta * 0.25;
        wgt[0] += fac;
        wgt[1] += fac;
        wgt[2] = fac;
        wgt[3] = fac;
        pix[2] = (((pix[0] as i64 + 2) & 3) + npix - 4) as u64;
        pix[3] = (((pix[1] as i64 + 2) & 3) + npix - 4) as u64;
    } else {
        let wtheta = (theta - theta1) / (theta2 - theta1);
        wgt[0] *= 1.0 - wtheta;
        wgt[1] *= 1.0 - wtheta;
        wgt[2] *= wtheta;
        wgt[3] *= wtheta;
    }

    InterpResult { pix, wgt }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_sum_to_one() {
        let nside = 8u64;
        // Sample many directions
        for i in 0..20 {
            let theta = PI * (i as f64 + 0.5) / 20.0;
            for j in 0..20 {
                let phi = 2.0 * PI * j as f64 / 20.0;
                let dir = Pointing::from_ang(theta, phi).unwrap();
                let res = interp_weights_ring(nside, dir);
                let sum: f64 = res.wgt.iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-12,
                    "weights sum to {sum} at theta={theta}, phi={phi}"
                );
            }
        }
    }

    #[test]
    fn pixels_are_valid() {
        let nside = 16u64;
        let npix = 12 * nside * nside;
        for i in 0..10 {
            let theta = PI * (i as f64 + 0.5) / 10.0;
            let phi = 1.5;
            let dir = Pointing::from_ang(theta, phi).unwrap();
            let res = interp_weights_ring(nside, dir);
            for &p in &res.pix {
                assert!(p < npix, "pixel {p} out of range (npix={npix})");
            }
        }
    }

    #[test]
    fn north_pole_weights() {
        let nside = 4u64;
        let dir = Pointing::from_ang(0.01, 0.0).unwrap();
        let res = interp_weights_ring(nside, dir);
        let sum: f64 = res.wgt.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }

    #[test]
    fn south_pole_weights() {
        let nside = 4u64;
        let dir = Pointing::from_ang(PI - 0.01, 0.0).unwrap();
        let res = interp_weights_ring(nside, dir);
        let sum: f64 = res.wgt.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }
}
