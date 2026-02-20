//! Internal (x, y, face) representation, lookup tables, and bit operations.
//!
//! This module is crate-internal. The 12 HEALPix base faces are indexed 0-11.
//! Within each face, (x, y) are pixel coordinates in [0, nside).

/// Face constants: ring number of northernmost ring at each face.
pub(crate) const JRLL: [u64; 12] = [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4];
/// Face constants: phi offset for each face (in units of nside/2).
pub(crate) const JPLL: [u64; 12] = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7];

/// Branchless division for polar-cap face index.
///
/// Given `q = iphi - 1` in `[0, 4*nr)`, returns the quotient `q / nr` in
/// `[0, 3]` using three comparisons instead of a hardware `div` instruction.
#[inline]
fn polar_face(q: u64, nr: u64) -> i32 {
    debug_assert!(q < 4 * nr, "polar cap quotient out of [0,3]");
    (q >= nr) as i32 + (q >= 2 * nr) as i32 + (q >= 3 * nr) as i32
}

/// Spread an integer v into even bit positions of a u64.
/// v can be up to 29 bits (for nside up to 2^29).
///
/// Uses a parallel bit-deposit chain (the algorithm that BMI2's PDEP
/// implements in hardware). Pure ALU -- no lookup tables, no cache pressure.
#[inline]
pub(crate) fn spread_bits(v: i32) -> u64 {
    let mut x = (v as u32) as u64;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    x = (x | (x << 1)) & 0x5555_5555_5555_5555;
    x
}

/// Compress: extract even-position bits from v into a contiguous integer.
///
/// Inverse of [`spread_bits`]. Uses a parallel bit-extract chain (the
/// algorithm that BMI2's PEXT implements in hardware).
#[inline]
pub(crate) fn compress_bits(v: u64) -> i32 {
    let mut x = v & 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF;
    x as i32
}

/// NESTED pixel -> (ix, iy, face_num). order = log2(nside).
#[inline]
pub(crate) fn nest2xyf(pix: u64, order: u8) -> (i32, i32, i32) {
    let npface = 1u64 << (2 * order as u32);
    let face_num = (pix >> (2 * order as u32)) as i32;
    let pix = pix & (npface - 1);
    let ix = compress_bits(pix);
    let iy = compress_bits(pix >> 1);
    (ix, iy, face_num)
}

/// (ix, iy, face_num) -> NESTED pixel. order = log2(nside).
#[inline]
pub(crate) fn xyf2nest(ix: i32, iy: i32, face_num: i32, order: u8) -> u64 {
    ((face_num as u64) << (2 * order as u32)) + spread_bits(ix) + (spread_bits(iy) << 1)
}

/// RING pixel -> (ix, iy, face_num).
#[inline]
pub(crate) fn ring2xyf(pix: u64, nside: u64) -> (i32, i32, i32) {
    let nside = nside as i64;
    let npix = 12 * nside * nside;
    let ncap = 2 * nside * (nside - 1);
    let nl2 = 2 * nside;
    let pix = pix as i64;

    let (iring, iphi, kshift, nr, face_num): (i64, i64, i64, i64, i32);

    if pix < ncap {
        // North Polar cap
        let ir = (1 + ((1 + 2 * pix) as u64).isqrt() as i64) >> 1;
        let ip = pix + 1 - 2 * ir * (ir - 1);
        iring = ir;
        iphi = ip;
        kshift = 0;
        nr = ir;
        face_num = polar_face((ip - 1) as u64, nr as u64);
    } else if pix < npix - ncap {
        // Equatorial region
        let ip = pix - ncap;
        let tmp = ip / (4 * nside);
        iring = tmp + nside;
        iphi = ip - tmp * 4 * nside + 1;
        kshift = (iring + nside) & 1;
        nr = nside;
        let ire = tmp + 1;
        let irm = nl2 + 1 - tmp;
        let ifm = iphi - (ire >> 1) + nside - 1;
        let ifp = iphi - (irm >> 1) + nside - 1;
        let ifm_d = ifm / nside;
        let ifp_d = ifp / nside;
        face_num = if ifp_d == ifm_d {
            (ifp_d | 4) as i32
        } else if ifp < ifm {
            ifp_d as i32
        } else {
            (ifm_d + 8) as i32
        };
    } else {
        // South Polar cap
        let ip = npix - pix;
        let ir = (1 + ((2 * ip - 1) as u64).isqrt() as i64) >> 1;
        let ip2 = 4 * ir + 1 - (ip - 2 * ir * (ir - 1));
        kshift = 0;
        nr = ir;
        iphi = ip2;
        iring = 2 * nl2 - ir;
        face_num = polar_face((ip2 - 1) as u64, nr as u64) + 8;
    }

    let irt = iring - (2 + (face_num as i64 >> 2)) * nside + 1;
    let mut ipt = 2 * iphi - JPLL[face_num as usize] as i64 * nr - kshift - 1;
    if ipt >= nl2 {
        ipt -= 8 * nside;
    }

    let ix = ((ipt - irt) >> 1) as i32;
    let iy = ((-ipt - irt) >> 1) as i32;
    (ix, iy, face_num)
}

/// (ix, iy, face_num) -> RING pixel.
#[inline]
pub(crate) fn xyf2ring(ix: i32, iy: i32, face_num: i32, nside: u64) -> u64 {
    let nside = nside as i64;
    let nl4 = 4 * nside;
    let jr = JRLL[face_num as usize] as i64 * nside - ix as i64 - iy as i64 - 1;

    let (n_before, nr, kshift): (i64, i64, i64);

    if jr < nside {
        // North polar cap
        nr = jr;
        n_before = 2 * nr * (nr - 1);
        kshift = 0;
    } else if jr > 3 * nside {
        // South polar cap
        nr = 4 * nside - jr;
        let npix = 12 * nside * nside;
        n_before = npix - 2 * nr * (nr + 1);
        kshift = 0;
    } else {
        // Equatorial belt
        nr = nside;
        let ncap = 2 * nside * (nside - 1);
        n_before = ncap + (jr - nside) * nl4;
        kshift = (jr - nside) & 1;
    }

    let mut jp = (JPLL[face_num as usize] as i64 * nr + ix as i64 - iy as i64 + 1 + kshift) / 2;
    if jp > nl4 {
        jp -= nl4;
    }
    if jp < 1 {
        jp += nl4;
    }

    (n_before + jp - 1) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_compress_round_trip() {
        for v in 0..1024i32 {
            let spread = spread_bits(v);
            let back = compress_bits(spread);
            assert_eq!(back, v, "round trip failed for {v}");
        }
    }

    #[test]
    fn nest_xyf_round_trip() {
        // For nside=4 (order=2), npface=16, 12*16=192 pixels
        let order = 2u8;
        let nside = 1u64 << order;
        let npix = 12 * nside * nside;
        for pix in 0..npix {
            let (ix, iy, face) = nest2xyf(pix, order);
            let pix2 = xyf2nest(ix, iy, face, order);
            assert_eq!(pix, pix2, "nest xyf round trip failed for pix={pix}");
        }
    }

    #[test]
    fn ring_xyf_round_trip() {
        // For nside=4, 192 pixels
        let nside = 4u64;
        let npix = 12 * nside * nside;
        for pix in 0..npix {
            let (ix, iy, face) = ring2xyf(pix, nside);
            let pix2 = xyf2ring(ix, iy, face, nside);
            assert_eq!(pix, pix2, "ring xyf round trip failed for pix={pix}");
        }
    }
}
