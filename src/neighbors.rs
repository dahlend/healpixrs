//! 8-connected pixel neighbor lookup.
//!
//! Works through (x, y, face) space for both RING and NESTED schemes.
//! A neighbor may not exist at the poles -- those entries are `None`.

use crate::xyf::{nest2xyf, ring2xyf, spread_bits, xyf2nest, xyf2ring};

/// Offsets for the 8 neighbors: SW, W, NW, N, NE, E, SE, S
const NB_XOFFSET: [i32; 8] = [-1, -1, 0, 1, 1, 1, 0, -1];
const NB_YOFFSET: [i32; 8] = [0, 1, 1, 1, 0, -1, -1, -1];

/// Face array for neighbor lookups. Indexed by [nbnum][face].
/// -1 means "no neighbor" (at poles).
#[rustfmt::skip]
const NB_FACEARRAY: [[i32; 12]; 9] = [
    [  8,  9, 10, 11, -1, -1, -1, -1, 10, 11,  8,  9 ], // S
    [  5,  6,  7,  4,  8,  9, 10, 11,  9, 10, 11,  8 ], // SE
    [ -1, -1, -1, -1,  5,  6,  7,  4, -1, -1, -1, -1 ], // E
    [  4,  5,  6,  7, 11,  8,  9, 10, 11,  8,  9, 10 ], // SW
    [  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11 ], // center
    [  1,  2,  3,  0,  0,  1,  2,  3,  5,  6,  7,  4 ], // NE
    [ -1, -1, -1, -1,  7,  4,  5,  6, -1, -1, -1, -1 ], // W
    [  3,  0,  1,  2,  3,  0,  1,  2,  4,  5,  6,  7 ], // NW
    [  2,  3,  0,  1, -1, -1, -1, -1,  0,  1,  2,  3 ], // N
];

/// Swap/mirror flags for cross-face neighbors. Indexed by [nbnum][face>>2].
/// bit 0: mirror x, bit 1: mirror y, bit 2: swap x<->y.
#[rustfmt::skip]
const NB_SWAPARRAY: [[u8; 3]; 9] = [
    [ 0, 0, 3 ], // S
    [ 0, 0, 6 ], // SE
    [ 0, 0, 0 ], // E
    [ 0, 0, 5 ], // SW
    [ 0, 0, 0 ], // center
    [ 5, 0, 0 ], // NE
    [ 0, 0, 0 ], // W
    [ 6, 0, 0 ], // NW
    [ 3, 0, 0 ], // N
];

/// Resolve a single edge neighbor's (x, y, face) after cross-face wrapping.
///
/// Given a pixel at `(ix, iy)` on `face`, compute the neighbor in direction
/// `dir` (0..8). Returns `None` if the neighbor doesn't exist (at the poles).
fn edge_neighbor_xyf(
    ix: i32,
    iy: i32,
    face: i32,
    nside: u64,
    dir: usize,
) -> Option<(i32, i32, i32)> {
    let nside_i = nside as i32;
    let mut x = ix + NB_XOFFSET[dir];
    let mut y = iy + NB_YOFFSET[dir];
    let mut nbnum: i32 = 4;

    if x < 0 {
        x += nside_i;
        nbnum -= 1;
    } else if x >= nside_i {
        x -= nside_i;
        nbnum += 1;
    }
    if y < 0 {
        y += nside_i;
        nbnum -= 3;
    } else if y >= nside_i {
        y -= nside_i;
        nbnum += 3;
    }

    let f = NB_FACEARRAY[nbnum as usize][face as usize];
    if f < 0 {
        return None;
    }

    let bits = NB_SWAPARRAY[nbnum as usize][(face >> 2) as usize];
    if bits & 1 != 0 {
        x = nside_i - x - 1;
    }
    if bits & 2 != 0 {
        y = nside_i - y - 1;
    }
    if bits & 4 != 0 {
        std::mem::swap(&mut x, &mut y);
    }
    Some((x, y, f))
}

/// Compute the 8 neighbors of a NESTED pixel. Returns `None` for
/// neighbors that don't exist (at exactly the poles).
pub(crate) fn neighbors_nest(nside: u64, order: u8, ipix: u64) -> [Option<u64>; 8] {
    let (ix, iy, face_num) = nest2xyf(ipix, order);
    let nsm1 = nside as i32 - 1;

    let mut result = [None; 8];

    if ix > 0 && ix < nsm1 && iy > 0 && iy < nsm1 {
        // Interior pixel -- fast path via direct bit manipulation
        let fpix = (face_num as u64) << (2 * order as u32);
        let px0 = spread_bits(ix);
        let py0 = spread_bits(iy) << 1;
        let pxp = spread_bits(ix + 1);
        let pyp = spread_bits(iy + 1) << 1;
        let pxm = spread_bits(ix - 1);
        let pym = spread_bits(iy - 1) << 1;

        result[0] = Some(fpix + pxm + py0);
        result[1] = Some(fpix + pxm + pyp);
        result[2] = Some(fpix + px0 + pyp);
        result[3] = Some(fpix + pxp + pyp);
        result[4] = Some(fpix + pxp + py0);
        result[5] = Some(fpix + pxp + pym);
        result[6] = Some(fpix + px0 + pym);
        result[7] = Some(fpix + pxm + pym);
    } else {
        // Edge pixel -- may cross face boundaries
        for (i, slot) in result.iter_mut().enumerate() {
            *slot = edge_neighbor_xyf(ix, iy, face_num, nside, i)
                .map(|(x, y, f)| xyf2nest(x, y, f, order));
        }
    }

    result
}

/// Compute the 8 neighbors of a RING pixel. Returns `None` for
/// neighbors that don't exist (at exactly the poles).
pub(crate) fn neighbors_ring(nside: u64, ipix: u64) -> [Option<u64>; 8] {
    let (ix, iy, face_num) = ring2xyf(ipix, nside);
    let nsm1 = nside as i32 - 1;

    let mut result = [None; 8];

    if ix > 0 && ix < nsm1 && iy > 0 && iy < nsm1 {
        // Interior pixel -- all neighbors on the same face
        for i in 0..8 {
            result[i] = Some(xyf2ring(
                ix + NB_XOFFSET[i],
                iy + NB_YOFFSET[i],
                face_num,
                nside,
            ));
        }
    } else {
        // Edge pixel -- may cross face boundaries
        for (i, slot) in result.iter_mut().enumerate() {
            *slot = edge_neighbor_xyf(ix, iy, face_num, nside, i)
                .map(|(x, y, f)| xyf2ring(x, y, f, nside));
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nest_interior_has_all_neighbors() {
        // nside=4, order=2: pick a pixel known to be interior
        let order = 2u8;
        let nside = 1u64 << order;
        // Face 4 (equatorial), interior pixel
        let pix = xyf2nest(1, 1, 4, order);
        let nb = neighbors_nest(nside, order, pix);
        for (i, n) in nb.iter().enumerate() {
            assert!(n.is_some(), "neighbor {i} should exist for interior pixel");
        }
        // All neighbors should be distinct
        let mut seen: Vec<u64> = nb.iter().map(|n| n.unwrap()).collect();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 8);
    }

    #[test]
    fn ring_interior_has_all_neighbors() {
        let nside = 4u64;
        let pix = xyf2ring(1, 1, 4, nside);
        let nb = neighbors_ring(nside, pix);
        for (i, n) in nb.iter().enumerate() {
            assert!(n.is_some(), "neighbor {i} should exist for interior pixel");
        }
        let mut seen: Vec<u64> = nb.iter().map(|n| n.unwrap()).collect();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 8);
    }

    #[test]
    fn nest_neighbors_symmetric() {
        // If B is a neighbor of A, then A should be a neighbor of B
        let order = 3u8;
        let nside = 1u64 << order;
        let npix = 12 * nside * nside;
        for pix in 0..npix {
            let nb = neighbors_nest(nside, order, pix);
            for n in nb.iter().flatten() {
                let nb2 = neighbors_nest(nside, order, *n);
                let back: Vec<u64> = nb2.iter().flatten().copied().collect();
                assert!(
                    back.contains(&pix),
                    "pixel {pix} has neighbor {n}, but {n} doesn't have {pix} as neighbor"
                );
            }
        }
    }

    #[test]
    fn ring_neighbors_symmetric() {
        let nside = 4u64;
        let npix = 12 * nside * nside;
        for pix in 0..npix {
            let nb = neighbors_ring(nside, pix);
            for n in nb.iter().flatten() {
                let nb2 = neighbors_ring(nside, *n);
                let back: Vec<u64> = nb2.iter().flatten().copied().collect();
                assert!(
                    back.contains(&pix),
                    "pixel {pix} has neighbor {n}, but {n} doesn't have {pix} as neighbor"
                );
            }
        }
    }

    #[test]
    fn pole_pixel_has_some_none() {
        // nside=1: pixel 0 is at north pole corner, should have a None neighbor
        let order = 0u8;
        let nside = 1u64;
        let nb = neighbors_nest(nside, order, 0);
        // At nside=1, every pixel is a face corner -- at least some neighbors are None
        let none_count = nb.iter().filter(|n| n.is_none()).count();
        assert!(
            none_count > 0,
            "pole pixel at nside=1 should have missing neighbors"
        );
    }

    #[test]
    fn nest_neighbor_count() {
        // Most pixels have 8 neighbors. Only 8 pixels (at the pole tips) have 7.
        let order = 3u8;
        let nside = 1u64 << order;
        let npix = 12 * nside * nside;
        let seven_count: usize = (0..npix)
            .filter(|&pix| {
                neighbors_nest(nside, order, pix)
                    .iter()
                    .filter(|n| n.is_some())
                    .count()
                    == 7
            })
            .count();
        // Exactly 24 pixels have 7 neighbors: at each of the 6 vertices where
        // 3 or 4 faces meet, the corner pixels have one missing neighbor.
        assert_eq!(
            seven_count, 24,
            "expected 24 pixels with 7 neighbors, got {seven_count}"
        );
    }
}
