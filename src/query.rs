//! Spatial queries: disc and polygon.
//!
//! - [`query_disc_ring`] -- flat RING-ordered disc query
//! - [`query_disc_bmoc`] -- multi-resolution NESTED disc query returning a [`Bmoc`](crate::Bmoc)
//! - [`query_polygon_nest`] -- recursive NESTED polygon query returning `Vec<u64>`

use std::f64::consts::PI;

use crate::coords::Pointing;
use crate::moc::bmoc::{Bmoc, BmocBuilder};
use crate::nest::{ang2pix_nest, max_pixrad_at_depth, pix2ang_nest, vertices_nest};
use crate::polygon::SphericalPolygon;
use crate::sphmath::{ring_above, ring_info};

/// Find all RING pixel indices whose centers fall within `radius` (radians)
/// of the direction `center`.
pub(crate) fn query_disc_ring(nside: u64, center: Pointing, radius: f64) -> Vec<u64> {
    let npix = 12 * nside * nside;
    let nside_i = nside as i64;

    // Trivial cases
    if radius >= PI {
        return (0..npix).collect();
    }
    if radius <= 0.0 {
        // Return the single pixel containing the center
        return vec![crate::ring::ang2pix_ring(nside, center)];
    }

    let (theta0, phi0) = center.ang();
    let z0 = theta0.cos();
    let cos_radius = radius.cos();

    // Range of rings that intersect the disc
    let rlat1 = theta0 - radius;
    let rlat2 = theta0 + radius;

    let irmin = if rlat1 <= 0.0 {
        1i64
    } else {
        ring_above(nside, rlat1.cos()) + 1
    };
    let irmax = if rlat2 >= PI {
        4 * nside_i - 1
    } else {
        ring_above(nside, rlat2.cos())
    };

    let mut result = Vec::new();

    // If the north pole is in the disc, add all pixels before irmin
    if rlat1 <= 0.0 && irmin > 1 {
        let ri = ring_info(nside, irmin - 1);
        for pix in 0..=(ri.startpix + ri.ringpix - 1) as u64 {
            result.push(pix);
        }
    }

    // Scan each ring
    for iz in irmin..=irmax {
        let ri = ring_info(nside, iz);
        let z = ri.z;

        // Compute the phi half-width of the disc intersection with this ring.
        // For a disc centered at (z0, phi0) with cos(radius) = cos_radius,
        // the intersection with a ring at z gives:
        //   cos(radius) = z*z0 + sin(z)*sin(z0)*cos(dphi)
        // Solve for dphi. If sin(theta0) ~= 0 (pole), xa is huge and we
        // handle it via the ysq <= 0 branch.
        let dphi;
        let sin2_theta0 = (1.0 - z0) * (1.0 + z0);
        if sin2_theta0 > 0.0 {
            let x = (cos_radius - z * z0) / sin2_theta0.sqrt();
            let ysq = 1.0 - z * z - x * x;
            if ysq <= 0.0 {
                // Ring doesn't cross the disc boundary -- check if it's inside
                dphi = if z * z0 + (1.0 - z * z).sqrt() * sin2_theta0.sqrt() >= cos_radius {
                    PI // full ring is inside
                } else {
                    -1.0 // ring is outside
                };
            } else {
                dphi = ysq.sqrt().atan2(x);
            }
        } else {
            // Center is at a pole: disc is a polar cap
            // All rings in [irmin, irmax] are fully inside
            dphi = PI;
        }
        if dphi > 0.0 {
            let shift = if ri.shifted { 0.5 } else { 0.0 };

            let inv_twopi = 1.0 / (2.0 * PI);
            let ip_lo = (ri.ringpix as f64 * inv_twopi * (phi0 - dphi) - shift).floor() as i64 + 1;
            let ip_hi = (ri.ringpix as f64 * inv_twopi * (phi0 + dphi) - shift).floor() as i64;

            for ip in ip_lo..=ip_hi {
                result.push((ri.startpix + ip.rem_euclid(ri.ringpix)) as u64);
            }
        }
    }

    // If the south pole is in the disc, add all pixels after irmax
    if rlat2 >= PI && irmax + 1 < 4 * nside_i {
        let ri = ring_info(nside, irmax + 1);
        for pix in ri.startpix as u64..npix {
            result.push(pix);
        }
    }

    result.sort_unstable();
    result.dedup();
    result
}

// ---------------------------------------------------------------------------
// Recursive BMOC cone query
// ---------------------------------------------------------------------------

/// Produce a [`Bmoc`] for a cone (disc) query using recursive multi-depth
/// refinement in the NESTED scheme.
///
/// Starting from the 12 base cells (depth 0), each cell is tested:
/// - **Fully inside** the cone -> push as full, stop recursion.
/// - **Fully outside** the cone -> discard.
/// - **Partially overlapping** -> if `depth < depth_max`, subdivide into 4
///   children and recurse; if `depth == depth_max`, push as partial.
pub(crate) fn query_disc_bmoc(depth_max: u8, center: Pointing, radius: f64) -> Bmoc {
    let mut builder = BmocBuilder::new(depth_max, 128);

    if radius >= PI {
        // Whole sphere -- all 12 base cells are full
        for h in 0..12u64 {
            builder.push_full(0, h);
        }
        return builder.build();
    }
    if radius <= 0.0 {
        // Single pixel at depth_max
        let nside = 1u64 << depth_max as u32;
        let hash = ang2pix_nest(nside, depth_max, center);
        builder.push_full(depth_max, hash);
        return builder.build();
    }

    for base_cell in 0..12u64 {
        refine_cell(&mut builder, depth_max, 0, base_cell, &center, radius);
    }
    builder.build()
}

/// Recursive refinement of a single cell.
fn refine_cell(
    builder: &mut BmocBuilder,
    depth_max: u8,
    depth: u8,
    hash: u64,
    center: &Pointing,
    radius: f64,
) {
    let nside = 1u64 << depth as u32;
    let cell_center = pix2ang_nest(nside, depth, hash);
    let cell_rad = max_pixrad_at_depth(depth);

    let dist = center.angular_distance(&cell_center);

    if dist + cell_rad <= radius {
        // Cell fully inside the cone
        builder.push_full(depth, hash);
    } else if dist >= radius + cell_rad {
        // Cell fully outside -- discard
    } else if depth < depth_max {
        // Partial overlap -- subdivide into 4 children
        let child_base = hash << 2;
        for i in 0..4u64 {
            refine_cell(
                builder,
                depth_max,
                depth + 1,
                child_base | i,
                center,
                radius,
            );
        }
    } else {
        // At max depth, mark as partial
        builder.push_partial(depth, hash);
    }
}

// ---------------------------------------------------------------------------
// Recursive polygon query (NESTED)
// ---------------------------------------------------------------------------

/// Find all NESTED pixel indices at `order` that overlap a spherical polygon.
///
/// Uses recursive top-down refinement from the 12 base cells.  A cell is:
/// - **Fully inside** -> all descendant pixels at `order` are added.
/// - **Fully outside** -> skipped.
/// - **Partially overlapping** -> subdivided into 4 children (or included
///   as-is at `order`).
pub(crate) fn query_polygon_nest(order: u8, polygon: &SphericalPolygon) -> Vec<u64> {
    let nside = 1u64 << order as u32;
    let npix = 12 * nside * nside;

    // Trivial: polygon covers (nearly) the full sphere
    if polygon.cone_radius() >= PI {
        return (0..npix).collect();
    }

    let mut result = Vec::new();

    for base_cell in 0..12u64 {
        refine_polygon_cell(&mut result, order, 0, base_cell, polygon);
    }

    result.sort_unstable();
    result.dedup();
    result
}

/// Recursive polygon refinement of a single cell.
fn refine_polygon_cell(
    result: &mut Vec<u64>,
    order: u8,
    depth: u8,
    hash: u64,
    polygon: &SphericalPolygon,
) {
    let nside = 1u64 << depth as u32;
    let cell_center = pix2ang_nest(nside, depth, hash);
    let cell_rad = max_pixrad_at_depth(depth);

    // -- Bounding-cone early rejection ----------------------------------
    let dist_to_cone = cell_center.angular_distance(&polygon.cone_center());
    if dist_to_cone > polygon.cone_radius() + cell_rad + 1e-12 {
        // Cell is entirely outside the polygon's bounding cone.
        return;
    }

    // -- Classify the cell ----------------------------------------------
    let corners = vertices_nest(nside, depth, hash);
    let mut n_inside = 0u8;
    for c in &corners {
        if polygon.contains(c) {
            n_inside += 1;
        }
    }

    if n_inside == 4 {
        // All corners inside -> cell fully inside (works for convex and
        // concave polygons as long as no polygon edge crosses through the
        // cell without touching a corner -- we'll also check edges below
        // for safety, but 4/4 corners inside is a strong signal).
        //
        // For extra safety: also verify no polygon edge intersects a cell
        // edge (which would mean the polygon boundary cuts through the cell).
        let edges_cross = cell_edges_intersect_polygon(&corners, polygon);
        if !edges_cross {
            push_all_descendants(result, order, depth, hash);
            return;
        }
        // If edges do cross (rare with all 4 corners inside), treat as partial.
    }

    if n_inside > 0 {
        // Some but not all corners inside -> partial overlap
        if depth < order {
            let child_base = hash << 2;
            for i in 0..4u64 {
                refine_polygon_cell(result, order, depth + 1, child_base | i, polygon);
            }
        } else {
            result.push(hash);
        }
        return;
    }

    // n_inside == 0: check if the polygon contains the cell center, or if
    // any polygon edge intersects any cell edge.
    let center_inside = polygon.contains(&cell_center);
    let edges_cross = cell_edges_intersect_polygon(&corners, polygon);

    if !center_inside && !edges_cross {
        // Check if the polygon is entirely contained within this cell.
        // This happens when the polygon is smaller than the cell — none of the
        // cell corners are inside the polygon, no edges cross, and the cell
        // center is not inside the polygon, yet the polygon sits inside the
        // cell. Detect this by checking if any polygon vertex maps to this
        // cell's pixel index at the current depth.
        let nside = 1u64 << depth as u32;
        let polygon_inside_cell = polygon
            .vertices()
            .iter()
            .any(|v| ang2pix_nest(nside, depth, *v) == hash);
        if !polygon_inside_cell {
            return;
        }
    }

    // Partial overlap (or cell entirely inside polygon).
    if depth < order {
        let child_base = hash << 2;
        for i in 0..4u64 {
            refine_polygon_cell(result, order, depth + 1, child_base | i, polygon);
        }
    } else {
        result.push(hash);
    }
}

/// Push all descendant pixel indices at `order` that descend from `(depth, hash)`.
fn push_all_descendants(result: &mut Vec<u64>, order: u8, depth: u8, hash: u64) {
    let shift = 2 * (order - depth) as u32;
    let first = hash << shift;
    let count = 1u64 << shift;
    for i in 0..count {
        result.push(first + i);
    }
}

/// Test whether any edge of the cell quad intersects any edge of the polygon.
fn cell_edges_intersect_polygon(corners: &[Pointing; 4], polygon: &SphericalPolygon) -> bool {
    // Cell edges: S->E, E->N, N->W, W->S
    for i in 0..4 {
        let j = (i + 1) % 4;
        if polygon.any_edge_intersects_arc(&corners[i], &corners[j]) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_sphere() {
        let nside = 4u64;
        let npix = 12 * nside * nside;
        let all = query_disc_ring(nside, Pointing::from_ang(1.0, 1.0).unwrap(), PI);
        assert_eq!(all.len(), npix as usize);
    }

    #[test]
    fn zero_radius_single_pixel() {
        let nside = 8u64;
        let dir = Pointing::from_ang(1.0, 2.0).unwrap();
        let result = query_disc_ring(nside, dir, 0.0);
        assert_eq!(result.len(), 1);
    }

    #[test]
    fn result_contains_center_pixel() {
        let nside = 16u64;
        let dir = Pointing::from_ang(1.0, 2.0).unwrap();
        let center_pix = crate::ring::ang2pix_ring(nside, dir);
        let result = query_disc_ring(nside, dir, 0.1);
        assert!(
            result.contains(&center_pix),
            "query_disc should contain the center pixel {center_pix}"
        );
    }

    #[test]
    fn larger_radius_more_pixels() {
        let nside = 16u64;
        let dir = Pointing::from_ang(1.0, 2.0).unwrap();
        let r1 = query_disc_ring(nside, dir, 0.1);
        let r2 = query_disc_ring(nside, dir, 0.3);
        assert!(
            r2.len() >= r1.len(),
            "larger radius should return at least as many pixels"
        );
    }

    #[test]
    fn all_pixels_valid() {
        let nside = 8u64;
        let npix = 12 * nside * nside;
        let result = query_disc_ring(nside, Pointing::from_ang(0.5, 3.0).unwrap(), 0.5);
        for &p in &result {
            assert!(p < npix, "pixel {p} out of range");
        }
    }

    #[test]
    fn north_pole_disc() {
        let nside = 8u64;
        let result = query_disc_ring(nside, Pointing::from_ang(0.0, 0.0).unwrap(), 0.3);
        assert!(!result.is_empty());
        // Should include pixel 0 (north pole)
        assert!(
            result.contains(&0),
            "disc at north pole should include pixel 0"
        );
    }

    #[test]
    fn south_pole_disc() {
        let nside = 8u64;
        let npix = 12 * nside * nside;
        let result = query_disc_ring(nside, Pointing::from_ang(PI, 0.0).unwrap(), 0.3);
        assert!(!result.is_empty());
        // Should include last pixel (south pole)
        assert!(
            result.contains(&(npix - 1)),
            "disc at south pole should include last pixel"
        );
    }

    #[test]
    fn no_duplicates() {
        let nside = 8u64;
        let result = query_disc_ring(nside, Pointing::from_ang(1.0, 0.0).unwrap(), 0.5);
        let mut sorted = result.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(result.len(), sorted.len(), "result contains duplicates");
    }

    #[test]
    fn pixels_are_actually_near_disc() {
        // Every returned pixel's center should be within radius + max_pixel_radius
        let nside = 16u64;
        let center = Pointing::from_ang(1.5, 3.0).unwrap();
        let radius = 0.2;
        let result = query_disc_ring(nside, center, radius);
        let max_pix_rad = max_pixrad_at_depth(nside.trailing_zeros() as u8);
        for &pix in &result {
            let p = crate::ring::pix2ang_ring(nside, pix);
            let dist = center.angular_distance(&p);
            assert!(
                dist < radius + max_pix_rad + 1e-10,
                "pixel {pix} at distance {dist} exceeds radius {radius} + max_pixrad {max_pix_rad}"
            );
        }
    }
}
