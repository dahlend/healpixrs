//! Spherical polygon geometry for polygon queries.
//!
//! A [`SphericalPolygon`] represents a simple (non-self-intersecting) polygon
//! on the unit sphere whose edges are **great-circle arcs** between consecutive
//! vertices.  It supports:
//!
//! - Point-in-polygon testing via a spherical ray-casting algorithm (ray
//!   toward the south pole, parity counting)
//! - Bounding-cone computation for early cell rejection
//! - Edge-great-circle intersection for detecting partial cell overlaps

use std::f64::consts::{PI, TAU};

use crate::coords::Pointing;
use crate::error::HealPixError;

/// A simple spherical polygon defined by its vertices (connected by
/// great-circle arcs in order, with an implicit closing edge from the last
/// vertex back to the first).
///
/// # Construction
///
/// ```
/// use healpixrs::{Pointing, SphericalPolygon};
///
/// let verts = vec![
///     Pointing::from_ang(1.3, 0.5).unwrap(),
///     Pointing::from_ang(1.3, 0.7).unwrap(),
///     Pointing::from_ang(1.5, 0.6).unwrap(),
/// ];
/// let poly = SphericalPolygon::new(verts).unwrap();
/// ```
#[derive(Debug, Clone)]
pub struct SphericalPolygon {
    /// The polygon's vertices on the unit sphere.
    vertices: Vec<Pointing>,
    /// Pre-computed edge normals: `normals[i] = vertices[i] x vertices[(i+1) % n]`.
    /// These are the outward (or inward, depending on winding) normals of each
    /// great-circle plane.
    normals: Vec<[f64; 3]>,
    /// Whether the polygon contains the south pole (needed for the
    /// ray-casting parity algorithm).
    contains_south_pole: bool,
    /// Bounding cone center (centroid direction).
    cone_center: Pointing,
    /// Bounding cone radius (angular distance from center to farthest vertex).
    cone_radius: f64,
}

impl SphericalPolygon {
    /// Build a polygon from a list of vertices.
    ///
    /// Vertices are connected by great-circle arcs in order, with an implicit
    /// closing edge from the last vertex back to the first.
    ///
    /// Returns an error if fewer than 3 vertices are given or if any pair of
    /// consecutive vertices is coincident or antipodal.
    pub fn new(vertices: Vec<Pointing>) -> Result<Self, HealPixError> {
        let n = vertices.len();
        if n < 3 {
            return Err(HealPixError::TooFewVertices);
        }

        // Pre-compute edge normals (cross products).
        let mut normals = Vec::with_capacity(n);
        for i in 0..n {
            let j = (i + 1) % n;
            let (ax, ay, az) = vertices[i].vec();
            let (bx, by, bz) = vertices[j].vec();
            let nx = ay * bz - az * by;
            let ny = az * bx - ax * bz;
            let nz = ax * by - ay * bx;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            if len < 1e-15 {
                return Err(HealPixError::DegenerateEdge(i));
            }
            normals.push([nx / len, ny / len, nz / len]);
        }

        // Bounding cone: centroid direction and max angular distance.
        let (mut cx, mut cy, mut cz) = (0.0, 0.0, 0.0);
        for v in &vertices {
            let (vx, vy, vz) = v.vec();
            cx += vx;
            cy += vy;
            cz += vz;
        }
        let r = (cx * cx + cy * cy + cz * cz).sqrt();
        // If the centroid is near zero (e.g. polygon covers half the sphere),
        // fall back to the first vertex as a rough center.
        let cone_center = if r > 1e-15 {
            Pointing::from_vec(cx, cy, cz).unwrap()
        } else {
            vertices[0]
        };
        let cone_radius = vertices
            .iter()
            .map(|v| cone_center.angular_distance(v))
            .fold(0.0_f64, f64::max);

        // Determine if the polygon contains the south pole by summing
        // longitude deltas around the polygon.  If the total winding in
        // longitude is ~+/-2pi the polygon wraps around a pole.
        let contains_south_pole = Self::compute_contains_south_pole(&vertices);

        Ok(Self {
            vertices,
            normals,
            contains_south_pole,
            cone_center,
            cone_radius,
        })
    }

    /// Determine whether the south pole is inside the polygon via longitude
    /// winding number.
    fn compute_contains_south_pole(vertices: &[Pointing]) -> bool {
        let n = vertices.len();
        let mut total_dphi = 0.0;
        for i in 0..n {
            let j = (i + 1) % n;
            let (_, phi_i) = vertices[i].ang();
            let (_, phi_j) = vertices[j].ang();
            let mut dphi = phi_j - phi_i;
            // Wrap to (-pi, pi]
            if dphi > PI {
                dphi -= TAU;
            } else if dphi <= -PI {
                dphi += TAU;
            }
            total_dphi += dphi;
        }
        // If total winding is ~+2pi, the polygon winds counter-clockwise
        // around the north pole, so it does NOT contain the south pole.
        // If ~-2pi, it winds clockwise (contains south pole in the
        // "interior is on the left" convention), but we use the simpler
        // absolute-value test: if |total| > pi, one pole is inside.
        //
        // Which pole?  We check: cast a hypothetical ray from the south pole
        // (z = -1) southward -- it intersects nothing further south, so the
        // parity contribution is just from the winding.  The south pole is
        // inside when the winding is negative (clockwise in longitude).
        total_dphi.abs() > PI && total_dphi < 0.0
    }

    /// Test whether a point on the unit sphere lies inside the polygon.
    ///
    /// Uses a spherical ray-casting algorithm: cast a ray from `point` toward
    /// the south pole along the great circle of constant longitude and count
    /// the parity of intersections with polygon edges.
    pub fn contains(&self, point: &Pointing) -> bool {
        self.contains_south_pole ^ self.odd_crossings_going_south(point)
    }

    /// Count whether the number of polygon edges crossed by the southward
    /// ray from `point` is odd.
    fn odd_crossings_going_south(&self, point: &Pointing) -> bool {
        let (_, phi_p) = point.ang();
        let n = self.vertices.len();
        let mut crossings = 0u32;

        for i in 0..n {
            let j = (i + 1) % n;
            if !Self::lon_in_range(phi_p, &self.vertices[i], &self.vertices[j]) {
                continue;
            }
            // The southward ray from `point` crosses edge i's great-circle
            // plane if the point is on the "positive" side of the edge normal.
            // (The ray goes toward z = -1, and we want crossings between
            // point and the south pole.)
            let (px, py, pz) = point.vec();
            let [nx, ny, nz] = self.normals[i];
            let dot_point = px * nx + py * ny + pz * nz;

            // The south pole (0, 0, -1) dot with normal:
            let dot_south = -nz;

            // A crossing occurs when point and south pole are on opposite
            // sides of the great-circle plane.
            if (dot_point > 0.0) != (dot_south > 0.0) {
                crossings += 1;
            }
        }
        crossings % 2 == 1
    }

    /// Check whether longitude `phi` falls within the longitude range
    /// spanned by the great-circle arc from `a` to `b`.
    ///
    /// Uses a half-open interval `[phi_a, phi_b)` (in the winding sense)
    /// so that a longitude exactly at a vertex is counted only once across
    /// adjacent edges.
    fn lon_in_range(phi: f64, a: &Pointing, b: &Pointing) -> bool {
        let (_, phi_a) = a.ang();
        let (_, phi_b) = b.ang();

        // Compute the signed angular extent of the arc in longitude.
        let mut dphi = phi_b - phi_a;
        if dphi > PI {
            dphi -= TAU;
        } else if dphi <= -PI {
            dphi += TAU;
        }

        // Offset of `phi` relative to `phi_a`, in the same wrapping sense.
        let mut dp = phi - phi_a;
        if dp > PI {
            dp -= TAU;
        } else if dp <= -PI {
            dp += TAU;
        }

        // Half-open: include start, exclude end.
        if dphi >= 0.0 {
            dp >= 0.0 && dp < dphi
        } else {
            dp <= 0.0 && dp > dphi
        }
    }

    /// The bounding cone center (centroid direction of the vertices).
    #[inline]
    pub fn cone_center(&self) -> Pointing {
        self.cone_center
    }

    /// The bounding cone radius in radians (max angular distance from the
    /// centroid to any vertex).
    #[inline]
    pub fn cone_radius(&self) -> f64 {
        self.cone_radius
    }

    /// The vertices of this polygon.
    #[inline]
    pub fn vertices(&self) -> &[Pointing] {
        &self.vertices
    }

    /// Number of edges (same as number of vertices).
    #[inline]
    pub fn n_edges(&self) -> usize {
        self.vertices.len()
    }

    /// Test whether any edge of this polygon intersects a great-circle arc
    /// defined by two points `c` and `d` on the sphere.
    ///
    /// This is used to detect partial cell overlap: when no polygon vertex
    /// is inside the cell and no cell vertex is inside the polygon, but an
    /// edge of one crosses an edge of the other.
    pub fn any_edge_intersects_arc(&self, c: &Pointing, d: &Pointing) -> bool {
        let n = self.vertices.len();
        for i in 0..n {
            let j = (i + 1) % n;
            if arcs_intersect(&self.vertices[i], &self.vertices[j], c, d) {
                return true;
            }
        }
        false
    }
}

// ---------------------------------------------------------------------------
// Great-circle arc intersection
// ---------------------------------------------------------------------------

/// Test whether two great-circle arcs (A-B) and (C-D) intersect.
///
/// Two great circles always intersect in two antipodal points; this function
/// checks whether either of those points lies within *both* arcs.
fn arcs_intersect(a: &Pointing, b: &Pointing, c: &Pointing, d: &Pointing) -> bool {
    let (ax, ay, az) = a.vec();
    let (bx, by, bz) = b.vec();
    let (cx, cy, cz) = c.vec();
    let (dx, dy, dz) = d.vec();

    // Normal of plane through A and B
    let n1 = cross(ax, ay, az, bx, by, bz);
    // Normal of plane through C and D
    let n2 = cross(cx, cy, cz, dx, dy, dz);

    // Intersection line direction: n1 x n2
    let ix = cross(n1[0], n1[1], n1[2], n2[0], n2[1], n2[2]);
    let len = (ix[0] * ix[0] + ix[1] * ix[1] + ix[2] * ix[2]).sqrt();
    if len < 1e-15 {
        // Great circles are identical or antipodal -- treat as non-intersecting
        // for the purposes of polygon queries (degenerate case).
        return false;
    }
    // Normalise to two candidate intersection points
    let p1 = [ix[0] / len, ix[1] / len, ix[2] / len];
    let p2 = [-p1[0], -p1[1], -p1[2]];

    (point_on_arc(&p1, a, b) && point_on_arc(&p1, c, d))
        || (point_on_arc(&p2, a, b) && point_on_arc(&p2, c, d))
}

/// Check whether a unit-vector point `p` lies on the shorter arc from `a` to `b`.
///
/// The point lies on the arc if:
///   dot(a, p) >= dot(a, b)  AND  dot(b, p) >= dot(a, b)
/// i.e. `p` is at least as close to both endpoints as the endpoints are to
/// each other.  This works for arcs shorter than a hemisphere.
fn point_on_arc(p: &[f64; 3], a: &Pointing, b: &Pointing) -> bool {
    let (ax, ay, az) = a.vec();
    let (bx, by, bz) = b.vec();
    let dot_ab = ax * bx + ay * by + az * bz;
    let dot_ap = ax * p[0] + ay * p[1] + az * p[2];
    let dot_bp = bx * p[0] + by * p[1] + bz * p[2];
    // Allow a tiny tolerance for numerical robustness
    dot_ap >= dot_ab - 1e-12 && dot_bp >= dot_ab - 1e-12
}

/// Cross product of two 3-vectors.
#[inline]
fn cross(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> [f64; 3] {
    [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    fn tri() -> SphericalPolygon {
        // Small triangle near theta=1.4, phi=1.0
        SphericalPolygon::new(vec![
            Pointing::from_ang(1.3, 0.9).unwrap(),
            Pointing::from_ang(1.3, 1.1).unwrap(),
            Pointing::from_ang(1.5, 1.0).unwrap(),
        ])
        .unwrap()
    }

    #[test]
    fn contains_interior() {
        let poly = tri();
        let inside = Pointing::from_ang(1.37, 1.0).unwrap();
        assert!(
            poly.contains(&inside),
            "centroid-ish point should be inside"
        );
    }

    #[test]
    fn excludes_exterior() {
        let poly = tri();
        let outside = Pointing::from_ang(0.5, 3.0).unwrap();
        assert!(!poly.contains(&outside), "distant point should be outside");
    }

    #[test]
    fn excludes_antipodal() {
        let poly = tri();
        // Opposite side of the sphere
        let far = Pointing::from_ang(PI - 1.37, 1.0 + PI).unwrap();
        assert!(!poly.contains(&far), "antipodal point should be outside");
    }

    #[test]
    fn bounding_cone_encloses_vertices() {
        let poly = tri();
        for v in poly.vertices() {
            let dist = poly.cone_center().angular_distance(v);
            assert!(
                dist <= poly.cone_radius() + 1e-12,
                "vertex at distance {dist} exceeds cone radius {}",
                poly.cone_radius()
            );
        }
    }

    #[test]
    fn too_few_vertices() {
        let v = vec![
            Pointing::from_ang(1.0, 0.0).unwrap(),
            Pointing::from_ang(1.0, 1.0).unwrap(),
        ];
        assert!(SphericalPolygon::new(v).is_err());
    }

    #[test]
    fn degenerate_edge() {
        let p = Pointing::from_ang(1.0, 0.0).unwrap();
        let v = vec![p, p, Pointing::from_ang(1.0, 1.0).unwrap()];
        assert!(SphericalPolygon::new(v).is_err());
    }

    #[test]
    fn square_polygon() {
        // A small square near the equator
        let poly = SphericalPolygon::new(vec![
            Pointing::from_ang(FRAC_PI_2 - 0.1, 1.0 - 0.1).unwrap(),
            Pointing::from_ang(FRAC_PI_2 - 0.1, 1.0 + 0.1).unwrap(),
            Pointing::from_ang(FRAC_PI_2 + 0.1, 1.0 + 0.1).unwrap(),
            Pointing::from_ang(FRAC_PI_2 + 0.1, 1.0 - 0.1).unwrap(),
        ])
        .unwrap();

        let inside = Pointing::from_ang(FRAC_PI_2, 1.0).unwrap();
        assert!(poly.contains(&inside));

        let outside = Pointing::from_ang(FRAC_PI_2, 1.5).unwrap();
        assert!(!poly.contains(&outside));
    }

    #[test]
    fn arc_intersection_crossing() {
        // Two arcs that cross
        let a = Pointing::from_ang(FRAC_PI_2, 0.0).unwrap();
        let b = Pointing::from_ang(FRAC_PI_2, 1.0).unwrap();
        let c = Pointing::from_ang(FRAC_PI_2 - 0.3, 0.5).unwrap();
        let d = Pointing::from_ang(FRAC_PI_2 + 0.3, 0.5).unwrap();
        assert!(arcs_intersect(&a, &b, &c, &d));
    }

    #[test]
    fn arc_intersection_no_crossing() {
        // Two arcs that don't cross
        let a = Pointing::from_ang(FRAC_PI_2, 0.0).unwrap();
        let b = Pointing::from_ang(FRAC_PI_2, 0.5).unwrap();
        let c = Pointing::from_ang(FRAC_PI_2, 1.0).unwrap();
        let d = Pointing::from_ang(FRAC_PI_2, 1.5).unwrap();
        assert!(!arcs_intersect(&a, &b, &c, &d));
    }

    #[test]
    fn contains_north_pole_polygon() {
        // Polygon around the north pole
        let poly = SphericalPolygon::new(vec![
            Pointing::from_ang(0.3, 0.0).unwrap(),
            Pointing::from_ang(0.3, FRAC_PI_2).unwrap(),
            Pointing::from_ang(0.3, PI).unwrap(),
            Pointing::from_ang(0.3, 3.0 * FRAC_PI_2).unwrap(),
        ])
        .unwrap();

        let north = Pointing::from_ang(0.05, 0.0).unwrap();
        assert!(poly.contains(&north), "north pole region should be inside");

        let south = Pointing::from_ang(PI - 0.05, 0.0).unwrap();
        assert!(!poly.contains(&south), "south pole should be outside");
    }

    #[test]
    fn concave_l_shape() {
        // An "L"-shaped (concave) polygon near the equator.
        //
        //  A --- B
        //  |     |
        //  |  D--C       <- notch cuts inward
        //  |  |
        //  F--E
        //
        // theta increases downward, phi increases rightward.
        let poly = SphericalPolygon::new(vec![
            Pointing::from_ang(1.3, 0.8).unwrap(), // A (top-left)
            Pointing::from_ang(1.3, 1.2).unwrap(), // B (top-right)
            Pointing::from_ang(1.5, 1.2).unwrap(), // C (mid-right)
            Pointing::from_ang(1.5, 1.0).unwrap(), // D (notch)
            Pointing::from_ang(1.7, 1.0).unwrap(), // E (bot-right)
            Pointing::from_ang(1.7, 0.8).unwrap(), // F (bot-left)
        ])
        .unwrap();

        // Point inside the top arm of the L
        let in_top = Pointing::from_ang(1.4, 1.1).unwrap();
        assert!(poly.contains(&in_top), "point in top arm should be inside");

        // Point inside the bottom arm of the L
        let in_bot = Pointing::from_ang(1.6, 0.9).unwrap();
        assert!(
            poly.contains(&in_bot),
            "point in bottom arm should be inside"
        );

        // Point in the concave notch (outside the L)
        let in_notch = Pointing::from_ang(1.6, 1.1).unwrap();
        assert!(
            !poly.contains(&in_notch),
            "point in notch should be outside"
        );

        // Point far away
        let far = Pointing::from_ang(0.5, 3.0).unwrap();
        assert!(!poly.contains(&far), "distant point should be outside");
    }
}
