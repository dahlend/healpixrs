//! # healpixrs
//!
//! A minimal, dependency-free HEALPix library in pure Rust.
//!
//! ```
//! use healpixrs::{Ring, Nested, HealPixScheme, Pointing};
//!
//! let hp = Ring::new(512).unwrap();
//! let dir = Pointing::from_ang(1.0, 2.0).unwrap();
//! let pix = hp.ang2pix(dir);
//! let dir2 = hp.pix2ang(pix).unwrap();
//! ```

mod base;
mod convert;
mod coords;
mod error;
mod interp;
mod moc;
mod neighbors;
mod nest;
mod polygon;
mod query;
mod ring;
mod sphmath;
mod xyf;

#[cfg(feature = "python")]
mod python_bindings;

pub use base::HealPixScheme;
pub use base::{MAX_NSIDE, UNSEEN};
pub use convert::{nest2ring, ring2nest};
pub use coords::Pointing;
pub use error::HealPixError;
pub use interp::InterpResult;
pub use moc::bmoc::BmocIter;
pub use moc::mom;
pub use moc::uniq::{ancestors, depth_to_nside, expand_hash, n_hash};
pub use moc::{Bmoc, BmocCell, DEPTH_MAX, Moc, MocIter, from_uniq, to_uniq};
pub use nest::Nested;
pub use polygon::SphericalPolygon;
pub use ring::Ring;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_basic() {
        let hp = Ring::new(512).unwrap();
        assert_eq!(hp.nside(), 512);
        assert_eq!(hp.npix(), 12 * 512 * 512);
    }

    #[test]
    fn ring_from_npix() {
        let hp = Ring::from_npix(12 * 64 * 64).unwrap();
        assert_eq!(hp.nside(), 64);
    }

    #[test]
    fn ring_non_power_of_two() {
        // RING allows non-power-of-2 nside
        assert!(Ring::new(3).is_ok());
        assert!(Ring::new(7).is_ok());
    }

    #[test]
    fn nested_basic() {
        let hp = Nested::new(512).unwrap();
        assert_eq!(hp.nside(), 512);
        assert_eq!(hp.order(), 9);
    }

    #[test]
    fn nested_rejects_non_power_of_two() {
        assert!(Nested::new(3).is_err());
        assert!(Nested::new(5).is_err());
    }

    #[test]
    fn nested_order_values() {
        assert_eq!(Nested::new(1).unwrap().order(), 0);
        assert_eq!(Nested::new(2).unwrap().order(), 1);
        assert_eq!(Nested::new(4).unwrap().order(), 2);
        assert_eq!(Nested::new(1024).unwrap().order(), 10);
    }

    #[test]
    fn nested_from_npix() {
        let hp = Nested::from_npix(12 * 256 * 256).unwrap();
        assert_eq!(hp.nside(), 256);
        assert_eq!(hp.order(), 8);
    }

    /// ang2pix RING vs healpy reference for multiple nside and directions.
    #[test]
    fn healpy_ang2pix_ring() {
        use std::f64::consts::PI;
        // (nside, theta, phi, expected_ring_pix)
        let cases: &[(u64, f64, f64, u64)] = &[
            (1, 0.0, 0.0, 0),
            (1, PI, 0.0, 8),
            (1, PI / 2.0, 0.0, 4),
            (1, PI / 2.0, PI, 6),
            (1, PI / 4.0, PI / 2.0, 1),
            (2, 0.0, 0.0, 0),
            (2, PI, 0.0, 44),
            (2, PI / 2.0, 0.0, 12),
            (2, PI / 2.0, PI, 24),
            (2, PI / 4.0, PI / 2.0, 6),
            (4, 0.0, 0.0, 0),
            (4, PI, 0.0, 188),
            (4, PI / 2.0, 0.0, 72),
            (8, 0.0, 0.0, 0),
            (8, PI, 0.0, 764),
            (8, PI / 2.0, 0.0, 336),
            (64, PI / 2.0, 0.0, 24192),
            (64, PI / 4.0, PI / 2.0, 7140),
            (512, PI / 2.0, 0.0, 1569792),
            (512, PI / 4.0, PI / 2.0, 460320),
        ];
        for &(nside, theta, phi, expected) in cases {
            let hp = Ring::new(nside).unwrap();
            let dir = Pointing::from_ang(theta, phi).unwrap();
            let got = hp.ang2pix(dir);
            assert_eq!(
                got, expected,
                "RING ang2pix mismatch: nside={nside}, theta={theta}, phi={phi}"
            );
        }
    }

    /// ang2pix NESTED vs healpy reference.
    #[test]
    fn healpy_ang2pix_nest() {
        use std::f64::consts::PI;
        let cases: &[(u64, f64, f64, u64)] = &[
            (1, 0.0, 0.0, 0),
            (1, PI, 0.0, 8),
            (1, PI / 2.0, 0.0, 4),
            (1, PI / 2.0, PI, 6),
            (2, 0.0, 0.0, 3),
            (2, PI, 0.0, 32),
            (2, PI / 2.0, 0.0, 19),
            (2, PI / 4.0, PI / 2.0, 6),
            (4, 0.0, 0.0, 15),
            (4, PI, 0.0, 128),
            (8, 0.0, 0.0, 63),
            (8, PI, 0.0, 512),
            (8, PI / 2.0, 0.0, 304),
            (64, PI / 2.0, 0.0, 19456),
            (64, PI / 4.0, PI / 2.0, 6842),
            (512, PI / 2.0, 0.0, 1245184),
            (512, PI / 4.0, PI / 2.0, 437930),
        ];
        for &(nside, theta, phi, expected) in cases {
            let hp = Nested::new(nside).unwrap();
            let dir = Pointing::from_ang(theta, phi).unwrap();
            let got = hp.ang2pix(dir);
            assert_eq!(
                got, expected,
                "NEST ang2pix mismatch: nside={nside}, theta={theta}, phi={phi}"
            );
        }
    }

    /// pix2ang RING vs healpy reference.
    #[test]
    fn healpy_pix2ang_ring() {
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
        let cases: &[(u64, u64, f64, f64)] = &[
            (1, 0, 8.410_686_705_679_303e-1, FRAC_PI_4),
            (1, 1, 8.410_686_705_679_303e-1, 3.0 * FRAC_PI_4),
            (1, 5, FRAC_PI_2, FRAC_PI_2),
            (1, 11, 2.300_523_983_021_863, 5.497_787_143_782_138),
            (8, 0, 1.0210642238260403e-01, FRAC_PI_4),
            (8, 1, 1.0210642238260403e-01, 3.0 * FRAC_PI_4),
            (8, 767, 3.039_486_231_207_189, 5.497_787_143_782_138),
            (64, 0, 1.2757845597670932e-02, FRAC_PI_4),
        ];
        for &(nside, pix, exp_theta, exp_phi) in cases {
            let hp = Ring::new(nside).unwrap();
            let dir = hp.pix2ang(pix).unwrap();
            let (theta, phi) = dir.ang();
            assert!(
                (theta - exp_theta).abs() < 1e-12,
                "pix2ang theta: nside={nside}, pix={pix}, got={theta}, exp={exp_theta}"
            );
            assert!(
                (phi - exp_phi).abs() < 1e-12,
                "pix2ang phi: nside={nside}, pix={pix}, got={phi}, exp={exp_phi}"
            );
        }
    }

    /// neighbors RING vs healpy reference.
    /// healpy returns -1 for missing neighbors; we use None.
    #[test]
    fn healpy_neighbors_ring() {
        // healpy order: SW, W, NW, N, NE, E, SE, S
        // (nside, pix, [sw, w, nw, n, ne, e, se, s]) where -1 = None
        let cases: &[(u64, u64, [i64; 8])] = &[
            (1, 0, [4, -1, 3, 2, 1, -1, 5, 8]),
            (8, 0, [4, 11, 3, 2, 1, 6, 5, 13]),
            (8, 4, [12, 23, 11, 3, 0, 5, 13, 25]),
        ];
        for &(nside, pix, ref expected) in cases {
            let hp = Ring::new(nside).unwrap();
            let nbrs = hp.neighbors(pix).unwrap();
            for i in 0..8 {
                let exp = if expected[i] < 0 {
                    None
                } else {
                    Some(expected[i] as u64)
                };
                assert_eq!(
                    nbrs[i], exp,
                    "neighbors mismatch: nside={nside}, pix={pix}, dir={i}"
                );
            }
        }
    }

    /// query_disc RING vs healpy reference.
    #[test]
    fn healpy_query_disc_ring() {
        use std::f64::consts::PI;
        // (nside, theta, phi, radius, expected sorted pixels)
        let hp8 = Ring::new(8).unwrap();

        // Mid-latitude disc
        let dir = Pointing::from_ang(PI / 4.0, 1.0).unwrap();
        let mut result = hp8.query_disc(dir, 0.3);
        result.sort_unstable();
        let expected = vec![
            42, 43, 62, 63, 64, 87, 88, 89, 115, 116, 117, 118, 148, 149, 150, 180, 181,
        ];
        assert_eq!(result, expected, "query_disc mid-lat mismatch");

        // North pole disc
        let dir_np = Pointing::from_ang(0.0, 0.0).unwrap();
        let mut result_np = hp8.query_disc(dir_np, 0.2);
        result_np.sort_unstable();
        let expected_np = vec![0, 1, 2, 3];
        assert_eq!(result_np, expected_np, "query_disc north pole mismatch");

        // Equatorial disc
        let dir_eq = Pointing::from_ang(PI / 2.0, 0.0).unwrap();
        let mut result_eq = hp8.query_disc(dir_eq, 0.5);
        result_eq.sort_unstable();
        let expected_eq = vec![
            208, 209, 239, 240, 241, 270, 271, 272, 273, 274, 302, 303, 304, 305, 334, 335, 336,
            337, 338, 366, 367, 368, 369, 370, 397, 398, 399, 400, 401, 402, 430, 431, 432, 433,
            462, 463, 464, 465, 466, 494, 495, 496, 497, 526, 527, 528, 529, 559,
        ];
        assert_eq!(result_eq, expected_eq, "query_disc equatorial mismatch");
    }

    /// Edge case: nside=1 basics.
    #[test]
    fn nside1_ring_all_pixels() {
        use std::f64::consts::PI;
        let hp = Ring::new(1).unwrap();
        assert_eq!(hp.npix(), 12);
        // Every pixel should have valid ang
        for pix in 0..12 {
            let dir = hp.pix2ang(pix).unwrap();
            let (theta, phi) = dir.ang();
            assert!((0.0..=PI).contains(&theta));
            assert!((0.0..2.0 * PI).contains(&phi));
            // Round-trip
            assert_eq!(hp.ang2pix(dir), pix);
        }
    }

    /// Edge case: nside=1 nested all pixels round-trip.
    #[test]
    fn nside1_nest_all_pixels() {
        let hp = Nested::new(1).unwrap();
        assert_eq!(hp.npix(), 12);
        for pix in 0..12 {
            let dir = hp.pix2ang(pix).unwrap();
            assert_eq!(hp.ang2pix(dir), pix);
        }
    }

    /// query_disc_inclusive returns a superset of query_disc.
    #[test]
    fn query_disc_inclusive_superset() {
        let hp = Ring::new(16).unwrap();
        let dir = Pointing::from_ang(1.0, 2.0).unwrap();
        let radius = 0.2;
        let exact = hp.query_disc(dir, radius);
        let inclusive = hp.query_disc_inclusive(dir, radius);
        for &pix in &exact {
            assert!(
                inclusive.contains(&pix),
                "inclusive result missing pixel {pix} from exact result"
            );
        }
        assert!(
            inclusive.len() >= exact.len(),
            "inclusive ({}) should have >= pixels than exact ({})",
            inclusive.len(),
            exact.len()
        );
    }

    /// Every pixel in query_disc_inclusive has its center within
    /// radius + max_pixrad of the disc center (exact bound).
    #[test]
    fn query_disc_inclusive_tight_bound() {
        use std::f64::consts::PI;
        let hp = Ring::new(32).unwrap();
        let dir = Pointing::from_ang(PI / 3.0, 1.5).unwrap();
        let radius = 0.15;
        let inclusive = hp.query_disc_inclusive(dir, radius);
        let max_pr = hp.max_pixrad();
        let (ax, ay, az) = dir.vec();
        for &pix in &inclusive {
            let p = hp.pix2ang(pix).unwrap();
            let (bx, by, bz) = p.vec();
            let dot = ax * bx + ay * by + az * bz;
            let dist = dot.clamp(-1.0, 1.0).acos();
            assert!(
                dist <= radius + max_pr + 1e-10,
                "pixel {pix} center at {dist:.6} > radius({radius}) + max_pixrad({max_pr})"
            );
        }
    }

    /// No false negatives: every pixel whose center is well inside the disc
    /// (distance < radius - max_pixrad) must appear in the result.
    #[test]
    fn query_disc_inclusive_no_false_negatives() {
        let hp = Ring::new(8).unwrap();
        let dir = Pointing::from_ang(1.5, 3.0).unwrap();
        let radius = 0.5;
        let inclusive = hp.query_disc_inclusive(dir, radius);
        let max_pr = hp.max_pixrad();
        let (ax, ay, az) = dir.vec();
        // Brute-force: any pixel whose center is within radius - max_pixrad
        // is guaranteed to overlap the disc, so it must be in the result.
        for pix in 0..hp.npix() {
            let p = hp.pix2ang(pix).unwrap();
            let (bx, by, bz) = p.vec();
            let dot = ax * bx + ay * by + az * bz;
            let dist = dot.clamp(-1.0, 1.0).acos();
            if dist < radius - max_pr {
                assert!(
                    inclusive.contains(&pix),
                    "pixel {pix} at dist {dist:.4} < radius - max_pixrad but missing"
                );
            }
        }
    }

    /// query_disc_inclusive works for NESTED scheme too.
    #[test]
    fn query_disc_inclusive_nested() {
        let ring = Ring::new(16).unwrap();
        let nest = Nested::new(16).unwrap();
        let dir = Pointing::from_ang(1.0, 2.0).unwrap();
        let radius = 0.2;
        // Both schemes should return the same number of pixels
        let r_inc = ring.query_disc_inclusive(dir, radius);
        let n_inc = nest.query_disc_inclusive(dir, radius);
        assert_eq!(
            r_inc.len(),
            n_inc.len(),
            "RING ({}) and NESTED ({}) inclusive counts differ",
            r_inc.len(),
            n_inc.len()
        );
    }

    /// Anti-meridian: phi near 2*pi should still work.
    #[test]
    fn anti_meridian() {
        use std::f64::consts::PI;
        let hp = Ring::new(64).unwrap();
        let dir_near_2pi = Pointing::from_ang(PI / 2.0, 2.0 * PI - 0.001).unwrap();
        let pix = hp.ang2pix(dir_near_2pi);
        let dir_back = hp.pix2ang(pix).unwrap();
        let (_, phi_back) = dir_back.ang();
        // The recovered phi should be near 2*pi or near 0 (wrapping)
        let phi_diff = (phi_back - (2.0 * PI - 0.001)).abs();
        let phi_diff_wrap = (2.0 * PI - phi_diff).min(phi_diff);
        assert!(
            phi_diff_wrap < hp.resolution(),
            "anti-meridian round-trip failed: phi_back={phi_back}"
        );
    }

    // ------- MOC / BMOC integration tests -------

    #[test]
    fn cone_coverage_basic() {
        let hp = Nested::new(16).unwrap();
        let dir = Pointing::from_ang(1.0, 2.0).unwrap();
        let bmoc = hp.cone_coverage(dir, 0.2, None);
        assert!(!bmoc.is_empty(), "cone coverage should not be empty");
        assert!(bmoc.n_full() > 0, "should have some fully-covered cells");
    }

    #[test]
    fn cone_coverage_full_sphere() {
        use std::f64::consts::PI;
        let hp = Nested::new(4).unwrap();
        let dir = Pointing::from_ang(1.0, 0.0).unwrap();
        let bmoc = hp.cone_coverage(dir, PI, None);
        assert!(
            (bmoc.sky_fraction_full() - 1.0).abs() < 1e-10,
            "full-sphere cone should cover 100%, got {}",
            bmoc.sky_fraction_full()
        );
    }

    #[test]
    fn cone_coverage_contains_center() {
        let hp = Nested::new(32).unwrap();
        let dir = Pointing::from_ang(1.0, 2.0).unwrap();
        let bmoc = hp.cone_coverage(dir, 0.1, None);
        assert!(
            bmoc.contains_any(dir),
            "BMOC should contain the center of the cone"
        );
    }

    #[test]
    fn cone_coverage_flat_matches_query_disc() {
        // The flat expansion of a BMOC should be a superset of query_disc
        // (since BMOC includes partial boundary cells).
        let hp = Nested::new(8).unwrap();
        let dir = Pointing::from_ang(1.0, 2.0).unwrap();
        let radius = 0.3;
        let bmoc = hp.cone_coverage(dir, radius, None);
        let flat_all = bmoc.to_flat_all();
        let query = hp.query_disc(dir, radius);
        for &pix in &query {
            assert!(
                flat_all.contains(&pix),
                "query_disc pixel {pix} missing from BMOC flat expansion"
            );
        }
    }

    #[test]
    fn moc_from_cone_set_ops() {
        let hp = Nested::new(8).unwrap();
        let dir1 = Pointing::from_ang(1.0, 1.0).unwrap();
        let dir2 = Pointing::from_ang(1.0, 1.3).unwrap();
        let b1 = hp.cone_coverage(dir1, 0.2, None);
        let b2 = hp.cone_coverage(dir2, 0.2, None);
        let m1 = b1.to_moc();
        let m2 = b2.to_moc();

        let union = m1.or(&m2);
        let inter = m1.and(&m2);

        // Union should cover at least as much as either input
        assert!(union.sky_fraction() >= m1.sky_fraction() - 1e-15);
        assert!(union.sky_fraction() >= m2.sky_fraction() - 1e-15);

        // Intersection should cover less than or equal to either input
        assert!(inter.sky_fraction() <= m1.sky_fraction() + 1e-15);
        assert!(inter.sky_fraction() <= m2.sky_fraction() + 1e-15);

        // Overlapping cones: intersection should be non-empty
        assert!(
            !inter.is_empty(),
            "overlapping cones should have non-empty intersection"
        );
    }

    #[test]
    fn nested_vertices_basic() {
        let hp = Nested::new(4).unwrap();
        let verts = hp.vertices(0).unwrap();
        // All 4 vertices should be valid directions
        for v in &verts {
            let (theta, phi) = v.ang();
            assert!((0.0..=std::f64::consts::PI).contains(&theta));
            assert!((0.0..std::f64::consts::TAU).contains(&phi));
        }
    }

    #[test]
    fn cell_radius_positive() {
        let hp = Nested::new(8).unwrap();
        let max_pr = hp.max_pixrad();
        for ipix in 0..hp.npix() {
            let r = hp.cell_radius(ipix).unwrap();
            assert!(r > 0.0, "cell_radius should be positive for pixel {ipix}");
            assert!(
                r <= max_pr + 1e-10,
                "cell_radius ({r}) should be <= max_pixrad ({max_pr}) for pixel {ipix}"
            );
        }
    }

    #[test]
    fn uniq_encode_decode() {
        let u = to_uniq(5, 1000);
        let (d, h) = from_uniq(u);
        assert_eq!(d, 5);
        assert_eq!(h, 1000);
    }

    // ------- Polygon query integration tests -------

    #[test]
    fn query_polygon_basic() {
        let hp = Nested::new(8).unwrap();
        let poly = SphericalPolygon::new(vec![
            Pointing::from_ang(1.3, 0.9).unwrap(),
            Pointing::from_ang(1.3, 1.1).unwrap(),
            Pointing::from_ang(1.5, 1.0).unwrap(),
        ])
        .unwrap();
        let pixels = hp.query_polygon(&poly);
        assert!(
            !pixels.is_empty(),
            "polygon query should return some pixels"
        );
        // All returned pixels should be valid
        for &p in &pixels {
            assert!(p < hp.npix(), "pixel {p} out of range");
        }
    }

    #[test]
    fn query_polygon_contains_interior_pixel() {
        // A pixel whose center is inside the polygon should be in the result
        let hp = Nested::new(16).unwrap();
        let center = Pointing::from_ang(1.4, 1.0).unwrap();
        let poly = SphericalPolygon::new(vec![
            Pointing::from_ang(1.3, 0.9).unwrap(),
            Pointing::from_ang(1.3, 1.1).unwrap(),
            Pointing::from_ang(1.5, 1.0).unwrap(),
        ])
        .unwrap();
        assert!(
            poly.contains(&center),
            "sanity: center should be inside polygon"
        );
        let center_pix = hp.ang2pix(center);
        let pixels = hp.query_polygon(&poly);
        assert!(
            pixels.contains(&center_pix),
            "polygon query should contain the pixel at the interior point"
        );
    }

    #[test]
    fn query_polygon_superset_of_interior() {
        // Every pixel whose center is well inside the polygon should appear
        use std::f64::consts::FRAC_PI_2;
        let hp = Nested::new(8).unwrap();
        let poly = SphericalPolygon::new(vec![
            Pointing::from_ang(FRAC_PI_2 - 0.15, 1.0 - 0.15).unwrap(),
            Pointing::from_ang(FRAC_PI_2 - 0.15, 1.0 + 0.15).unwrap(),
            Pointing::from_ang(FRAC_PI_2 + 0.15, 1.0 + 0.15).unwrap(),
            Pointing::from_ang(FRAC_PI_2 + 0.15, 1.0 - 0.15).unwrap(),
        ])
        .unwrap();
        let result = hp.query_polygon(&poly);
        // Brute-force: any pixel whose center is inside the polygon must appear
        for pix in 0..hp.npix() {
            let dir = hp.pix2ang(pix).unwrap();
            if poly.contains(&dir) {
                assert!(
                    result.contains(&pix),
                    "pixel {pix} center is inside polygon but missing from result"
                );
            }
        }
    }

    #[test]
    fn query_polygon_no_duplicates() {
        let hp = Nested::new(8).unwrap();
        let poly = SphericalPolygon::new(vec![
            Pointing::from_ang(1.3, 0.9).unwrap(),
            Pointing::from_ang(1.3, 1.1).unwrap(),
            Pointing::from_ang(1.5, 1.0).unwrap(),
        ])
        .unwrap();
        let result = hp.query_polygon(&poly);
        let mut sorted = result.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(result.len(), sorted.len(), "result contains duplicates");
    }

    #[test]
    fn query_polygon_ring_same_count() {
        // RING and NESTED polygon queries should return the same number of pixels
        let nest = Nested::new(8).unwrap();
        let ring = Ring::new(8).unwrap();
        let poly = SphericalPolygon::new(vec![
            Pointing::from_ang(1.3, 0.9).unwrap(),
            Pointing::from_ang(1.3, 1.1).unwrap(),
            Pointing::from_ang(1.5, 1.0).unwrap(),
        ])
        .unwrap();
        let n_result = nest.query_polygon(&poly);
        let r_result = ring.query_polygon(&poly);
        assert_eq!(
            n_result.len(),
            r_result.len(),
            "NESTED ({}) and RING ({}) polygon query counts differ",
            n_result.len(),
            r_result.len()
        );
    }

    #[test]
    fn query_polygon_concave_superset() {
        // Concave "L"-shaped polygon: every pixel whose center is inside
        // must appear in the result, and the notch must be excluded.
        let hp = Nested::new(16).unwrap();
        let poly = SphericalPolygon::new(vec![
            Pointing::from_ang(1.3, 0.8).unwrap(),
            Pointing::from_ang(1.3, 1.2).unwrap(),
            Pointing::from_ang(1.5, 1.2).unwrap(),
            Pointing::from_ang(1.5, 1.0).unwrap(),
            Pointing::from_ang(1.7, 1.0).unwrap(),
            Pointing::from_ang(1.7, 0.8).unwrap(),
        ])
        .unwrap();
        let result = hp.query_polygon(&poly);
        assert!(
            !result.is_empty(),
            "concave polygon query should return pixels"
        );

        // Every pixel whose center is inside must appear
        for pix in 0..hp.npix() {
            let dir = hp.pix2ang(pix).unwrap();
            if poly.contains(&dir) {
                assert!(
                    result.contains(&pix),
                    "pixel {pix} center is inside concave polygon but missing from result"
                );
            }
        }
    }

    #[test]
    fn query_polygon_small_polygon_inside_cell() {
        // A polygon much smaller than a single cell should still return at
        // least the pixel containing it. This tests the case where the polygon
        // is entirely contained within one cell -- no cell corners are inside
        // the polygon and no edges cross.
        let hp = Nested::at_depth(10).unwrap();
        // ~10 arcmin box near RA=80°, Dec=+1° (galactic plane)
        let poly = SphericalPolygon::new(vec![
            Pointing::from_lonlat(79.917, 0.917).unwrap(),
            Pointing::from_lonlat(80.083, 0.917).unwrap(),
            Pointing::from_lonlat(80.083, 1.083).unwrap(),
            Pointing::from_lonlat(79.917, 1.083).unwrap(),
        ])
        .unwrap();
        let result = hp.query_polygon(&poly);
        assert!(
            !result.is_empty(),
            "small polygon inside a single cell should return pixels"
        );

        // Every polygon vertex's containing pixel must appear
        for v in poly.vertices() {
            let pix = hp.ang2pix(*v);
            assert!(
                result.contains(&pix),
                "pixel {pix} containing polygon vertex missing from result"
            );
        }
    }

    #[test]
    fn query_polygon_tiny_polygon_at_depth2() {
        // Even at low depth, a small polygon must be found.
        let hp = Nested::at_depth(2).unwrap();
        let poly = SphericalPolygon::new(vec![
            Pointing::from_lonlat(79.917, 0.917).unwrap(),
            Pointing::from_lonlat(80.083, 0.917).unwrap(),
            Pointing::from_lonlat(80.083, 1.083).unwrap(),
            Pointing::from_lonlat(79.917, 1.083).unwrap(),
        ])
        .unwrap();
        let result = hp.query_polygon(&poly);
        assert!(
            !result.is_empty(),
            "small polygon should return pixels even at low depth"
        );
    }
}
