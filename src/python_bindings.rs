//! Optional Python bindings via PyO3.
//!
//! Activated with the `python` feature flag.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::base::HealPixScheme;
use crate::convert;
use crate::coords::Pointing;
use crate::error::HealPixError;
use crate::moc::uniq;
use crate::moc::{Bmoc, Moc};
use crate::polygon::SphericalPolygon;

// ---------------------------------------------------------------------------
// Error conversion
// ---------------------------------------------------------------------------

impl From<HealPixError> for PyErr {
    fn from(e: HealPixError) -> Self {
        PyValueError::new_err(e.to_string())
    }
}

// ---------------------------------------------------------------------------
// Pointing
// ---------------------------------------------------------------------------

/// A direction on the unit sphere.
#[pyclass(name = "Pointing")]
#[derive(Clone)]
struct PyPointing {
    inner: Pointing,
}

#[pymethods]
impl PyPointing {
    /// Create from co-latitude theta [0, pi] and longitude phi [0, 2*pi), in radians.
    #[new]
    fn new(theta: f64, phi: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Pointing::from_ang(theta, phi)?,
        })
    }

    /// Create from longitude/latitude in degrees (e.g. RA/Dec, Galactic l/b).
    #[staticmethod]
    fn from_lonlat(lon_deg: f64, lat_deg: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Pointing::from_lonlat(lon_deg, lat_deg)?,
        })
    }

    /// Create from a Cartesian unit vector (auto-normalized).
    #[staticmethod]
    fn from_vec(x: f64, y: f64, z: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Pointing::from_vec(x, y, z)?,
        })
    }

    /// The north pole (theta=0).
    #[staticmethod]
    fn north_pole() -> Self {
        Self {
            inner: Pointing::NORTH_POLE,
        }
    }

    /// The south pole (theta=pi).
    #[staticmethod]
    fn south_pole() -> Self {
        Self {
            inner: Pointing::SOUTH_POLE,
        }
    }

    /// Returns (theta, phi) in radians.
    fn ang(&self) -> (f64, f64) {
        self.inner.ang()
    }

    /// Returns (lon, lat) in degrees.
    fn lonlat(&self) -> (f64, f64) {
        self.inner.lonlat()
    }

    /// Returns (x, y, z) Cartesian components.
    fn vec3(&self) -> (f64, f64, f64) {
        self.inner.vec()
    }

    /// Angular distance to another Pointing, in radians.
    fn angular_distance(&self, other: &PyPointing) -> f64 {
        self.inner.angular_distance(&other.inner)
    }

    /// Dot product (cosine of angular distance).
    fn dot(&self, other: &PyPointing) -> f64 {
        self.inner.dot(&other.inner)
    }

    fn __repr__(&self) -> String {
        let (theta, phi) = self.inner.ang();
        format!("Pointing(theta={theta:.6}, phi={phi:.6})")
    }
}

// ---------------------------------------------------------------------------
// SphericalPolygon
// ---------------------------------------------------------------------------

/// A spherical polygon with great-circle arc edges.
#[pyclass(name = "SphericalPolygon")]
#[derive(Clone)]
struct PySphericalPolygon {
    inner: SphericalPolygon,
}

#[pymethods]
impl PySphericalPolygon {
    /// Build a polygon from a list of (theta, phi) vertex pairs.
    ///
    /// Vertices are connected by great-circle arcs in order, with an implicit
    /// closing edge from the last vertex back to the first.
    /// Requires at least 3 vertices.
    #[new]
    fn new(vertices: Vec<(f64, f64)>) -> PyResult<Self> {
        let pts: Result<Vec<Pointing>, _> = vertices
            .iter()
            .map(|&(theta, phi)| Pointing::from_ang(theta, phi))
            .collect();
        Ok(Self {
            inner: SphericalPolygon::new(pts?)?,
        })
    }

    /// Build a polygon from a list of (lon_deg, lat_deg) vertex pairs.
    #[staticmethod]
    fn from_lonlat(vertices: Vec<(f64, f64)>) -> PyResult<Self> {
        let pts: Result<Vec<Pointing>, _> = vertices
            .iter()
            .map(|&(lon, lat)| Pointing::from_lonlat(lon, lat))
            .collect();
        Ok(Self {
            inner: SphericalPolygon::new(pts?)?,
        })
    }

    /// Test whether a point is inside the polygon.
    fn contains(&self, theta: f64, phi: f64) -> PyResult<bool> {
        let dir = Pointing::from_ang(theta, phi)?;
        Ok(self.inner.contains(&dir))
    }

    /// Number of edges (= number of vertices).
    #[getter]
    fn n_edges(&self) -> usize {
        self.inner.n_edges()
    }

    /// Bounding cone center as (theta, phi).
    fn cone_center(&self) -> (f64, f64) {
        self.inner.cone_center().ang()
    }

    /// Bounding cone radius in radians.
    fn cone_radius(&self) -> f64 {
        self.inner.cone_radius()
    }

    /// Returns the vertices as a list of (theta, phi) tuples.
    fn vertices(&self) -> Vec<(f64, f64)> {
        self.inner.vertices().iter().map(|p| p.ang()).collect()
    }

    fn __repr__(&self) -> String {
        format!("SphericalPolygon(n_edges={})", self.inner.n_edges())
    }
}

// ---------------------------------------------------------------------------
// HealPixRing
// ---------------------------------------------------------------------------

/// RING-ordered HEALPix grid.
#[pyclass(name = "HealPixRing")]
struct PyRing {
    inner: crate::ring::Ring,
}

#[pymethods]
impl PyRing {
    /// Create a RING-ordered grid with the given nside.
    #[new]
    fn new(nside: u64) -> PyResult<Self> {
        Ok(Self {
            inner: crate::ring::Ring::new(nside)?,
        })
    }

    /// Create a RING-ordered grid from a total pixel count.
    #[staticmethod]
    fn from_npix(npix: u64) -> PyResult<Self> {
        Ok(Self {
            inner: crate::ring::Ring::from_npix(npix)?,
        })
    }

    /// The nside resolution parameter.
    #[getter]
    fn nside(&self) -> u64 {
        self.inner.nside()
    }

    /// Total number of pixels (12 * nside^2).
    #[getter]
    fn npix(&self) -> u64 {
        self.inner.npix()
    }

    /// Pixel angular resolution in radians.
    #[getter]
    fn resolution(&self) -> f64 {
        self.inner.resolution()
    }

    /// Pixel solid angle in steradians.
    #[getter]
    fn pixel_area(&self) -> f64 {
        self.inner.pixel_area()
    }

    /// Maximum angular distance from any pixel center to its farthest corner.
    #[getter]
    fn max_pixrad(&self) -> f64 {
        self.inner.max_pixrad()
    }

    /// Convert (theta, phi) in radians to the containing pixel index.
    fn ang2pix(&self, theta: f64, phi: f64) -> PyResult<u64> {
        let dir = Pointing::from_ang(theta, phi)?;
        Ok(self.inner.ang2pix(dir))
    }

    /// Convert a pixel index to (theta, phi) of its center.
    fn pix2ang(&self, ipix: u64) -> PyResult<(f64, f64)> {
        Ok(self.inner.pix2ang(ipix)?.ang())
    }

    /// The 8 neighbors of a pixel. Missing neighbors (at poles) are None.
    fn neighbors(&self, ipix: u64) -> PyResult<[Option<u64>; 8]> {
        Ok(self.inner.neighbors(ipix)?)
    }

    /// Bilinear interpolation: returns (pix[4], wgt[4]).
    fn interp_weights(&self, theta: f64, phi: f64) -> PyResult<([u64; 4], [f64; 4])> {
        let dir = Pointing::from_ang(theta, phi)?;
        let r = self.inner.interp_weights(dir);
        Ok((r.pix, r.wgt))
    }

    /// All pixels whose centers lie within radius (radians) of (theta, phi).
    fn query_disc(&self, theta: f64, phi: f64, radius: f64) -> PyResult<Vec<u64>> {
        let dir = Pointing::from_ang(theta, phi)?;
        Ok(self.inner.query_disc(dir, radius))
    }

    /// All pixels overlapping the disc of radius (radians) around (theta, phi).
    fn query_disc_inclusive(&self, theta: f64, phi: f64, radius: f64) -> PyResult<Vec<u64>> {
        let dir = Pointing::from_ang(theta, phi)?;
        Ok(self.inner.query_disc_inclusive(dir, radius))
    }

    /// All pixels overlapping a spherical polygon.
    fn query_polygon(&self, polygon: &PySphericalPolygon) -> Vec<u64> {
        self.inner.query_polygon(&polygon.inner)
    }

    fn __repr__(&self) -> String {
        format!("HealPixRing(nside={})", self.inner.nside())
    }
}

// ---------------------------------------------------------------------------
// HealPixNested
// ---------------------------------------------------------------------------

/// NESTED-ordered HEALPix grid (nside must be a power of 2).
#[pyclass(name = "HealPixNested")]
struct PyNested {
    inner: crate::nest::Nested,
}

#[pymethods]
impl PyNested {
    /// Create a NESTED-ordered grid with the given nside (must be power of 2).
    #[new]
    fn new(nside: u64) -> PyResult<Self> {
        Ok(Self {
            inner: crate::nest::Nested::new(nside)?,
        })
    }

    /// Create a NESTED-ordered grid from a total pixel count.
    #[staticmethod]
    fn from_npix(npix: u64) -> PyResult<Self> {
        Ok(Self {
            inner: crate::nest::Nested::from_npix(npix)?,
        })
    }

    /// Create a NESTED-ordered grid from a depth (order) value.
    #[staticmethod]
    fn at_depth(depth: u8) -> PyResult<Self> {
        Ok(Self {
            inner: crate::nest::Nested::at_depth(depth)?,
        })
    }

    /// The nside resolution parameter.
    #[getter]
    fn nside(&self) -> u64 {
        self.inner.nside()
    }

    /// Total number of pixels (12 * nside^2).
    #[getter]
    fn npix(&self) -> u64 {
        self.inner.npix()
    }

    /// The order (hierarchy level) = log2(nside).
    #[getter]
    fn order(&self) -> u8 {
        self.inner.order()
    }

    /// Pixel angular resolution in radians.
    #[getter]
    fn resolution(&self) -> f64 {
        self.inner.resolution()
    }

    /// Pixel solid angle in steradians.
    #[getter]
    fn pixel_area(&self) -> f64 {
        self.inner.pixel_area()
    }

    /// Maximum angular distance from any pixel center to its farthest corner.
    #[getter]
    fn max_pixrad(&self) -> f64 {
        self.inner.max_pixrad()
    }

    /// Convert (theta, phi) in radians to the containing pixel index.
    fn ang2pix(&self, theta: f64, phi: f64) -> PyResult<u64> {
        let dir = Pointing::from_ang(theta, phi)?;
        Ok(self.inner.ang2pix(dir))
    }

    /// Convert a pixel index to (theta, phi) of its center.
    fn pix2ang(&self, ipix: u64) -> PyResult<(f64, f64)> {
        Ok(self.inner.pix2ang(ipix)?.ang())
    }

    /// The 8 neighbors of a pixel. Missing neighbors (at poles) are None.
    fn neighbors(&self, ipix: u64) -> PyResult<[Option<u64>; 8]> {
        Ok(self.inner.neighbors(ipix)?)
    }

    /// Bilinear interpolation: returns (pix[4], wgt[4]).
    fn interp_weights(&self, theta: f64, phi: f64) -> PyResult<([u64; 4], [f64; 4])> {
        let dir = Pointing::from_ang(theta, phi)?;
        let r = self.inner.interp_weights(dir);
        Ok((r.pix, r.wgt))
    }

    /// All pixels whose centers lie within radius (radians) of (theta, phi).
    fn query_disc(&self, theta: f64, phi: f64, radius: f64) -> PyResult<Vec<u64>> {
        let dir = Pointing::from_ang(theta, phi)?;
        Ok(self.inner.query_disc(dir, radius))
    }

    /// All pixels overlapping the disc of radius (radians) around (theta, phi).
    fn query_disc_inclusive(&self, theta: f64, phi: f64, radius: f64) -> PyResult<Vec<u64>> {
        let dir = Pointing::from_ang(theta, phi)?;
        Ok(self.inner.query_disc_inclusive(dir, radius))
    }

    /// All pixels overlapping a spherical polygon.
    fn query_polygon(&self, polygon: &PySphericalPolygon) -> Vec<u64> {
        self.inner.query_polygon(&polygon.inner)
    }

    /// The 4 vertex directions of a pixel as [(theta, phi); 4] (S, E, N, W order).
    fn vertices(&self, ipix: u64) -> PyResult<[(f64, f64); 4]> {
        let verts = self.inner.vertices(ipix)?;
        Ok([
            verts[0].ang(),
            verts[1].ang(),
            verts[2].ang(),
            verts[3].ang(),
        ])
    }

    /// Largest angular distance from a pixel center to any of its 4 vertices.
    fn cell_radius(&self, ipix: u64) -> PyResult<f64> {
        Ok(self.inner.cell_radius(ipix)?)
    }

    /// Cone (disc) query returning a Bmoc with full/partial flags.
    ///
    /// If depth is None, uses the grid's own order.
    fn cone_coverage(
        &self,
        theta: f64,
        phi: f64,
        radius: f64,
        depth: Option<u8>,
    ) -> PyResult<PyBmoc> {
        let dir = Pointing::from_ang(theta, phi)?;
        Ok(PyBmoc {
            inner: self.inner.cone_coverage(dir, radius, depth),
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "HealPixNested(nside={}, order={})",
            self.inner.nside(),
            self.inner.order()
        )
    }
}

// ---------------------------------------------------------------------------
// Moc
// ---------------------------------------------------------------------------

/// Multi-Order Coverage map: a set of HEALPix cells at varying depths.
#[pyclass(name = "Moc")]
#[derive(Clone)]
struct PyMoc {
    inner: Moc,
}

#[pymethods]
impl PyMoc {
    /// Create an empty MOC with the given maximum depth.
    #[new]
    fn new(depth_max: u8) -> Self {
        Self {
            inner: Moc::new(depth_max),
        }
    }

    /// Build from pixel indices all at the same depth.
    #[staticmethod]
    fn from_fixed_depth(depth: u8, pixels: Vec<u64>) -> Self {
        Self {
            inner: Moc::from_fixed_depth(depth, &pixels),
        }
    }

    /// Build from (depth, hash) pairs at mixed depths.
    #[staticmethod]
    fn from_cells(depth_max: u8, cells: Vec<(u8, u64)>) -> Self {
        Self {
            inner: Moc::from_cells(depth_max, &cells),
        }
    }

    /// Maximum depth of this MOC.
    #[getter]
    fn depth_max(&self) -> u8 {
        self.inner.depth_max()
    }

    /// Number of cells (all depths combined).
    #[getter]
    fn n_cells(&self) -> usize {
        self.inner.len()
    }

    /// True if the MOC contains no cells.
    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// List of (depth, hash) pairs.
    fn cells(&self) -> Vec<(u8, u64)> {
        self.inner.iter().collect()
    }

    /// Expand all cells to target_depth, returning sorted pixel indices.
    fn to_flat(&self, target_depth: u8) -> Vec<u64> {
        self.inner.to_flat(target_depth)
    }

    /// True if the given (depth, hash) cell is fully contained.
    fn contains(&self, depth: u8, hash: u64) -> bool {
        self.inner.contains(depth, hash)
    }

    /// True if the given direction (theta, phi) falls inside the MOC.
    fn contains_point(&self, theta: f64, phi: f64) -> PyResult<bool> {
        let dir = Pointing::from_ang(theta, phi)?;
        Ok(self.inner.contains_point(dir))
    }

    /// Fraction of the sphere covered, in [0.0, 1.0].
    fn sky_fraction(&self) -> f64 {
        self.inner.sky_fraction()
    }

    /// Complement of this MOC.
    fn complement(&self) -> Self {
        Self {
            inner: self.inner.not(),
        }
    }

    /// Intersection of two MOCs.
    fn intersection(&self, other: &PyMoc) -> Self {
        Self {
            inner: self.inner.and(&other.inner),
        }
    }

    /// Union of two MOCs.
    fn union(&self, other: &PyMoc) -> Self {
        Self {
            inner: self.inner.or(&other.inner),
        }
    }

    /// Symmetric difference of two MOCs.
    fn symmetric_difference(&self, other: &PyMoc) -> Self {
        Self {
            inner: self.inner.xor(&other.inner),
        }
    }

    /// Degrade to a lower depth, merging cells upward.
    fn degraded(&self, new_depth_max: u8) -> Self {
        Self {
            inner: self.inner.degraded(new_depth_max),
        }
    }

    // Python operators
    fn __and__(&self, other: &PyMoc) -> Self {
        self.intersection(other)
    }
    fn __or__(&self, other: &PyMoc) -> Self {
        self.union(other)
    }
    fn __xor__(&self, other: &PyMoc) -> Self {
        self.symmetric_difference(other)
    }
    fn __invert__(&self) -> Self {
        self.complement()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Moc(depth_max={}, n_cells={})",
            self.inner.depth_max(),
            self.inner.len()
        )
    }
}

// ---------------------------------------------------------------------------
// Bmoc
// ---------------------------------------------------------------------------

/// Boolean Multi-Order Coverage map: cells with full/partial flags.
#[pyclass(name = "Bmoc")]
#[derive(Clone)]
struct PyBmoc {
    inner: Bmoc,
}

#[pymethods]
impl PyBmoc {
    /// Create an empty BMOC with the given maximum depth.
    #[new]
    fn new(depth_max: u8) -> Self {
        Self {
            inner: Bmoc::new(depth_max),
        }
    }

    /// Maximum depth of this BMOC.
    #[getter]
    fn depth_max(&self) -> u8 {
        self.inner.depth_max()
    }

    /// Total number of cells (full + partial).
    #[getter]
    fn n_cells(&self) -> usize {
        self.inner.len()
    }

    /// True if the BMOC contains no cells.
    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Number of fully-covered cells.
    #[getter]
    fn n_full(&self) -> usize {
        self.inner.n_full()
    }

    /// Number of partially-covered cells.
    #[getter]
    fn n_partial(&self) -> usize {
        self.inner.n_partial()
    }

    /// All cells as a list of (depth, hash, is_full) tuples.
    fn cells(&self) -> Vec<(u8, u64, bool)> {
        self.inner
            .iter()
            .map(|c| (c.depth, c.hash, c.is_full))
            .collect()
    }

    /// Only fully-covered cells as (depth, hash) pairs.
    fn full_cells(&self) -> Vec<(u8, u64)> {
        self.inner.full_cells().collect()
    }

    /// Only partially-covered cells as (depth, hash) pairs.
    fn partial_cells(&self) -> Vec<(u8, u64)> {
        self.inner.partial_cells().collect()
    }

    /// Expand fully-covered cells to sorted pixel indices at depth_max.
    fn to_flat_full(&self) -> Vec<u64> {
        self.inner.to_flat_full()
    }

    /// Expand all cells (full + partial) to sorted pixel indices at depth_max.
    fn to_flat_all(&self) -> Vec<u64> {
        self.inner.to_flat_all()
    }

    /// Convert to a plain Moc, discarding full/partial flags.
    fn to_moc(&self) -> PyMoc {
        PyMoc {
            inner: self.inner.to_moc(),
        }
    }

    /// True if the point (theta, phi) is in a fully-covered cell.
    fn contains_full(&self, theta: f64, phi: f64) -> PyResult<bool> {
        let dir = Pointing::from_ang(theta, phi)?;
        Ok(self.inner.contains_full(dir))
    }

    /// True if the point (theta, phi) is in any cell (full or partial).
    fn contains_any(&self, theta: f64, phi: f64) -> PyResult<bool> {
        let dir = Pointing::from_ang(theta, phi)?;
        Ok(self.inner.contains_any(dir))
    }

    /// Sky fraction of fully-covered cells.
    fn sky_fraction_full(&self) -> f64 {
        self.inner.sky_fraction_full()
    }

    /// Sky fraction of all cells (full + partial).
    fn sky_fraction_any(&self) -> f64 {
        self.inner.sky_fraction_any()
    }

    /// Complement.
    fn complement(&self) -> Self {
        Self {
            inner: self.inner.not(),
        }
    }

    /// Intersection (full only if full in both).
    fn intersection(&self, other: &PyBmoc) -> Self {
        Self {
            inner: self.inner.and(&other.inner),
        }
    }

    /// Union (full if full in either).
    fn union(&self, other: &PyBmoc) -> Self {
        Self {
            inner: self.inner.or(&other.inner),
        }
    }

    /// Symmetric difference.
    fn symmetric_difference(&self, other: &PyBmoc) -> Self {
        Self {
            inner: self.inner.xor(&other.inner),
        }
    }

    // Python operators
    fn __and__(&self, other: &PyBmoc) -> Self {
        self.intersection(other)
    }
    fn __or__(&self, other: &PyBmoc) -> Self {
        self.union(other)
    }
    fn __xor__(&self, other: &PyBmoc) -> Self {
        self.symmetric_difference(other)
    }
    fn __invert__(&self) -> Self {
        self.complement()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Bmoc(depth_max={}, n_full={}, n_partial={})",
            self.inner.depth_max(),
            self.inner.n_full(),
            self.inner.n_partial()
        )
    }
}

// ---------------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------------

/// Convert a RING pixel index to NESTED ordering.
#[pyfunction]
fn ring2nest(nside: u64, ipix: u64) -> PyResult<u64> {
    Ok(convert::ring2nest(nside, ipix)?)
}

/// Convert a NESTED pixel index to RING ordering.
#[pyfunction]
fn nest2ring(nside: u64, ipix: u64) -> PyResult<u64> {
    Ok(convert::nest2ring(nside, ipix)?)
}

/// Encode (depth, hash) as an IVOA uniq index.
#[pyfunction]
fn to_uniq(depth: u8, hash: u64) -> u64 {
    uniq::to_uniq(depth, hash)
}

/// Decode an IVOA uniq index to (depth, hash).
#[pyfunction]
fn from_uniq(uniq_val: u64) -> (u8, u64) {
    uniq::from_uniq(uniq_val)
}

/// Number of HEALPix cells at a given depth: 12 * 4^depth.
#[pyfunction]
fn n_hash(depth: u8) -> u64 {
    uniq::n_hash(depth)
}

/// Convert depth (order) to nside: 2^depth.
#[pyfunction]
fn depth_to_nside(depth: u8) -> u64 {
    uniq::depth_to_nside(depth)
}

/// Angular distance between two directions (theta, phi), in radians.
#[pyfunction]
fn angular_distance(theta1: f64, phi1: f64, theta2: f64, phi2: f64) -> PyResult<f64> {
    let a = Pointing::from_ang(theta1, phi1)?;
    let b = Pointing::from_ang(theta2, phi2)?;
    Ok(a.angular_distance(&b))
}

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------

/// Python module for healpixrs.
#[pymodule]
fn healpixrs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPointing>()?;
    m.add_class::<PySphericalPolygon>()?;
    m.add_class::<PyRing>()?;
    m.add_class::<PyNested>()?;
    m.add_class::<PyMoc>()?;
    m.add_class::<PyBmoc>()?;
    m.add_function(wrap_pyfunction!(ring2nest, m)?)?;
    m.add_function(wrap_pyfunction!(nest2ring, m)?)?;
    m.add_function(wrap_pyfunction!(to_uniq, m)?)?;
    m.add_function(wrap_pyfunction!(from_uniq, m)?)?;
    m.add_function(wrap_pyfunction!(n_hash, m)?)?;
    m.add_function(wrap_pyfunction!(depth_to_nside, m)?)?;
    m.add_function(wrap_pyfunction!(angular_distance, m)?)?;
    m.add("MAX_NSIDE", crate::base::MAX_NSIDE)?;
    m.add("UNSEEN", crate::base::UNSEEN)?;
    m.add("DEPTH_MAX", uniq::DEPTH_MAX)?;
    Ok(())
}
