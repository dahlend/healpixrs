# healpixrs

A Rust implementation of the HEALPix spherical pixelization scheme, with optional Python bindings.

HEALPix (Hierarchical Equal Area isoLatitude Pixelization) is a pixelization of the sphere widely used in CMB analysis, large-scale structure surveys, and other all-sky data sets. Every pixel covers the same solid angle, and pixel centers lie on isolatitude rings, which makes harmonic transforms efficient.

The core Rust library has no runtime dependencies. 


## Installation

### Python

```
pip install healpixrs
```

Or build from source (requires a Rust toolchain and maturin):

```
pip install .
```

### Rust

```toml
[dependencies]
healpixrs = "0.1"
```

## Python usage

Angles are in radians throughout. The colatitude theta is measured from the north pole (0 at north pole, pi at south pole). The longitude phi runs from 0 to 2*pi.

### Creating a grid

```python
import healpixrs

# RING ordering -- standard for spherical harmonic transforms
ring = healpixrs.HealPixRing(nside=512)

# NESTED ordering -- nside must be a power of 2
nest = healpixrs.HealPixNested(nside=512)

# Construct from total pixel count or depth
ring = healpixrs.HealPixRing.from_npix(3145728)
nest = healpixrs.HealPixNested.at_depth(9)  # depth=9 -> nside=512
```

### Grid properties

```python
ring.nside        # resolution parameter
ring.npix         # total number of pixels: 12 * nside**2
ring.resolution   # approximate pixel side length in radians
ring.pixel_area   # pixel solid angle in steradians
ring.max_pixrad   # maximum angular distance from center to corner (radians)

nest.order        # hierarchy level = log2(nside); NESTED only
```

### Pixel lookup

```python
import math

# (theta, phi) -> pixel index
ipix = ring.ang2pix(theta=math.pi / 3, phi=1.2)

# pixel index -> (theta, phi) of pixel center
theta, phi = ring.pix2ang(ipix)
```

### Directions

The `Pointing` class represents a direction on the unit sphere.

```python
# From colatitude/longitude in radians
p = healpixrs.Pointing(theta=1.0, phi=2.0)

# From longitude/latitude in degrees (e.g. RA/Dec)
p = healpixrs.Pointing.from_lonlat(lon_deg=180.0, lat_deg=45.0)

# From a Cartesian vector (auto-normalized)
p = healpixrs.Pointing.from_vec(x=1.0, y=0.0, z=1.0)

# Accessors
theta, phi = p.ang()
lon, lat = p.lonlat()
x, y, z = p.vec3()

# Angular distance between two directions
dist = p.angular_distance(other)
```

### Neighbors

Returns the 8 neighbors in the standard HEALPix compass order. Pixels at the poles may have fewer than 8 neighbors; missing entries are None.

```python
neighbors = ring.neighbors(ipix)  # tuple of 8 elements, each int or None
```

### Disc queries

```python
# Pixels whose centers fall within radius of (theta, phi)
pixels = ring.query_disc(theta, phi, radius)

# Pixels that overlap the disc -- no pixel that intersects the disc is omitted
pixels = ring.query_disc_inclusive(theta, phi, radius)
```

### Polygon queries

```python
# Define a polygon by its vertices (connected by great-circle arcs)
poly = healpixrs.SphericalPolygon([(1.3, 0.9), (1.3, 1.1), (1.5, 1.0)])

# Or from lon/lat in degrees
poly = healpixrs.SphericalPolygon.from_lonlat([(10.0, 20.0), (12.0, 20.0), (11.0, 22.0)])

# Point-in-polygon test
poly.contains(theta=1.4, phi=1.0)

# All pixels overlapping the polygon
pixels = nest.query_polygon(poly)
pixels = ring.query_polygon(poly)
```

### Pixel geometry (NESTED only)

```python
# 4 vertex directions of a pixel as [(theta, phi); 4], in S/E/N/W order
verts = nest.vertices(ipix)

# Largest angular distance from pixel center to any vertex
radius = nest.cell_radius(ipix)
```

### Cone coverage (NESTED only)

Returns a BMOC (Boolean Multi-Order Coverage map) with full/partial cell flags.

```python
bmoc = nest.cone_coverage(theta, phi, radius, depth=None)
bmoc.n_full       # number of fully-covered cells
bmoc.n_partial    # number of partially-covered cells
bmoc.sky_fraction_full()
bmoc.contains_full(theta, phi)
bmoc.contains_any(theta, phi)
```

### Multi-Order Coverage maps (MOC)

A MOC represents a region on the sphere as a set of HEALPix cells at varying depths.

```python
# Build from pixel indices at a single depth
moc = healpixrs.Moc.from_fixed_depth(depth=8, pixels=[100, 101, 102])

# Build from mixed-depth cells
moc = healpixrs.Moc.from_cells(depth_max=10, cells=[(5, 42), (8, 1000)])

# Properties
moc.depth_max
moc.n_cells
moc.is_empty
moc.sky_fraction()
moc.contains(depth=5, hash=42)
moc.contains_point(theta, phi)

# Set operations
union = moc1 | moc2
inter = moc1 & moc2
diff  = moc1 ^ moc2
comp  = ~moc1

# Also available as methods
union = moc1.union(moc2)
inter = moc1.intersection(moc2)

# Degrade to a coarser resolution
coarse = moc.degraded(new_depth_max=4)

# Expand to flat pixel list at a target depth
pixels = moc.to_flat(target_depth=10)

# Convert from BMOC
moc = bmoc.to_moc()
```

### BMOC set operations

```python
union = bmoc1 | bmoc2   # full if full in either
inter = bmoc1 & bmoc2   # full only if full in both
diff  = bmoc1 ^ bmoc2
comp  = ~bmoc1
```

### UNIQ encoding

IVOA multi-order cell indexing.

```python
u = healpixrs.to_uniq(depth=5, hash=42)
depth, hash = healpixrs.from_uniq(u)
n = healpixrs.n_hash(depth=10)          # 12 * 4**10
nside = healpixrs.depth_to_nside(10)    # 1024
```

### Ordering conversion

```python
nest_idx = healpixrs.ring2nest(nside, ring_idx)
ring_idx = healpixrs.nest2ring(nside, nest_idx)
```

### Constants

```python
healpixrs.MAX_NSIDE   # maximum supported nside
healpixrs.UNSEEN      # sentinel value for missing data (-1.6375e30)
healpixrs.DEPTH_MAX   # maximum supported depth (29)
```

### Utility functions

```python
# Angular distance between two directions (radians)
dist = healpixrs.angular_distance(theta1, phi1, theta2, phi2)
```

## Rust usage

The Rust API mirrors the Python API. The two ordering schemes are provided by the `Ring` and `Nested` structs, both implementing the `HealPixScheme` trait.

```rust
use healpixrs::{Ring, Nested, HealPixScheme, Pointing, SphericalPolygon};

let grid = Ring::new(512)?;
let dir = Pointing::from_ang(std::f64::consts::PI / 3.0, 1.2)?;
let ipix = grid.ang2pix(dir);
let center = grid.pix2ang(ipix)?;
let pixels = grid.query_disc(dir, 0.01);
```

### MOC and BMOC

```rust
use healpixrs::{Moc, Bmoc, Nested, Pointing, HealPixScheme};

// Build a MOC from pixel indices
let moc = Moc::from_fixed_depth(8, &[100, 101, 102, 103]);
assert!(moc.contains(8, 100));

// Set operations
let union = &moc | &other_moc;
let inter = &moc & &other_moc;

// Cone query returning a BMOC
let hp = Nested::new(512)?;
let dir = Pointing::from_ang(1.0, 2.0)?;
let bmoc = hp.cone_coverage(dir, 0.1, None);
let flat_pixels = bmoc.to_flat_full();
```

### Multi-Order Maps (MOM)

The Rust API also exposes Multi-Order Maps for associating values with
adaptive-resolution cells. MOMs support custom merge criteria for
controlling when sibling cells should be aggregated.

```rust
use healpixrs::mom::{Mom, Count, Chi2Merge};

let pairs: Vec<(u64, Count)> = vec![(0, Count(5)), (1, Count(3)), (2, Count(4)), (3, Count(6))];
let mom = Mom::from_fixed_depth(2, &pairs, &Chi2Merge::P005);
```

## Relation to healpy

[healpy](https://healpy.readthedocs.io) is the standard Python HEALPix library and wraps the C++ HEALPix library. healpixrs is a separate, independent implementation in pure Rust. The two are not drop-in replacements for each other; healpy provides a much broader feature set including spherical harmonic transforms and visualization. healpixrs focuses on pixel arithmetic with no compiled C/C++ dependency chain.

## License

Licensed under either of

- Apache License, Version 2.0 (LICENSE-APACHE)
- MIT License (LICENSE-MIT)

at your option.
