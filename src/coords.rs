/// A direction on the unit sphere. Stored as Cartesian (x, y, z) internally.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pointing {
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) z: f64,
}

impl Pointing {
    /// The north pole: theta = 0, (x, y, z) = (0, 0, 1).
    pub const NORTH_POLE: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    /// The south pole: theta = pi, (x, y, z) = (0, 0, -1).
    pub const SOUTH_POLE: Self = Self {
        x: 0.0,
        y: 0.0,
        z: -1.0,
    };
}

impl std::fmt::Display for Pointing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (theta, phi) = self.ang();
        write!(f, "(theta={theta:.6}, phi={phi:.6})")
    }
}

impl Pointing {
    /// From co-latitude theta in [0, pi] and longitude phi in [0, 2*pi), in radians.
    ///
    /// Returns an error if theta is outside [0, pi] or is NaN/Inf.
    pub fn from_ang(theta: f64, phi: f64) -> Result<Self, crate::error::HealPixError> {
        use std::f64::consts::PI;
        if !theta.is_finite() || !(0.0..=PI).contains(&theta) {
            return Err(crate::error::HealPixError::InvalidPointing { theta });
        }
        let sin_theta = theta.sin();
        Ok(Self {
            x: sin_theta * phi.cos(),
            y: sin_theta * phi.sin(),
            z: theta.cos(),
        })
    }

    /// Unchecked constructor from (theta, phi) -- used internally when the
    /// values are known to be valid (e.g. from `pix2ang`).
    pub(crate) fn from_ang_unchecked(theta: f64, phi: f64) -> Self {
        let sin_theta = theta.sin();
        Self {
            x: sin_theta * phi.cos(),
            y: sin_theta * phi.sin(),
            z: theta.cos(),
        }
    }

    /// From longitude/latitude in degrees (e.g. RA/Dec, Galactic l/b).
    ///
    /// Returns an error if latitude is outside [-90, 90] degrees or is NaN/Inf.
    pub fn from_lonlat(lon_deg: f64, lat_deg: f64) -> Result<Self, crate::error::HealPixError> {
        if !lat_deg.is_finite() || !(-90.0..=90.0).contains(&lat_deg) {
            let theta = if lat_deg.is_finite() {
                (90.0 - lat_deg).to_radians()
            } else {
                f64::NAN
            };
            return Err(crate::error::HealPixError::InvalidPointing { theta });
        }
        let lon = lon_deg.to_radians();
        let lat = lat_deg.to_radians();
        let cos_lat = lat.cos();
        Ok(Self {
            x: cos_lat * lon.cos(),
            y: cos_lat * lon.sin(),
            z: lat.sin(),
        })
    }

    /// From a Cartesian vector. Normalises to unit length.
    ///
    /// Returns an error if the vector has zero length or contains NaN/Inf.
    pub fn from_vec(x: f64, y: f64, z: f64) -> Result<Self, crate::error::HealPixError> {
        let r = (x * x + y * y + z * z).sqrt();
        if !r.is_finite() || r == 0.0 {
            return Err(crate::error::HealPixError::InvalidVector);
        }
        Ok(Self {
            x: x / r,
            y: y / r,
            z: z / r,
        })
    }

    /// Returns (theta, phi) in radians. theta in [0, pi], phi in [0, 2*pi).
    pub fn ang(&self) -> (f64, f64) {
        use std::f64::consts::TAU;
        let theta = self.z.clamp(-1.0, 1.0).acos();
        let phi = self.y.atan2(self.x).rem_euclid(TAU);
        (theta, phi)
    }

    /// Returns (lon, lat) in degrees.
    pub fn lonlat(&self) -> (f64, f64) {
        let (theta, phi) = self.ang();
        let lon = phi.to_degrees();
        let lat = 90.0 - theta.to_degrees();
        (lon, lat)
    }

    /// Returns (x, y, z) Cartesian components.
    pub fn vec(&self) -> (f64, f64, f64) {
        (self.x, self.y, self.z)
    }

    /// Angular distance to another direction, in radians.
    ///
    /// ```
    /// use healpixrs::Pointing;
    /// let a = Pointing::from_ang(0.0, 0.0).unwrap();
    /// let b = Pointing::from_ang(1.0, 0.0).unwrap();
    /// assert!((a.angular_distance(&b) - 1.0).abs() < 1e-12);
    /// ```
    #[inline]
    pub fn angular_distance(&self, other: &Pointing) -> f64 {
        self.dot(other).clamp(-1.0, 1.0).acos()
    }

    /// Dot product with another direction (cosine of the angular distance).
    #[inline]
    pub fn dot(&self, other: &Pointing) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Cross product with another direction. The result is **not**
    /// normalised -- its magnitude equals `sin(angular_distance)`.
    ///
    /// Returns `Err` if the two directions are (anti-)parallel
    /// (cross product has zero length).
    pub fn cross(&self, other: &Pointing) -> Result<Pointing, crate::error::HealPixError> {
        let x = self.y * other.z - self.z * other.y;
        let y = self.z * other.x - self.x * other.z;
        let z = self.x * other.y - self.y * other.x;
        Pointing::from_vec(x, y, z)
    }
}

impl TryFrom<(f64, f64, f64)> for Pointing {
    type Error = crate::error::HealPixError;
    /// Construct from a Cartesian `(x, y, z)` vector (normalised to unit length).
    fn try_from((x, y, z): (f64, f64, f64)) -> Result<Self, Self::Error> {
        Self::from_vec(x, y, z)
    }
}

impl From<Pointing> for (f64, f64, f64) {
    /// Extract the unit-vector components `(x, y, z)`.
    fn from(p: Pointing) -> Self {
        p.vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, PI};

    const EPS: f64 = 1e-12;

    #[test]
    fn ang_round_trip() {
        for &(theta, phi) in &[
            (0.0, 0.0),
            (PI, 0.0),
            (FRAC_PI_2, 1.0),
            (1.0, 5.0),
            (0.1, 0.0),
        ] {
            let p = Pointing::from_ang(theta, phi).unwrap();
            let (t2, p2) = p.ang();
            assert!((t2 - theta).abs() < EPS, "theta: {theta} -> {t2}");
            assert!((p2 - phi).abs() < EPS, "phi: {phi} -> {p2}");
        }
    }

    #[test]
    fn lonlat_round_trip() {
        for &(lon, lat) in &[(0.0, 0.0), (180.0, 45.0), (270.0, -90.0), (90.0, 90.0)] {
            let p = Pointing::from_lonlat(lon, lat).unwrap();
            let (lon2, lat2) = p.lonlat();
            assert!(
                (lon2 - lon).abs() < EPS || (lon2 - lon).abs() - 360.0 < EPS,
                "lon: {lon} -> {lon2}"
            );
            assert!((lat2 - lat).abs() < EPS, "lat: {lat} -> {lat2}");
        }
    }

    #[test]
    fn vec_normalises() {
        let p = Pointing::from_vec(3.0, 4.0, 0.0).unwrap();
        let (x, y, z) = p.vec();
        let r = (x * x + y * y + z * z).sqrt();
        assert!((r - 1.0).abs() < EPS);
    }

    #[test]
    fn vec_zero_length_is_err() {
        assert!(Pointing::from_vec(0.0, 0.0, 0.0).is_err());
    }

    #[test]
    fn vec_nan_is_err() {
        assert!(Pointing::from_vec(f64::NAN, 1.0, 0.0).is_err());
    }

    #[test]
    fn north_pole() {
        let p = Pointing::from_ang(0.0, 0.0).unwrap();
        let (_, _, z) = p.vec();
        assert!((z - 1.0).abs() < EPS);
    }

    #[test]
    fn south_pole() {
        let p = Pointing::from_ang(PI, 0.0).unwrap();
        let (_, _, z) = p.vec();
        assert!((z + 1.0).abs() < EPS);
    }

    #[test]
    fn angular_distance_zero() {
        let p = Pointing::from_ang(1.0, 2.0).unwrap();
        assert!(p.angular_distance(&p) < EPS);
    }

    #[test]
    fn angular_distance_poles() {
        assert!((Pointing::NORTH_POLE.angular_distance(&Pointing::SOUTH_POLE) - PI).abs() < EPS);
    }

    #[test]
    fn dot_orthogonal() {
        let a = Pointing::from_ang(FRAC_PI_2, 0.0).unwrap();
        let b = Pointing::from_ang(FRAC_PI_2, FRAC_PI_2).unwrap();
        assert!(a.dot(&b).abs() < EPS);
    }

    #[test]
    fn cross_orthogonal() {
        let a = Pointing::from_ang(FRAC_PI_2, 0.0).unwrap(); // (1,0,0)
        let b = Pointing::from_ang(FRAC_PI_2, FRAC_PI_2).unwrap(); // (0,1,0)
        let c = a.cross(&b).unwrap();
        let (_, _, z) = c.vec();
        assert!((z - 1.0).abs() < EPS, "cross of x,y should be z-hat");
    }

    #[test]
    fn pole_constants() {
        let (_, _, zn) = Pointing::NORTH_POLE.vec();
        let (_, _, zs) = Pointing::SOUTH_POLE.vec();
        assert!((zn - 1.0).abs() < EPS);
        assert!((zs + 1.0).abs() < EPS);
    }
}
