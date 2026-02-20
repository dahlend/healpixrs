use std::fmt;

/// Errors returned by healpixrs operations.
#[derive(Debug, Clone, PartialEq)]
pub enum HealPixError {
    /// nside must be in [1, MAX_NSIDE].
    InvalidNside(u64),
    /// Pixel index out of range for the given npix.
    InvalidPixel { ipix: u64, npix: u64 },
    /// npix does not correspond to any valid nside (must be 12 * nside^2).
    InvalidNpix(u64),
    /// NESTED scheme requires nside to be a power of 2.
    NsideNotPowerOf2(u64),
    /// Theta outside [0, pi] or NaN/Inf in angular arguments.
    InvalidPointing { theta: f64 },
    /// Zero-length or non-finite vector passed to `from_vec`.
    InvalidVector,
    /// Polygon requires at least 3 vertices.
    TooFewVertices,
    /// Two consecutive polygon vertices are identical or antipodal.
    DegenerateEdge(usize),
}

impl fmt::Display for HealPixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidNside(n) => write!(f, "invalid nside: {n}"),
            Self::InvalidPixel { ipix, npix } => {
                write!(f, "pixel {ipix} out of range [0, {npix})")
            }
            Self::InvalidNpix(n) => write!(f, "invalid npix: {n} (must be 12*nside^2)"),
            Self::NsideNotPowerOf2(n) => {
                write!(f, "nside {n} is not a power of 2 (required for NESTED)")
            }
            Self::InvalidPointing { theta } => {
                write!(f, "invalid pointing: theta={theta} (must be in [0, pi])")
            }
            Self::InvalidVector => {
                write!(f, "invalid vector: zero-length or non-finite")
            }
            Self::TooFewVertices => {
                write!(f, "polygon requires at least 3 vertices")
            }
            Self::DegenerateEdge(i) => {
                write!(f, "degenerate edge at index {i} (identical or antipodal vertices)")
            }
        }
    }
}

impl std::error::Error for HealPixError {}
