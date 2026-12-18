//! Sums of Fourier modes, `sum_n cos(k_n . x + phi_n)`, at any points.
//!
//! Scaled by `sqrt(2 / N)` this is the von Karman random field of
//! `nzcvm/layers/von_karman.py`, which draws the modes and explains why a sum of
//! modes keeps the field continuous across chunks.
//!
//! The kernel sums the cosines and leaves the `sqrt(2 / N)` to the caller, which
//! may have drawn more modes than it passes: dropping the short wavelengths
//! low-passes the field without rescaling the modes it keeps.
//!
//! [`weighted_fourier_sums`] gives each mode `J` amplitudes and returns `J` sums,
//! `sum_n a_nj cos(k_n . x + phi_n)`, from one cosine per point and mode. The layer
//! blends them into a field whose spectrum changes with depth.
//!
//! This is a kernel because the work is `points * modes` cosines, a billion or more
//! for one chunk. NumPy would build a `points * modes` temporary, or loop over modes
//! in Python. The phase is in `f64`: a wavenumber of `2 pi / 100 m` at an NZTM
//! easting of `2e6 m` gives a phase of about `1e5` radians, where `f32` keeps only
//! hundredths of a radian.
//!
//! The cosine is [`cos`], not `f64::cos`: libm's reduction of a phase near `1e5`
//! branches and doesn't vectorise. It took 18 ns a term, against 2.5 ns for [`cos`]
//! (`benches/model_bench.rs`), which reduces with a split `2 pi` and a rounding that
//! needs no instruction beyond SSE2, so the inner loop over a block of points
//! vectorises. ndarray's own `.cos()` maps `f64::cos`, and is as slow.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, azip, s};

/// Points evaluated together. Their coordinates and sums, `4 * 8` bytes each, stay in L1
/// while every mode passes over them. Without blocks a large chunk's sums stream from
/// memory once a mode, which took about 2.5 times as long with eight threads.
const BLOCK: usize = 512;

/// `2 pi` as the nearest `f64`, and the remainder `2 pi - TAU_HI`.
const TAU_HI: f64 = std::f64::consts::TAU;
const TAU_LO: f64 = 2.449_293_598_294_706_4e-16;

/// The largest phase magnitude [`cos`] reduces correctly, in radians.
pub const MAX_PHASE: f64 = (1u64 << 50) as f64;

/// `1.5 * 2^52`: adding and subtracting it rounds an `f64` below `2^51` in
/// magnitude to the nearest integer, in plain arithmetic that vectorises.
const ROUNDER: f64 = 6_755_399_441_055_744.0;

/// `(-1)^m / (2m)!` for `m = 0..=10`, the Taylor series of `cos` to `r^20`.
const COS_TAYLOR: [f64; 11] = [
    1.0,
    -1.0 / 2.0,
    1.0 / 24.0,
    -1.0 / 720.0,
    1.0 / 40_320.0,
    -1.0 / 3_628_800.0,
    1.0 / 479_001_600.0,
    -1.0 / 87_178_291_200.0,
    1.0 / 20_922_789_888_000.0,
    -1.0 / 6_402_373_705_728_000.0,
    1.0 / 2_432_902_008_176_640_000.0,
];

/// `cos(theta)` to within about `|theta| * 1e-16 + 1e-10`, for
/// `|theta| <` [`MAX_PHASE`].
///
/// Subtracting the nearest multiple of `2 pi`, in two parts, leaves `r` in
/// `[-pi, pi]`, off by the rounding of `turns * TAU_HI`: half an ulp of `theta`.
/// Multiplying by `1 / (2 pi)` rather than dividing measured 9 % faster; its
/// rounding can pick the neighbouring multiple at a half turn, which leaves `r`
/// a hair outside `[-pi, pi]`, where the series is as accurate.
/// The Taylor series to `r^20` then errs by at most the next term,
/// `pi^22 / 22! < 1e-10`. A phase in a velocity model, `2 pi / 50 m` at an easting
/// of `2e6 m`, is about `2.5e5` radians and errs by under `1e-10`.
#[inline(always)]
pub fn cos(theta: f64) -> f64 {
    let turns = (theta * (1.0 / TAU_HI) + ROUNDER) - ROUNDER;
    let r = (theta - turns * TAU_HI) - turns * TAU_LO;
    let r2 = r * r;
    COS_TAYLOR
        .iter()
        .rev()
        .fold(0.0, |sum, &coefficient| sum * r2 + coefficient)
}

/// One Fourier mode of a random field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mode {
    /// Wavenumber in radians per metre, along `x`, `y` and `z`.
    pub wavenumber: [f64; 3],
    /// Phase in radians.
    pub phase: f64,
}

impl Mode {
    /// `cos(k . x + phi)` at one point.
    #[inline(always)]
    fn cosine(self, x: f64, y: f64, z: f64) -> f64 {
        let [kx, ky, kz] = self.wavenumber;
        cos(kx * x + ky * y + kz * z + self.phase)
    }
}

/// A phase too large for [`cos`] to reduce: some `|k . x + phi|` may reach
/// [`MAX_PHASE`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhaseOutOfRange {
    /// A bound on the largest phase, in radians.
    pub bound: f64,
}

impl std::fmt::Display for PhaseOutOfRange {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "phases may reach {:e} radians, beyond the {MAX_PHASE:e} the cosine reduces",
            self.bound
        )
    }
}

impl std::error::Error for PhaseOutOfRange {}

/// Raise [`PhaseOutOfRange`] if `sum_axis |k| * max |x| + |phi|`, a bound on every
/// phase at the points, reaches [`MAX_PHASE`].
fn check_phases(
    modes: &[Mode],
    x: ArrayView1<f32>,
    y: ArrayView1<f32>,
    z: ArrayView1<f32>,
) -> Result<(), PhaseOutOfRange> {
    let extent = [x, y, z].map(|c| c.fold(0.0f64, |m, &v| m.max(f64::from(v).abs())));
    let bound = modes.iter().fold(0.0f64, |m, mode| {
        let reach: f64 = (0..3).map(|i| mode.wavenumber[i].abs() * extent[i]).sum();
        m.max(reach + mode.phase.abs())
    });
    if bound >= MAX_PHASE {
        return Err(PhaseOutOfRange { bound });
    }
    Ok(())
}

/// The points in blocks of [`BLOCK`], the last one shorter, as `f64`.
///
/// Each block is converted once, and not again for every mode.
///
/// These are iterators and not [`azip!`] producers: ndarray's `axis_chunks_iter`
/// isn't one, and `exact_chunks`, which is, drops the last block.
///
/// # Panics
///
/// If `y` or `z` differ in length from `x`.
fn blocks<'a>(
    x: &'a ArrayView1<f32>,
    y: &'a ArrayView1<f32>,
    z: &'a ArrayView1<f32>,
) -> impl Iterator<Item = [Array1<f64>; 3]> + 'a {
    assert!(
        y.len() == x.len() && z.len() == x.len(),
        "x, y and z must have the same length"
    );
    x.axis_chunks_iter(Axis(0), BLOCK)
        .zip(y.axis_chunks_iter(Axis(0), BLOCK))
        .zip(z.axis_chunks_iter(Axis(0), BLOCK))
        .map(|((x, y), z)| [x, y, z].map(|c| c.mapv(f64::from)))
}

/// `sum_n cos(k_n . x_i + phi_n)` at each point `x_i = (x[i], y[i], z[i])`. With no
/// modes it's zero.
///
/// Each value depends on its point and the modes alone, in the same order of
/// operations whatever other points share the call, so any split of the points
/// gives bitwise the same values.
///
/// # Errors
///
/// [`PhaseOutOfRange`] if `sum_axis |k| * max |x| + |phi|`, a bound on every
/// phase, reaches [`MAX_PHASE`].
///
/// # Panics
///
/// If `y` or `z` differ in length from `x`.
pub fn fourier_sums(
    modes: &[Mode],
    x: ArrayView1<f32>,
    y: ArrayView1<f32>,
    z: ArrayView1<f32>,
) -> Result<Array1<f32>, PhaseOutOfRange> {
    check_phases(modes, x, y, z)?;
    let mut sums = Array1::<f64>::zeros(x.len());
    for ([x, y, z], mut sums) in blocks(&x, &y, &z).zip(sums.axis_chunks_iter_mut(Axis(0), BLOCK)) {
        for &mode in modes {
            azip!((sum in &mut sums, &x in &x, &y in &y, &z in &z) *sum += mode.cosine(x, y, z));
        }
    }
    Ok(sums.mapv(|sum| sum as f32))
}

/// `sum_n a_nj cos(k_n . x_i + phi_n)` at each point `x_i` for each column `j` of
/// `amplitudes`, as a `(points, J)` array.
///
/// The cosine is computed once per point and mode, into a block, and then added
/// to each of the `J` sums with its amplitude. With one column of ones it's
/// bitwise [`fourier_sums`], at the cost of the extra pass. Each value depends on
/// its point and the modes alone, so any split of the points gives bitwise the
/// same values.
///
/// # Errors
///
/// [`PhaseOutOfRange`] as for [`fourier_sums`].
///
/// # Panics
///
/// If `y` or `z` differ in length from `x`, or `amplitudes` has a row count other
/// than the number of modes.
pub fn weighted_fourier_sums(
    modes: &[Mode],
    amplitudes: ArrayView2<f64>,
    x: ArrayView1<f32>,
    y: ArrayView1<f32>,
    z: ArrayView1<f32>,
) -> Result<Array2<f32>, PhaseOutOfRange> {
    assert_eq!(
        amplitudes.nrows(),
        modes.len(),
        "amplitudes must have one row per mode"
    );
    check_phases(modes, x, y, z)?;
    let mut cosines = Array1::zeros(BLOCK);
    // One row per column of amplitudes, so each sum is contiguous.
    let mut sums = Array2::<f64>::zeros((amplitudes.ncols(), x.len()));
    for ([x, y, z], mut sums) in blocks(&x, &y, &z).zip(sums.axis_chunks_iter_mut(Axis(1), BLOCK)) {
        let mut cosines = cosines.slice_mut(s![..x.len()]);
        for (&mode, row) in modes.iter().zip(amplitudes.rows()) {
            azip!((c in &mut cosines, &x in &x, &y in &y, &z in &z) *c = mode.cosine(x, y, z));
            azip!((mut sum in sums.rows_mut(), &a in &row) sum.scaled_add(a, &cosines));
        }
    }
    Ok(sums.t().mapv(|sum| sum as f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::{Array1, Array2, array};
    use proptest::prelude::*;

    /// A mode with wavenumbers up to `k` along each axis.
    fn mode(k: f64) -> impl Strategy<Value = Mode> {
        (proptest::array::uniform3(-k..k), 0.0..std::f64::consts::TAU)
            .prop_map(|(wavenumber, phase)| Mode { wavenumber, phase })
    }

    /// Points along each axis, as the kernels take them.
    fn axes(points: &[[f32; 3]]) -> [Array1<f32>; 3] {
        [0, 1, 2].map(|i| points.iter().map(|p| p[i]).collect())
    }

    /// `J` amplitudes for each of `modes` modes, in `[0, 2)`.
    fn amplitudes(modes: usize, j: usize) -> impl Strategy<Value = Array2<f64>> {
        proptest::collection::vec(0.0..2.0f64, modes * j)
            .prop_map(move |a| Array2::from_shape_vec((modes, j), a).unwrap())
    }

    fn weighted(modes: &[Mode], amplitudes: &Array2<f64>, points: &[[f32; 3]]) -> Array2<f32> {
        let [x, y, z] = axes(points);
        weighted_fourier_sums(modes, amplitudes.view(), x.view(), y.view(), z.view()).unwrap()
    }

    fn sum_at(modes: &[Mode], point: [f32; 3]) -> f32 {
        let [x, y, z] = point.map(|c| array![c]);
        fourier_sums(modes, x.view(), y.view(), z.view()).unwrap()[0]
    }

    #[test]
    fn test_huge_phase_is_an_error() {
        let mode = Mode {
            wavenumber: [1e9, 0.0, 0.0],
            phase: 0.0,
        };
        let (x, yz) = (array![2e6f32], array![0.0f32]);
        assert!(fourier_sums(&[mode], x.view(), yz.view(), yz.view()).is_err());
    }

    #[test]
    fn test_no_modes_is_zero() {
        assert_eq!(sum_at(&[], [1.0, 2.0, 3.0]), 0.0);
    }

    #[test]
    fn test_one_mode_is_a_cosine() {
        let mode = Mode {
            wavenumber: [1e-3, 2e-3, -5e-4],
            phase: 0.3,
        };
        let point = [1_570_000.0_f32, 5_180_000.0, 1500.0];
        let expected = (1e-3 * 1_570_000.0 + 2e-3 * 5_180_000.0 - 5e-4 * 1500.0 + 0.3_f64).cos();
        assert_relative_eq!(sum_at(&[mode], point), expected as f32, max_relative = 1e-5);
    }

    proptest! {
        #[test]
        fn prop_cos_matches_libm(theta in -1e8f64..1e8) {
            let tolerance = theta.abs() * 2e-16 + 1e-10;
            prop_assert!((cos(theta) - theta.cos()).abs() < tolerance);
        }

        /// Each mode contributes at most one in absolute value.
        #[test]
        fn prop_sum_is_bounded(
            modes in proptest::collection::vec(mode(1.0), 1..64),
            point in proptest::array::uniform3(-1e6f32..1e6),
        ) {
            let bound = modes.len() as f32 * (1.0 + 1e-5);
            prop_assert!(sum_at(&modes, point).abs() <= bound);
        }

        /// Splitting the points between calls, across a block boundary or not,
        /// changes no value by a single bit.
        #[test]
        fn prop_split_is_bitwise_identical(
            modes in proptest::collection::vec(mode(1e-2), 1..16),
            points in proptest::collection::vec(
                proptest::array::uniform3(-1e6f32..1e6), 1..3 * BLOCK,
            ),
            split in any::<prop::sample::Index>(),
        ) {
            let split = split.index(points.len());
            let sums = |points: &[[f32; 3]]| {
                let [x, y, z] = axes(points);
                fourier_sums(&modes, x.view(), y.view(), z.view()).unwrap().to_vec()
            };
            let (head, tail) = points.split_at(split);
            prop_assert_eq!(sums(&points), [sums(head), sums(tail)].concat());
        }

        /// The same holds for every one of several weighted sums.
        #[test]
        fn prop_weighted_split_is_bitwise_identical(
            (modes, amplitudes) in proptest::collection::vec(mode(1e-2), 1..16)
                .prop_flat_map(|modes| {
                    let n = modes.len();
                    (Just(modes), (1..5usize).prop_flat_map(move |j| amplitudes(n, j)))
                }),
            points in proptest::collection::vec(
                proptest::array::uniform3(-1e6f32..1e6), 1..3 * BLOCK,
            ),
            split in any::<prop::sample::Index>(),
        ) {
            let split = split.index(points.len());
            let (head, tail) = points.split_at(split);
            let whole = weighted(&modes, &amplitudes, &points);
            let parts = ndarray::concatenate(
                Axis(0),
                &[weighted(&modes, &amplitudes, head).view(), weighted(&modes, &amplitudes, tail).view()],
            ).unwrap();
            prop_assert_eq!(whole, parts);
        }

        /// One column of ones is the unweighted sum, bit for bit, and a column of
        /// twos is exactly twice it.
        #[test]
        fn prop_unit_amplitudes_are_the_plain_sum(
            modes in proptest::collection::vec(mode(1e-2), 0..64),
            points in proptest::collection::vec(
                proptest::array::uniform3(-1e6f32..1e6), 1..2 * BLOCK,
            ),
        ) {
            let [x, y, z] = axes(&points);
            let plain = fourier_sums(&modes, x.view(), y.view(), z.view()).unwrap();
            let mut ones_and_twos = Array2::ones((modes.len(), 2));
            ones_and_twos.column_mut(1).fill(2.0);
            let sums = weighted(&modes, &ones_and_twos, &points);
            prop_assert_eq!(sums.column(0), plain.view());
            prop_assert_eq!(sums.column(1).to_owned(), plain * 2.0);
        }

        /// Each mode contributes at most its amplitude in absolute value.
        #[test]
        fn prop_weighted_sum_is_bounded(
            (modes, amplitudes) in proptest::collection::vec(mode(1.0), 1..64)
                .prop_flat_map(|modes| {
                    let n = modes.len();
                    (Just(modes), amplitudes(n, 3))
                }),
            point in proptest::array::uniform3(-1e6f32..1e6),
        ) {
            let sums = weighted(&modes, &amplitudes, &[point]);
            for (sum, column) in sums.row(0).iter().zip(amplitudes.columns()) {
                let bound = column.sum() as f32 * (1.0 + 1e-5) + 1e-5;
                prop_assert!(sum.abs() <= bound);
            }
        }
    }
}
