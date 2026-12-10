//! A von Karman random field as a sum of Fourier modes, evaluated at any point.
//!
//! The field is `f(x) = sqrt(2 / N) * sum_n cos(k_n . x + phi_n)` over `N` modes. Each
//! wavenumber `k_n` comes from the von Karman spectrum and each phase `phi_n` from
//! `U(0, 2 pi)`, so over realisations `f` has zero mean, unit variance and the von
//! Karman covariance (the randomisation method of Kraichnan 1970 and Shinozuka 1971).
//! By the central limit theorem it's close to Gaussian once `N` is in the hundreds.
//!
//! > **Kraichnan, R. H. (1970).** Diffusion by a random velocity field. *Physics of
//! > Fluids* **13**(1), 22-31.
//!
//! Python draws the modes from the seed; see `nzcvm/layers/von_karman.py` for why a
//! sum of modes keeps the field continuous across chunks.
//!
//! The kernel sums the cosines and leaves the `sqrt(2 / N)` to the caller, which
//! may have drawn more modes than it passes: dropping the short wavelengths
//! low-passes the field without rescaling the modes it keeps.
//!
//! This is a kernel because the work is `points * modes` cosines, a billion or more
//! for one chunk. NumPy would build a `points * modes` temporary, or loop over modes
//! in Python. The phase is in `f64`: a wavenumber of `2 pi / 100 m` at an NZTM
//! easting of `2e6 m` gives a phase of about `1e5` radians, where `f32` keeps only
//! hundredths of a radian.
//!
//! The cosine is [`cos`], not `f64::cos`: libm's reduction of a phase near `1e5`
//! branches and doesn't vectorise. It took 20 ns a term, against 2.8 ns for [`cos`]
//! (`benches/model_bench.rs`), which reduces with a split `2 pi` and a rounding that
//! needs no instruction beyond SSE2, so the inner loop over a block of points
//! vectorises.

use ndarray::{Array1, ArrayView1, Axis};

/// Points evaluated together. Their coordinates and sums, `4 * 8` bytes each, stay
/// in L1 while every mode passes over them.
const BLOCK: usize = 512;

/// `2 pi` as the nearest `f64`, and the remainder `2 pi - TAU_HI`.
const TAU_HI: f64 = std::f64::consts::TAU;
const TAU_LO: f64 = 2.449_293_598_294_706_4e-16;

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

/// `cos(theta)` to within about `|theta| * 1e-16 + 1e-10`, for `|theta| < 2^50`.
///
/// Subtracting the nearest multiple of `2 pi`, in two parts, leaves `r` in
/// `[-pi, pi]`, off by the rounding of `turns * TAU_HI`: half an ulp of `theta`.
/// The Taylor series to `r^20` then errs by at most the next term,
/// `pi^22 / 22! < 1e-10`. A phase in a velocity model, `2 pi / 50 m` at an easting
/// of `2e6 m`, is about `2.5e5` radians and errs by under `1e-10`.
#[inline(always)]
pub fn cos(theta: f64) -> f64 {
    let turns = (theta / TAU_HI + ROUNDER) - ROUNDER;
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

/// `sum_n cos(k_n . x_i + phi_n)` at each point `x_i = (x[i], y[i], z[i])`. With no
/// modes it's zero.
///
/// Each value depends on its point and the modes alone, in the same order of
/// operations whatever other points share the call, so any split of the points
/// gives bitwise the same values.
///
/// # Panics
///
/// If `y` or `z` differ in length from `x`.
pub fn fourier_sums(
    modes: &[Mode],
    x: ArrayView1<f32>,
    y: ArrayView1<f32>,
    z: ArrayView1<f32>,
) -> Array1<f32> {
    assert!(
        y.len() == x.len() && z.len() == x.len(),
        "x, y and z must have the same length"
    );
    let mut out = Array1::zeros(x.len());
    let mut point = [[0.0; BLOCK]; 3];
    let mut sums = [0.0; BLOCK];
    let blocks = x
        .axis_chunks_iter(Axis(0), BLOCK)
        .zip(y.axis_chunks_iter(Axis(0), BLOCK))
        .zip(z.axis_chunks_iter(Axis(0), BLOCK))
        .zip(out.axis_chunks_iter_mut(Axis(0), BLOCK));
    for (((x, y), z), mut out) in blocks {
        for (axis, coordinates) in [x, y, z].iter().enumerate() {
            for (to, &from) in point[axis].iter_mut().zip(coordinates) {
                *to = from.into();
            }
        }
        let sums = &mut sums[..x.len()];
        sums.fill(0.0);
        let [px, py, pz] = &point;
        for &Mode {
            wavenumber: [kx, ky, kz],
            phase,
        } in modes
        {
            for (((sum, &x), &y), &z) in sums.iter_mut().zip(px).zip(py).zip(pz) {
                *sum += cos(kx * x + ky * y + kz * z + phase);
            }
        }
        for (out, &sum) in out.iter_mut().zip(sums.iter()) {
            *out = sum as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::{Array1, array};
    use proptest::prelude::*;

    /// A mode with wavenumbers up to `k` along each axis.
    fn mode(k: f64) -> impl Strategy<Value = Mode> {
        (proptest::array::uniform3(-k..k), 0.0..std::f64::consts::TAU)
            .prop_map(|(wavenumber, phase)| Mode { wavenumber, phase })
    }

    fn sum_at(modes: &[Mode], point: [f32; 3]) -> f32 {
        let [x, y, z] = point.map(|c| array![c]);
        fourier_sums(modes, x.view(), y.view(), z.view())[0]
    }

    #[test]
    fn test_cos_matches_libm() {
        for &theta in &[0.0_f64, 1.0, -3.0, 3.2, 1e3, -7.5e4, 2.5e5, 3e7, 1e8] {
            let tolerance = theta.abs() * 2e-16 + 1e-10;
            assert!(
                (cos(theta) - theta.cos()).abs() < tolerance,
                "theta = {theta}"
            );
        }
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
        fn prop_cos_matches_libm(theta in -1e6f64..1e6) {
            prop_assert!((cos(theta) - theta.cos()).abs() < 1e-9);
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
            let axis = |i: usize, points: &[[f32; 3]]| -> Array1<f32> {
                points.iter().map(|p| p[i]).collect()
            };
            let sums = |points: &[[f32; 3]]| {
                let (x, y, z) = (axis(0, points), axis(1, points), axis(2, points));
                fourier_sums(&modes, x.view(), y.view(), z.view()).to_vec()
            };
            let (head, tail) = points.split_at(split);
            prop_assert_eq!(sums(&points), [sums(head), sums(tail)].concat());
        }
    }
}
