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
//! The modes are the whole state, a few kilobytes that Python draws once from the
//! seed. Every chunk of a grid evaluates the same function of position, so the field
//! is continuous across chunk boundaries without a shared generator, a halo, or a
//! global grid, and an irregular chunk (a terrain-following grid, a list of
//! boreholes) costs no more than a regular one.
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
//! branches and doesn't vectorise, and took 20 ns a term. [`cos`] reduces with a
//! split `2 pi` and a rounding that needs no instruction beyond SSE2, so the inner
//! loop over a block of points vectorises.

use ndarray::{ArrayView1, ArrayView2, ArrayViewMut1};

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

/// Fourier modes of a random field: one wavenumber and one phase per mode.
#[derive(Debug, Clone, Copy)]
pub struct Modes<'a> {
    /// `(N, 3)` wavenumbers in radians per metre, along `x`, `y` and `z`.
    pub wavenumbers: ArrayView2<'a, f64>,
    /// `(N,)` phases in radians.
    pub phases: ArrayView1<'a, f64>,
}

impl Modes<'_> {
    /// Write `sum_n cos(k_n . x_i + phi_n)` at each point `x_i = (x[i], y[i], z[i])`
    /// into `out[i]`. With no modes it's zero.
    ///
    /// Each value depends on its point and the modes alone, in the same order of
    /// operations whatever other points share the call, so any split of the points
    /// gives bitwise the same values.
    ///
    /// # Panics
    ///
    /// If the modes' wavenumbers don't have three columns or the phases' length
    /// differs from the number of wavenumbers, or if `y`, `z` or `out` differ in
    /// length from `x`.
    pub fn evaluate(
        &self,
        x: ArrayView1<f32>,
        y: ArrayView1<f32>,
        z: ArrayView1<f32>,
        mut out: ArrayViewMut1<f32>,
    ) {
        assert_eq!(self.wavenumbers.ncols(), 3, "wavenumbers must be (N, 3)");
        assert_eq!(
            self.wavenumbers.nrows(),
            self.phases.len(),
            "one phase per wavenumber"
        );
        let n = x.len();
        assert!(
            y.len() == n && z.len() == n && out.len() == n,
            "x, y, z and out must have the same length"
        );
        let modes: Vec<[f64; 4]> = self
            .wavenumbers
            .rows()
            .into_iter()
            .zip(self.phases)
            .map(|(k, &phase)| [k[0], k[1], k[2], phase])
            .collect();

        let (mut bx, mut by, mut bz) = ([0.0; BLOCK], [0.0; BLOCK], [0.0; BLOCK]);
        let mut sums = [0.0f64; BLOCK];
        for start in (0..n).step_by(BLOCK) {
            let len = BLOCK.min(n - start);
            for p in 0..len {
                bx[p] = x[start + p].into();
                by[p] = y[start + p].into();
                bz[p] = z[start + p].into();
            }
            let sums = &mut sums[..len];
            sums.fill(0.0);
            for &[kx, ky, kz, phase] in &modes {
                for (((sum, &x), &y), &z) in sums.iter_mut().zip(&bx).zip(&by).zip(&bz) {
                    *sum += cos(kx * x + ky * y + kz * z + phase);
                }
            }
            for (p, &sum) in sums.iter().enumerate() {
                out[start + p] = sum as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::{Array1, Array2, array};
    use proptest::prelude::*;

    fn evaluate(wavenumbers: &Array2<f64>, phases: &Array1<f64>, point: [f32; 3]) -> f32 {
        let modes = Modes {
            wavenumbers: wavenumbers.view(),
            phases: phases.view(),
        };
        let mut out = Array1::zeros(1);
        modes.evaluate(
            array![point[0]].view(),
            array![point[1]].view(),
            array![point[2]].view(),
            out.view_mut(),
        );
        out[0]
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
        let field = evaluate(&Array2::zeros((0, 3)), &Array1::zeros(0), [1.0, 2.0, 3.0]);
        assert_eq!(field, 0.0);
    }

    #[test]
    fn test_one_mode_is_a_cosine() {
        let k = array![[1e-3, 2e-3, -5e-4]];
        let phase = array![0.3];
        let point = [1_570_000.0_f32, 5_180_000.0, 1500.0];
        let expected = (1e-3 * 1_570_000.0 + 2e-3 * 5_180_000.0 - 5e-4 * 1500.0 + 0.3_f64).cos();
        assert_relative_eq!(
            evaluate(&k, &phase, point),
            expected as f32,
            max_relative = 1e-5
        );
    }

    proptest! {
        #[test]
        fn prop_cos_matches_libm(theta in -1e6f64..1e6) {
            prop_assert!((cos(theta) - theta.cos()).abs() < 1e-9);
        }

        /// Each mode contributes at most one in absolute value.
        #[test]
        fn prop_field_is_bounded(
            modes in proptest::collection::vec(
                (-1.0f64..1.0, -1.0f64..1.0, -1.0f64..1.0, 0.0f64..std::f64::consts::TAU),
                1..64,
            ),
            point in proptest::array::uniform3(-1e6f32..1e6),
        ) {
            let n = modes.len();
            let wavenumbers = Array2::from_shape_fn((n, 3), |(i, j)| match j {
                0 => modes[i].0,
                1 => modes[i].1,
                _ => modes[i].2,
            });
            let phases = modes.iter().map(|m| m.3).collect::<Array1<_>>();
            let bound = n as f32 * (1.0 + 1e-5);
            prop_assert!(evaluate(&wavenumbers, &phases, point).abs() <= bound);
        }

        /// Shifting every point by `d` is the same as adding `k . d` to the phases:
        /// the field depends on position alone, not on which points share a call.
        #[test]
        fn prop_translation_shifts_phase(
            k in proptest::array::uniform3(-1e-2f64..1e-2),
            phase in 0.0f64..std::f64::consts::TAU,
            point in proptest::array::uniform3(-1e4f32..1e4),
            shift in proptest::array::uniform3(-1e4f32..1e4),
        ) {
            let wavenumbers = Array2::from_shape_vec((1, 3), k.to_vec()).unwrap();
            let moved = [point[0] + shift[0], point[1] + shift[1], point[2] + shift[2]];
            // The sum in f32 rounds, so take the shift the floats actually made.
            let d: Vec<f64> = (0..3).map(|i| f64::from(moved[i]) - f64::from(point[i])).collect();
            let shifted_phase = array![phase + k[0] * d[0] + k[1] * d[1] + k[2] * d[2]];
            prop_assert!(
                (evaluate(&wavenumbers, &array![phase], moved)
                    - evaluate(&wavenumbers, &shifted_phase, point)).abs() < 1e-5
            );
        }
    }
}
