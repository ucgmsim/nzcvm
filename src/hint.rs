//! Batch policy: when a batch's lookups in a mesh record where they went.
//!
//! A [`Hint`] pairs the last [`Recorded`] descent with a [`BackOff`] that
//! decides when a lookup pays to record one. Recording costs about half a
//! descent, which points in order earn back many times over and points in
//! no order never do; the back-off keeps the cost to the latter small.

use nalgebra::{Point3, Point4};

use crate::compact_bvh::{CompactBvh, Recorded};
use crate::real::Real;
use crate::simplex::Simplex;

/// A run of misses first records at its `2^START_LEVEL`-th miss, so a batch
/// of fewer points records nothing.
const START_LEVEL: u8 = 4;

/// A run of misses records at least at every `2^MAX_LEVEL`-th.
// Points in no order over a 96³ warped mesh (4.3M tetrahedra) cost 2-5%
// more than without a hint with a cap of 6 or 8, and 0-3% more with 12.
const MAX_LEVEL: u8 = 12;

/// When to record: a run of misses records at every `2^level`-th miss.
/// `level` starts at [`START_LEVEL`], rises by one (up to [`MAX_LEVEL`])
/// with each recording and falls by one with each hit. Points in order hit
/// and keep it at 0, recording at their first miss; points in no order
/// raise it with every recording, so they record ever more rarely.
#[derive(Clone, Copy, Debug)]
struct BackOff {
    /// Lookups since the last hit.
    misses: u32,
    level: u8,
}

impl Default for BackOff {
    fn default() -> Self {
        Self {
            misses: 0,
            level: START_LEVEL,
        }
    }
}

impl BackOff {
    /// Whether the next lookup, if it misses, should record.
    fn should_record(&self) -> bool {
        self.misses.wrapping_add(1) & ((1 << self.level) - 1) == 0
    }

    /// A lookup found its point through the recorded descent.
    fn hit(&mut self) {
        self.misses = 0;
        self.level = self.level.saturating_sub(1);
    }

    /// A lookup did not, and `recorded` its descent or not.
    fn miss(&mut self, recorded: bool) {
        self.misses = self.misses.wrapping_add(1);
        if recorded {
            self.level = (self.level + 1).min(MAX_LEVEL);
        }
    }
}

/// Where a batch's last lookups in one mesh went, so that the next can
/// start there: see [`Recorded`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Hint {
    recorded: Recorded,
    back_off: BackOff,
}

impl Hint {
    /// Returns what [`CompactBvh::locate`] returns for `point`, starting
    /// from the descent recorded for an earlier point if `point` is in its
    /// region. The hint must only ever be used with `bvh` and `simplices`.
    pub fn locate(
        &mut self,
        bvh: &CompactBvh,
        simplices: &[Simplex],
        point: Point3<Real>,
    ) -> Option<(usize, Point4<Real>)> {
        if let Some(found) = self.recorded.locate(simplices, &point) {
            self.back_off.hit();
            return Some(found);
        }
        let record = self.back_off.should_record();
        let found = if record {
            bvh.locate_recording(simplices, point, &mut self.recorded)
        } else {
            bvh.locate(simplices, point)
        };
        // A point outside the mesh records nothing but still counts as a
        // miss, so a run of them tries to record once per `2^level`.
        self.back_off.miss(record && found.is_some());
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    use crate::mesh::MeshModel;
    use crate::model::Interpolated;
    use crate::quality::Quality;

    /// The misses, counted from 1, at which a run of `n` misses that all
    /// find their point records.
    fn recordings(back_off: &mut BackOff, n: u32, found: bool) -> Vec<u32> {
        (1..=n)
            .filter(|_| {
                let record = back_off.should_record();
                back_off.miss(record && found);
                record
            })
            .collect()
    }

    /// Points in no order record at the `2^START_LEVEL`-th miss, then at
    /// each power of two up to `2^MAX_LEVEL`, then every `2^MAX_LEVEL`-th.
    #[test]
    fn test_misses_back_off_exponentially() {
        let n = 40_000;
        let powers = (START_LEVEL..=MAX_LEVEL).map(|k| 1 << k);
        let then = (2..).map(|k| k << MAX_LEVEL);
        let expected: Vec<u32> = powers.chain(then).take_while(|&m| m <= n).collect();
        let mut back_off = BackOff::default();
        assert_eq!(recordings(&mut back_off, n, true), expected);
        assert_eq!(back_off.level, MAX_LEVEL);
    }

    /// Points in order hit after their first recording, and the hits bring
    /// the level down to 0, where the next miss records at once.
    #[test]
    fn test_hits_decay_to_level_zero() {
        let mut back_off = BackOff::default();
        assert_eq!(
            recordings(&mut back_off, 1 << START_LEVEL, true),
            [1 << START_LEVEL]
        );
        for _ in 0..=START_LEVEL + 1 {
            back_off.hit();
        }
        assert_eq!(back_off.level, 0);
        assert_eq!(recordings(&mut back_off, 1, true), [1]);
        // The recording raised the level; the next hit lowers it again.
        back_off.hit();
        assert_eq!(back_off.level, 0);
    }

    /// A run of points outside the mesh tries to record once per
    /// `2^level` points, and leaves the level as it was.
    #[test]
    fn test_points_outside_try_to_record_once_per_period() {
        let mut back_off = BackOff::default();
        let n = 1000;
        assert_eq!(
            recordings(&mut back_off, n, false).len() as u32,
            n >> START_LEVEL
        );
        assert_eq!(back_off.level, START_LEVEL);
    }

    /// A grid model of `n`³ vertices a unit apart, each moved by the next of
    /// `jitter` in turn: enough to invert some tetrahedra, so that they
    /// overlap their neighbours. `None` if a tetrahedron is degenerate.
    fn grid(n: usize, jitter: &[[Real; 3]]) -> Option<MeshModel<Interpolated>> {
        let vertices = (0..n * n * n)
            .map(|idx| {
                let ijk = [idx / (n * n), (idx / n) % n, idx % n];
                let j = jitter[idx % jitter.len()];
                Point3::from(std::array::from_fn(|d| ijk[d] as Real + j[d]))
            })
            .collect();
        let q = Quality {
            rho: 1.0,
            vp: 1.0,
            vs: 1.0,
            qp: 1.0,
            qs: 1.0,
            alpha: 1.0,
        };
        let chart = |i, j, k| k + j * n + i * n * n;
        MeshModel::curvilinear_mesh(vertices, vec![q; n * n * n], (n, n, n), chart).ok()
    }

    fn jitter() -> impl Strategy<Value = Vec<[Real; 3]>> {
        prop_oneof![
            Just(vec![[0.0 as Real; 3]]),
            prop::collection::vec([-0.3 as Real..0.3, -0.3..0.3, -0.3..0.3], 1..20),
        ]
    }

    /// Straight runs of points, as a grid column or a fault passes them:
    /// from a grid node as often as not, in steps of a half or a quarter
    /// of the spacing or any, so many sit on nodes, edges and faces, and
    /// some reaching outside the mesh. A few points are not finite.
    fn walks() -> impl Strategy<Value = Vec<Point3<Real>>> {
        let start = prop_oneof![(-1i8..7).prop_map(Real::from), -1.0 as Real..7.0];
        let step = prop_oneof![
            prop::sample::select(vec![0.0 as Real, 0.5, 0.25, -0.25]),
            -0.5 as Real..0.5,
        ];
        let walk = (
            [start.clone(), start.clone(), start],
            [step.clone(), step.clone(), step],
            1usize..80,
        )
            .prop_map(|(start, step, n)| {
                (0..n)
                    .map(|k| Point3::from(std::array::from_fn(|d| start[d] + k as Real * step[d])))
                    .collect::<Vec<_>>()
            });
        let not_finite = prop::sample::select(vec![Real::NAN, Real::INFINITY])
            .prop_map(|c| vec![Point3::new(c, 1.0, 1.0)]);
        prop::collection::vec(prop_oneof![8 => walk, 1 => not_finite], 1..8)
            .prop_map(|walks| walks.concat())
    }

    /// A location as bits, so it compares exactly.
    fn bits(located: Option<(usize, Point4<Real>)>) -> Option<(usize, [u64; 4])> {
        // A no-op under `high_precision`, where `Real` is `f64`.
        #[allow(clippy::useless_conversion)]
        located.map(|(s, b)| (s, [b.x, b.y, b.z, b.w].map(|c| u64::from(c.to_bits()))))
    }

    proptest! {
        /// Located through one hint in turn, any points give what they give
        /// without it, bit for bit.
        #[test]
        fn prop_hinted_locate_matches_plain(n in 2usize..7, jitter in jitter(), points in walks()) {
            let model = grid(n, &jitter);
            prop_assume!(model.is_some());
            let mesh = model.unwrap();
            let mesh = mesh.mesh();
            let mut hint = Hint::default();
            for p in points {
                prop_assert_eq!(bits(mesh.locate(p, Some(&mut hint))), bits(mesh.locate(p, None)));
            }
        }
    }
}
