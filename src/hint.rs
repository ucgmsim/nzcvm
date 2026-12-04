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
pub(crate) const START_LEVEL: u8 = 4;

/// A run of misses records at least at every `2^MAX_LEVEL`-th.
pub(crate) const MAX_LEVEL: u8 = 12;

/// How a lookup went, for [`BackOff::observe`].
#[derive(Clone, Copy, Debug)]
enum Lookup {
    /// Found through the recorded descent.
    Hit,
    /// Not, and whether it recorded a descent.
    Miss { recorded: bool },
}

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
    #[cfg(test)]
    hits: u64,
}

impl Default for BackOff {
    fn default() -> Self {
        Self {
            misses: 0,
            level: START_LEVEL,
            #[cfg(test)]
            hits: 0,
        }
    }
}

impl BackOff {
    /// Whether the next lookup, if it misses, should record.
    fn should_record(&self) -> bool {
        self.misses.wrapping_add(1) & ((1 << self.level) - 1) == 0
    }

    fn observe(&mut self, lookup: Lookup) {
        match lookup {
            Lookup::Hit => {
                self.misses = 0;
                self.level = self.level.saturating_sub(1);
                #[cfg(test)]
                {
                    self.hits += 1;
                }
            }
            Lookup::Miss { recorded } => {
                self.misses = self.misses.wrapping_add(1);
                if recorded {
                    self.level = (self.level + 1).min(MAX_LEVEL);
                }
            }
        }
    }
}

/// Where a batch's last lookups in one mesh went, so that the next can
/// start there: see [`Recorded`]. A lookup through a hint gives the plain
/// lookup's answer bit for bit, whatever the hint holds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hint {
    recorded: Recorded,
    back_off: BackOff,
}

impl Hint {
    /// [`CompactBvh::locate`], the same answer bit for bit, through this
    /// hint, which must only ever be used with `bvh` and `simplices`.
    pub fn locate(
        &mut self,
        bvh: &CompactBvh,
        simplices: &[Simplex],
        point: Point3<Real>,
    ) -> Option<(usize, Point4<Real>)> {
        if let Some(found) = self.recorded.locate(simplices, &point) {
            self.back_off.observe(Lookup::Hit);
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
        self.back_off.observe(Lookup::Miss {
            recorded: record && found.is_some(),
        });
        found
    }

    /// How many points were found through the hint.
    #[cfg(test)]
    pub fn hits(&self) -> u64 {
        self.back_off.hits
    }

    #[cfg(test)]
    pub(crate) fn level(&self) -> u8 {
        self.back_off.level
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The misses, counted from 1, at which a run of `n` misses that all
    /// find their point records.
    fn recordings(back_off: &mut BackOff, n: u32) -> Vec<u32> {
        (1..=n)
            .filter(|_| {
                let record = back_off.should_record();
                back_off.observe(Lookup::Miss { recorded: record });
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
        assert_eq!(recordings(&mut back_off, n), expected);
        assert_eq!(back_off.level, MAX_LEVEL);
    }

    /// Points in order hit after their first recording, and the hits bring
    /// the level down to 0, where the next miss records at once.
    #[test]
    fn test_hits_decay_to_level_zero() {
        let mut back_off = BackOff::default();
        assert_eq!(
            recordings(&mut back_off, 1 << START_LEVEL),
            [1 << START_LEVEL]
        );
        for _ in 0..=START_LEVEL + 1 {
            back_off.observe(Lookup::Hit);
        }
        assert_eq!(back_off.level, 0);
        assert_eq!(recordings(&mut back_off, 1), [1]);
        // The recording raised the level; the next hit lowers it again.
        back_off.observe(Lookup::Hit);
        assert_eq!(back_off.level, 0);
        assert_eq!(back_off.hits, START_LEVEL as u64 + 3);
    }

    /// A run of points outside the mesh tries to record once per
    /// `2^level` points, and leaves the level as it was.
    #[test]
    fn test_points_outside_try_to_record_once_per_period() {
        let mut back_off = BackOff::default();
        let n = 1000;
        let attempts = (0..n)
            .filter(|_| {
                let record = back_off.should_record();
                back_off.observe(Lookup::Miss { recorded: false });
                record
            })
            .count();
        assert_eq!(attempts, n >> START_LEVEL);
        assert_eq!(back_off.level, START_LEVEL);
    }
}
