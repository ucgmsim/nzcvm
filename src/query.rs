use crate::quality::Quality;
use crate::real::Real;
use nalgebra::Point4;
use serde::Serialize;

/// Performance counters collected during a single model query.
#[derive(Debug, Serialize)]
pub struct QueryStats {
    pub aabb_tests: usize,
    pub simplex_tests: usize,
    /// Models that contain the point, including any below the one the blend
    /// stops at.
    pub hit_count: usize,
    pub output: Option<Quality>,
    /// Wall-clock time for the full query in nanoseconds.
    pub elapsed: u64,
}

/// One model's contribution to a blended query result.
#[derive(Serialize)]
pub struct ModelContribution {
    pub priority: u8,
    pub quality: Quality,
}

/// Diagnostic breakdown of a query, listing every model that contributed.
#[derive(Serialize)]
pub struct Explanation {
    pub contributions: Vec<ModelContribution>,
    pub output: Option<Quality>,
    pub termination: Option<usize>,
}

/// Spatial query interface for velocity models.
pub trait Query {
    type Explanation;

    /// Blend models whose priority falls in `[lo, hi]` into `existing` at
    /// `point`, given as `(x, y, z, depth)`.
    ///
    /// Pass `existing = None` for a fresh query and `lo = 0, hi = 255` to
    /// consider all models.  This single method subsumes the old
    /// `query`, `query_bounded`, `query_into`, and `query_bounded_into`.
    fn query(
        &self,
        point: Point4<Real>,
        existing: Option<Quality>,
        lo: u8,
        hi: u8,
    ) -> Option<Quality>;

    /// Returns a closure that answers the same as [`Self::query`]. It keeps
    /// per-model search state between calls, which makes it faster when
    /// consecutive points are close together. The state belongs to the
    /// closure alone.
    fn batch_query(&self) -> impl FnMut(Point4<Real>, Option<Quality>, u8, u8) -> Option<Quality>;

    fn query_stats(&self, point: Point4<Real>) -> QueryStats;
    fn query_explain(&self, point: Point4<Real>) -> Self::Explanation;
}
