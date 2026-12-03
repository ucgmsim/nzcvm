use std::time::Instant;

use approx::abs_diff_eq;
use bvh::bounding_hierarchy::BoundingHierarchy;
use bvh::bvh::{Bvh, BvhNode};
use deepsize::{Context, DeepSizeOf};
use serde::Serialize;
use smallvec::{SmallVec, smallvec};

use crate::compact_bvh::Hint;
use crate::mesh::MeshModel;
use crate::model::AnyField;
use crate::quality::Quality;
use crate::query::{Explanation, ModelContribution, Query, QueryStats};
use crate::real::Real;
use crate::tree_query::{
    Contains, priority_ray_iterator, priority_ray_locate_iterator, priority_ray_stats_iterator,
};
use bvh::aabb::{Aabb, Bounded};
use bvh::bounding_hierarchy::BHShape;
use nalgebra::{Affine3, Point, Point3, Point4};

const ALPHA_SATURATED: Real = 1.0;
const ALPHA_EPS: Real = 1e-4;

/// Half-unit extent added to the priority dimension of the 4D AABB to keep
/// the AABB non-degenerate. The value 0.5 sits between any two consecutive
/// integer priorities, so BVH node AABBs correctly reflect the minimum and
/// maximum priority reachable through each subtree.
const PRIORITY_AABB_EXTENT: Real = 0.5;

/// The vertical coordinate a mesh model's vertices use, both positive down.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Vertical {
    /// Negated elevation, so the model stays put as the topography changes:
    /// tomography.
    Elevation,
    /// Depth below the topography, so the model follows it: basins.
    Depth,
}

/// Serialisable summary of a [`TreeModel`] for diagnostics.
#[derive(Serialize)]
pub struct MeshModelView {
    pub id: usize,
    pub name: String,
    pub bounds: [f32; 6],
    pub transform: Option<Affine3<Real>>,
    pub priority: u8,
    pub vertical: Vertical,
    /// In-memory size of the model in bytes.
    pub size: usize,
}

/// A mesh model with what the [`ModelTree`] needs to rank it and index it.
pub struct TreeModel {
    pub model: MeshModel<AnyField>,
    /// Lower numbers take precedence.
    pub priority: u8,
    /// Human-readable name for this mesh model.
    pub name: String,
    /// Which coordinate of a query point the mesh's third axis matches.
    pub vertical: Vertical,
    /// Where the model lies in `(x, y, z)` with `z` negated elevation,
    /// whatever its vertices hold. The mesh file stores it.
    pub bounds: Aabb<Real, 3>,
    /// Position in the tree, assigned by [`ModelTree::new`].
    pub id: usize,
    node_index: usize,
}

impl TreeModel {
    pub fn new(
        model: MeshModel<AnyField>,
        priority: u8,
        name: String,
        vertical: Vertical,
        bounds: Aabb<Real, 3>,
    ) -> Self {
        Self {
            model,
            priority,
            name,
            vertical,
            bounds,
            id: 0,
            node_index: 0,
        }
    }

    pub fn pretty_print(&self) {
        let name_display = if self.name.is_empty() {
            format!("(id={})", self.id)
        } else {
            format!("{:?}", self.name)
        };
        let mesh = self.model.mesh();
        println!(
            "Mesh model {} with {} vertices and {} simplices, tree depth = {}, priority = {}.",
            name_display,
            mesh.num_vertices(),
            mesh.num_simplices(),
            mesh.depth(),
            self.priority,
        )
    }

    pub fn view(&self) -> MeshModelView {
        let aabb = self.bounds;
        // The view is a diagnostics summary, so `bounds` stays f32 regardless
        // of `Real`, keeping the serialised schema stable.  The casts are
        // no-ops in the default build and load-bearing under `high_precision`.
        #[allow(clippy::unnecessary_cast)]
        let bounds: [f32; 6] = [
            aabb.min.x as f32,
            aabb.min.y as f32,
            aabb.min.z as f32,
            aabb.max.x as f32,
            aabb.max.y as f32,
            aabb.max.z as f32,
        ];
        MeshModelView {
            id: self.id,
            name: self.name.clone(),
            bounds,
            transform: self.model.mesh().transform(),
            priority: self.priority,
            vertical: self.vertical,
            size: self.deep_size_of(),
        }
    }
}

impl DeepSizeOf for TreeModel {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.model.heap_size() + self.name.deep_size_of_children(context)
    }
}

/// `Contains` yields `(priority, quality)` when a simplex of the model
/// contains the query point `(x, y, z, depth)`, so the outer `ModelTree`
/// traversal gets the result without a second lookup. The model reads the
/// vertical coordinate its mesh uses.
impl Contains<Real, 4, (u8, Quality)> for TreeModel {
    fn contains(&self, query_point: &Point4<Real>) -> Option<(u8, Quality)> {
        self.locate(query_point, None)
    }
}

impl TreeModel {
    /// [`Contains::contains`], the same answer bit for bit, through `hint`
    /// if given, which must have been recorded on this model: see [`Hint`].
    fn locate(&self, query_point: &Point4<Real>, hint: Option<&mut Hint>) -> Option<(u8, Quality)> {
        let vertical = match self.vertical {
            Vertical::Elevation => query_point.z,
            Vertical::Depth => query_point.w,
        };
        // The tree prunes on elevation. Reject a point outside the model's
        // own vertical extent here too, before searching its mesh.
        let aabb = self.model.aabb3();
        if vertical < aabb.min.z || vertical > aabb.max.z {
            return None;
        }
        let point = Point3::new(query_point.x, query_point.y, vertical);
        self.model
            .query_hinted(point, hint)
            .map(|q| (self.priority, q))
    }
}

/// 4-D AABB used by the outer `ModelTree` BVH: `(x, y, z, priority)`.
///
/// The first three axes are the model's stored bounds, in negated elevation
/// for every model, so the tree tests a query's `z` against depth and
/// elevation models alike. The last dimension is the model's priority:
/// both ends are set to `priority` (with a half-unit extent so the AABB is
/// non-degenerate), which lets the priority-ray traversal use `aabb.min[3]`
/// as the `t_min` hit distance and thereby visit models in priority order.
impl Bounded<Real, 4> for TreeModel {
    fn aabb(&self) -> Aabb<Real, 4> {
        let (min, max) = (self.bounds.min, self.bounds.max);
        let p = self.priority as Real;
        Aabb::with_bounds(
            Point::<Real, 4>::from([min.x, min.y, min.z, p]),
            Point::<Real, 4>::from([max.x, max.y, max.z, p + PRIORITY_AABB_EXTENT]),
        )
    }
}

impl BHShape<Real, 4> for TreeModel {
    fn set_bh_node_index(&mut self, index: usize) {
        self.node_index = index;
    }

    fn bh_node_index(&self) -> usize {
        self.node_index
    }
}

#[derive(Serialize)]
pub struct ModelTreeView {
    pub models: Vec<MeshModelView>,
    pub size: usize,
}

/// A collection of [`TreeModel`]s indexed by a BVH over `(x, y, z, priority)`.
///
/// A ray along the priority axis visits models in ascending priority order
/// (lowest number = highest priority).
pub struct ModelTree {
    bvh_tree: Bvh<Real, 4>,
    models: Vec<TreeModel>,
}

impl DeepSizeOf for ModelTree {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        // The outer BVH is 4-dimensional (x, y, z, priority), so the node
        // size must use `BvhNode<Real, 4>` to account for the extra extent.
        self.bvh_tree.nodes.capacity() * size_of::<BvhNode<Real, 4>>()
            + self.models.deep_size_of_children(context)
    }
}

impl ModelTree {
    pub fn new(mut models: Vec<TreeModel>) -> Self {
        for (i, model) in models.iter_mut().enumerate() {
            model.id = i;
        }
        let bvh_tree = Bvh::build_par(&mut models);
        Self { bvh_tree, models }
    }

    /// The union of the models' stored bounds, with `z` negated elevation.
    pub fn aabb(&self) -> bvh::aabb::Aabb<Real, 3> {
        self.models
            .iter()
            .map(|m| m.bounds)
            .reduce(|a, b| a.join(&b))
            .expect("ModelTree must contain at least one model")
    }

    pub fn pretty_print(&self) {
        println!("ModelTree with {} mesh models:", self.models.len());
        for model in &self.models {
            model.pretty_print();
        }
    }

    pub fn view(&self) -> ModelTreeView {
        ModelTreeView {
            models: self.models.iter().map(|model| model.view()).collect(),
            size: self.deep_size_of(),
        }
    }

    /// [`Query::query`], the same answer bit for bit, locating the point in
    /// model `i` through `hints[i]`, and in a model past the end of `hints`
    /// without one.
    fn query_hinted(
        &self,
        point: Point4<Real>,
        existing: Option<Quality>,
        lo: u8,
        hi: u8,
        hints: &mut [Hint],
    ) -> Option<Quality> {
        let locate = |i: usize, model: &TreeModel, point: &Point4<Real>| {
            model.locate(point, hints.get_mut(i))
        };
        blend_accumulate(
            existing,
            priority_ray_locate_iterator(
                &self.bvh_tree,
                &self.models,
                point,
                lo as Real,
                hi as Real,
                locate,
            ),
        )
    }
}

/// Whether `quality` is opaque enough that the blend stops at it.
fn is_saturated(quality: &Quality) -> bool {
    abs_diff_eq!(quality.alpha, ALPHA_SATURATED, epsilon = ALPHA_EPS)
}

/// Blend the hits of `iter`, in the order it yields them, under `quality`.
///
/// Stops at the first saturated quality, the starting one included, without
/// advancing `iter` again: each advance of the priority-ray iterator locates
/// the point in the next model, which a saturated result would discard.
fn blend_accumulate(
    mut quality: Option<Quality>,
    iter: impl Iterator<Item = (u8, Quality)>,
) -> Option<Quality> {
    if quality.as_ref().is_some_and(is_saturated) {
        return quality;
    }
    for (_, q) in iter {
        let next = quality.map_or(q, |current| current.blend(&q));
        if is_saturated(&next) {
            return Some(next);
        }
        quality = Some(next);
    }
    quality
}

impl Query for ModelTree {
    type Explanation = Explanation;

    fn query(
        &self,
        point: Point4<Real>,
        existing: Option<Quality>,
        lo: u8,
        hi: u8,
    ) -> Option<Quality> {
        self.query_hinted(point, existing, lo, hi, &mut [])
    }

    /// Hints for every model: each point's search of a model's mesh starts
    /// from where the point before was found in it.
    fn batch_query(
        &self,
        hint: bool,
    ) -> impl FnMut(Point4<Real>, Option<Quality>, u8, u8) -> Option<Quality> {
        // Inline for a few models: a small batch then allocates nothing.
        let mut hints: SmallVec<[Hint; 4]> =
            smallvec![Hint::default(); if hint { self.models.len() } else { 0 }];
        move |point, existing, lo, hi| self.query_hinted(point, existing, lo, hi, &mut hints)
    }

    fn query_stats(&self, point: Point4<Real>) -> QueryStats {
        let now = Instant::now();
        // NOTE: This method traverses the BVH *twice* — once for AABB/simplex
        // counts and once for the blended quality — so `elapsed` reflects two
        // full traversals (~2× a normal query).  Separating them would require
        // a single combined iterator; the current split keeps the hot paths
        // simpler and this diagnostic path is never on the critical path.
        // The hits are counted on the full traversal: the blend stops at the
        // saturating one, so counting its hits would depend on alphas.
        let mut iter = priority_ray_stats_iterator(&self.bvh_tree, &self.models, point, 0.0, 255.0);
        let hit_count = iter.by_ref().count();
        let outer_stats = iter.stats;
        let quality = blend_accumulate(
            None,
            priority_ray_iterator(&self.bvh_tree, &self.models, point, 0.0, 255.0),
        );
        QueryStats {
            aabb_tests: outer_stats.aabb_tests,
            simplex_tests: outer_stats.simplex_tests,
            hit_count,
            output: quality,
            elapsed: now.elapsed().as_nanos() as u64,
        }
    }

    fn query_explain(&self, point: Point4<Real>) -> Explanation {
        let mut contributions = Vec::new();
        let mut blended: Option<Quality> = None;
        let mut termination = None;
        for (i, (priority, q)) in
            priority_ray_iterator(&self.bvh_tree, &self.models, point, 0.0, 255.0).enumerate()
        {
            contributions.push(ModelContribution {
                priority,
                quality: q,
            });
            blended = Some(match blended {
                None => q,
                Some(ref current) => {
                    if is_saturated(current) && termination.is_none() {
                        termination = Some(i);
                    }
                    // Intentionally continue blending past saturation so that
                    // `contributions` is a complete record of every model that
                    // was visited, not just those that contributed before
                    // saturation.  The `termination` index marks the point at
                    // which further blending became a no-op.
                    current.blend(&q)
                }
            });
        }
        Explanation {
            contributions,
            output: blended,
            termination,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    use approx::assert_relative_eq;
    use nalgebra::{Point3, Point4};
    use proptest::prelude::*;

    use crate::compact_bvh::START_LEVEL;
    use crate::mesh::MeshModel;
    use crate::model::{Constant, Interpolated};
    use crate::quality::Quality;
    use crate::real::Real;

    fn cube_mesh(priority: u8, val: Real, alpha: Real) -> TreeModel {
        vertical_cube_mesh(priority, val, alpha, Vertical::Elevation)
    }

    fn vertical_cube_mesh(priority: u8, val: Real, alpha: Real, vertical: Vertical) -> TreeModel {
        let v: Vec<Point3<Real>> = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
            Point3::new(1.0, 1.0, 0.0),
            Point3::new(0.0, 0.0, 1.0),
            Point3::new(1.0, 0.0, 1.0),
            Point3::new(0.0, 1.0, 1.0),
            Point3::new(1.0, 1.0, 1.0),
        ];
        let faces = vec![
            [0, 1, 2, 4],
            [3, 1, 2, 7],
            [5, 1, 4, 7],
            [6, 2, 4, 7],
            [1, 2, 4, 7],
        ];
        let q = Quality {
            rho: val,
            vp: val,
            vs: val,
            qp: val,
            qs: val,
            alpha,
        };
        let field = Interpolated::new(vec![q; v.len()]);
        let model = MeshModel::new(v, faces, field, None).unwrap();
        let bounds = match vertical {
            Vertical::Elevation => model.aabb3(),
            // Whatever elevation the topography puts the cube at.
            Vertical::Depth => {
                Aabb::with_bounds(Point3::new(0.0, 0.0, -100.0), Point3::new(1.0, 1.0, 100.0))
            }
        };
        TreeModel::new(model.into_any(), priority, String::new(), vertical, bounds)
    }

    /// Inside the unit cube in both elevation and depth.
    const PT: Point4<Real> = Point4::new(0.5, 0.5, 0.5, 0.5);

    #[test]
    fn test_query_hit_and_miss() {
        let tree = ModelTree::new(vec![cube_mesh(0, 5.0, 1.0)]);
        assert_relative_eq!(
            tree.query(PT, None, 0, 255).unwrap().rho,
            5.0,
            epsilon = 1e-4
        );
        assert!(
            tree.query(Point4::new(10.0, 10.0, 10.0, 10.0), None, 0, 255)
                .is_none()
        );
    }

    #[test]
    fn test_priority_ordering() {
        // Lower priority number wins regardless of insertion order.
        let tree = ModelTree::new(vec![cube_mesh(1, 10.0, 1.0), cube_mesh(0, 5.0, 1.0)]);
        assert_relative_eq!(
            tree.query(PT, None, 0, 255).unwrap().rho,
            5.0,
            epsilon = 1e-4
        );
    }

    #[test]
    fn test_alpha_blending() {
        let tree = ModelTree::new(vec![cube_mesh(0, 0.0, 0.5), cube_mesh(1, 10.0, 1.0)]);
        let q = tree.query(PT, None, 0, 255).unwrap();
        assert_relative_eq!(q.rho, 5.0, epsilon = 1e-4);
        assert_relative_eq!(q.alpha, 1.0, epsilon = 1e-4);
    }

    #[test]
    fn test_query_bounded() {
        let tree = ModelTree::new(vec![cube_mesh(10, 5.0, 1.0), cube_mesh(200, 99.0, 1.0)]);
        assert_relative_eq!(
            tree.query(PT, None, 0, 127).unwrap().rho,
            5.0,
            epsilon = 1e-4
        );
        assert_relative_eq!(
            tree.query(PT, None, 128, 255).unwrap().rho,
            99.0,
            epsilon = 1e-4
        );
    }

    /// The `(lo, hi)` priority window is inclusive at both ends.
    ///
    /// A half-open window would exclude the `hi == priority` model, and an
    /// exclusive lower bound would exclude the `lo == priority` one.
    #[test]
    fn test_query_priority_bounds_are_inclusive() {
        let tree = ModelTree::new(vec![cube_mesh(10, 5.0, 1.0)]);

        // Degenerate window on the model's own priority.
        assert_relative_eq!(
            tree.query(PT, None, 10, 10).unwrap().rho,
            5.0,
            epsilon = 1e-4
        );
        // lo == priority
        assert_relative_eq!(
            tree.query(PT, None, 10, 20).unwrap().rho,
            5.0,
            epsilon = 1e-4
        );
        // hi == priority
        assert_relative_eq!(
            tree.query(PT, None, 0, 10).unwrap().rho,
            5.0,
            epsilon = 1e-4
        );

        // Just outside on either side must miss entirely.
        assert!(tree.query(PT, None, 11, 20).is_none());
        assert!(tree.query(PT, None, 0, 9).is_none());
    }

    /// Adjacent priorities must be discriminated.
    ///
    /// This is what exercises `PRIORITY_AABB_EXTENT = 0.5` (`mesh.rs`): the
    /// half-unit padding on the priority dimension of the AABB has to sit
    /// strictly between two consecutive integers, or a query for priority 10
    /// would also sweep in the priority-11 model.
    #[test]
    fn test_adjacent_priorities_are_discriminated() {
        let tree = ModelTree::new(vec![cube_mesh(10, 5.0, 1.0), cube_mesh(11, 99.0, 1.0)]);

        assert_relative_eq!(
            tree.query(PT, None, 10, 10).unwrap().rho,
            5.0,
            epsilon = 1e-4
        );
        assert_relative_eq!(
            tree.query(PT, None, 11, 11).unwrap().rho,
            99.0,
            epsilon = 1e-4
        );
        // Spanning both, the lower priority number wins.
        assert_relative_eq!(
            tree.query(PT, None, 10, 11).unwrap().rho,
            5.0,
            epsilon = 1e-4
        );
    }

    #[test]
    fn test_blend_into_existing() {
        let tree = ModelTree::new(vec![cube_mesh(0, 4.0, 0.5)]);
        let existing = Some(Quality {
            rho: 10.0,
            vp: 10.0,
            vs: 10.0,
            qp: 10.0,
            qs: 10.0,
            alpha: 0.5,
        });
        let q = tree.query(PT, existing, 0, 255).unwrap();
        // alpha = 0.5 + 0.5*(1-0.5) = 0.75; rho = (0.5/0.75)*10 + (0.25/0.75)*4
        assert_relative_eq!(q.alpha, 0.75, epsilon = 1e-4);
        assert_relative_eq!(
            q.rho,
            (0.5 / 0.75) * 10.0 + (0.25 / 0.75) * 4.0,
            epsilon = 1e-4
        );
    }

    #[test]
    fn test_query_stats() {
        let tree = ModelTree::new(vec![cube_mesh(0, 5.0, 1.0)]);
        let stats = tree.query_stats(PT);
        assert!(stats.hit_count >= 1);
        assert!(stats.output.is_some());
    }

    /// `hit_count` counts every model containing the point, including those
    /// below the one the blend stops at.
    #[test]
    fn test_query_stats_counts_hits_past_saturation() {
        let tree = ModelTree::new(vec![
            cube_mesh(0, 5.0, 1.0),
            cube_mesh(1, 6.0, 1.0),
            cube_mesh(2, 7.0, 1.0),
        ]);
        let stats = tree.query_stats(PT);
        assert_eq!(stats.hit_count, 3);
        assert_eq!(stats.output.unwrap().rho, 5.0);
    }

    #[test]
    fn test_query_explain() {
        let tree = ModelTree::new(vec![cube_mesh(0, 5.0, 0.5), cube_mesh(1, 10.0, 1.0)]);
        let e = tree.query_explain(PT);
        assert!(e.contributions.len() >= 2);
        assert_eq!(e.contributions[0].priority, 0);
    }

    #[test]
    fn test_constant_model() {
        let v = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
            Point3::new(0.0, 0.0, 1.0),
        ];
        let faces = vec![[0, 1, 2, 3]];
        let q = Quality {
            rho: 42.0,
            vp: 1.0,
            vs: 1.0,
            qp: 1.0,
            qs: 1.0,
            alpha: 1.0,
        };
        let model = MeshModel::new(v, faces, Constant::new(vec![q]), None).unwrap();
        let bounds = model.aabb3();
        let tree = ModelTree::new(vec![TreeModel::new(
            model.into_any(),
            0,
            String::new(),
            Vertical::Elevation,
            bounds,
        )]);
        assert_relative_eq!(
            tree.query(Point4::new(0.1, 0.1, 0.1, 0.1), None, 0, 255)
                .unwrap()
                .rho,
            42.0,
            epsilon = 1e-4
        );
    }

    /// `blend_accumulate` as it was before it stopped at saturation: it
    /// tested the running quality only when the next hit arrived, so it
    /// advanced the iterator once past the saturating hit.
    fn blend_accumulate_reference(
        mut quality: Option<Quality>,
        iter: impl Iterator<Item = (u8, Quality)>,
    ) -> Option<Quality> {
        for (_, q) in iter {
            quality = Some(match quality {
                None => q,
                Some(current) => {
                    if abs_diff_eq!(current.alpha, ALPHA_SATURATED, epsilon = ALPHA_EPS) {
                        return Some(current);
                    }
                    current.blend(&q)
                }
            });
        }
        quality
    }

    /// A quality as bits, so NaNs compare equal to themselves.
    fn bits(quality: Option<Quality>) -> Option<[u64; 6]> {
        // A no-op under `high_precision`, where `Real` is `f64`.
        #[allow(clippy::useless_conversion)]
        quality.map(|q| [q.rho, q.vp, q.vs, q.qp, q.qs, q.alpha].map(|v| u64::from(v.to_bits())))
    }

    /// Opacities on both sides of every threshold the blend tests.
    fn alpha() -> impl Strategy<Value = Real> {
        prop_oneof![
            Just(0.0 as Real),
            Just(1.0 as Real),
            Just(Real::NAN),
            Just(1.0 - ALPHA_EPS),
            Just(1.0 + ALPHA_EPS),
            (1.0 - 2.0 * ALPHA_EPS)..(1.0 + 2.0 * ALPHA_EPS),
            (0.0 as Real)..1.0,
        ]
    }

    fn field() -> impl Strategy<Value = Real> {
        prop_oneof![
            8 => (0.0 as Real)..10_000.0,
            1 => Just(0.0 as Real),
            1 => Just(Real::NAN),
        ]
    }

    fn quality() -> impl Strategy<Value = Quality> {
        (field(), field(), field(), field(), field(), alpha()).prop_map(
            |(rho, vp, vs, qp, qs, alpha)| Quality {
                rho,
                vp,
                vs,
                qp,
                qs,
                alpha,
            },
        )
    }

    /// An iterator that counts how many times it is advanced.
    struct Counted<'a, I> {
        inner: I,
        advances: &'a Cell<usize>,
    }

    impl<I: Iterator> Iterator for Counted<'_, I> {
        type Item = I::Item;

        fn next(&mut self) -> Option<I::Item> {
            self.advances.set(self.advances.get() + 1);
            self.inner.next()
        }
    }

    proptest! {
        /// Stopping at saturation returns, bit for bit, what blending until
        /// the next hit did, for any stack of hits and any starting quality.
        #[test]
        fn prop_blend_accumulate_matches_reference(
            existing in proptest::option::of(quality()),
            hits in proptest::collection::vec(quality(), 0..6),
        ) {
            let hits: Vec<(u8, Quality)> = hits.into_iter().map(|q| (0, q)).collect();
            prop_assert_eq!(
                bits(blend_accumulate(existing, hits.iter().copied())),
                bits(blend_accumulate_reference(existing, hits.iter().copied())),
            );
        }

        /// The iterator is advanced up to the first saturated running
        /// quality and no further, and to its end if none saturates.
        #[test]
        fn prop_blend_accumulate_stops_at_saturation(
            existing in proptest::option::of(quality()),
            hits in proptest::collection::vec(quality(), 0..6),
        ) {
            // Where the reference saturates: 0 for `existing`, k for the
            // running quality after the k-th hit.
            let mut running = existing;
            let mut saturated_at = running.as_ref().is_some_and(is_saturated).then_some(0);
            for (k, q) in hits.iter().enumerate() {
                if saturated_at.is_some() {
                    break;
                }
                let next = running.map_or(*q, |c| c.blend(q));
                if is_saturated(&next) {
                    saturated_at = Some(k + 1);
                }
                running = Some(next);
            }

            let advances = Cell::new(0);
            let iter = Counted {
                inner: hits.iter().map(|&q| (0, q)),
                advances: &advances,
            };
            blend_accumulate(existing, iter);
            // Without saturation the final advance is the one returning `None`.
            prop_assert_eq!(advances.get(), saturated_at.unwrap_or(hits.len() + 1));
        }
    }

    /// A model stub that counts its point-location calls.
    struct CountingModel {
        priority: u8,
        quality: Quality,
        locations: Cell<usize>,
        node_index: usize,
    }

    impl Contains<Real, 4, (u8, Quality)> for CountingModel {
        fn contains(&self, _: &Point4<Real>) -> Option<(u8, Quality)> {
            self.locations.set(self.locations.get() + 1);
            Some((self.priority, self.quality))
        }
    }

    impl Bounded<Real, 4> for CountingModel {
        fn aabb(&self) -> Aabb<Real, 4> {
            let p = self.priority as Real;
            Aabb::with_bounds(
                Point::<Real, 4>::from([0.0, 0.0, 0.0, p]),
                Point::<Real, 4>::from([1.0, 1.0, 1.0, p + PRIORITY_AABB_EXTENT]),
            )
        }
    }

    impl BHShape<Real, 4> for CountingModel {
        fn set_bh_node_index(&mut self, index: usize) {
            self.node_index = index;
        }

        fn bh_node_index(&self) -> usize {
            self.node_index
        }
    }

    /// Through the priority-ray iterator, a query that saturates in its
    /// first model locates the point in no other model.
    #[test]
    fn test_saturated_hit_locates_no_further_model() {
        let model = |priority, alpha| CountingModel {
            priority,
            quality: Quality {
                rho: priority as Real,
                vp: 1.0,
                vs: 1.0,
                qp: 1.0,
                qs: 1.0,
                alpha,
            },
            locations: Cell::new(0),
            node_index: 0,
        };
        let locations = |models: &[CountingModel]| -> Vec<usize> {
            models.iter().map(|m| m.locations.get()).collect()
        };

        // Translucent, then opaque, then two models the blend never reaches.
        let mut models = vec![model(3, 1.0), model(0, 0.5), model(2, 1.0), model(1, 1.0)];
        let bvh = Bvh::build(&mut models);
        let q =
            blend_accumulate(None, priority_ray_iterator(&bvh, &models, PT, 0.0, 255.0)).unwrap();
        assert_eq!(q.alpha, 1.0);
        // Priorities 0 and 1 are located; 2 and 3 are not.
        assert_eq!(locations(&models), vec![0, 1, 0, 1]);

        // An opaque starting quality locates the point in no model at all.
        for m in &models {
            m.locations.set(0);
        }
        let existing = Some(Quality {
            alpha: 1.0,
            ..models[0].quality
        });
        assert_eq!(
            blend_accumulate(
                existing,
                priority_ray_iterator(&bvh, &models, PT, 0.0, 255.0),
            ),
            existing
        );
        assert_eq!(locations(&models), vec![0; 4]);
    }

    /// A column of points through two stacked models takes the hinted path
    /// in both, and each answer is the plain query's, bit for bit.
    #[test]
    fn test_columns_use_each_models_hint() {
        let tree = ModelTree::new(vec![
            vertical_cube_mesh(0, 5.0, 0.5, Vertical::Depth),
            cube_mesh(1, 9.0, 1.0),
        ]);
        let mut hints = vec![Hint::default(); 2];
        let column = (0..100).map(|k| Point4::new(0.3, 0.6, 0.005 + 0.01 * k as Real, 0.5));
        for point in column {
            let hinted = tree.query_hinted(point, None, 0, 255, &mut hints);
            assert_eq!(bits(hinted), bits(tree.query(point, None, 0, 255)));
            // Translucent over opaque: both models are located.
            assert_eq!(hinted.unwrap().alpha, 1.0);
        }
        let hits: Vec<u64> = hints.iter().map(Hint::hits).collect();
        // The depth model sees one point a hundred times: a hint is first
        // recorded at the `2^START_LEVEL`-th. The other sees a column through
        // its five tetrahedra.
        assert_eq!(hits[0], 100 - (1 << START_LEVEL));
        assert!(hits[1] > 70, "{hits:?}");

        // A model without a hint is queried without one.
        let mut short = vec![Hint::default()];
        let point = Point4::new(0.3, 0.6, 0.5, 0.5);
        assert_eq!(
            bits(tree.query_hinted(point, None, 0, 255, &mut short)),
            bits(tree.query(point, None, 0, 255))
        );
        // Outside both: a miss for both hints.
        let outside = Point4::new(10.0, 10.0, 10.0, 10.0);
        assert!(
            tree.query_hinted(outside, None, 0, 255, &mut hints)
                .is_none()
        );
        assert_eq!(hints.iter().map(Hint::hits).collect::<Vec<_>>(), hits);
    }

    /// Each model reads the vertical coordinate its mesh uses: an elevation
    /// model the query's z, a depth model its depth.
    #[test]
    fn test_models_read_their_own_vertical_coordinate() {
        let tree = ModelTree::new(vec![
            vertical_cube_mesh(0, 5.0, 1.0, Vertical::Depth),
            vertical_cube_mesh(1, 9.0, 1.0, Vertical::Elevation),
        ]);
        // Inside both: the depth model has the higher priority.
        assert_relative_eq!(
            tree.query(Point4::new(0.5, 0.5, 0.5, 0.5), None, 0, 255)
                .unwrap()
                .rho,
            5.0,
            epsilon = 1e-4
        );
        // Deeper than the depth model reaches, but inside the elevation one.
        assert_relative_eq!(
            tree.query(Point4::new(0.5, 0.5, 0.5, 5.0), None, 0, 255)
                .unwrap()
                .rho,
            9.0,
            epsilon = 1e-4
        );
        // Inside the depth model only, by depth, whatever the elevation.
        assert_relative_eq!(
            tree.query(Point4::new(0.5, 0.5, 50.0, 0.5), None, 0, 255)
                .unwrap()
                .rho,
            5.0,
            epsilon = 1e-4
        );
        assert!(
            tree.query(Point4::new(0.5, 0.5, 50.0, 5.0), None, 0, 255)
                .is_none()
        );
    }
}
