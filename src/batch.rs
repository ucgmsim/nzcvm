//! Querying a batch of points, in the caller's order or in Morton order.
//!
//! Each point's query is independent of the others, so the order the points
//! are visited in can't change a result. It changes the cost: a query
//! descends the outer BVH and then a model's BVH, and consecutive queries
//! that land near each other find those nodes, and the model's simplices,
//! still in cache. Grid chunks (k fastest) and faults (along strike) arrive
//! in such an order already. Scattered points, such as a list of sites, do
//! not, and [`query_into`] can visit those in Morton (Z-order) order
//! instead, writing each result to its own row.

use nalgebra::Point4;
use ndarray::{ArrayView1, ArrayViewMut2};

use crate::morton;
use crate::query::Query;
use crate::real::Real;

/// Points whose coordinates [`query_into`] reads ahead of their queries,
/// when it visits them out of place.
const GATHER: usize = 64;

/// The coordinates of a batch of `n` points, each array of length `n`.
pub struct Coordinates<'a> {
    pub x: ArrayView1<'a, Real>,
    pub y: ArrayView1<'a, Real>,
    pub z: ArrayView1<'a, Real>,
    pub depth: ArrayView1<'a, Real>,
}

impl Coordinates<'_> {
    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// The coordinates of every point that the visiting order is computed
    /// from: `(x, y, z)`. Elevation and depth differ by the smooth
    /// topography, so either would order points alike; `z` is what the
    /// outer BVH prunes on.
    fn keys(&self) -> impl ExactSizeIterator<Item = [f64; 3]> + '_ {
        let xyz = self.x.iter().zip(&self.y).zip(&self.z);
        xyz.map(|((&x, &y), &z)| [x, y, z].map(f64::from))
    }
}

/// Query `tree` at every point of `coords`, writing each hit's
/// `[rho, vp, vs, qp, qs, alpha]` into the point's row of `out` and leaving
/// the rows of misses as they are.
///
/// With `sort`, the points are queried in [`morton_order`], and otherwise in
/// the caller's order. The output is the same, bit for bit, either way.
pub fn query_into<Q: Query>(
    tree: &Q,
    mut out: ArrayViewMut2<Real>,
    coords: &Coordinates,
    lo: u8,
    hi: u8,
    sort: bool,
) {
    let n = coords.len();
    let permutation = sort.then(|| morton_order(|| coords.keys()));
    // Blocks of points: their indices, and their coordinates. In Morton
    // order the coordinates of a block are read ahead of its queries, so
    // their cache misses overlap: on 1e6 scattered points of the synthetic
    // root (`query_many`, sort=True, min of 3 interleaved runs), 237 ms
    // against 287 ms for a loop reading each point as it queries it, and
    // level at 1e5. In the given order the block is a run of indices, so
    // both orders share one `query` call site; with two, `query` stopped
    // inlining and the given order lost 2-3%. Next to a plain loop over
    // `0..n` the run costs about 2% (210 against 204 ms at 1e6).
    let mut run = [0usize; GATHER];
    let mut points = [Point4::origin(); GATHER];
    for start in (0..n).step_by(GATHER) {
        let len = GATHER.min(n - start);
        let block = match &permutation {
            Some(permutation) => &permutation[start..start + len],
            None => {
                for (k, i) in run.iter_mut().zip(start..) {
                    *k = i;
                }
                &run[..len]
            }
        };
        for (pt, &i) in points.iter_mut().zip(block) {
            *pt = Point4::new(coords.x[i], coords.y[i], coords.z[i], coords.depth[i]);
        }
        for (&pt, &i) in points.iter().zip(block) {
            if let Some(q) = tree.query(pt, None, lo, hi) {
                let mut row = out.row_mut(i);
                row[0] = q.rho;
                row[1] = q.vp;
                row[2] = q.vs;
                row[3] = q.qp;
                row[4] = q.qs;
                row[5] = q.alpha;
            }
        }
    }
}

/// The indices `0..n` in Morton order of the points' quantised coordinates.
///
/// The points are quantised by a [`Quantiser`] over their bounding box, as
/// finely as the key's bits allow, and sorted by the cells' Morton codes
/// ([`morton::encode`]). Each code shares a `u64` with the point's index, in
/// the low bits, so the sort needs no other memory, points in one cell keep
/// the caller's order and the result is deterministic. Points with a
/// non-finite coordinate go last, in the caller's order.
///
/// `points` is called twice, for the bounding box and for the codes, and
/// must give the same points each time.
pub fn morton_order<I>(points: impl Fn() -> I) -> Vec<usize>
where
    I: ExactSizeIterator<Item = [f64; 3]>,
{
    let (index_bits, axis_bits) = key_bits(points().len());
    let quantiser = Quantiser::new(points(), axis_bits);
    // Above every finite point's code.
    let not_finite = 1u64 << (3 * axis_bits);

    let mut keys: Vec<u64> = points()
        .enumerate()
        .map(|(i, p)| {
            let code = quantiser.cell(p).map_or(not_finite, morton::encode);
            code.checked_shl(index_bits).unwrap_or(0) | i as u64
        })
        .collect();
    keys.sort_unstable();
    let mask = u64::MAX.checked_shr(u64::BITS - index_bits).unwrap_or(0);
    // Reuses the keys' allocation: `u64` and `usize` have the same layout.
    keys.into_iter().map(|k| (k & mask) as usize).collect()
}

/// The bits of a [`morton_order`] key over `n` points that hold the index,
/// and that hold each axis of the code, of what's left after one bit for the
/// points that aren't finite.
pub fn key_bits(n: usize) -> (u32, u32) {
    let index_bits = u64::BITS - (n.saturating_sub(1) as u64).leading_zeros();
    let axis_bits = ((u64::BITS - 1).saturating_sub(index_bits) / 3).min(morton::AXIS_BITS);
    (index_bits, axis_bits)
}

/// Maps points to the integer cells of a grid of cubes over their bounding
/// box, `2^bits` cells along its longest side.
///
/// Cubes rather than boxes, so the cells are the same size along every axis:
/// a batch tens of kilometres wide and a few deep isn't cut into slabs. The
/// grids nest: a point's cell with fewer bits is its cell with more, shifted
/// right by the difference, as their scales differ by a power of two.
pub struct Quantiser {
    min: [f64; 3],
    scale: f64,
    last: u64,
}

impl Quantiser {
    /// Over the bounding box of the finite `points`.
    pub fn new(points: impl Iterator<Item = [f64; 3]>, bits: u32) -> Self {
        let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in points.filter(is_finite) {
            for d in 0..3 {
                min[d] = min[d].min(p[d]);
                max[d] = max[d].max(p[d]);
            }
        }
        let extent = (0..3).map(|d| max[d] - min[d]).fold(0.0, f64::max);
        let last = (1u64 << bits) - 1;
        let scale = if extent > 0.0 {
            (1u64 << bits) as f64 / extent
        } else {
            0.0
        };
        Self { min, scale, last }
    }

    /// The cell of `p`, or `None` if a coordinate isn't finite.
    pub fn cell(&self, p: [f64; 3]) -> Option<[u64; 3]> {
        // The cast saturates and `min` clamps, so the points on the box's far
        // sides, and any just outside it by rounding, land in edge cells.
        is_finite(&p).then(|| {
            std::array::from_fn(|d| (((p[d] - self.min[d]) * self.scale) as u64).min(self.last))
        })
    }
}

fn is_finite(p: &[f64; 3]) -> bool {
    p.iter().all(|c| c.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Point3;
    use ndarray::{Array1, Array2};
    use proptest::prelude::*;

    use crate::mesh::MeshModel;
    use crate::model_tree::{ModelTree, TreeModel, Vertical};
    use crate::quality::Quality;

    /// An `n`³ grid mesh with unit spacing from `origin`, its qualities
    /// varying from vertex to vertex.
    fn grid_model(
        n: usize,
        origin: Real,
        priority: u8,
        alpha: Real,
        vertical: Vertical,
    ) -> TreeModel {
        let vertices = (0..n * n * n)
            .map(|idx| {
                let (i, j, k) = (idx / (n * n), (idx / n) % n, idx % n);
                Point3::new(i as Real, j as Real, k as Real).map(|c| c + origin)
            })
            .collect();
        let qualities = (0..n * n * n)
            .map(|idx| {
                let v = idx as Real + 10.0 * priority as Real;
                Quality {
                    rho: v,
                    vp: 2.0 * v,
                    vs: 0.5 * v,
                    qp: v + 1.0,
                    qs: v + 2.0,
                    alpha,
                }
            })
            .collect();
        let model = MeshModel::curvilinear_mesh(vertices, qualities, (n, n, n), |i, j, k| {
            k + j * n + i * n * n
        })
        .unwrap();
        let mut bounds = model.aabb3();
        if vertical == Vertical::Depth {
            // Whatever elevation the topography puts the basin at.
            bounds.min.z = -100.0;
            bounds.max.z = 100.0;
        }
        TreeModel::new(model.into_any(), priority, String::new(), vertical, bounds)
    }

    /// A translucent basin read by depth, an opaque one by elevation that
    /// overlaps it, and a background, over `[0, 8]³`.
    fn tree() -> ModelTree {
        ModelTree::new(vec![
            grid_model(4, 1.0, 0, 0.5, Vertical::Depth),
            grid_model(4, 2.5, 1, 1.0, Vertical::Elevation),
            grid_model(9, 0.0, 2, 1.0, Vertical::Elevation),
        ])
    }

    /// Mostly inside the tree, some outside it, some repeated (a few values
    /// drawn often) and some not finite.
    fn coordinate() -> impl Strategy<Value = Real> {
        prop_oneof![
            8 => (-1.0 as Real)..9.0,
            2 => (-20.0 as Real)..30.0,
            2 => prop::sample::select(vec![0.0 as Real, 2.5, 4.0, 8.0]),
            1 => prop::sample::select(vec![Real::NAN, Real::INFINITY, Real::NEG_INFINITY]),
        ]
    }

    #[derive(Debug)]
    struct Batch {
        x: Array1<Real>,
        y: Array1<Real>,
        z: Array1<Real>,
        depth: Array1<Real>,
    }

    impl Batch {
        fn new(points: &[[Real; 4]]) -> Self {
            let column = |d: usize| points.iter().map(|p| p[d]).collect();
            Batch {
                x: column(0),
                y: column(1),
                z: column(2),
                depth: column(3),
            }
        }

        fn coordinates(&self) -> Coordinates<'_> {
            Coordinates {
                x: self.x.view(),
                y: self.y.view(),
                z: self.z.view(),
                depth: self.depth.view(),
            }
        }

        fn len(&self) -> usize {
            self.x.len()
        }
    }

    fn batch(max: usize) -> impl Strategy<Value = Batch> {
        prop::collection::vec(
            [coordinate(), coordinate(), coordinate(), coordinate()],
            0..max,
        )
        .prop_map(|points| Batch::new(&points))
    }

    /// `out` after querying `batch` in `order`, as bits, from a buffer
    /// prefilled with a distinct pattern so untouched rows show.
    fn query_bits(tree: &ModelTree, batch: &Batch, sort: bool) -> Vec<u64> {
        let n = batch.len();
        let mut out = Array2::from_shape_fn((n, 6), |(i, c)| -((i * 6 + c) as Real) - 0.25);
        query_into(tree, out.view_mut(), &batch.coordinates(), 0, 255, sort);
        // A no-op under `high_precision`, where `Real` is `f64`.
        #[allow(clippy::useless_conversion)]
        out.iter().map(|v| u64::from(v.to_bits())).collect()
    }

    fn is_permutation(permutation: &[usize], n: usize) -> bool {
        let mut seen = vec![false; n];
        permutation.len() == n
            && permutation
                .iter()
                .all(|&i| i < n && !std::mem::replace(&mut seen[i], true))
    }

    /// The cell of point `i` on a `bits`-bit grid over `coords`, as its
    /// Morton code (`u64::MAX` for a non-finite point), and `i`.
    fn cell_keys(coords: &Coordinates, bits: u32) -> impl Fn(usize) -> (u64, usize) {
        let quantiser = Quantiser::new(coords.keys(), bits);
        let points: Vec<_> = coords.keys().collect();
        move |i| {
            (
                quantiser.cell(points[i]).map_or(u64::MAX, morton::encode),
                i,
            )
        }
    }

    proptest! {
        /// Sorting writes the same bits, to hits and misses alike.
        #[test]
        fn prop_order_does_not_change_the_output(batch in batch(300)) {
            let tree = tree();
            prop_assert_eq!(query_bits(&tree, &batch, true), query_bits(&tree, &batch, false));
        }

        #[test]
        fn prop_morton_order_is_a_permutation(batch in batch(500)) {
            let coords = batch.coordinates();
            let order = morton_order(|| coords.keys());
            prop_assert!(is_permutation(&order, batch.len()));
        }

        /// The permutation visits the cells of the finest grid the key holds
        /// in Morton order, then the non-finite points, each group in the
        /// caller's order; and so the cells of any coarser grid in order too.
        #[test]
        fn prop_morton_order_sorts_by_cell(batch in batch(500), bits in 1u32..=21) {
            let coords = batch.coordinates();
            let order = morton_order(|| coords.keys());
            let axis_bits = key_bits(batch.len()).1;
            let fine = cell_keys(&coords, axis_bits);
            prop_assert!(order.windows(2).all(|w| fine(w[0]) < fine(w[1])));
            let coarse = cell_keys(&coords, bits.min(axis_bits));
            prop_assert!(order.windows(2).all(|w| coarse(w[0]).0 <= coarse(w[1]).0));
        }
    }

    #[test]
    fn test_morton_order_of_tiny_batches() {
        assert_eq!(morton_order(std::iter::empty), Vec::<usize>::new());
        assert_eq!(morton_order(|| std::iter::once([f64::NAN; 3])), vec![0]);
        // All at one place: the caller's order.
        assert_eq!(
            morton_order(|| [[1.0, 2.0, 3.0]; 5].into_iter()),
            vec![0, 1, 2, 3, 4]
        );
        // Non-finite points go last, in order.
        let points = [[f64::NAN, 0.0, 0.0], [1.0; 3], [f64::INFINITY; 3], [0.0; 3]];
        assert_eq!(morton_order(|| points.into_iter()), vec![3, 1, 0, 2]);
    }
}
