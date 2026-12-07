//! Querying a batch of points, in the caller's order or in Morton order.
//!
//! Each point's query is independent of the others, so the order the points
//! are visited in can't change a result. It changes the cost: a query
//! descends the outer BVH and then a model's BVH, and consecutive queries
//! that land near each other find those nodes, and the model's simplices,
//! still in cache. Grid chunks (k fastest) and faults (along strike) arrive
//! in such an order already. Scattered points, such as a list of sites, do
//! not, and [`query_into`] can visit those in Morton (Z-order) order
//! instead, writing each result to its own row. Consecutive queries that land
//! in the same simplex of a model's mesh, or close by, also skip most of the
//! mesh's BVH: see [`Hint`](crate::hint::Hint).

use bvh::aabb::Aabb;
use nalgebra::Point4;
use ndarray::{ArrayView1, ArrayViewMut2, aview1, azip};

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
    fn len(&self) -> usize {
        self.x.len()
    }

    /// The coordinates of every point that the visiting order is computed
    /// from: `(x, y, z)`. Elevation and depth differ by the smooth
    /// topography, so either would order points alike; `z` is what the
    /// outer BVH prunes on.
    fn keys(&self) -> impl ExactSizeIterator<Item = [f64; 3]> + Clone + '_ {
        let xyz = self.x.iter().zip(&self.y).zip(&self.z);
        xyz.map(|((&x, &y), &z)| [x, y, z].map(f64::from))
    }
}

/// Query `tree` at every point of `coords`, writing each hit's
/// `[rho, vp, vs, qp, qs, alpha]` into the point's row of `out` and leaving
/// the rows of misses as they are.
///
/// With `sort`, the points are queried in [`morton_order`], and otherwise in
/// the caller's order. The output is the same, bit for bit, either way, and
/// the same as [`Query::query`] gives point by point: each query starts from
/// where the one before found its point ([`Query::batch_query`]).
pub fn query_into<Q: Query>(
    tree: &Q,
    mut out: ArrayViewMut2<Real>,
    coords: &Coordinates,
    lo: u8,
    hi: u8,
    sort: bool,
) {
    let n = coords.len();
    let permutation = sort.then(|| morton_order(coords.keys()));
    let mut query = tree.batch_query();
    // Blocks of points: their indices, and their coordinates. In Morton
    // order the coordinates of a block are read ahead of its queries, so
    // their cache misses overlap: on 1e6 scattered points of the synthetic
    // root (`query_many`, sort=True, min of 3 interleaved runs), 237 ms
    // against 287 ms for a loop reading each point as it queries it, and
    // level at 1e5. In the given order the block is a run of indices, so
    // both orders share one `query` call site; with two, `query` stopped
    // inlining and the given order lost 2-3%. Next to a plain loop over
    // `0..n` the run costs about 2% (210 against 204 ms at 1e6).
    let mut run: [usize; GATHER];
    let mut points = [Point4::origin(); GATHER];
    for start in (0..n).step_by(GATHER) {
        let len = GATHER.min(n - start);
        let block = match &permutation {
            Some(permutation) => &permutation[start..start + len],
            None => {
                run = std::array::from_fn(|k| start + k);
                &run[..len]
            }
        };
        let points = &mut points[..len];
        azip!((pt in &mut *points, &i in block) {
            *pt = Point4::new(coords.x[i], coords.y[i], coords.z[i], coords.depth[i]);
        });
        // Rows scatter by `block`, so `out` is indexed rather than zipped.
        // A miss leaves its row as it is, as `query_many` promises Python.
        azip!((&pt in &*points, &i in block) {
            if let Some(q) = query(pt, None, lo, hi) {
                out.row_mut(i).assign(&aview1(&[q.rho, q.vp, q.vs, q.qp, q.qs, q.alpha]));
            }
        });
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
/// `points` is walked three times, through clones, for the count, the
/// bounding box and the codes, rather than collected.
fn morton_order(points: impl ExactSizeIterator<Item = [f64; 3]> + Clone) -> Vec<usize> {
    let (index_bits, axis_bits) = key_bits(points.len());
    let quantiser = Quantiser::new(points.clone(), axis_bits);
    // Above every finite point's code.
    let not_finite = 1u64 << (3 * axis_bits);

    let mut keys: Vec<u64> = points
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

/// How a [`morton_order`] key over `n` points splits its 64 bits:
/// `(index_bits, axis_bits)`.
///
/// From the top, a key is one bit set for a non-finite point, then the
/// Morton code of the point's cell, `3 * axis_bits` bits, then its index,
/// `index_bits = ⌈log2 n⌉` bits. Each axis gets an equal share of what the
/// index leaves, at most [`morton::AXIS_BITS`]: 14 bits at 10^6 points,
/// which over a 100 km batch is a cell about 6 m across.
fn key_bits(n: usize) -> (u32, u32) {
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
struct Quantiser {
    min: [f64; 3],
    scale: f64,
    last: u64,
}

impl Quantiser {
    /// Over the bounding box of the finite `points`, with `bits` at most
    /// [`morton::AXIS_BITS`].
    fn new(points: impl Iterator<Item = [f64; 3]>, bits: u32) -> Self {
        let bounds = points
            .filter(is_finite)
            .fold(Aabb::<f64, 3>::empty(), |b, p| b.grow(&p.into()));
        let extent = bounds.size().max();
        let last = (1u64 << bits) - 1;
        let scale = if extent > 0.0 {
            (1u64 << bits) as f64 / extent
        } else {
            0.0
        };
        Self {
            min: bounds.min.into(),
            scale,
            last,
        }
    }

    /// The cell of `p`, or `None` if a coordinate isn't finite.
    fn cell(&self, p: [f64; 3]) -> Option<[u64; 3]> {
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
    use ndarray::{Array2, s};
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

    /// Batches of points, one row of `[x, y, z, depth]` each.
    fn batch(max: usize) -> impl Strategy<Value = Array2<Real>> {
        prop::collection::vec(
            [coordinate(), coordinate(), coordinate(), coordinate()],
            0..max,
        )
        .prop_map(Array2::from)
    }

    fn coordinates(batch: &Array2<Real>) -> Coordinates<'_> {
        Coordinates {
            x: batch.column(0),
            y: batch.column(1),
            z: batch.column(2),
            depth: batch.column(3),
        }
    }

    /// Batches of grid columns, k fastest: from a grid node of the models
    /// as often as not, down in steps of a whole, half, quarter or other
    /// part of their spacing, so many points sit on their nodes, edges and
    /// faces.
    fn columns(max: usize) -> impl Strategy<Value = Array2<Real>> {
        let column = (
            coordinate(),
            coordinate(),
            coordinate(),
            prop_oneof![
                prop::sample::select(vec![1.0 as Real, 0.5, 0.25, -0.25]),
                -1.0 as Real..1.0,
            ],
            1usize..40,
            prop::sample::select(vec![0.0 as Real, 0.5, -1.0]),
        )
            .prop_map(|(x, y, z, dz, n, depth)| {
                (0..n)
                    .map(|k| {
                        let z = z + k as Real * dz;
                        [x, y, z, z + depth]
                    })
                    .collect::<Vec<_>>()
            });
        prop::collection::vec(column, 0..max).prop_map(|columns| Array2::from(columns.concat()))
    }

    /// A buffer for `n` points' results, prefilled with a distinct pattern
    /// so untouched rows show.
    fn prefilled(n: usize) -> Array2<Real> {
        Array2::from_shape_fn((n, 6), |(i, c)| -((i * 6 + c) as Real) - 0.25)
    }

    fn bits(out: &Array2<Real>) -> Vec<u64> {
        // A no-op under `high_precision`, where `Real` is `f64`.
        #[allow(clippy::useless_conversion)]
        out.iter().map(|v| u64::from(v.to_bits())).collect()
    }

    /// `out` after querying `batch`, sorted or not, as bits.
    fn query_bits(tree: &ModelTree, batch: &Array2<Real>, sort: bool) -> Vec<u64> {
        let mut out = prefilled(batch.nrows());
        query_into(tree, out.view_mut(), &coordinates(batch), 0, 255, sort);
        bits(&out)
    }

    /// The same from [`Query::query`], point by point, without hints.
    fn plain_bits(tree: &ModelTree, batch: &Array2<Real>) -> Vec<u64> {
        let mut out = prefilled(batch.nrows());
        for (mut row, p) in out.rows_mut().into_iter().zip(batch.rows()) {
            let point = Point4::new(p[0], p[1], p[2], p[3]);
            if let Some(q) = tree.query(point, None, 0, 255) {
                for (v, q) in row.iter_mut().zip([q.rho, q.vp, q.vs, q.qp, q.qs, q.alpha]) {
                    *v = q;
                }
            }
        }
        bits(&out)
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
        /// Sorted or not, the batch query writes the bits the plain
        /// point-by-point query does, to hits and misses alike.
        #[test]
        fn prop_order_does_not_change_the_output(batch in batch(300)) {
            let tree = tree();
            let plain = plain_bits(&tree, &batch);
            for sort in [true, false] {
                prop_assert_eq!(&query_bits(&tree, &batch, sort), &plain);
            }
        }

        /// So too for grid columns, where the hints are used, and with the
        /// points reversed, so each follows a different point.
        #[test]
        fn prop_hints_do_not_change_the_output(batch in columns(20)) {
            let tree = tree();
            let plain = plain_bits(&tree, &batch);
            for sort in [true, false] {
                prop_assert_eq!(&query_bits(&tree, &batch, sort), &plain);
            }
            let reversed = batch.slice(s![..;-1, ..]).to_owned();
            prop_assert_eq!(query_bits(&tree, &reversed, false), plain_bits(&tree, &reversed));
        }

        #[test]
        fn prop_morton_order_is_a_permutation(batch in batch(500)) {
            let coords = coordinates(&batch);
            let order = morton_order(coords.keys());
            prop_assert!(is_permutation(&order, batch.nrows()));
        }

        /// The permutation visits the cells of the finest grid the key holds
        /// in Morton order, then the non-finite points, each group in the
        /// caller's order; and so the cells of any coarser grid in order too.
        #[test]
        fn prop_morton_order_sorts_by_cell(batch in batch(500), bits in 1u32..=21) {
            let coords = coordinates(&batch);
            let order = morton_order(coords.keys());
            let axis_bits = key_bits(batch.nrows()).1;
            let fine = cell_keys(&coords, axis_bits);
            prop_assert!(order.windows(2).all(|w| fine(w[0]) < fine(w[1])));
            let coarse = cell_keys(&coords, bits.min(axis_bits));
            prop_assert!(order.windows(2).all(|w| coarse(w[0]).0 <= coarse(w[1]).0));
        }
    }

    #[test]
    fn test_morton_order_of_tiny_batches() {
        assert_eq!(morton_order(std::iter::empty()), Vec::<usize>::new());
        assert_eq!(morton_order(std::iter::once([f64::NAN; 3])), vec![0]);
        // All at one place: the caller's order.
        assert_eq!(
            morton_order([[1.0, 2.0, 3.0]; 5].into_iter()),
            vec![0, 1, 2, 3, 4]
        );
        // Non-finite points go last, in order.
        let points = [[f64::NAN, 0.0, 0.0], [1.0; 3], [f64::INFINITY; 3], [0.0; 3]];
        assert_eq!(morton_order(points.into_iter()), vec![3, 1, 0, 2]);
    }
}
