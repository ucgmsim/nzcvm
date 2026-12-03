//! Querying a batch of points, in a spatially coherent order when that helps.
//!
//! Each point's query is independent of the others, so the order the points
//! are visited in can't change a result. It changes the cost: a query
//! descends the outer BVH and then a model's BVH, and consecutive queries
//! that land near each other find those nodes, and the model's simplices,
//! still in cache. Grid chunks (k fastest) and faults (along strike) arrive
//! in such an order already. Scattered points, such as a list of sites, do
//! not, and [`query_into`] visits those in Morton (Z-order) order instead,
//! writing each result to its own row. Consecutive queries that land in the
//! same simplex of a model's mesh, or close by, also skip most of the
//! mesh's BVH: see [`Hint`](crate::compact_bvh::Hint).

use nalgebra::Point4;
use ndarray::{ArrayView1, ArrayViewMut2};

use crate::morton;
use crate::query::Query;
use crate::real::Real;

/// The order [`query_into`] visits a batch's points in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Order {
    /// Morton order for a batch of at least [`MIN_SORTED`] points that
    /// [`is_scattered`], the caller's order otherwise.
    #[default]
    Auto,
    /// Always Morton order.
    Spatial,
    /// Always the caller's order.
    Given,
}

/// The fewest points [`Order::Auto`] sorts. Below this the sort's fixed cost
/// is a large share of the queries' and there is little cache to win.
pub const MIN_SORTED: usize = 4096;

/// Windows of consecutive points, spread over the batch, that
/// [`is_scattered`] samples, and the steps in each. A window is a run of
/// steps rather than steps at a regular stride, so a stride can't alias with
/// a grid's period (always sampling the jump between columns, say).
const WINDOWS: usize = 32;
const WINDOW: usize = 32;

/// How many times longer than the step Morton order would take the mean
/// step between consecutive points must be for [`is_scattered`] to call a
/// batch scattered.
///
/// Morton order steps about `extent / ∛n` between the `n` points of a batch
/// filling a cube of side `extent`, and less in a flatter one. Points in
/// random order step about a third of the extent or more; a grid chunk in
/// k-fastest order about a level's spacing, with a jump at each column; a
/// fault in strike order about a sample's spacing.
pub const SCATTERED_FACTOR: f64 = 4.0;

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

    /// The coordinates the visiting order is computed from: `(x, y, z)`.
    /// Elevation and depth differ by the smooth topography, so either would
    /// order points alike; `z` is what the outer BVH prunes on.
    fn key(&self, i: usize) -> [f64; 3] {
        [self.x[i], self.y[i], self.z[i]].map(f64::from)
    }

    /// [`Self::key`] of every point, in order.
    fn keys(&self) -> impl ExactSizeIterator<Item = [f64; 3]> + '_ {
        let xyz = self.x.iter().zip(&self.y).zip(&self.z);
        xyz.map(|((&x, &y), &z)| [x, y, z].map(f64::from))
    }
}

/// Query `tree` at every point of `coords`, writing each hit's
/// `[rho, vp, vs, qp, qs, alpha]` into the point's row of `out` and leaving
/// the rows of misses as they are.
///
/// The output is the same, bit for bit, whatever `order` and `hint` are:
/// `order` only decides the order the points are queried in, and `hint`
/// whether each query starts from where the one before found its point
/// ([`Query::batch_query`]).
pub fn query_into<Q: Query>(
    tree: &Q,
    mut out: ArrayViewMut2<Real>,
    coords: &Coordinates,
    lo: u8,
    hi: u8,
    order: Order,
    hint: bool,
) {
    let n = coords.len();
    let permutation = visit_order(coords, order);
    let mut query = tree.batch_query(hint);
    // Blocks of points: their indices, and their coordinates. Out of place,
    // the coordinates of a block are read ahead of its queries: the reads
    // are independent, so their cache misses overlap instead of each
    // stalling the query that needs it. In place, the block is a run.
    // (One loop for both orders keeps one call of `query`, which inlines.)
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
            if let Some(q) = query(pt, None, lo, hi) {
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

/// The permutation [`query_into`] visits `coords` in, or `None` for the
/// caller's order.
pub fn visit_order(coords: &Coordinates, order: Order) -> Option<Vec<usize>> {
    let n = coords.len();
    let sort = match order {
        Order::Given => false,
        Order::Spatial => true,
        Order::Auto => n >= MIN_SORTED && is_scattered(n, |i| coords.key(i)),
    };
    sort.then(|| morton_order(|| coords.keys()))
}

/// Whether consecutive points of the batch lie far apart: whether their mean
/// step, measured on [`WINDOWS`] runs of [`WINDOW`] steps spread over the
/// batch, exceeds [`SCATTERED_FACTOR`] times `extent / ∛n`, the step of
/// Morton order, with `extent` that of the points sampled.
///
/// The step is the largest coordinate difference, and the extent the
/// largest side of the sample's bounding box, so a thin batch (a grid chunk
/// a few hundred metres deep and tens of kilometres wide) isn't called
/// scattered for its steps in its thinnest direction. Steps with a
/// non-finite coordinate are left out; with none left, or the points all at
/// one place, the batch is not scattered.
pub fn is_scattered(n: usize, point: impl Fn(usize) -> [f64; 3]) -> bool {
    if n < 2 {
        return false;
    }
    let steps = n - 1;
    let (windows, window) = if steps <= WINDOWS * WINDOW {
        (1, steps)
    } else {
        (WINDOWS, WINDOW)
    };
    let stride = steps / windows;
    let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let (mut total, mut counted) = (0.0, 0usize);
    for w in 0..windows {
        let start = w * stride;
        let mut previous = point(start);
        for i in start + 1..=start + window {
            let current = point(i);
            if current.iter().chain(&previous).all(|c| c.is_finite()) {
                for d in 0..3 {
                    min[d] = min[d].min(current[d]).min(previous[d]);
                    max[d] = max[d].max(current[d]).max(previous[d]);
                }
                total += (0..3)
                    .map(|d| (current[d] - previous[d]).abs())
                    .fold(0.0, f64::max);
                counted += 1;
            }
            previous = current;
        }
    }
    let extent = (0..3).map(|d| max[d] - min[d]).fold(0.0, f64::max);
    counted > 0
        && extent > 0.0
        && total / counted as f64 > SCATTERED_FACTOR * extent / (n as f64).cbrt()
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

    /// Batches of grid columns, k fastest: from a grid node of the models
    /// as often as not, down in steps of a whole, half, quarter or other
    /// part of their spacing, so many points sit on their nodes, edges and
    /// faces.
    fn columns(max: usize) -> impl Strategy<Value = Batch> {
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
        prop::collection::vec(column, 0..max).prop_map(|columns| Batch::new(&columns.concat()))
    }

    /// `out` after querying `batch` in `order`, with or without hints, as
    /// bits, from a buffer prefilled with a distinct pattern so untouched
    /// rows show.
    fn query_bits(tree: &ModelTree, batch: &Batch, order: Order, hint: bool) -> Vec<u64> {
        let n = batch.len();
        let mut out = Array2::from_shape_fn((n, 6), |(i, c)| -((i * 6 + c) as Real) - 0.25);
        query_into(
            tree,
            out.view_mut(),
            &batch.coordinates(),
            0,
            255,
            order,
            hint,
        );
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
        move |i| {
            let p = [coords.x[i], coords.y[i], coords.z[i]].map(f64::from);
            (quantiser.cell(p).map_or(u64::MAX, morton::encode), i)
        }
    }

    proptest! {
        /// Every order, with hints or without, writes the same bits, to
        /// hits and misses alike.
        #[test]
        fn prop_order_does_not_change_the_output(batch in batch(300)) {
            let tree = tree();
            let given = query_bits(&tree, &batch, Order::Given, false);
            for order in [Order::Given, Order::Spatial, Order::Auto] {
                for hint in [false, true] {
                    prop_assert_eq!(&query_bits(&tree, &batch, order, hint), &given);
                }
            }
        }

        /// So too for grid columns, where the hints are used, and with the
        /// points reversed, so each follows a different point.
        #[test]
        fn prop_hints_do_not_change_the_output(batch in columns(20)) {
            let tree = tree();
            let given = query_bits(&tree, &batch, Order::Given, false);
            for order in [Order::Given, Order::Spatial, Order::Auto] {
                prop_assert_eq!(&query_bits(&tree, &batch, order, true), &given);
            }
            let points: Vec<[Real; 4]> = (0..batch.len())
                .rev()
                .map(|i| [batch.x[i], batch.y[i], batch.z[i], batch.depth[i]])
                .collect();
            let reversed = query_bits(&tree, &Batch::new(&points), Order::Given, true);
            let rows: Vec<&[u64]> = reversed.chunks(6).rev().collect();
            let given_rows: Vec<&[u64]> = given.chunks(6).collect();
            // Rows of misses keep their prefill, which follows the row.
            for (i, (row, want)) in rows.iter().zip(&given_rows).enumerate() {
                let prefilled = |row: &[u64], at: usize| {
                    row.iter().enumerate().all(|(c, &v)| {
                        // A no-op under `high_precision`, where `Real` is `f64`.
                        #[allow(clippy::useless_conversion)]
                        let fill = u64::from((-((at * 6 + c) as Real) - 0.25).to_bits());
                        v == fill
                    })
                };
                let j = batch.len() - 1 - i;
                prop_assert!(row == want || (prefilled(row, j) && prefilled(want, i)));
            }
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

    /// An `ni × nj × nk` grid of points `spacing` apart horizontally and
    /// `vertical` apart vertically, k fastest.
    fn grid_points(ni: usize, nj: usize, nk: usize, spacing: f64, vertical: f64) -> Vec<[f64; 3]> {
        (0..ni * nj * nk)
            .map(|idx| {
                let (i, j, k) = (idx / (nj * nk), (idx / nk) % nj, idx % nk);
                [i as f64 * spacing, j as f64 * spacing, k as f64 * vertical]
            })
            .collect()
    }

    /// A deterministic shuffle (Fisher–Yates on a SplitMix64 stream).
    fn shuffled<T: Copy>(points: &[T]) -> Vec<T> {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut points = points.to_vec();
        for i in (1..points.len()).rev() {
            points.swap(i, (next() % (i as u64 + 1)) as usize);
        }
        points
    }

    fn scattered(points: &[[f64; 3]]) -> bool {
        is_scattered(points.len(), |i| points[i])
    }

    #[test]
    fn test_grid_chunks_in_grid_order_are_not_scattered() {
        // As `nzcvm generate` passes a chunk: k fastest, 500 m columns, 200 m
        // levels; shallow and deep, and 11 levels, which divides the
        // sampling stride of the 64 × 64 × 11 chunk.
        for (nk, vertical) in [(11, 200.0), (2, 200.0), (400, 100.0), (1, 0.0)] {
            let grid = grid_points(64, 64, nk, 500.0, vertical);
            assert!(!scattered(&grid), "nk = {nk}");
            assert!(scattered(&shuffled(&grid)), "shuffled, nk = {nk}");
        }
        // i fastest.
        let grid: Vec<_> = grid_points(64, 64, 11, 500.0, 200.0)
            .into_iter()
            .map(|[x, y, z]| [z, y, x])
            .collect();
        assert!(!scattered(&grid));
    }

    #[test]
    fn test_faults_in_strike_order_are_not_scattered() {
        // 200 rows down dip of 500 points along a curved strike.
        let fault: Vec<[f64; 3]> = (0..200 * 500)
            .map(|idx| {
                let (row, t) = ((idx / 500) as f64, (idx % 500) as f64 / 500.0);
                [
                    40_000.0 * t + 30.0 * row,
                    10_000.0 * t * t + 30.0 * row,
                    60.0 * row,
                ]
            })
            .collect();
        assert!(!scattered(&fault));
        assert!(scattered(&shuffled(&fault)));
    }

    #[test]
    fn test_degenerate_batches_are_not_scattered() {
        assert!(!scattered(&[]));
        assert!(!scattered(&[[1.0, 2.0, 3.0]]));
        assert!(!scattered(&vec![[1.0, 2.0, 3.0]; 10_000]));
        assert!(!scattered(&vec![[f64::NAN; 3]; 10_000]));
        // Non-finite points among scattered ones are left out of the mean.
        let mut points = shuffled(&grid_points(20, 20, 20, 1.0, 1.0));
        for p in points.iter_mut().step_by(3) {
            *p = [f64::INFINITY, 0.0, 0.0];
        }
        assert!(scattered(&points));
    }

    /// The automatic order sorts scattered batches from `MIN_SORTED` points
    /// up, and never ordered ones, and the output is the same either way.
    #[test]
    fn test_auto_order_around_the_threshold() {
        let tree = tree();
        let cube: Vec<[Real; 4]> = grid_points(17, 17, 17, 0.5, 0.5)
            .into_iter()
            .map(|[x, y, z]| [x as Real, y as Real, z as Real, z as Real])
            .collect();
        let points = shuffled(&cube);
        for n in [MIN_SORTED - 1, MIN_SORTED, MIN_SORTED + 1] {
            let batch = Batch::new(&points[..n]);
            let order = visit_order(&batch.coordinates(), Order::Auto);
            assert_eq!(order.is_some(), n >= MIN_SORTED, "n = {n}");
            assert!(order.is_none_or(|o| is_permutation(&o, n)));
            let ordered = Batch::new(&cube[..n]);
            assert!(visit_order(&ordered.coordinates(), Order::Auto).is_none());

            let given = query_bits(&tree, &batch, Order::Given, false);
            for hint in [false, true] {
                assert_eq!(query_bits(&tree, &batch, Order::Given, hint), given);
                assert_eq!(query_bits(&tree, &batch, Order::Auto, hint), given);
                assert_eq!(query_bits(&tree, &batch, Order::Spatial, hint), given);
            }
        }
    }

    #[test]
    fn test_explicit_orders() {
        let empty = Batch::new(&[]);
        assert_eq!(
            visit_order(&empty.coordinates(), Order::Spatial),
            Some(vec![])
        );
        let small = Batch::new(&[[1.0; 4], [0.0; 4]]);
        assert_eq!(
            visit_order(&small.coordinates(), Order::Spatial),
            Some(vec![1, 0])
        );
        assert_eq!(visit_order(&small.coordinates(), Order::Auto), None);
        assert_eq!(visit_order(&small.coordinates(), Order::Given), None);
    }
}
