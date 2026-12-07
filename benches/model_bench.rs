use criterion::{
    AxisScale, BenchmarkId, Criterion, PlotConfiguration, criterion_group, criterion_main,
};
use nalgebra::{Point3, Point4};
use ndarray::{Array1, Array2};
use nzcvm::batch::{self, Coordinates};
use nzcvm::mesh::MeshModel;
use nzcvm::model::Interpolated;
use nzcvm::model_tree::{ModelTree, TreeModel, Vertical};
use nzcvm::quality::Quality;
use nzcvm::query::Query;
use nzcvm::real::Real;
use pprof::criterion::{Output, PProfProfiler};
use std::hint::black_box;

fn mock_quality() -> Quality {
    Quality {
        rho: 2500.0,
        vp: 3000.0,
        vs: 1500.0,
        qp: 100.0,
        qs: 50.0,
        alpha: 1.0,
    }
}

fn bench_mesh_queries(c: &mut Criterion) {
    let plot_config = PlotConfiguration::default().summary_scale(AxisScale::Logarithmic);
    let mut group = c.benchmark_group("Mesh_Point_Query");
    group.plot_config(plot_config);

    for size in [160].iter() {
        let n = *size;
        let total_vertices = n * n * n;
        let mesh = grid_mesh(n, 0.0);

        // Each query point gets its own benchmark case.  Summing them inside a
        // single `b.iter` averaged the three together, which is the opposite of
        // isolating spatial bias: a regression affecting only deep-BVH lookups
        // would be diluted by two thirds.
        let queries = [
            ("near_origin", Point3::new(0.1, 0.1, 0.1)),
            (
                "centre",
                Point3::new(n as Real / 2.0, n as Real / 2.0, n as Real / 2.0),
            ),
            (
                "far_corner",
                Point3::new(n as Real - 1.1, n as Real - 1.1, n as Real - 1.1),
            ),
        ];

        for (name, query) in queries {
            group.bench_with_input(
                BenchmarkId::new(name, total_vertices),
                &mesh,
                |b, m: &MeshModel<Interpolated>| {
                    // The result must be black-boxed, not just the input:
                    // discarding it lets LLVM elide the whole lookup, so the
                    // benchmark would happily "pass" if `query` returned `None`
                    // unconditionally.
                    b.iter(|| black_box(m.query(black_box(query))))
                },
            );
        }
    }
    group.finish();
}

/// A regular `n`³ grid mesh with unit spacing, offset by `origin`.
fn grid_mesh(n: usize, origin: Real) -> MeshModel<Interpolated> {
    let vertices = (0..n * n * n)
        .map(|idx| {
            let (i, j, k) = (idx / (n * n), (idx / n) % n, idx % n);
            Point3::new(i as Real, j as Real, k as Real).map(|c| c + origin)
        })
        .collect();
    MeshModel::curvilinear_mesh(
        vertices,
        vec![mock_quality(); n * n * n],
        (n, n, n),
        |i, j, k| k + j * n + i * n * n,
    )
    .unwrap_or_else(|_| panic!("mesh construction failed"))
}

fn tree_model(model: MeshModel<Interpolated>, priority: u8) -> TreeModel {
    let bounds = model.aabb3();
    TreeModel::new(
        model.into_any(),
        priority,
        String::new(),
        Vertical::Elevation,
        bounds,
    )
}

/// A small opaque "basin" over a larger "tomography", the overlap the
/// `ModelTree` blend stops early on. A point in the basin should cost about
/// one basin lookup, not a basin and a tomography lookup.
///
/// The tomography is 48³ (about 0.5M tetrahedra, built in well under a
/// second): large enough that its lookup dominates, small enough to keep
/// this group's setup cheap next to `Mesh_Point_Query`.
fn bench_tree_queries(c: &mut Criterion) {
    let mut group = c.benchmark_group("Tree_Point_Query");
    // The basin spans [10, 29]³ inside the tomography's [0, 47]³.
    let tree = ModelTree::new(vec![
        tree_model(grid_mesh(20, 10.0), 0),
        tree_model(grid_mesh(48, 0.0), 1),
    ]);
    let queries = [
        ("opaque_overlap", Point4::new(20.3, 20.6, 20.2, 0.0)),
        ("background_only", Point4::new(38.3, 38.6, 38.2, 0.0)),
    ];
    for (name, query) in queries {
        group.bench_function(name, |b| {
            b.iter(|| black_box(tree.query(black_box(query), None, 0, 255)))
        });
    }
    group.finish();
}

/// `query_into` over 10^5 points scattered over a 96³ tomography (about
/// 4.4M tetrahedra, too large for cache) with a 24³ basin, visited in the
/// caller's order (`given`) and in Morton order (`sorted`). The tomography
/// must be too large for cache for the order to matter: on an i7-9700 this
/// case measured 111 ms given against 52 ms sorted.
fn bench_batch_queries(c: &mut Criterion) {
    let mut group = c.benchmark_group("Batch_Query");
    group.sample_size(10);
    let tree = ModelTree::new(vec![
        tree_model(grid_mesh(24, 36.0), 0),
        tree_model(grid_mesh(96, 0.0), 1),
    ]);
    // A Weyl sequence: deterministic, and consecutive points are far apart.
    let n = 100_000;
    let along =
        |step: f64| Array1::from_shape_fn(n, |i| (0.5 + 94.0 * (i as f64 * step).fract()) as Real);
    let (x, y, z) = (along(2f64.sqrt()), along(3f64.sqrt()), along(5f64.sqrt()));
    let depth = Array1::<Real>::zeros(n);
    let coords = Coordinates {
        x: x.view(),
        y: y.view(),
        z: z.view(),
        depth: depth.view(),
    };
    let mut out = Array2::<Real>::zeros((n, 6));
    for (name, sort) in [("given", false), ("sorted", true)] {
        group.bench_function(name, |b| {
            b.iter(|| batch::query_into(&tree, out.view_mut(), black_box(&coords), 0, 255, sort))
        });
    }
    black_box(&out);
    group.finish();
}

/// A column of points a tenth of a cell apart down the 48³ tomography, in
/// order as a grid chunk passes them (k varying first): queried one by one
/// (`plain`), and as a batch (`hinted`), whose hint starts each point's
/// search where the point before was found. `scattered` is a batch of as
/// many points spread over the tomography in no order, where the hint
/// should back off and cost next to nothing over `scattered_plain`, the
/// same points one by one.
fn bench_column_queries(c: &mut Criterion) {
    let mut group = c.benchmark_group("Column_Query");
    let tree = ModelTree::new(vec![tree_model(grid_mesh(48, 0.0), 1)]);
    let column: Vec<_> = (0..400)
        .map(|k| Point4::new(20.3, 20.6, 1.05 + 0.1 * k as Real, 0.0))
        .collect();
    let mut state = 1u64;
    let mut coordinate = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        0.5 + (state >> 40) as Real / (1u64 << 24) as Real * 46.0
    };
    let scattered: Vec<_> = (0..400)
        .map(|_| Point4::new(coordinate(), coordinate(), coordinate(), 0.0))
        .collect();
    for (name, points) in [("plain", &column), ("scattered_plain", &scattered)] {
        group.bench_function(name, |b| {
            b.iter(|| {
                for &point in points {
                    black_box(tree.query(black_box(point), None, 0, 255));
                }
            })
        });
    }
    for (name, points) in [("hinted", &column), ("scattered", &scattered)] {
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut query = tree.batch_query();
                for &point in points {
                    black_box(query(black_box(point), None, 0, 255));
                }
            })
        });
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .with_profiler(PProfProfiler::new(500, Output::Flamegraph(None)));
    targets =
        bench_mesh_queries,
        bench_tree_queries,
        bench_batch_queries,
        bench_column_queries,

}

criterion_main!(benches);
