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
use nzcvm::von_karman::{self, Mode};
use pprof::criterion::{Output, PProfProfiler};
use proptest::prelude::RngExt;
use proptest::test_runner::{RngAlgorithm, TestRng};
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
                    b.iter(|| black_box(m.query(black_box(query), None)))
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

/// A batch of points a tenth of a cell apart down a column of the 48³
/// tomography, in order as a grid chunk passes them (k varying first),
/// where each point's search starts where the point before was found
/// (`column`); and a batch of as many points spread over the tomography in
/// no order, where that should back off and cost next to nothing
/// (`scattered`).
fn bench_column_queries(c: &mut Criterion) {
    let mut group = c.benchmark_group("Column_Query");
    let tree = ModelTree::new(vec![tree_model(grid_mesh(48, 0.0), 1)]);
    let column: Vec<_> = (0..400)
        .map(|k| Point4::new(20.3, 20.6, 1.05 + 0.1 * k as Real, 0.0))
        .collect();
    // Seeded, so every run benchmarks the same points.
    let mut rng = TestRng::deterministic_rng(RngAlgorithm::ChaCha);
    let mut coordinate = || rng.random_range(0.5..46.5);
    let scattered: Vec<_> = (0..400)
        .map(|_| Point4::new(coordinate(), coordinate(), coordinate(), 0.0))
        .collect();
    for (name, points) in [("column", &column), ("scattered", &scattered)] {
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

/// `fourier_sums` over a 32³ chunk's worth of points at NZTM-sized
/// coordinates, with 1024 modes at wavelengths from 100 m to 10 km, and
/// `weighted_fourier_sums` over the same with four amplitudes a mode, the
/// sums of a field with four depth sections. Throughput is in point-modes,
/// so the reported time per element is the cost of one cosine term. On an
/// i7-9700 the plain sum measured 2.5 ns, against 18 ns with `f64::cos`.
/// The four weighted sums measured 2.9 ns, against 2.6 ns for the plain sum
/// in the same run.
fn bench_fourier_sums(c: &mut Criterion) {
    let mut group = c.benchmark_group("Fourier_Sums");
    group.sample_size(10);
    let mut rng = TestRng::deterministic_rng(RngAlgorithm::ChaCha);
    let modes: Vec<Mode> = (0..1024)
        .map(|_| {
            let wavelength = 10f64.powf(rng.random_range(2.0..4.0));
            let k = std::f64::consts::TAU / wavelength / 3f64.sqrt();
            Mode {
                wavenumber: [k, -k, k],
                phase: rng.random_range(0.0..std::f64::consts::TAU),
            }
        })
        .collect();
    let amplitudes = Array2::from_shape_fn((modes.len(), 4), |_| rng.random_range(0.0..2.0));
    let n = 32 * 32 * 32;
    let mut coordinate = |offset: f32| -> Array1<f32> {
        (0..n)
            .map(|_| offset + rng.random_range(0.0..2e4))
            .collect()
    };
    let (x, y, z) = (coordinate(1.57e6), coordinate(5.18e6), coordinate(0.0));
    group.throughput(criterion::Throughput::Elements((n * modes.len()) as u64));
    group.bench_function("chunk_32_cubed", |b| {
        b.iter(|| {
            von_karman::fourier_sums(black_box(&modes), x.view(), y.view(), z.view()).unwrap()
        })
    });
    group.bench_function("chunk_32_cubed_4_sections", |b| {
        b.iter(|| {
            von_karman::weighted_fourier_sums(
                black_box(&modes),
                amplitudes.view(),
                x.view(),
                y.view(),
                z.view(),
            )
            .unwrap()
        })
    });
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
        bench_fourier_sums,

}

criterion_main!(benches);
