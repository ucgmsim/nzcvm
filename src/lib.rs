pub mod barycentric;
pub mod batch;
pub mod blend;
pub mod coastline;
pub mod compact_bvh;
pub mod grid;
pub mod hint;
pub mod mesh;
pub mod model;
pub mod model_tree;
pub mod morton;
pub mod quality;
pub mod query;
pub mod real;
pub mod simplex;
pub mod tin;
mod tree_query;
pub mod von_karman;
use pyo3::prelude::*;

#[pymodule]
mod nzcvm {
    use crate::batch::{self, Coordinates};
    use crate::coastline::{Coastline, Segment};
    use crate::grid::StructuredGrid;
    use crate::mesh::MeshModel;
    use crate::model::{AnyField, DepthProfile, Interpolated, Profiled};
    use crate::model_tree::{ModelTree, TreeModel, Vertical};
    use crate::morton;
    use crate::quality::Quality;
    use crate::query::Query;
    use crate::real::Real;
    use crate::tin::{self, TinSurface};
    use crate::von_karman::{self, Mode};
    use bvh::aabb::Aabb;

    use nalgebra::{Affine3, Matrix4, Point2, Point3, Point4};
    use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array, azip};
    use numpy::{
        IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
        PyReadonlyArray3, PyReadwriteArray2, PyUntypedArrayMethods,
    };
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::pybacked::PyBackedStr;
    use pythonize::pythonize;

    /// Coordinate arrays for a vectorised query.
    ///
    /// Bundles the four `(N,)` coordinate arrays into a single object so that
    /// [`PyModelTree::query_many`] stays under Clippy's argument-count limit.  The object holds no GIL lock — arrays are
    /// borrowed only during the actual query call.
    #[pyclass]
    pub struct QueryCoordinates {
        pub x: Py<PyArray1<Real>>,
        pub y: Py<PyArray1<Real>>,
        pub z: Py<PyArray1<Real>>,
        pub depth: Py<PyArray1<Real>>,
    }

    #[pymethods]
    impl QueryCoordinates {
        /// Create a new ``QueryCoordinates``.
        ///
        /// Parameters
        /// ----------
        /// x, y, z, depth :
        ///     Four 1-D float32 arrays of length *N*: the position, and its
        ///     depth below the topography.
        #[new]
        #[pyo3(signature = (x, y, z, depth))]
        pub fn new(
            x: Py<PyArray1<Real>>,
            y: Py<PyArray1<Real>>,
            z: Py<PyArray1<Real>>,
            depth: Py<PyArray1<Real>>,
        ) -> Self {
            QueryCoordinates { x, y, z, depth }
        }
    }

    /// Parameters controlling a vectorised query (priority range and visiting
    /// order).
    ///
    /// Bundles them into a single object so that [`PyModelTree::query_many`]
    /// has a compact signature.
    #[pyclass(from_py_object)]
    // Not `Copy`: `from_py_object` extracts by calling `.clone()`, which
    // clippy flags as `clone_on_copy` when the type is `Copy`.
    #[derive(Debug, Clone)]
    pub struct QueryParams {
        pub priority_lo: u8,
        pub priority_hi: u8,
        pub sort: bool,
    }

    #[pymethods]
    impl QueryParams {
        /// Create a new ``QueryParams``.
        ///
        /// Parameters
        /// ----------
        /// priority_lo, priority_hi :
        ///     Inclusive priority bounds; only models whose priority falls in
        ///     ``[priority_lo, priority_hi]`` are queried.  Pass ``0, 255`` to
        ///     query all models.
        /// sort :
        ///     Whether to visit the points in Morton order rather than the
        ///     given one. The results are the same either way; only the speed
        ///     differs.
        #[new]
        #[pyo3(signature = (priority_lo, priority_hi, sort=false))]
        pub fn new(priority_lo: u8, priority_hi: u8, sort: bool) -> Self {
            QueryParams {
                priority_lo,
                priority_hi,
                sort,
            }
        }
    }

    /// Python-facing single tetrahedral mesh model.
    ///
    /// Wraps a [`MeshModel`] and exposes query, AABB, name and priority.
    /// Consumed (moved into a [`ModelTree`]) when passed to [`model_tree`].
    #[pyclass]
    pub struct PyMeshModel {
        inner: Option<TreeModel>,
    }

    /// Python-facing velocity model (a compiled [`ModelTree`]).
    #[pyclass]
    pub struct PyModelTree {
        pub inner: ModelTree,
    }

    /// A mesh's vertices and faces.
    type Geometry = (Vec<Point3<Real>>, Vec<[u32; 4]>);

    /// Builds a [`PyMeshModel`] from a mesh's geometry and its quality field.
    ///
    /// Set the options, then finish with the method for the mesh's field,
    /// which consumes the builder:
    ///
    /// ```python
    /// MeshModelBuilder(vertices, faces, priority, "elevation", bounds).name("crust").interpolated(qualities)
    /// ```
    ///
    /// Each field has its own finishing method, so the field types are
    /// defined once, here; the file format's model types map onto them in
    /// Python.  (Constant fields have no file format, so no method.)
    impl<'a, 'py> FromPyObject<'a, 'py> for Vertical {
        type Error = PyErr;

        /// ``"elevation"`` or ``"depth"``, as the mesh file's ``vertical``
        /// attribute spells it.
        fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
            match &*obj.extract::<PyBackedStr>()? {
                "elevation" => Ok(Vertical::Elevation),
                "depth" => Ok(Vertical::Depth),
                other => Err(PyValueError::new_err(format!(
                    "vertical must be 'elevation' or 'depth', got {other:?}"
                ))),
            }
        }
    }

    /// Where a mesh lies, from the mesh file's ``aabb`` attribute:
    /// ``[min_x, min_y, min_z, max_x, max_y, max_z]`` with ``z`` negated
    /// elevation.
    pub struct Bounds(Aabb<Real, 3>);

    impl<'a, 'py> FromPyObject<'a, 'py> for Bounds {
        type Error = PyErr;

        fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
            let [min_x, min_y, min_z, max_x, max_y, max_z] = obj.extract::<[Real; 6]>()?;
            Ok(Bounds(Aabb::with_bounds(
                Point3::new(min_x, min_y, min_z),
                Point3::new(max_x, max_y, max_z),
            )))
        }
    }

    #[pyclass(name = "MeshModelBuilder")]
    pub struct PyMeshModelBuilder {
        /// Taken by the finishing method.
        geometry: Option<Geometry>,
        priority: u8,
        vertical: Vertical,
        bounds: Bounds,
        transform: Option<Affine3<Real>>,
        name: String,
    }

    #[pymethods]
    impl PyMeshModelBuilder {
        /// Start a mesh model.
        ///
        /// Parameters
        /// ----------
        /// vertices :
        ///     ``(N, 3)`` float array of vertex coordinates.
        /// faces :
        ///     ``(M, 4)`` integer array of tetrahedral cell indices.
        /// priority :
        ///     Model priority (lower number = higher priority).
        /// vertical :
        ///     ``"elevation"`` if the vertices' third coordinate is negated
        ///     elevation, or ``"depth"`` if it is depth below the topography.
        /// bounds :
        ///     ``[min_x, min_y, min_z, max_x, max_y, max_z]``, with ``z``
        ///     negated elevation whatever *vertical* is. The model tree
        ///     prunes on it.
        #[new]
        fn new(
            vertices: PyReadonlyArray2<Real>,
            faces: PyReadonlyArray2<usize>,
            priority: u8,
            vertical: Vertical,
            bounds: Bounds,
        ) -> PyResult<Self> {
            let vertices = vertices
                .as_array()
                .axis_iter(Axis(0))
                .map(|a| Point3::new(a[0], a[1], a[2]))
                .collect();
            let faces = faces
                .as_array()
                .axis_iter(Axis(0))
                .map(|a| {
                    let index = |k: usize| u32::try_from(a[k]);
                    Ok([index(0)?, index(1)?, index(2)?, index(3)?])
                })
                .collect::<Result<Vec<[u32; 4]>, std::num::TryFromIntError>>()
                .map_err(|_| PyValueError::new_err("vertex indices must fit in 32 bits"))?;
            Ok(Self {
                geometry: Some((vertices, faces)),
                priority,
                vertical,
                bounds,
                transform: None,
                name: String::new(),
            })
        }

        /// Set the 4×4 world-to-local affine transform.
        fn transform<'py>(
            mut slf: PyRefMut<'py, Self>,
            transform: PyReadonlyArray2<'py, Real>,
        ) -> PyRefMut<'py, Self> {
            slf.transform = Some(Affine3::from_matrix_unchecked(Matrix4::from_iterator(
                transform.as_array().iter().cloned(),
            )));
            slf
        }

        /// Set the human-readable name (empty by default).
        fn name(mut slf: PyRefMut<'_, Self>, name: String) -> PyRefMut<'_, Self> {
            slf.name = name;
            slf
        }

        /// Finish with barycentric interpolation of the ``(N, 6)`` quality of
        /// each vertex.
        fn interpolated(&mut self, qualities: PyReadonlyArray2<Real>) -> PyResult<PyMeshModel> {
            let qualities = qualities
                .as_array()
                .axis_iter(Axis(0))
                .map(Quality::from)
                .collect();
            self.build(Interpolated::new(qualities).into())
        }

        /// Finish with a 1-D depth profile, evaluated at the barycentrically
        /// interpolated depth below the profile's reference surface.
        ///
        /// Parameters
        /// ----------
        /// alpha :
        ///     ``(N,)`` alpha of each vertex.
        /// depth :
        ///     ``(N,)`` depth of each vertex below the reference surface.
        /// tops :
        ///     ``(L,)`` depth of the top of each layer, strictly increasing
        ///     after the first, which is ignored: the first layer extends
        ///     upwards without limit.
        /// layers :
        ///     ``(L, 5)`` ``[rho, vp, vs, qp, qs]`` of each layer.
        fn depth_profile(
            &mut self,
            alpha: PyReadonlyArray1<Real>,
            depth: PyReadonlyArray1<Real>,
            tops: PyReadonlyArray1<Real>,
            layers: PyReadonlyArray2<Real>,
        ) -> PyResult<PyMeshModel> {
            let layers = layers.as_array();
            if layers.ncols() != 5 {
                return Err(PyValueError::new_err(format!(
                    "profile qualities must have 5 columns [rho, vp, vs, qp, qs], got {}",
                    layers.ncols()
                )));
            }
            let layers = layers
                .rows()
                .into_iter()
                .map(|r| Quality {
                    rho: r[0],
                    vp: r[1],
                    vs: r[2],
                    qp: r[3],
                    qs: r[4],
                    alpha: 1.0,
                })
                .collect();
            let profile = DepthProfile::new(&tops.as_array().to_vec(), layers)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let (alpha, depth) = (alpha.as_array(), depth.as_array());
            if alpha.len() != depth.len() {
                return Err(PyValueError::new_err(
                    "depth profile needs one alpha and one depth per vertex",
                ));
            }
            let vertices = depth.iter().zip(alpha).map(|(&d, &a)| [d, a]).collect();
            self.build(Profiled::new(vertices, profile).into())
        }
    }

    impl PyMeshModelBuilder {
        fn build(&mut self, field: AnyField) -> PyResult<PyMeshModel> {
            let name = std::mem::take(&mut self.name);
            let (vertices, faces) = self.geometry.take().ok_or_else(|| {
                PyValueError::new_err("MeshModelBuilder has already built a model")
            })?;
            let model = MeshModel::new(vertices, faces, field, self.transform)
                .map_err(|e| PyValueError::new_err(format!("Model {name:?}: {e}")))?;
            Ok(PyMeshModel {
                inner: Some(TreeModel::new(
                    model,
                    self.priority,
                    name,
                    self.vertical,
                    self.bounds.0,
                )),
            })
        }
    }

    /// Combine one or more [`PyMeshModel`]s into a queryable [`PyModelTree`].
    ///
    /// Each `PyMeshModel` is consumed (its inner data is moved out) so it
    /// cannot be reused after this call.
    ///
    /// # Errors
    ///
    /// Returns `ValueError` if a `PyMeshModel` has already been consumed.
    #[pyfunction]
    pub fn model_tree(py: Python<'_>, mesh_models: Vec<Py<PyMeshModel>>) -> PyResult<PyModelTree> {
        let mut models = Vec::with_capacity(mesh_models.len());
        for m_py in mesh_models {
            let mut m = m_py.borrow_mut(py);
            let model = m.inner.take().ok_or_else(|| {
                PyValueError::new_err(
                    "MeshModel has already been consumed by a previous model_tree() call",
                )
            })?;
            models.push(model);
        }
        Ok(PyModelTree {
            inner: ModelTree::new(models),
        })
    }

    #[pymethods]
    impl PyMeshModel {
        /// Query the mesh model at a single point.
        ///
        /// Returns a dict with keys `rho`, `vp`, `vs`, `qp`, `qs`, `alpha`,
        /// or `None` if the point lies outside this model's region.
        ///
        /// # Errors
        ///
        /// Returns `ValueError` if the model has been consumed by `model_tree()`.
        pub fn query<'py>(
            &self,
            py: Python<'py>,
            x: Real,
            y: Real,
            z: Real,
        ) -> PyResult<Option<Bound<'py, PyAny>>> {
            let inner = self.inner.as_ref().ok_or_else(|| {
                PyValueError::new_err("MeshModel has been consumed by model_tree()")
            })?;
            let pt = Point3::new(x, y, z);
            inner
                .model
                .query(pt, None)
                .map(|q| pythonize(py, &q).map_err(|e| e.into()))
                .transpose()
        }

        /// Return the 3-D axis-aligned bounding box of this mesh model.
        ///
        /// Returns a pair ``(min_xyz, max_xyz)`` of shape-``(3,)`` float32 arrays.
        ///
        /// # Errors
        ///
        /// Returns `ValueError` if the model has been consumed by `model_tree()`.
        #[allow(clippy::type_complexity)]
        pub fn aabb<'py>(
            &self,
            py: Python<'py>,
        ) -> PyResult<(Bound<'py, PyArray1<Real>>, Bound<'py, PyArray1<Real>>)> {
            let inner = self.inner.as_ref().ok_or_else(|| {
                PyValueError::new_err("MeshModel has been consumed by model_tree()")
            })?;
            let b = inner.bounds;
            let min = array![b.min.x, b.min.y, b.min.z];
            let max = array![b.max.x, b.max.y, b.max.z];
            Ok((min.into_pyarray(py), max.into_pyarray(py)))
        }

        /// Human-readable name assigned at construction time.
        ///
        /// # Errors
        ///
        /// Returns `ValueError` if the model has been consumed by `model_tree()`.
        #[getter]
        pub fn name(&self) -> PyResult<String> {
            let inner = self.inner.as_ref().ok_or_else(|| {
                PyValueError::new_err("MeshModel has been consumed by model_tree()")
            })?;
            Ok(inner.name.clone())
        }

        /// Model priority (lower number = higher priority in the tree).
        ///
        /// # Errors
        ///
        /// Returns `ValueError` if the model has been consumed by `model_tree()`.
        #[getter]
        pub fn priority(&self) -> PyResult<u8> {
            let inner = self.inner.as_ref().ok_or_else(|| {
                PyValueError::new_err("MeshModel has been consumed by model_tree()")
            })?;
            Ok(inner.priority)
        }

        /// Return a serialisable Python dict describing this mesh model.
        ///
        /// # Errors
        ///
        /// Returns `ValueError` if the model has been consumed by `model_tree()`.
        pub fn view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
            let inner = self.inner.as_ref().ok_or_else(|| {
                PyValueError::new_err("MeshModel has been consumed by model_tree()")
            })?;
            pythonize(py, &inner.view()).map_err(|e| e.into())
        }
    }

    #[pymethods]
    impl PyModelTree {
        /// Query the velocity model at a single point.
        ///
        /// Only models whose priority falls in `[priority_lo, priority_hi]` contribute.
        /// Use `0, 255` to query all models. `depth` is the point's depth
        /// below the topography, which depth-queried models read in place of
        /// `z`.
        /// Returns a dict `{rho, vp, vs, qp, qs, alpha}` or `None` if outside all models.
        #[allow(clippy::too_many_arguments)]
        pub fn query<'py>(
            &self,
            py: Python<'py>,
            x: Real,
            y: Real,
            z: Real,
            depth: Real,
            priority_lo: u8,
            priority_hi: u8,
        ) -> PyResult<Option<Bound<'py, PyAny>>> {
            let pt = Point4::new(x, y, z, depth);
            self.inner
                .query(pt, None, priority_lo, priority_hi)
                .map(|q| pythonize(py, &q).map_err(|e| e.into()))
                .transpose()
        }

        /// Return the combined 3-D axis-aligned bounding box of all mesh models.
        ///
        /// Returns a pair ``(min_xyz, max_xyz)`` of shape-``(3,)`` float32 arrays.
        pub fn aabb<'py>(
            &self,
            py: Python<'py>,
        ) -> (Bound<'py, PyArray1<Real>>, Bound<'py, PyArray1<Real>>) {
            let b = self.inner.aabb();
            let min = array![b.min.x, b.min.y, b.min.z];
            let max = array![b.max.x, b.max.y, b.max.z];
            (min.into_pyarray(py), max.into_pyarray(py))
        }

        /// Query with BVH traversal statistics (AABB tests, simplex tests, etc.).
        ///
        /// Returns a dict with keys `aabb_tests`, `simplex_tests`, `hit_count`,
        /// `output` (quality dict or `None`), and `elapsed` (nanoseconds).
        pub fn query_stats<'py>(
            &self,
            py: Python<'py>,
            x: Real,
            y: Real,
            z: Real,
            depth: Real,
        ) -> PyResult<Bound<'py, PyAny>> {
            let pt = Point4::new(x, y, z, depth);
            pythonize(py, &self.inner.query_stats(pt)).map_err(|e| e.into())
        }

        /// Return a full diagnostic breakdown listing each model's contribution.
        ///
        /// Returns a dict with keys `contributions` (list of dicts), `output`
        /// (quality dict or `None`), and `termination` (int or `None`).
        pub fn explain<'py>(
            &self,
            py: Python<'py>,
            x: Real,
            y: Real,
            z: Real,
            depth: Real,
        ) -> PyResult<Bound<'py, PyAny>> {
            let pt = Point4::new(x, y, z, depth);
            pythonize(py, &self.inner.query_explain(pt)).map_err(|e| e.into())
        }

        /// Return a serialisable Python dict describing the model tree structure.
        pub fn view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
            let view = self.inner.view();
            pythonize(py, &view).map_err(|e| e.into())
        }

        /// Query the model for many points at once, writing results into a
        /// caller-supplied output buffer (ufunc style).
        ///
        /// Python is responsible for allocating and zeroing `out` before
        /// calling; this avoids the allocation inside Rust and lets the caller
        /// reuse memory across calls.
        ///
        /// # Arguments
        ///
        /// * `out`    – `(N, 6)` float32 array that receives the results
        ///   in-place.  Columns are ordered `[rho, vp, vs, qp, qs, alpha]`.
        ///   Rows for points outside all matching models are left unchanged.
        /// * `coords` – [`QueryCoordinates`] bundling the four `(N,)` float32
        ///   coordinate arrays.
        /// * `params` – priority bounds; use `QueryParams(0, 255)` for all models.
        ///   Its visiting order decides only the speed: see [`batch::query_into`].
        ///
        /// The GIL is released during the hot loop so other Python threads
        /// can run concurrently.
        #[pyo3(signature = (out, coords, params))]
        pub fn query_many(
            &self,
            py: Python<'_>,
            mut out: PyReadwriteArray2<Real>,
            coords: &QueryCoordinates,
            params: QueryParams,
        ) -> PyResult<()> {
            // Borrow all array views while the GIL is held.
            // The views hold no Python token so they are safe to use after detach.
            let x_ro = coords.x.bind(py).readonly();
            let y_ro = coords.y.bind(py).readonly();
            let z_ro = coords.z.bind(py).readonly();
            let depth_ro = coords.depth.bind(py).readonly();
            let xs = x_ro.as_array();
            let ys = y_ro.as_array();
            let zs = z_ro.as_array();
            let depths = depth_ro.as_array();
            let n = xs.len();
            if ys.len() != n || zs.len() != n || depths.len() != n {
                return Err(PyValueError::new_err(format!(
                    "x, y, z, depth must have the same length; got x={}, y={}, z={}, depth={}",
                    n,
                    ys.len(),
                    zs.len(),
                    depths.len(),
                )));
            }
            if out.shape()[0] != n || out.shape()[1] != 6 {
                return Err(PyValueError::new_err(format!(
                    "out must have shape ({n}, 6); got {:?}",
                    out.shape(),
                )));
            }
            let coords = Coordinates {
                x: xs,
                y: ys,
                z: zs,
                depth: depths,
            };
            let buf = out.as_array_mut();
            py.detach(|| {
                batch::query_into(
                    &self.inner,
                    buf,
                    &coords,
                    params.priority_lo,
                    params.priority_hi,
                    params.sort,
                );
            });
            Ok(())
        }

        /// Print a human-readable summary of the model tree to stdout.
        pub fn print_structure(&self) {
            self.inner.pretty_print();
        }
    }

    /// Vectorised Porter-Duff "over" blend of two ``(N, 6)`` quality arrays.
    ///
    /// Each row of *lhs* (foreground) is composited over the corresponding row
    /// of *rhs* (background) using the same ``Quality::blend`` formula used
    /// internally by the BVH query loop.  Column order is
    /// ``[rho, vp, vs, qp, qs, alpha]``.
    ///
    /// Called from ``nzcvm.qualities.blend`` via ``xr.apply_ufunc`` so that
    /// Python / xarray orchestrate the spatial dimensions while the hot loop
    /// runs in Rust with the GIL released.
    #[pyfunction]
    pub fn blend_many<'py>(
        py: Python<'py>,
        lhs: PyReadonlyArray2<Real>,
        rhs: PyReadonlyArray2<Real>,
    ) -> PyResult<Bound<'py, PyArray2<Real>>> {
        let la = lhs.as_array();
        let ra = rhs.as_array();
        let n = la.nrows();
        if ra.nrows() != n {
            return Err(PyValueError::new_err(format!(
                "lhs and rhs must have the same number of rows; got lhs={n}, rhs={}",
                ra.nrows(),
            )));
        }
        if la.ncols() != 6 || ra.ncols() != 6 {
            return Err(PyValueError::new_err(
                "lhs and rhs must each have exactly 6 columns [rho, vp, vs, qp, qs, alpha]",
            ));
        }
        let mut out = Array2::<Real>::zeros((n, 6));
        py.detach(|| {
            azip!((mut o in out.rows_mut(), l in la.rows(), r in ra.rows()) {
                let bq = Quality::from(l).blend(&Quality::from(r));
                o[0] = bq.rho;
                o[1] = bq.vp;
                o[2] = bq.vs;
                o[3] = bq.qp;
                o[4] = bq.qs;
                o[5] = bq.alpha;
            });
        });
        Ok(out.into_pyarray(py))
    }

    /// Morton (Z-order) codes of integer cells.
    ///
    /// Bit ``b`` of ``a[i]`` goes to bit ``3b`` of code ``i``, of ``b[i]`` to
    /// ``3b + 1`` and of ``c[i]`` to ``3b + 2``. Only the low 21 bits of each
    /// coordinate count. See [`crate::morton::encode`].
    ///
    /// Parameters
    /// ----------
    /// a, b, c :
    ///     ``(N,)`` uint64 cell coordinates.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     ``(N,)`` uint64 codes, each below ``2**63``.
    #[pyfunction]
    pub fn morton_encode<'py>(
        py: Python<'py>,
        a: PyReadonlyArray1<u64>,
        b: PyReadonlyArray1<u64>,
        c: PyReadonlyArray1<u64>,
    ) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let (a, b, c) = (a.as_array(), b.as_array(), c.as_array());
        if b.len() != a.len() || c.len() != a.len() {
            return Err(PyValueError::new_err(format!(
                "a, b, c must have the same length; got a={}, b={}, c={}",
                a.len(),
                b.len(),
                c.len(),
            )));
        }
        let mut codes = Array1::<u64>::zeros(a.len());
        py.detach(|| {
            azip!((o in &mut codes, &a in &a, &b in &b, &c in &c) *o = morton::encode([a, b, c]));
        });
        Ok(codes.into_pyarray(py))
    }

    /// Raise ``ValueError`` unless *x*, *y* and *z* share a length.
    fn check_same_length(
        x: ArrayView1<f32>,
        y: ArrayView1<f32>,
        z: ArrayView1<f32>,
    ) -> PyResult<()> {
        if y.len() != x.len() || z.len() != x.len() {
            return Err(PyValueError::new_err(format!(
                "x, y, z must have the same length; got x={}, y={}, z={}",
                x.len(),
                y.len(),
                z.len(),
            )));
        }
        Ok(())
    }

    /// Pair *wavenumbers* with *phases* as modes.
    fn fourier_modes(wavenumbers: ArrayView2<f64>, phases: ArrayView1<f64>) -> PyResult<Vec<Mode>> {
        if wavenumbers.ncols() != 3 || wavenumbers.nrows() != phases.len() {
            return Err(PyValueError::new_err(format!(
                "wavenumbers must be (N, 3) and phases (N,); got {:?} and {:?}",
                wavenumbers.shape(),
                phases.shape(),
            )));
        }
        Ok(wavenumbers
            .rows()
            .into_iter()
            .zip(phases)
            .map(|(k, &phase)| Mode {
                wavenumber: [k[0], k[1], k[2]],
                phase,
            })
            .collect())
    }

    /// A sum of Fourier modes, ``sum_n cos(k_n . x + phi_n)``, at each point.
    ///
    /// Scaled by ``sqrt(2 / N)``, it's a unit-variance random field. It depends
    /// on the position alone, so any split of the points into calls gives the
    /// same values. See [`crate::von_karman`].
    ///
    /// Parameters
    /// ----------
    /// x, y, z :
    ///     ``(P,)`` float32 coordinates in metres.
    /// wavenumbers :
    ///     ``(N, 3)`` float64 wavenumbers in radians per metre.
    /// phases :
    ///     ``(N,)`` float64 phases in radians.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     ``(P,)`` float32 sums.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the arrays' shapes disagree, or a phase may be too large for the
    ///     kernel's cosine (about ``1e15`` radians).
    #[pyfunction]
    pub fn fourier_field<'py>(
        py: Python<'py>,
        x: PyReadonlyArray1<f32>,
        y: PyReadonlyArray1<f32>,
        z: PyReadonlyArray1<f32>,
        wavenumbers: PyReadonlyArray2<f64>,
        phases: PyReadonlyArray1<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let (x, y, z) = (x.as_array(), y.as_array(), z.as_array());
        check_same_length(x, y, z)?;
        let modes = fourier_modes(wavenumbers.as_array(), phases.as_array())?;
        let sums = py
            .detach(|| von_karman::fourier_sums(&modes, x, y, z))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(sums.into_pyarray(py))
    }

    /// Weighted sums of Fourier modes, ``sum_n a_nj cos(k_n . x + phi_n)``, at
    /// each point for each column ``j`` of *amplitudes*.
    ///
    /// Each sum is :func:`fourier_field` with the modes rescaled, from one
    /// cosine per point and mode. See [`crate::von_karman`].
    ///
    /// Parameters
    /// ----------
    /// x, y, z :
    ///     ``(P,)`` float32 coordinates in metres.
    /// wavenumbers :
    ///     ``(N, 3)`` float64 wavenumbers in radians per metre.
    /// phases :
    ///     ``(N,)`` float64 phases in radians.
    /// amplitudes :
    ///     ``(N, J)`` float64 amplitudes, one column per sum.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     ``(P, J)`` float32 sums.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     As :func:`fourier_field`, or if *amplitudes* hasn't one row per mode.
    #[pyfunction]
    pub fn weighted_fourier_field<'py>(
        py: Python<'py>,
        x: PyReadonlyArray1<f32>,
        y: PyReadonlyArray1<f32>,
        z: PyReadonlyArray1<f32>,
        wavenumbers: PyReadonlyArray2<f64>,
        phases: PyReadonlyArray1<f64>,
        amplitudes: PyReadonlyArray2<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (x, y, z) = (x.as_array(), y.as_array(), z.as_array());
        check_same_length(x, y, z)?;
        let modes = fourier_modes(wavenumbers.as_array(), phases.as_array())?;
        let amplitudes = amplitudes.as_array();
        if amplitudes.nrows() != modes.len() {
            return Err(PyValueError::new_err(format!(
                "amplitudes must be (N, J) for N = {} modes; got {:?}",
                modes.len(),
                amplitudes.shape(),
            )));
        }
        let sums = py
            .detach(|| von_karman::weighted_fourier_sums(&modes, amplitudes, x, y, z))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(sums.into_pyarray(py))
    }

    /// A structured grid of Cartesian nodes, interpolated bilinearly.
    ///
    /// See [`crate::grid::StructuredGrid`].
    #[pyclass(name = "StructuredGrid")]
    pub struct PyStructuredGrid {
        inner: StructuredGrid,
    }

    /// Create a [`PyStructuredGrid`] from `(m, n)` NumPy arrays of Cartesian node
    /// coordinates and node values.
    #[pyfunction]
    pub fn structured_grid(
        x: PyReadonlyArray2<f64>,
        y: PyReadonlyArray2<f64>,
        values: PyReadonlyArray2<f64>,
    ) -> PyResult<PyStructuredGrid> {
        StructuredGrid::new(
            x.as_array().to_owned(),
            y.as_array().to_owned(),
            values.as_array().to_owned(),
        )
        .map(|inner| PyStructuredGrid { inner })
        .map_err(PyValueError::new_err)
    }

    /// One surface for [`adaptive_tin`]: the surface's grid, the `(N, 2)`
    /// points to fit it at, the spacing to fit it at along the boundary, and
    /// the vertical tolerance.
    type TinSurfaceArgs<'py> = (
        PyRef<'py, PyStructuredGrid>,
        PyReadonlyArray2<'py, f64>,
        f64,
        f64,
    );

    /// Vertices and triangles returned by [`adaptive_tin`].
    type TinArrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>);

    /// Triangulate a polygon to fit gridded surfaces within vertical tolerances.
    ///
    /// See [`crate::tin::adaptive_tin`].
    ///
    /// Parameters
    /// ----------
    /// boundary :
    ///     ``(B, 2)`` polygon vertices, without repeating the first.
    /// surfaces :
    ///     ``(grid, samples, boundary_spacing, tolerance)`` per surface: the
    ///     surface's ``StructuredGrid``, ``(N, 2)`` positions inside the
    ///     polygon where the TIN must fit it, the spacing of the points along
    ///     the boundary where it must also fit it, and the largest vertical
    ///     error to leave there.
    /// max_edge :
    ///     Optional longest edge length.
    ///
    /// Returns
    /// -------
    /// vertices, triangles :
    ///     ``(V, 2)`` vertex positions and ``(T, 3)`` counter-clockwise vertex
    ///     indices of the triangles inside the polygon.
    #[pyfunction]
    #[pyo3(signature = (boundary, surfaces, max_edge=None))]
    pub fn adaptive_tin<'py>(
        py: Python<'py>,
        boundary: PyReadonlyArray2<'py, f64>,
        surfaces: Vec<TinSurfaceArgs<'py>>,
        max_edge: Option<f64>,
    ) -> PyResult<TinArrays<'py>> {
        let points = |a: ndarray::ArrayView2<f64>| -> Vec<spade::Point2<f64>> {
            a.rows()
                .into_iter()
                .map(|r| spade::Point2::new(r[0], r[1]))
                .collect()
        };
        let boundary = points(boundary.as_array());
        let surfaces: Vec<TinSurface> = surfaces
            .iter()
            .map(|(grid, samples, spacing, tolerance)| {
                TinSurface::new(
                    &grid.inner,
                    &points(samples.as_array()),
                    *spacing,
                    *tolerance,
                )
            })
            .collect();
        let tin = py
            .detach(|| tin::adaptive_tin(&boundary, &surfaces, max_edge))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let vertices = Array2::from_shape_fn((tin.vertices.len(), 2), |(i, k)| {
            let p = tin.vertices[i];
            if k == 0 { p.x } else { p.y }
        });
        let triangles = Array2::from_shape_fn((tin.triangles.len(), 3), |(i, k)| {
            tin.triangles[i][k] as i64
        });
        Ok((vertices.into_pyarray(py), triangles.into_pyarray(py)))
    }

    /// Interpolated values and outside-grid mask returned by
    /// [`PyStructuredGrid::query_many`].
    type QueryManyResult<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<bool>>);

    #[pymethods]
    impl PyStructuredGrid {
        /// Interpolate at one point, returning `(value, outside)`.
        ///
        /// A point outside the grid is clamped onto its edge when `clamp` is
        /// true, and takes NaN otherwise.
        #[pyo3(signature = (x, y, clamp = true))]
        pub fn query(&self, x: f64, y: f64, clamp: bool) -> (f64, bool) {
            self.inner.query(x, y, clamp)
        }

        /// Interpolate at many points, as for [`Self::query`].
        ///
        /// Returns the `(N,)` interpolated values and an `(N,)` boolean mask
        /// of the points outside the grid.
        #[pyo3(signature = (x, y, clamp = true))]
        pub fn query_many<'py>(
            &self,
            py: Python<'py>,
            x: PyReadonlyArray1<f64>,
            y: PyReadonlyArray1<f64>,
            clamp: bool,
        ) -> PyResult<QueryManyResult<'py>> {
            let x = x.as_array();
            let y = y.as_array();
            if x.len() != y.len() {
                return Err(PyValueError::new_err(format!(
                    "x and y must have the same length; got x={}, y={}",
                    x.len(),
                    y.len(),
                )));
            }
            let mut result = Array1::<f64>::zeros(x.len());
            let mut outside = Array1::<bool>::from_elem(x.len(), false);
            py.detach(|| {
                azip!((r in &mut result, o in &mut outside, &px in &x, &py in &y) {
                    (*r, *o) = self.inner.query(px, py, clamp);
                });
            });
            Ok((result.into_pyarray(py), outside.into_pyarray(py)))
        }
    }

    /// Python-facing coastline for signed-distance queries.
    #[pyclass]
    pub struct PyCoastline {
        inner: Coastline,
    }

    /// Build a [`PyCoastline`] from an array of segments.
    ///
    /// # Arguments
    /// * `segments_py` – `(S, 2, 2)` array of segment endpoints, indexed
    ///   `[segment, endpoint, (x, y)]`.  The segments are expected to close
    ///   into one or more rings.
    #[pyfunction]
    pub fn coastline(segments_py: PyReadonlyArray3<Real>) -> PyResult<PyCoastline> {
        let array = segments_py.as_array();
        let shape = array.shape();
        if shape[1] != 2 || shape[2] != 2 {
            return Err(PyValueError::new_err(format!(
                "segments must have shape (S, 2, 2), got ({}, {}, {})",
                shape[0], shape[1], shape[2]
            )));
        }
        let segments = array
            .axis_iter(Axis(0))
            .map(|s| {
                Segment::new(
                    Point2::new(s[[0, 0]], s[[0, 1]]),
                    Point2::new(s[[1, 0]], s[[1, 1]]),
                )
            })
            .collect();
        Ok(PyCoastline {
            inner: Coastline::new(segments),
        })
    }

    #[pymethods]
    impl PyCoastline {
        /// Number of segments in the coastline.
        pub fn __len__(&self) -> usize {
            self.inner.len()
        }

        /// Signed distance from each point to the coastline, negative inside.
        ///
        /// Parameters
        /// ----------
        /// x, y :
        ///     Two 1-D float arrays of the same length.
        ///
        /// Returns
        /// -------
        /// numpy.ndarray
        ///     Distances, negative where the point lies inside the coastline.
        pub fn signed_distance<'py>(
            &self,
            py: Python<'py>,
            x: PyReadonlyArray1<Real>,
            y: PyReadonlyArray1<Real>,
        ) -> PyResult<Bound<'py, PyArray1<Real>>> {
            let x = x.as_array();
            let y = y.as_array();
            if x.len() != y.len() {
                return Err(PyValueError::new_err(format!(
                    "x and y must be the same length, got {} and {}",
                    x.len(),
                    y.len()
                )));
            }
            let mut out = Array1::<Real>::zeros(x.len());
            py.detach(|| self.inner.signed_distance_many(x, y, out.view_mut()));
            Ok(out.into_pyarray(py))
        }
    }

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyMeshModel>()?;
        m.add_class::<PyCoastline>()?;
        m.add_class::<PyModelTree>()?;
        m.add_class::<QueryParams>()?;
        m.add_class::<QueryCoordinates>()?;
        m.add_class::<PyMeshModelBuilder>()?;
        m.add_function(wrap_pyfunction!(coastline, m)?)?;
        m.add_function(wrap_pyfunction!(model_tree, m)?)?;
        m.add_function(wrap_pyfunction!(blend_many, m)?)?;
        m.add_function(wrap_pyfunction!(morton_encode, m)?)?;
        m.add_function(wrap_pyfunction!(fourier_field, m)?)?;
        m.add_function(wrap_pyfunction!(weighted_fourier_field, m)?)?;
        m.add_class::<PyStructuredGrid>()?;
        m.add_function(wrap_pyfunction!(structured_grid, m)?)?;
        m.add_function(wrap_pyfunction!(adaptive_tin, m)?)?;

        Ok(())
    }
}
