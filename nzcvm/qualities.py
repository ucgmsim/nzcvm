import math
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import xarray as xr
from mashumaro import DataClassDictMixin
from xarray_dataclasses import AsDataset, Data, DataOptions

from nzcvm import nzcvm as _nzcvm  # ty: ignore[unresolved-import]
from nzcvm.components import Component


@dataclass
class Quality(DataClassDictMixin):
    """Seismic material properties at one point in the velocity model.

    Attributes
    ----------
    rho :
        Density in kg m⁻³.
    vp :
        P-wave velocity in m s⁻¹.
    vs :
        S-wave velocity in m s⁻¹.
    qp :
        P-wave quality factor (attenuation).
    qs :
        S-wave quality factor (attenuation).
    alpha :
        Opacity weight in [0, 1] used for alpha blending when multiple
        models overlap.  A value of 1.0 means the model is fully opaque
        and no lower-priority models contribute.

    Examples
    --------
    >>> q = Quality(rho=2700.0, vp=6000.0, vs=3500.0, qp=200.0, qs=100.0, alpha=1.0)
    >>> str(q)
    '(ρ=2700.00, Vp=6000.00, Vs=3500.00, Qp=200.00, Qs=100.00, ɑ=1.00)'
    """

    rho: float
    vp: float
    vs: float
    qp: float
    qs: float
    alpha: float

    def __str__(self):
        """Return a compact string like ``(ρ=…, Vp=…, Vs=…, Qp=…, Qs=…, ɑ=…)``."""
        return (
            f"(ρ={self.rho:.2f}, Vp={self.vp:.2f}, Vs={self.vs:.2f},"
            f" Qp={self.qp:.2f}, Qs={self.qs:.2f}, ɑ={self.alpha:.2f})"
        )


class Qualities(xr.Dataset):
    """Typed :class:`xarray.Dataset` subclass holding seismic material properties.

    Contains one variable for each :class:`~nzcvm.components.Component`
    (``rho``, ``vp``, ``vs``, ``qp``, ``qs``, ``alpha``) on an ``(i, j, k)``
    grid.
    """

    __slots__ = ()


i = Literal["i"]
j = Literal["j"]
k = Literal["k"]


@dataclass
class QualitiesSchema(AsDataset):
    __dataoptions__ = DataOptions(Qualities)

    rho: Data[tuple[i, j, k], np.float32]
    vp: Data[tuple[i, j, k], np.float32]
    vs: Data[tuple[i, j, k], np.float32]
    qp: Data[tuple[i, j, k], np.float32]
    qs: Data[tuple[i, j, k], np.float32]
    alpha: Data[tuple[i, j, k], np.float32]

    @classmethod
    def from_dataset(cls, dataset: xr.Dataset) -> Qualities:
        """Build a :class:`Qualities` instance from a plain :class:`xarray.Dataset`."""
        return cls.new(**dataset.data_vars)  # ty: ignore[invalid-argument-type]


#: The dims of every component of a :class:`Qualities`, in order.
DIMS: tuple[str, str, str] = ("i", "j", "k")
#: The names of the components of a :class:`Qualities`, in order.
COMPONENTS: tuple[str, ...] = tuple(component.value for component in Component)
_COMPONENT_SET = frozenset(COMPONENTS)


def make_qualities(
    components: Mapping[Any, xr.DataArray | xr.Variable | np.ndarray],
    coords: xr.Coordinates | None = None,
) -> Qualities:
    """Build a :class:`Qualities` cheaply from its six components.

    The layers build a :class:`Qualities` many times per call, so this skips
    the per-call type introspection and the one-at-a-time merging of
    :class:`QualitiesSchema`, which validates external input: 209 µs
    against 2.67 ms for 100 points.  It builds the
    same dataset as ``QualitiesSchema.new(**components)`` when its inputs
    meet the preconditions, and shares their memory.

    Parameters
    ----------
    components :
        One array for each :class:`~nzcvm.components.Component`, by name.
        Each is a :class:`xarray.DataArray` or :class:`xarray.Variable` on
        :data:`DIMS`, in that order, or a 3-D :class:`numpy.ndarray` laid
        out on them.  All have the same shape and, as the schema expects,
        ``float32`` values; it casts any others, which copies them.  Any
        coordinate that more than one of the data arrays has is the same in
        each.
    coords :
        Coordinates of the result, on :data:`DIMS`.  When omitted, the
        result takes every coordinate of the data arrays among the
        components.

    Returns
    -------
    Qualities
        The components, in :class:`~nzcvm.components.Component` order, with
        each array's attributes and no dataset attributes.

    Raises
    ------
    ValueError
        If the components aren't exactly the six components, or one isn't on
        :data:`DIMS`.
    """
    if components.keys() != _COMPONENT_SET:
        raise ValueError(
            f"Qualities needs exactly the components {list(COMPONENTS)}; "
            f"got {sorted(components)}"
        )
    variables = {}
    coord_variables: dict[Hashable, xr.Variable] = {}
    indexes: dict[Hashable, xr.Index] = {}
    for name in COMPONENTS:
        array = components[name]
        if isinstance(array, xr.DataArray):
            if coords is None:
                for coord_name, coord in array.coords.variables.items():
                    coord_variables.setdefault(coord_name, coord)
                for index_name, index in array.xindexes.items():
                    indexes.setdefault(index_name, index)
            array = array.variable
        elif not isinstance(array, xr.Variable):
            array = xr.Variable(DIMS, array)
        if array.dims != DIMS:
            raise ValueError(f"Component {name} is on {array.dims}, not {DIMS}")
        if array.dtype != np.float32:
            array = array.astype(np.float32)
        variables[name] = array
    if coords is None:
        coords = xr.Coordinates(coord_variables, indexes=indexes)
    return Qualities(variables, coords=coords)


def template_like(arr: xr.DataArray) -> xr.Dataset:
    return xr.Dataset({component: arr for component in list(Component)})


#: Points that :func:`blend` blends at once, which bounds its scratch memory
#: to a few MB.  It takes whole rows along ``i``, so a block may be larger.
BLEND_BLOCK = 1 << 16
#: Fraction of a block's points above which :func:`blend` blends the whole
#: block and writes it through the mask, rather than gathering the masked
#: points to blend them alone.  On 1e5 points, gathering a 5% mask takes
#: 1.0 ms against 3.5 ms to blend them all.  A half, between the two, is
#: not tuned further.
DENSE_MASK = 0.5


def _component_arrays(dataset: xr.Dataset, writable: bool = False) -> list[np.ndarray]:
    """The component arrays of *dataset* on :data:`DIMS`, in component order.

    Each array is the variable's own memory, or a view of it, so writing into
    it writes into *dataset*.
    """
    arrays = []
    for name in COMPONENTS:
        variable = dataset.variables[name]
        if variable.dims != DIMS:
            variable = variable.transpose(*DIMS)
        array = variable.data
        if writable and not isinstance(array, np.ndarray):
            raise TypeError(
                f"Can't blend into {name}, which isn't held in a NumPy array."
            )
        arrays.append(np.asarray(array))
    return arrays


def _stack(arrays: list[np.ndarray], where: np.ndarray | None = None) -> np.ndarray:
    """Stack the components into the ``(n, 6)`` rows that ``blend_many`` takes.

    The stack contains every point of the arrays, in C order, or with
    *where* only the points where it's true.
    """
    if where is None:
        stacked = np.empty((*arrays[0].shape, len(arrays)), dtype=np.float32)
        for column, array in enumerate(arrays):
            stacked[..., column] = array
        return stacked.reshape(-1, len(arrays))
    stacked = np.empty((np.count_nonzero(where), len(arrays)), dtype=np.float32)
    for column, array in enumerate(arrays):
        stacked[:, column] = array[where]
    return stacked


def blend(
    lhs: Qualities,
    rhs: Qualities,
    out: Qualities | None = None,
    where: np.ndarray | None = None,
) -> Qualities:
    """Alpha-composite *lhs* (foreground) over *rhs* (background).

    Parameters
    ----------
    lhs :
        Foreground qualities.
    rhs :
        Background qualities, on the same points as *lhs*.
    out :
        Optional existing :class:`Qualities` dataset to write results into
        in-place.  When provided it's also the return value.  It may be
        *lhs* or *rhs* itself.
    where :
        Optional boolean array broadcastable to the qualities shape.  When
        supplied, the blend writes only where the mask is ``True`` and leaves
        every other position in *out* alone.  Requires *out*.

    Returns
    -------
    Qualities
        Alpha-composited result, or *out* if provided.

    Raises
    ------
    ValueError
        If *lhs*, *rhs* and *out* aren't all the same shape.

    Notes
    -----
    The blend runs on blocks of about :data:`BLEND_BLOCK` points.  In each
    block it blends only the points where *where* is true, unless more than
    :data:`DENSE_MASK` of them are, when it blends them all and writes only
    the masked ones.  Each point blends alone, so the choice doesn't change
    the result.
    """
    # Straight on the arrays, in blocks, rather than through xr.concat and
    # apply_ufunc: 91 µs against 6.2 ms for 100 points, and 3.5 ms against
    # 11 ms for 1e5, with scratch memory bounded by the block.
    if out is None:
        where = None
        coords = xr.merge(
            [lhs.coords.to_dataset(), rhs.coords.to_dataset()], join="exact"
        ).coords
        shape = tuple(lhs.sizes[dim] for dim in DIMS)
        out = make_qualities(
            {name: np.empty(shape, dtype=np.float32) for name in COMPONENTS}, coords
        )
    lhs_arrays = _component_arrays(lhs)
    rhs_arrays = _component_arrays(rhs)
    out_arrays = _component_arrays(out, writable=True)
    shape = out_arrays[0].shape
    for array in (*lhs_arrays, *rhs_arrays, *out_arrays):
        if array.shape != shape:
            raise ValueError(
                f"Can't blend qualities of shape {array.shape} into {shape}."
            )
    mask = (
        None if where is None else np.broadcast_to(np.asarray(where, dtype=bool), shape)
    )

    # Whole rows along i, so each block is a view of every array.
    row = math.prod(shape[1:])
    rows = max(1, BLEND_BLOCK // max(1, row))
    for start in range(0, shape[0], rows):
        block = slice(start, start + rows)
        lhs_block = [array[block] for array in lhs_arrays]
        rhs_block = [array[block] for array in rhs_arrays]
        out_block = [array[block] for array in out_arrays]
        where_block = None if mask is None else mask[block]
        size = out_block[0].size
        count = size if where_block is None else np.count_nonzero(where_block)
        if count == 0:
            continue
        if where_block is None or count > DENSE_MASK * size:
            blended = _nzcvm.blend_many(_stack(lhs_block), _stack(rhs_block))
            blended = blended.reshape(*out_block[0].shape, len(out_block))
            for column, array in enumerate(out_block):
                # A view of the variable's memory, so this writes into it.
                np.copyto(
                    array,
                    blended[..., column],
                    where=True if where_block is None else where_block,
                )
        else:
            blended = _nzcvm.blend_many(
                _stack(lhs_block, where_block), _stack(rhs_block, where_block)
            )
            for column, array in enumerate(out_block):
                # Boolean-mask assignment writes into the array, even a
                # strided view.
                array[where_block] = blended[:, column]
    return out
