"""The coastline segment extraction as it was before vectorising it.

``test_extract_segments.py`` checks
:func:`nzcvm.layers.coastline._extract_segments` against this. The body is the
previous code from ``nzcvm/layers/coastline.py``, unchanged.
"""

import numpy as np
import shapely


def extract_segments(geometry: shapely.Geometry) -> np.ndarray:
    boundary = geometry.boundary
    lines = boundary.geoms if hasattr(boundary, "geoms") else [boundary]

    extracted_segments = []
    for line in lines:
        coords = np.array(line.coords)
        for i in range(len(coords) - 1):
            extracted_segments.append([coords[i], coords[i + 1]])

    return np.array(extracted_segments)
