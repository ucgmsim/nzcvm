# Data for Chile

What [NZCVM](https://github.com/ucgmsim/nzcvm) needs to build a velocity model
in Chile:

| Path | Contents |
| --- | --- |
| `models/csn2019_*.zarr` | Tetrahedral meshes of Vp, Vs, density, Qp and Qs |
| `resources/dem.zarr` | Ground elevation every 90 m |
| `resources/vs30.zarr` | Vs30 every 500 m |
| `resources/coastline.wkb.gz` | Land polygons, without islands under 1 km² |

It's all in UTM zone 19S on WGS84 (EPSG:32719), unless you built it with another
`CHILE_CRS`. The DEM and the Vs30 cover the bounding box of the tomography, about
18°S to 46°S, Argentina's side included. The coastline goes a little further.

[`examples/chile.toml`](https://github.com/ucgmsim/nzcvm/blob/master/examples/chile.toml)
builds a model from nothing else.

## Sources and licences

Each layer keeps the terms of its source. If you pass any of them on, pass on
its notice too.

### Tomography

The meshes adapt the velocity models of:

> Potin, B., Barrientos, S. and Ruiz, S. (2024). *Chilean Tomography - CSN
> version - 2019*. Zenodo. <https://doi.org/10.5281/zenodo.13146424>

The authors license it under the
[Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/),
and the meshes are under the same licence. If you use them, cite the dataset
and its article:

> Potin, B., Ruiz, S., Aden-Antoniow, F., Madariaga, R. and Barrientos, S.
> (2024). A Revised Chilean Seismic Catalog from 1982 to Mid-2020.
> *Seismological Research Letters*. <https://doi.org/10.1785/0220240047>

### DEM

The DEM adapts the
[Copernicus GLO-90 DEM](https://doi.org/10.5270/ESA-c5d3d65), whose licence asks
for this notice:

<!-- vale Google.Spacing = NO -->

> produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus
> Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European
> Union and ESA; all rights reserved

<!-- vale Google.Spacing = YES -->

> The organisations in charge of the Copernicus programme by law or by
> delegation do not incur any liability for any use of the Copernicus
> WorldDEM™-90

The licence lets you copy, adapt and distribute it, with both notices. Don't
suggest that the European Union, ESA or the providers of the data endorse what
you do with it. Anyone you pass it to has the same obligations.

### Vs30

The Vs30 is from the USGS global Vs30 map, as the USGS served it in December
2026 (a file of September 2022). It's in the public domain in the United States.
Cite:

> Heath, D. C., Wald, D. J., Worden, C. B., Thompson, E. M. and Smoczyk, G. M.
> (2020). A global hybrid Vs30 map with a topographic slope-based default and
> regional map insets. *Earthquake Spectra*.
> <https://doi.org/10.1177/8755293020911137>

### Coastline

The coastline is the `cl` region of
[`region_geo`](https://github.com/ucgmsim/region_geo), Argentina's side included.
That comes from the Global Islands of the USGS and Esri, in the public domain in
the United States:

> Sayre, R. (2023). *Global Islands*. U.S. Geological Survey data release.
> <https://doi.org/10.5066/P91ZCSGM>

## What NZCVM changed

- Each node of the tomography's original 4 km grids is at its own latitude,
  longitude and depth, projected. Vp and Vs at the nodes are the authors' values.
- Density isn't in the original. It follows Vp by
  [Brocher (2005)](https://doi.org/10.1785/0120050077).
- Qs and Qp aren't either. Qs = 50 Vs (Vs in km/s) and Qp = 2 Qs.
- The original is six separate models. The meshes blend where they overlap.
- The DEM and the Vs30 are interpolated bilinearly. The DEM is positive down, so
  a mountain is negative, and it's 0 m at sea.
- The Vs30 map is 600 m/s over all water. The sea has the Vs30 of the nearest
  land instead, so that the coast isn't blended with it.

## Tomography blocks

| Mesh | Latitudes | Priority |
| --- | --- | --- |
| `csn2019_18_26.zarr` | 18.0°S to 25.2°S | 250 |
| `csn2019_22_30.zarr` | 21.9°S to 30.1°S | 251 |
| `csn2019_26_34.zarr` | 26.1°S to 34.1°S | 252 |
| `csn2019_30_38.zarr` | 30.0°S to 38.1°S | 253 |
| `csn2019_34_42.zarr` | 33.9°S to 42.0°S | 254 |
| `csn2019_38_46.zarr` | 38.0°S to 45.9°S | 255 |

Where two blocks overlap, the weight of the northern one falls from 1 to 0 as a
cosine in latitude across the whole overlap
([Ajala and Persaud 2021](https://doi.org/10.1029/2021JB021915)). Their east and
west edges don't line up. Each also fades over the last 100 km inside its own
sides where the other continues, which avoids a step in velocity there.

Keep all the meshes together. A velocity model loads only the ones it meets, but
a block without its southern neighbour is no longer blended into it.

## Limits

- It's a smooth regional tomography, with no sedimentary basins.
- Outside the blocks there is no model. In places their west edge is only about
  120 km from the coast.
- The DEM and the Vs30 fill a rectangle, so they go further than the blocks do.
- The DEM has no bathymetry.
- The Vs30 comes mostly from topographic slope. It isn't measured.
- The Vs30 map's grid is about 900 m, so 500 m nodes don't add detail.
- Each block goes from 8 km above sea level to about 310 km deep, and takes
  about 7 GB of memory to load and 1.6 GB after that.
- The blocks extend outside UTM zone 19S, where lengths in the projection are up to
  0.4 % too long.
