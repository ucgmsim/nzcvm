# Tomography of Chile

Tetrahedral meshes of Vp, Vs, density, Qp, and Qs under Chile, for
[NZCVM](https://github.com/ucgmsim/nzcvm). They're in UTM zone 19S on WGS84
(EPSG:32719), unless you built them with another `CHILE_CRS`.

## Source and licence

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

## What NZCVM changed

- Each node of the original 4 km grids is at its own latitude, longitude and
  depth, projected. Vp and Vs at the nodes are the authors' values.
- Density isn't in the original. It follows Vp by
  [Brocher (2005)](https://doi.org/10.1785/0120050077).
- Qs and Qp aren't either. Qs = 50 Vs (Vs in km/s) and Qp = 2 Qs.
- The original is six separate models. The meshes blend where they overlap.

## Blocks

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
- Each block goes from 8 km above sea level to about 310 km deep, and takes
  about 7 GB of memory to load and 1.6 GB after that.
- The blocks extend outside UTM zone 19S, where lengths in the projection are up to
  0.4 % too long.
