set dotenv-load

# Default resolution
res := "500"
smoothing := "10000.0"
# Basins mesh in depth below the DEM, averaged to their basement's spacing.
construct := "uv run nzcvm basin main"
coastline := "resources/coastline.wkb.gz"
# Topography the models are queried against: the Copernicus DEM on an
# upright NZTM grid, built by `just dem`.
dem := "resources/dem.zarr"
# Topographies the basin surfaces were modelled against. Each basin's depths
# are measured from its own, then follow the Copernicus DEM.
nz_dem := "${NZCVM_DATA_ROOT}/surface/NZ_DEM_HD.h5"
cant_dem := "${NZCVM_DATA_ROOT}/regional/Canterbury/CantDEM.h5"

# Layer bottoms (m) that slice the Banks Peninsula mesh: every 50 m to
# 1150 m, then every 100 m to 2850 m. They give the mesh vertical resolution
# for banks.py, which rewrites rho, vp and vs at every vertex, so those
# constants are placeholders. Qp and Qs outside the taper are kept.
banks_layer_bottoms := `seq -s, 50 50 1150` + "," + `seq -s, 1250 100 2850`

banks:
    if [ ! -d models/BanksPeninsula_GTL.zarr ]; then \
        {{ construct }} ${NZCVM_DATA_ROOT}/regional/BanksPeninsulaVolcanics/BanksPeninsulaVolcanics_outline_WGS84.geojson {{ cant_dem }} ${NZCVM_DATA_ROOT}/regional/BanksPeninsulaVolcanics/BanksPeninsulaVolcanics_basement_WGS84.h5 ${NZCVM_DATA_ROOT}/regional/BanksPeninsulaVolcanics/BanksPeninsulaVolcanics_Miocene_WGS84.h5 --topography {{ dem }} --output models/BanksPeninsula.zarr --priority 44 --model rho=1810,vp=1800,vs=9999000,qp=38,qs=19 --layer-bottoms {{ banks_layer_bottoms }} --no-pad-top --layered; \
        uv run nzcvm/scripts/banks.py; \
        rm -r models/BanksPeninsula.zarr; \
    fi

# Each stack's layers mesh in one run over one triangulation, so the bottom
# of one layer and the top of the next meet exactly.
canterbury:
    @test -d models/CantPaleogene.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Canterbury/Canterbury_outline_WGS84.geojson {{ cant_dem }} {{ cant_dem }} ${NZCVM_DATA_ROOT}/regional/Canterbury/Canterbury_Pliocene_46_WGS84_v8p9p18.h5 ${NZCVM_DATA_ROOT}/regional/Canterbury/Canterbury_Miocene_WGS84.h5 ${NZCVM_DATA_ROOT}/regional/Canterbury/Canterbury_Paleogene_WGS84.h5 ${NZCVM_DATA_ROOT}/regional/Canterbury/Canterbury_basement_WGS84.h5 --topography {{ dem }} \
        --output models/CantQuatenary.zarr --priority 46 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v3_Pliocene_Enforced.fd_modfile \
        --output models/CantPliocene.zarr --priority 47 --model rho=1950,vp=2100,vs=677,qp=67.7,qs=33.85 \
        --output models/CantMiocene.zarr --priority 48 --model rho=2090,vp=2500,vs=984,qp=98.4,qs=49.2 \
        --output models/CantPaleogene.zarr --priority 49 --model rho=2190,vp=2850,vs=1281,qp=128.1,qs=64.05 \
        --smoothing {{ smoothing }} --coastline {{ coastline }}

hanmer:
    @test -d models/Hanmer_Basin.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Hanmer/Hanmer_outline_WGS84_v25p3.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Hanmer/Hanmer_basement_WGS84_v25p3.h5 --topography {{ dem }} --output models/Hanmer_Basin.zarr --priority 41 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

mackenzie:
    @test -d models/Mackenzie.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Mackenzie/Mackenzie_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Mackenzie/Mackenzie_basement_WGS84.h5 --topography {{ dem }} --output models/Mackenzie.zarr --priority 35 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

southland:
    @test -d models/Southland_Basin_1.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Southland/Southland_outline_WGS84_1.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Southland/Southland_basement_WGS84.h5 --topography {{ dem }} --output models/Southland_Basin_1.zarr --priority 10 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile
    @test -d models/Southland_Basin_2.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Southland/Southland_outline_WGS84_2.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Southland/Southland_basement_WGS84.h5 --topography {{ dem }} --output models/Southland_Basin_2.zarr --priority 10 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

west_coast:
    @test -d models/WestCoast.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/WestCoast/WestCoast_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/WestCoast/WestCoast_basement_WGS84.h5 --topography {{ dem }} --output models/WestCoast.zarr --priority 6 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile --smoothing {{ smoothing }} --coastline {{ coastline }}

te_anau:
    @test -d models/TeAnau.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/TeAnau/TeAnau_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/TeAnau/TeAnau_basement_WGS84.h5 --topography {{ dem }} --output models/TeAnau.zarr --priority 9 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

balclutha:
    @test -d models/Balclutha.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Balclutha/Balclutha_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Balclutha/Balclutha_basement_WGS84.h5 --topography {{ dem }} --output models/Balclutha.zarr --priority 29 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

castle_hill:
    @test -d models/CastleHill.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/CastleHill/CastleHill_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/CastleHill/CastleHill_basement_WGS84.h5 --topography {{ dem }} --output models/CastleHill.zarr --priority 3 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

cheviot:
    @test -d models/Cheviot.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Cheviot/Cheviot_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Cheviot/Cheviot_basement_WGS84.h5 --topography {{ dem }} --output models/Cheviot.zarr --priority 42 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

collingwood:
    @for i in 1 2 3; do \
        test -d models/Collingwood${i}.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Collingwood/Collingwood_outline_WGS84_${i}.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Collingwood/Collingwood_basement_WGS84.h5 --topography {{ dem }} --output models/Collingwood${i}.zarr --priority 23 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile ; \
    done

hawkes_bay:
    @for i in 1 2 3 4; do \
        test -d models/HawkesBay${i}.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/HawkesBay/HawkesBay_outline_WGS84_${i}.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/HawkesBay/HawkesBay_basement_WGS84.h5 --topography {{ dem }} --output models/HawkesBay${i}.zarr --priority 21 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile --smoothing {{ smoothing }} --coastline {{ coastline }}; \
    done

southern_hawkes_bay:
    @test -d models/SouthernHawkesBay.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/SouthernHawkesBay/SouthernHawkesBay_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/SouthernHawkesBay/SouthernHawkesBay_basement_WGS84.h5 --topography {{ dem }} --output models/SouthernHawkesBay.zarr --priority 16 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

te_araroa:
    @test -d models/TeAraroa.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/TeAraroa/TeAraroa_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/TeAraroa/TeAraroa_basement_WGS84.h5 --topography {{ dem }} --output models/TeAraroa.zarr --priority 1 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

whangaparoa:
    @test -d models/Whangaparoa.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Whangaparoa/Whangaparoa_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Whangaparoa/Whangaparoa_basement_WGS84.h5 --topography {{ dem }} --output models/Whangaparoa.zarr --priority 13 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

whakatane:
    @test -d models/Whakatane.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Whakatane/Whakatane_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Whakatane/Whakatane_basement_WGS84_v25p8.h5 --topography {{ dem }} --output models/Whakatane.zarr --priority 2 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

napier:
    @for i in 1 2 3 4 5 6; do \
        test -d models/Napier${i}.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Napier/Napier_outline_WGS84_${i}.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Napier/Napier_basement_WGS84.h5 --topography {{ dem }} --output models/Napier${i}.zarr --priority 20 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile --smoothing {{ smoothing }} --coastline {{ coastline }}; \
    done

porirua:
    @for i in 1 2; do \
        test -d models/Porirua${i}.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Porirua/Porirua_outline_WGS84_${i}.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Porirua/Porirua_basement_WGS84.h5 --topography {{ dem }} --output models/Porirua${i}.zarr --priority 18 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile --smoothing {{ smoothing }} --coastline {{ coastline }}; \
    done

queen_charlotte:
    @test -d models/QueenCharlotte.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/QueenCharlotte/QueenCharlotte_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/QueenCharlotte/QueenCharlotte_basement_WGS84_v25p8.h5 --topography {{ dem }} --output models/QueenCharlotte.zarr --priority 4 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

greater_wellington:
    @for i in 1 2 3 4 5 6; do \
        test -d models/GreaterWellington${i}.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/GreaterWellington/GreaterWellington_outline_WGS84_${i}.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/GreaterWellington/GreaterWellington_basement_WGS84.h5 --topography {{ dem }} --output models/GreaterWellington${i}.zarr --priority 19 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile --smoothing {{ smoothing }} --coastline {{ coastline }}; \
    done

ne_otago:
    @for i in 1 2 3 4 5; do \
        test -d models/NE_Otago${i}.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/NE_Otago/NE_Otago_outline_WGS84_${i}.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/NE_Otago/NE_Otago_basement_WGS84.h5 --topography {{ dem }} --output models/NE_Otago${i}.zarr --priority 31 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile ; \
    done

dunedin:
    @test -d models/Dunedin.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Dunedin/Dunedin_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Dunedin/Dunedin_basement_WGS84.h5 --topography {{ dem }} --output models/Dunedin.zarr --priority 28 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile --smoothing {{ smoothing }} --coastline {{ coastline }}

alexandra:
    @test -d models/Alexandra.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Alexandra/Alexandra_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Alexandra/Alexandra_basement_WGS84.h5 --topography {{ dem }} --output models/Alexandra.zarr --priority 33 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

gisborne:
    @test -d models/Gisborne.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Gisborne/Gisborne_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Gisborne/Gisborne_basement_WGS84.h5 --topography {{ dem }} --output models/Gisborne.zarr --priority 17 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

hakataramea:
    @test -d models/Hakataramea.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Hakataramea/Hakataramea_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Hakataramea/Hakataramea_basement_WGS84.h5 --topography {{ dem }} --output models/Hakataramea.zarr --priority 25 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

karamea:
    @test -d models/Karamea.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Karamea/Karamea_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Karamea/Karamea_basement_WGS84.h5 --topography {{ dem }} --output models/Karamea.zarr --priority 24 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

marlborough:
    @test -d models/Marlborough.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Marlborough/Marlborough_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Marlborough/Marlborough_basement_WGS84.h5 --topography {{ dem }} --output models/Marlborough.zarr --priority 40 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

mosgiel:
    @test -d models/Mosgiel.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Mosgiel/Mosgiel_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Mosgiel/Mosgiel_basement_WGS84.h5 --topography {{ dem }} --output models/Mosgiel.zarr --priority 30 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

murchison:
    @test -d models/Murchison.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Murchison/Murchison_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Murchison/Murchison_basement_WGS84.h5 --topography {{ dem }} --output models/Murchison.zarr --priority 27 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

ranfurly:
    @test -d models/Ranfurly.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Ranfurly/Ranfurly_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Ranfurly/Ranfurly_basement_WGS84.h5 --topography {{ dem }} --output models/Ranfurly.zarr --priority 32 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

rarakau:
    @test -d models/Rarakau.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Rarakau/Rarakau_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Rarakau/Rarakau_basement_WGS84.h5 --topography {{ dem }} --output models/Rarakau.zarr --priority 0 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

springs_junction:
    @test -d models/SpringsJunction.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/SpringsJunction/SpringsJunction_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/SpringsJunction/SpringsJunction_basement_WGS84.h5 --topography {{ dem }} --output models/SpringsJunction.zarr --priority 22 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

tolaga_bay:
    @test -d models/TolagaBay.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/TolagaBay/TolagaBay_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/TolagaBay/TolagaBay_basement_WGS84.h5 --topography {{ dem }} --output models/TolagaBay.zarr --priority 8 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

waiapu:
    @test -d models/Waiapu.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Waiapu/Waiapu_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Waiapu/Waiapu_basement_WGS84.h5 --topography {{ dem }} --output models/Waiapu.zarr --priority 7 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

waikato_hauraki:
    @test -d models/WaikatoHauraki.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/WaikatoHauraki/WaikatoHauraki_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/WaikatoHauraki/WaikatoHauraki_basement_WGS84.h5 --topography {{ dem }} --output models/WaikatoHauraki.zarr --priority 37 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

wairarapa:
    @test -d models/Wairarapa.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Wairarapa/Wairarapa_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Wairarapa/Wairarapa_basement_WGS84.h5 --topography {{ dem }} --output models/Wairarapa.zarr --priority 15 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

waitaki:
    @test -d models/Waitaki.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Waitaki/Waitaki_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Waitaki/Waitaki_basement_WGS84.h5 --topography {{ dem }} --output models/Waitaki.zarr --priority 26 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

wakatipu:
    @test -d models/Wakatipu.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Wakatipu/Wakatipu_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Wakatipu/Wakatipu_basement_WGS84.h5 --topography {{ dem }} --output models/Wakatipu.zarr --priority 34 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

wanaka:
    @test -d models/Wanaka.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Wanaka/Wanaka_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Wanaka/Wanaka_basement_WGS84.h5 --topography {{ dem }} --output models/Wanaka.zarr --priority 36 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

westport:
    @test -d models/Westport.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Westport/Westport_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Westport/Westport_basement_WGS84.h5 --topography {{ dem }} --output models/Westport.zarr --priority 5 --model ${NZCVM_DATA_ROOT}/vm1d/Nelson_v1.fd_modfile --smoothing {{ smoothing }} --coastline {{ coastline }}

north_canterbury:
    @test -d models/NorthCanterbury.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/NorthCanterbury/NorthCanterbury_outline_WGS84_v25p8.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/NorthCanterbury/NorthCanterbury_basement_WGS84_v25p8.h5 --topography {{ dem }} --output models/NorthCanterbury.zarr --priority 45 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile

wellington:
    @test -d models/Wellington.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Wellington/Wellington_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Wellington/Wellington_basement_WGS84_v25p5.h5 --topography {{ dem }} --output models/Wellington.zarr --priority 38 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile --smoothing {{ smoothing }} --coastline {{ coastline }}

palmerston_north:
    @test -d models/PalmerstonNorthPliocene.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/PalmerstonNorth/PalmerstonNorth_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/PalmerstonNorth/PalmerstonNorth_pliocenetop_WGS84_v25p8.h5 ${NZCVM_DATA_ROOT}/regional/PalmerstonNorth/PalmerstonNorth_basement_WGS84_v25p8.h5 --topography {{ dem }} \
        --output models/PalmerstonNorth.zarr --priority 11 --model ${NZCVM_DATA_ROOT}/vm1d/PalmerstonNorth_v1.fd_modfile \
        --output models/PalmerstonNorthPliocene.zarr --priority 12 --model rho=2120,vp=2600,vs=1100,qp=110,qs=55 \
        --smoothing {{ smoothing }} --coastline {{ coastline }}

omaio_bay:
    @for i in 1 2 3 4 5; do \
        test -d models/OmaioBay${i}.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/OmaioBay/OmaioBay_outline_WGS84_${i}.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/OmaioBay/OmaioBay_basement_WGS84.h5 --topography {{ dem }} --output models/OmaioBay${i}.zarr --priority 14 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile --smoothing {{ smoothing }} --coastline {{ coastline }}; \
    done

nelson:
    @test -d models/Nelson.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Nelson/Nelson_outline_WGS84.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Nelson/Nelson_basement_WGS84_v25p5.h5 --topography {{ dem }} --output models/Nelson.zarr --priority 39 --model ${NZCVM_DATA_ROOT}/vm1d/Nelson_v1.fd_modfile --smoothing {{ smoothing }} --coastline {{ coastline }}

kaikoura:
    @test -d models/Kaikoura.zarr || {{ construct }} ${NZCVM_DATA_ROOT}/regional/Kaikoura/Kaikoura_outline_WGS84_v25p5.geojson {{ nz_dem }} {{ nz_dem }} ${NZCVM_DATA_ROOT}/regional/Kaikoura/Kaikoura_basement_WGS84_v25p5.h5 --topography {{ dem }} --output models/Kaikoura.zarr --priority 43 --model ${NZCVM_DATA_ROOT}/vm1d/Cant1D_v2.fd_modfile --smoothing {{ smoothing }} --coastline {{ coastline }}

[parallel]
basins: alexandra balclutha banks canterbury castle_hill cheviot collingwood dunedin gisborne greater_wellington hakataramea hanmer hawkes_bay kaikoura karamea mackenzie marlborough mosgiel murchison napier ne_otago nelson north_canterbury omaio_bay palmerston_north porirua queen_charlotte ranfurly rarakau southern_hawkes_bay southland springs_junction te_anau te_araroa tolaga_bay waiapu waikato_hauraki wairarapa waitaki wakatipu wanaka wellington west_coast westport whakatane whangaparoa

tomography := "uv run nzcvm tomography convert"
surface := "uv run --extra raster nzcvm convert-tiff main"

# NZwide 2.2 (Eberhart-Phillips et al. 2020): velocity, Qp and Qs tables on
# one grid, from https://doi.org/10.5281/zenodo.3779523. Checked against the
# record's MD5s.
ep2020_zenodo := "https://zenodo.org/records/3779523/files"
ep2020_cache := "/var/tmp/ep2020"

ep2020_download:
    mkdir -p {{ ep2020_cache }}
    cd {{ ep2020_cache }} && for table in vlnzw2p2dnxyzltln Qpnzw2p2xyzltln Qsnzw2p2xyzltln; do \
        test -f $table.tbl.txt.gz || curl -fsSL -o $table.tbl.txt.gz {{ ep2020_zenodo }}/$table.tbl.txt.gz; \
    done
    cd {{ ep2020_cache }} && printf '%s  %s\n' \
        15fd976ee7e468b601e195676cee1b9e vlnzw2p2dnxyzltln.tbl.txt.gz \
        3de39d3529b4696ab6978f006cfc58ab Qpnzw2p2xyzltln.tbl.txt.gz \
        2cfe70fba5d8a68f9f50d403afd12a4b Qsnzw2p2xyzltln.tbl.txt.gz \
        | md5sum --check --quiet

# The mesh is named after the velocity table's stem, hence ep2020.csv.
ep2020: ep2020_download
    @test -d models/ep2020.zarr || ( \
        gunzip -c {{ ep2020_cache }}/vlnzw2p2dnxyzltln.tbl.txt.gz > {{ ep2020_cache }}/ep2020.csv && \
        {{ tomography }} {{ ep2020_cache }}/ep2020.csv models/ep2020.zarr \
            --qp {{ ep2020_cache }}/Qpnzw2p2xyzltln.tbl.txt.gz \
            --qs {{ ep2020_cache }}/Qsnzw2p2xyzltln.tbl.txt.gz )

# A complete data root for Chile, in chile/: the tomography, and the DEM, the
# Vs30 and the coastline under it. It's apart from models/ and resources/ since
# it's in another CRS, and a velocity model refuses a mix. docs/chile.md holds
# the notices the sources' licences ask for, and goes in the zip. Set CHILE_CRS
# to build it all in UTM zone 18S, EPSG:32718. Needs the AWS CLI and GDAL.
chile_crs := env("CHILE_CRS", "EPSG:32719")
chile_cache := "/var/tmp/chile"
chile_sources := chile_cache / "sources"
csn2019 := chile_cache / "chilean_tomography_csn_version_2019-publication_release"
chile_tool := "uv run --extra raster nzcvm/scripts/chile.py"

# Download a file unless it's there, then check it if there's a SHA-256. It has
# its name only once it's whole, so an interrupted download isn't taken for it.
[private]
fetch file url sha256="":
    mkdir -p $(dirname {{ file }})
    test -f {{ file }} || ( curl -fsSL --retry 5 --retry-all-errors -o {{ file }}.part "{{ url }}" && mv {{ file }}.part {{ file }} )
    test -z "{{ sha256 }}" || echo "{{ sha256 }}  {{ file }}" | sha256sum --check --quiet

# Potin et al. (2024), CC BY 4.0: https://doi.org/10.5281/zenodo.13146424.
chile_tomography_source: (fetch (chile_sources / "csn2019.zip") "https://zenodo.org/records/13146424/files/chilean_tomography_csn_version_2019-publication_release.zip" "bf4c12a2de1239d791b3b76029452e84b5059222530d0fc1b983b9702e848530")
    unzip -qo {{ chile_sources }}/csn2019.zip -d {{ chile_cache }}

chile_models: chile_tomography_source
    mkdir -p chile/models
    @for block in 18_26 22_30 26_34 30_38 34_42 38_46; do \
        test -d chile/models/csn2019_$block.zarr || uv run nzcvm/scripts/csn2019.py {{ csn2019 }} $block chile/models/csn2019_$block.zarr --crs {{ chile_crs }} || exit 1; \
    done
    MODEL_PATH=$(realpath chile/models) uv run pytest -svv tests/test_models.py

# Copernicus GLO-90 tiles over 17°S to 47°S and 61°W to 77°W. GLO-90 has no
# tile where a whole square degree is sea, and the DEM is 0 m there. The bucket's
# own list says which those are. One missing for any other reason stops the
# build: each copy has to succeed, and one SHA-256 covers the tiles' names and MD5s.
chile_dem_tiles := chile_sources / "dem"
chile_dem_sha256 := "dc73eb4e0bbe73af11e30c96b402bcb0cb75abc2cf7f9008ac46802daa5059d2"

chile_dem_source: (fetch (chile_sources / "tileList.txt") "https://copernicus-dem-90m.s3.amazonaws.com/tileList.txt" "e5a5efe088e70506bc1007d22006bdcb09b0ec03177b62f9652363c13f49ed97")
    mkdir -p {{ chile_dem_tiles }}
    tr -d '\r' < {{ chile_sources }}/tileList.txt \
        | grep -E '_S(1[89]|[23][0-9]|4[0-7])_00_W0(6[2-9]|7[0-7])_00_' \
        | xargs -P 8 -I{} sh -c 'test -f {{ chile_dem_tiles }}/{}.tif || aws s3 cp --no-sign-request --only-show-errors s3://copernicus-dem-90m/{}/{}.tif {{ chile_dem_tiles }}/{}.tif'
    cd {{ chile_dem_tiles }} && test "$(LC_ALL=C; export LC_ALL; md5sum *.tif | sha256sum | cut -d' ' -f1)" = {{ chile_dem_sha256 }}

# 90 m, as the tiles are: 30 m would take the zip past the 2 GB a GitHub
# release asset can be.
chile_dem: chile_tomography_source chile_dem_source
    @test -d chile/resources/dem.zarr || ( \
        gdalbuildvrt -q -overwrite {{ chile_cache }}/dem.vrt {{ chile_dem_tiles }}/*.tif && \
        extent=$({{ chile_tool }} extent {{ csn2019 }} 90 --crs {{ chile_crs }}) && \
        gdalwarp -q -overwrite -t_srs {{ chile_crs }} -te $extent -tr 90 90 -r bilinear -et 0 \
            -multi -wo NUM_THREADS=ALL_CPUS -wm 512 \
            -co COMPRESS=DEFLATE -co PREDICTOR=3 -co TILED=YES -co BIGTIFF=YES \
            {{ chile_cache }}/dem.vrt {{ chile_cache }}/dem.tif && \
        {{ surface }} {{ chile_cache }}/dem.tif 1 chile/resources/dem.zarr --flip )

# The land of the USGS and Esri Global Islands (https://doi.org/10.5066/P91ZCSGM),
# simplified to 0.0003 degrees, about 30 m, its resolution. Layer 0 is the
# islands over 1 km², and layer 3 the mainlands. The service writes the same
# polygons differently each time, so there's no checksum. chile.py checks that
# each reply is whole.
islands := "https://services.arcgis.com/v01gqwM5QqNysAAi/arcgis/rest/services/Global_Islands/FeatureServer"
islands_query := "where=1%3D1&geometry=-78,-48,-60,-16&geometryType=esriGeometryEnvelope&inSR=4326&outSR=4326&spatialRel=esriSpatialRelIntersects&outFields=OBJECTID&geometryPrecision=6&maxAllowableOffset=0.0003&f=geojson"
chile_land := (chile_sources / "islands.geojson") + " " + (chile_sources / "mainlands.geojson")

chile_coastline_source: (fetch (chile_sources / "islands.geojson") (islands + "/0/query?" + islands_query)) (fetch (chile_sources / "mainlands.geojson") (islands + "/3/query?" + islands_query))

chile_coastline: chile_coastline_source
    mkdir -p chile/resources
    @test -f chile/resources/coastline.wkb.gz || {{ chile_tool }} coastline {{ chile_land }} chile/resources/coastline.wkb.gz --crs {{ chile_crs }}

# The USGS global Vs30 map, 30 arcseconds (Heath et al. 2020).
chile_vs30_source: (fetch (chile_sources / "global_vs30.grd") "https://apps.usgs.gov/shakemap_geodata/vs30/global_vs30.grd" "b07944c5be332c5a261777d23b3390fe8d5638f25b388b82f5dc1e98c6356011")

chile_vs30: chile_tomography_source chile_coastline_source chile_vs30_source
    @test -d chile/resources/vs30.zarr || {{ chile_tool }} vs30 {{ chile_sources }}/global_vs30.grd {{ csn2019 }} {{ chile_land }} chile/resources/vs30.zarr --crs {{ chile_crs }}

chile: chile_models chile_dem chile_vs30 chile_coastline
    cp docs/chile.md chile/README.md
    rm -f chile.zip
    zip -qr chile.zip chile

models: ep2020 basins
    MODEL_PATH=$(realpath models) uv run pytest -svv tests/test_models.py
    zip -r models.zip models

# Profiles and Vs30/Z1.0/Z2.5 at the observational stations in stations.csv,
# from the models in models/. Extra arguments go to the script, e.g.
# `--all-stations` for the virtual stations too.
sites *args:
    uv run scripts/site_database.py examples/site_database.toml examples/whole_country.toml sites {{ args }}
    zip -r sites.zip sites

# The Vs30 surface on a 300 m NZTM grid. It can't be rebuilt from public data,
# so it is a fixed file in the QuakeCoRE Dropbox folder that holds the VM data,
# checked against its SHA-256. Needs rclone with a remote that reads that
# folder; set DROPBOX_DIR if yours isn't `dropbox:`. Without one, put
# vs30.zarr.zip in resources/ by hand and this recipe checks and unzips it.
dropbox_dir := env("DROPBOX_DIR", "dropbox:/QuakeCoRE/Public/VM Data")
vs30_file := "vs30.zarr.zip"
vs30_sha256 := "93734403716fc140a423bfd03148243fb7798b8614db9c945eb413b2af41bf13"

vs30:
    @test -d resources/vs30.zarr || ( \
        mkdir -p resources && cd resources && \
        ( test -f {{ vs30_file }} || rclone copy "{{ dropbox_dir }}/{{ vs30_file }}" . ) && \
        echo "{{ vs30_sha256 }}  {{ vs30_file }}" | sha256sum --check --quiet && \
        unzip -q {{ vs30_file }} && rm {{ vs30_file }} )

# The same surface from the original Vs30 GeoTIFF, for whoever has it.
vs30_from_tiff:
    @test -d resources/vs30.zarr || {{ surface }} ${VS30_TIFF} 1 resources/vs30.zarr --downsample 3

# Copernicus GLO-30 tiles over New Zealand's main islands, mosaicked and warped
# onto an upright 30 m NZTM raster. Needs the AWS CLI and GDAL. `just dem`
# runs it if the raster is missing.
dem_tiles := "/var/tmp/copernicus"

copernicus_dem:
    mkdir -p {{ dem_tiles }}/tiles
    aws s3 ls --no-sign-request s3://copernicus-dem-30m/ \
        | awk '{print $2}' | tr -d '/' \
        | grep -E '_(S3[5-9]|S4[0-8])_00_(E16[6-9]|E17[0-8])_00_' \
        | xargs -P 8 -I{} aws s3 cp --no-sign-request --only-show-errors \
            s3://copernicus-dem-30m/{}/{}.tif {{ dem_tiles }}/tiles/{}.tif
    gdalbuildvrt -q {{ dem_tiles }}/nz_cop30.vrt {{ dem_tiles }}/tiles/*.tif
    gdalwarp -q -overwrite -t_srs EPSG:2193 -tr 30 30 -tap -r bilinear \
        -multi -wo NUM_THREADS=ALL_CPUS -wm 2048 \
        -co COMPRESS=DEFLATE -co PREDICTOR=3 -co TILED=YES -co BIGTIFF=YES \
        {{ dem_tiles }}/nz_cop30.vrt {{ dem_tiles }}/nz_dem_30m.tif

# The topography, stored as depth (+z down) like every other surface.
dem:
    @test -d {{ dem }} || ( \
        ( test -f {{ dem_tiles }}/nz_dem_30m.tif || {{ just_executable() }} copernicus_dem ) && \
        {{ surface }} {{ dem_tiles }}/nz_dem_30m.tif 1 {{ dem }} --flip )

# New Zealand's land from region_geo (the LINZ 1:50k coastline), in NZTM. The
# box keeps the main islands and the islands near them, and leaves out the
# subantarctic islands.
coastline:
    @test -f {{ coastline }} || uv run --extra coastline nzcvm coastline main {{ coastline }} --bbox 166.0 -47.5 179.0 -34.0

resources: dem vs30 coastline
    rm -f resources.zip
    zip -qr resources.zip resources

pytest:
    SETUPTOOLS_RUST_CARGO_PROFILE=dev uv run --dev pytest -s tests
    SETUPTOOLS_RUST_CARGO_PROFILE=dev uv run --dev pytest --doctest-modules nzcvm/ -v

cargo:
    cargo test
    cargo test --features high_precision
    cargo test --doc

test: pytest cargo

ty:
    uv run ty check nzcvm

ruff:
    uv run ruff format
    uv run ruff check --select I --fix

clippy:
    cargo clippy -- -D warnings

lint: ty ruff clippy

# Layer pipeline benchmarks over the synthetic root, which they build with
# `just synthetic` if it's missing. Extra arguments go to the script, such as
# `-k points` to select benchmarks or `--json base.json` to save the results.
bench *args:
    uv run --dev python benchmarks/benchmark_queries.py {{ args }}

# Rebuild the README fence diagram, docs/images/canterbury_fence.png, from a
# fresh run of examples/canterbury.toml. scripts/canterbury_fence.toml places
# the fences and sets the view. Needs resources/ and models/.
canterbury_fence model="canterbury.zarr":
    uv run nzcvm generate examples/canterbury.toml {{ model }}
    uv run --extra vis scripts/fence_diagram.py scripts/canterbury_fence.toml {{ model }} docs/images/canterbury_fence.png

# ---------------------------------------------------------------------------
# Synthetic data
#
# `just synthetic` builds a self-contained data root from closed-form fields
# (see nzcvm/synthetic.py), small enough to regenerate in seconds and complete
# enough to drive `nzcvm generate`. It needs no NZCVM_DATA_ROOT.
# ---------------------------------------------------------------------------

synthetic_root := "synthetic"
synthetic_cli := "uv run nzcvm synthetic"
convert_surface := "uv run nzcvm surface convert"

# Every input `examples/synthetic.toml` reads.
synthetic: synthetic_dem synthetic_vs30 synthetic_coastline synthetic_models

synthetic_dem:
    {{ synthetic_cli }} dem {{ synthetic_root }}/dem.h5
    {{ convert_surface }} {{ synthetic_root }}/dem.h5 {{ synthetic_root }}/dem.zarr

synthetic_vs30:
    {{ synthetic_cli }} vs30 {{ synthetic_root }}/vs30.h5
    {{ convert_surface }} {{ synthetic_root }}/vs30.h5 {{ synthetic_root }}/vs30.zarr --scalar-key vs30 --no-flip

synthetic_coastline:
    {{ synthetic_cli }} coastline {{ synthetic_root }}/coastline.wkb.gz

synthetic_tomography:
    {{ synthetic_cli }} tomography {{ synthetic_root }}/tomography.csv
    {{ tomography }} {{ synthetic_root }}/tomography.csv {{ synthetic_root }}/models/tomography.zarr

# Priorities mirror the real basin recipes: lower wins over the tomography.
synthetic_basins: synthetic_dem
    {{ synthetic_cli }} profile {{ synthetic_root }}/profile.fd_modfile
    @for basin in gully terrace; do \
        {{ synthetic_cli }} basin $basin {{ synthetic_root }}; \
        {{ construct }} {{ synthetic_root }}/${basin}_outline.geojson {{ synthetic_root }}/dem.h5 {{ synthetic_root }}/dem.h5 {{ synthetic_root }}/${basin}_basement.h5 --topography {{ synthetic_root }}/dem.zarr --output {{ synthetic_root }}/models/${basin}.zarr --priority 1 --model {{ synthetic_root }}/profile.fd_modfile; \
    done

synthetic_models: synthetic_tomography synthetic_basins

clean_synthetic:
    rm -rf {{ synthetic_root }}
