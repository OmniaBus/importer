# OmniaBus importer

Generates OmniaBus world tiles from open data: OpenStreetMap, elevation models
(Copernicus DEM, national 1 m models), orthophotos and GTFS timetables.

> **Status: early development.** Builds a first v0 tile (terrain + roads + stops) around a transit line.

## Design

All logic lives in the `omniabus_importer` library. The `omniabus-import` CLI is a thin
front end; a graphical front end can be added later on top of the same library
(see ADR 0009 in the `omniabus` repo). Coordinates follow ADR 0007 (WGS84 + local
East-North-Up frames in metres).

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
```

## Usage

```sh
# Cut a region out of a large extract (much faster for repeated runs)
omniabus-import extract --pbf austria-latest.osm.pbf --out linz.osm.pbf --bbox 14.20 48.24 14.40 48.37
# Inspect a line (length, stops, optional height profile from a DEM)
omniabus-import route-info --pbf linz.osm.pbf --ref 38 --operator "Linz Linien" --stops --dem dtm.tif
# Build a tile (format v0: omniabus/docs/formats/tile-v0.md)
omniabus-import build-tile --pbf linz.osm.pbf --dem dtm.tif --ref 38 --operator "Linz Linien" \
    --id linz38-dev --out tiles/linz38-dev
```

Source data is never committed. OpenStreetMap data © OpenStreetMap contributors, ODbL.

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
