import json
from pathlib import Path

import pytest

from omniabus_importer import __version__
from omniabus_importer.cli import main


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_subcommand_is_required():
    with pytest.raises(SystemExit) as e:
        main([])
    assert e.value.code == 2


@pytest.mark.parametrize("argv", [
    ["route-info", "--pbf", "x.pbf"],  # --ref missing
    ["extract", "--pbf", "x", "--out", "y"],  # --bbox missing
    ["extract", "--pbf", "x", "--out", "y", "--bbox", "1", "2", "3"],  # needs four numbers
    ["build-region", "--pbf", "x", "--geoid-constant", "0", "--ref", "1", "--id", "t", "--out", "o"],  # --dem missing
    ["build-region", "--pbf", "x", "--dem", "d", "--ref", "1", "--id", "t", "--out", "o"],  # geoid missing
    ["build-region", "--pbf", "x", "--dem", "d", "--geoid-constant", "0", "--ref", "1", "--id", "t", "--out", "o",
     "--zoom", "20"],  # zoom out of range
    ["build-region", "--pbf", "x", "--dem", "d", "--geoid-constant", "0", "--ref", "1", "--id", "t", "--out", "o",
     "--buffer-tiles", "-1"],
])
def test_bad_arguments_exit_2(argv):
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2


def test_route_info_prints_summary_and_stops(town, flat_dem, capsys):
    rc = main(["route-info", "--pbf", town, "--ref", "99", "--operator", "Test", "--stops", "--dem", flat_dem])
    out = capsys.readouterr().out
    assert rc == 0
    assert "relation 500: Bus 99: Alpha => Beta" in out
    assert "operator Test Linien, 2 ways, gaps 0" in out
    assert "2 stops" in out
    assert "- Alpha" in out and "- Beta" in out
    assert "height" in out and "ascent" in out  # DEM profile requested


def test_route_info_unknown_ref_returns_1(town, capsys):
    rc = main(["route-info", "--pbf", town, "--ref", "12345"])
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.err.startswith("error: no bus route")


def test_extract_command_writes_file_and_reports_counts(town, tmp_path, capsys):
    out = tmp_path / "cut.osm.pbf"
    rc = main(["extract", "--pbf", town, "--out", str(out), "--bbox", "14.29", "48.29", "14.31", "48.31"])
    captured = capsys.readouterr()
    assert rc == 0 and out.exists()
    assert "wrote" in captured.out and "1 relations" in captured.out
    assert "pass 1/3" in captured.err  # progress goes to stderr, results to stdout


def test_build_region_end_to_end(town, flat_dem, tmp_path, capsys):
    out = tmp_path / "region"
    rc = main(["build-region", "--pbf", town, "--dem", flat_dem, "--geoid-constant", "48", "--ref", "99",
               "--id", "unit-test", "--name", "Testville", "--out", str(out), "--zoom", "17", "--buffer-tiles", "0"])
    assert rc == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["name"] == "Testville" and manifest["grid"]["z"] == 17 and len(manifest["tiles"]) >= 3
    assert "region unit-test" in capsys.readouterr().out


def test_build_region_ground_pilot_options(town, flat_dem, tmp_path, capsys):
    from omniabus_importer.osm_routes import find_routes
    from omniabus_importer.tile_build import region_tiles_for_routes
    pilot = str(region_tiles_for_routes(find_routes(town, "99"), 17, 0)[0])
    out = tmp_path / "region"
    rc = main(["build-region", "--pbf", town, "--dem", flat_dem, "--geoid-constant", "48", "--ref", "99", "--id", "g",
               "--out", str(out), "--zoom", "17", "--buffer-tiles", "0", "--ground-tile", pilot, "--ground-preview"])
    assert rc == 0
    tiles = json.loads((out / "manifest.json").read_text())["tiles"]
    assert "ground.bin" in tiles[pilot]["parts"]
    assert all("ground.bin" not in t["parts"] for k, t in tiles.items() if k != pilot)  # only that tile
    nog = tmp_path / "nog"
    rc = main(["build-region", "--pbf", town, "--dem", flat_dem, "--geoid-constant", "48", "--ref", "99", "--id", "g",
               "--out", str(nog), "--zoom", "17", "--buffer-tiles", "0", "--no-ground"])
    assert rc == 0
    assert all("ground.bin" not in t["parts"] for t in json.loads((nog / "manifest.json").read_text())["tiles"].values())
    rc = main(["build-region", "--pbf", town, "--dem", flat_dem, "--geoid-constant", "48", "--ref", "99", "--id", "g",
               "--out", str(nog), "--zoom", "17", "--buffer-tiles", "0", "--no-ground", "--ground-tile", pilot])
    assert rc == 2 and "ground_tiles needs ground" in capsys.readouterr().err
    rc = main(["build-region", "--pbf", town, "--dem", flat_dem, "--geoid-constant", "48", "--ref", "99", "--id", "g",
               "--out", str(out), "--zoom", "17", "--buffer-tiles", "0", "--ground-tile", "17/1/1"])
    assert rc == 2 and "ground_tiles must be tiles of the region" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        main(["build-region", "--pbf", town, "--dem", flat_dem, "--geoid-constant", "48", "--ref", "99", "--id", "g",
              "--out", str(out), "--ground-tile", "17/x"])
    assert e.value.code == 2 and "z/x/y" in capsys.readouterr().err


def test_build_region_needs_a_geoid(town, flat_dem, tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["build-region", "--pbf", town, "--dem", flat_dem, "--ref", "99", "--id", "x", "--out", str(tmp_path)])
    assert e.value.code == 2
    assert "--geoid" in capsys.readouterr().err


def test_build_region_unknown_line_returns_1(town, flat_dem, tmp_path, capsys):
    assert main(["build-region", "--pbf", town, "--dem", flat_dem, "--geoid-constant", "0", "--ref", "nope",
                 "--id", "x", "--out", str(tmp_path / "x")]) == 1
    assert "error:" in capsys.readouterr().err


def test_build_region_with_too_small_dem_fails_unless_allowed(town, tmp_path, capsys):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from conftest import LAT0, LON0
    dem = str(tmp_path / "small.tif")
    # Starts at LON0 - 0.0055: inside the westernmost z17 tile of the line (x 70740, lon 14.2932..14.2960),
    # so that tile is only partly covered.
    with rasterio.open(dem, "w", driver="GTiff", width=255, height=400, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(LON0 - 0.0055, LAT0 + 0.02, 0.0001, 0.0001)) as ds:
        ds.write(np.full((400, 255), 300.0, np.float32), 1)
    args = ["build-region", "--pbf", town, "--dem", dem, "--geoid-constant", "48", "--ref", "99", "--id", "t",
            "--zoom", "17", "--buffer-tiles", "0"]
    assert main([*args, "--out", str(tmp_path / "a")]) == 2
    err = capsys.readouterr().err
    assert "error:" in err and "covers only" in err and not (tmp_path / "a" / "manifest.json").exists()
    assert main([*args, "--out", str(tmp_path / "b"), "--min-dem-coverage", "0"]) == 0
    assert "warning:" in capsys.readouterr().err and (tmp_path / "b" / "manifest.json").exists()


def test_build_region_with_too_much_relief_fails_cleanly(town, tmp_path, capsys):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from conftest import LAT0, LON0
    dem = str(tmp_path / "cliff.tif")
    data = np.full((400, 400), 300.0, np.float32)
    data[:, 205:] = 1800.0  # a 1500 m wall just east of the fixture origin: beyond int16 x 2 cm
    with rasterio.open(dem, "w", driver="GTiff", width=400, height=400, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(LON0 - 0.02, LAT0 + 0.02, 0.0001, 0.0001)) as ds:
        ds.write(data, 1)
    out = tmp_path / "cliff"
    assert main(["build-region", "--pbf", town, "--dem", dem, "--geoid-constant", "0", "--ref", "99", "--id", "c",
                 "--out", str(out), "--zoom", "15", "--buffer-tiles", "0"]) == 2
    err = capsys.readouterr().err
    assert "error: terrain height range 1500" in err and "2 cm" in err
    assert not (out / "manifest.json").exists()


def test_route_info_warns_when_line_leaves_the_dem(town, tmp_path, capsys):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from conftest import LAT0, LON0
    dem = str(tmp_path / "tiny.tif")
    with rasterio.open(dem, "w", driver="GTiff", width=4, height=4, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(LON0 - 0.0002, LAT0 + 0.0002, 0.0001, 0.0001)) as ds:
        ds.write(np.full((4, 4), 300.0, np.float32), 1)
    assert main(["route-info", "--pbf", town, "--ref", "99", "--operator", "Test", "--dem", dem]) == 0
    assert "warning:" in capsys.readouterr().err
