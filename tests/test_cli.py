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
    ["build-tile", "--pbf", "x", "--ref", "1", "--id", "t", "--out", "o"],  # --dem missing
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


def test_build_tile_end_to_end(town, flat_dem, tmp_path, capsys):
    out = tmp_path / "tile"
    rc = main(["build-tile", "--pbf", town, "--dem", flat_dem, "--ref", "99", "--id", "unit-test",
               "--name", "Testville", "--out", str(out), "--margin", "100"])
    assert rc == 0
    assert (out / "tile.json").exists()
    assert "tile unit-test" in capsys.readouterr().out
    assert json.loads((out / "tile.json").read_text())["name"] == "Testville"


def test_build_tile_with_too_small_dem_fails_unless_allowed(town, tmp_path, capsys):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from conftest import LAT0, LON0
    dem = str(tmp_path / "small.tif")
    # Covers only the western part of the 100 m-margin tile around the fixture line.
    with rasterio.open(dem, "w", driver="GTiff", width=200, height=400, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(LON0 - 0.02, LAT0 + 0.02, 0.0001, 0.0001)) as ds:
        ds.write(np.full((400, 200), 300.0, np.float32), 1)
    args = ["build-tile", "--pbf", town, "--dem", dem, "--ref", "99", "--id", "t", "--margin", "100"]
    assert main([*args, "--out", str(tmp_path / "a")]) == 2
    err = capsys.readouterr().err
    assert "error:" in err and "DEM covers only" in err and not (tmp_path / "a" / "tile.json").exists()
    assert main([*args, "--out", str(tmp_path / "b"), "--min-dem-coverage", "0"]) == 0
    assert "warning:" in capsys.readouterr().err


def test_build_tile_with_too_much_relief_fails_cleanly(town, tmp_path, capsys):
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
    assert main(["build-tile", "--pbf", town, "--dem", dem, "--ref", "99", "--id", "c", "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "error: terrain height range 1500" in err and "2 cm" in err
    assert not (out / "tile.json").exists()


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
