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
