import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import h5py
import matplotlib.figure
import numpy as np
import pytest

from tests.unit.simplemask.partition_helpers import (
    DEEP_VARIANTS,
    LINK_VARIANTS,
    SWUNG,
    case_clash_message,
    deep_links,
    final_chain,
    kernel_meta,
    make_record,
    make_versionless,
    one_line,
    standing_link,
    swung_record,
    symlink_limit,
    with_image,
)
from xpcsviewer.cli import qmap_tools
from xpcsviewer.cli.build_qmap import add_build_qmap_parser
from xpcsviewer.cli.qmap_tools import (
    add_combine_qmap_parser,
    add_qmap_report_parser,
    run_combine_qmap,
    run_qmap_report,
)
from xpcsviewer.simplemask.partition_file import (
    read_partition_file,
    write_partition_file,
)
from xpcsviewer.simplemask.reader import READERS, SUPPORTED_BEAMLINES
from xpcsviewer.simplemask.reader.io_utils import file_ids


def parse(argv):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd")
    add_combine_qmap_parser(sub)
    add_qmap_report_parser(sub)
    return p.parse_args(argv)


def run_combine(argv):
    return run_combine_qmap(parse(argv))


def run_report(argv):
    return run_qmap_report(parse(argv))


def _write(tmp_path, name, **kw):
    path = tmp_path / name
    write_partition_file(make_record(**kw), path)
    return path


@pytest.fixture
def two_files(tmp_path):
    return [
        str(_write(tmp_path, "a.h5", cols=slice(0, 4), n0=2)),
        str(_write(tmp_path, "b.h5", cols=slice(4, 8), n0=3)),
    ]


@pytest.fixture
def incompatible_files(tmp_path, two_files):
    return [
        two_files[0],
        str(_write(tmp_path, "c.h5", cols=slice(4, 8), n0=3, energy_kev=9.0)),
    ]


@pytest.fixture
def saved_file(tmp_path):
    return _write(tmp_path, "q.h5", cols=slice(0, 8), n0=2)


class FakeLoad:
    """Stands in for load_raw_average: records its arguments, returns what a
    1200-frame stack of saved_file's acquisition gives."""

    shape = (8, 8)  # a test that uses a swung 100 x 200 record sets (100, 200)

    def __init__(self, meta, input_paths):
        self.meta, self.input_paths, self.calls = meta, input_paths, []
        self.override = {}  # per-test RawLoad keys

    def __call__(
        self, path, beamline, *, begin_idx=0, num_frames=-1, check_cancelled=None
    ):
        self.calls.append(
            {
                "path": path,
                "beamline": beamline,
                "begin_idx": begin_idx,
                "num_frames": num_frames,
            }
        )
        end = begin_idx + (num_frames or 1200 - begin_idx)
        return {
            "scattering": np.ones(self.shape),
            "metadata": dict(self.meta),
            "metadata_is_placeholder": False,
            "source_path": path,
            "frame_count": 1200,
            "frame_range": (begin_idx, end),
            "frame_note": "",
            "input_paths": self.input_paths,
            "input_ids": (),
            "inputs_complete": True,
            "qmap_result": ({}, {}),
        } | self.override


@pytest.fixture
def fake_load(monkeypatch, tmp_path, saved_file):
    # the second path stands for the metadata sidecar; it is named like an output
    # so a test can aim an output at it
    fake = FakeLoad(
        kernel_meta(read_partition_file(saved_file)),
        (str(tmp_path / "scan.h5"), str(tmp_path / "scan_meta.pdf")),
    )
    monkeypatch.setattr(qmap_tools, "load_raw_average", fake)
    return fake


@pytest.fixture
def spy_render(monkeypatch):
    calls, real = [], qmap_tools.render_partition_report

    def spy(record, output, **kw):
        calls.append(kw)
        return real(record, output, **kw)

    monkeypatch.setattr(qmap_tools, "render_partition_report", spy)
    return calls


def DATASET(tmp_path):
    return ["--dataset", str(tmp_path / "scan.h5"), "--beamline", "APS_8IDI"]


def test_combine_cli(tmp_path, two_files):
    assert run_combine(["combine-qmap", *two_files, "-o", str(tmp_path / "c.h5")]) == 0
    assert read_partition_file(tmp_path / "c.h5").dynamic_num_pts == (5, 1)


def test_combine_cli_requires_output(two_files):
    with pytest.raises(SystemExit) as e:
        parse(["combine-qmap", *two_files])
    assert e.value.code == 2


def test_combine_cli_incompatible(tmp_path, capsys, incompatible_files):
    assert (
        run_combine(["combine-qmap", *incompatible_files, "-o", str(tmp_path / "o.h5")])
        == 1
    )
    assert "energy" in capsys.readouterr().err and not (tmp_path / "o.h5").exists()


def test_combine_cli_never_overwrites_an_input_or_clobbers(tmp_path, two_files, capsys):
    before = Path(two_files[0]).read_bytes()
    assert (
        run_combine(["combine-qmap", *two_files, "-o", two_files[0], "--overwrite"])
        == 1
    )
    assert Path(two_files[0]).read_bytes() == before
    assert "input file" in capsys.readouterr().err
    out = tmp_path / "c.h5"
    out.write_bytes(b"old")
    assert run_combine(["combine-qmap", *two_files, "-o", str(out)]) == 1
    assert out.read_bytes() == b"old"
    assert run_combine(["combine-qmap", *two_files, "-o", str(out), "--overwrite"]) == 0
    assert read_partition_file(out).dynamic_num_pts == (5, 1)


def test_combine_cli_existing_output_names_overwrite(tmp_path, two_files):
    out = tmp_path / "c.h5"
    out.write_bytes(b"old")
    argv = [sys.executable, "-m", "xpcsviewer.cli_main", "combine-qmap", *two_files]
    done = subprocess.run(
        [*argv, "-o", str(out)], capture_output=True, text=True
    )  # the real entry point
    assert done.returncode == 1 and out.read_bytes() == b"old"
    line = [t for t in done.stderr.splitlines() if t.startswith("combine-qmap:")]
    assert len(line) == 1 and str(out) in line[0] and "--overwrite" in line[0]
    assert "replace=True" not in done.stderr


def test_report_default_output_next_to_input(saved_file):
    assert run_report(["qmap-report", str(saved_file)]) == 0
    assert saved_file.with_suffix(".pdf").read_bytes()[:4] == b"%PDF"


def test_report_existing_output_needs_overwrite(saved_file):
    out = saved_file.with_suffix(".pdf")
    out.write_bytes(b"old")
    assert run_report(["qmap-report", str(saved_file)]) == 1
    assert out.read_bytes() == b"old"
    assert run_report(["qmap-report", str(saved_file), "--overwrite"]) == 0
    assert out.read_bytes()[:4] == b"%PDF"


def test_report_dataset_defaults_to_all_frames_and_protects_its_inputs(
    tmp_path, saved_file, fake_load, spy_render
):
    argv = [
        "qmap-report",
        str(saved_file),
        "--dataset",
        str(tmp_path / "scan.h5"),
        "-o",
        str(tmp_path / "r.pdf"),
    ]
    assert run_report(argv) == 0  # no --beamline: the parser default
    assert fake_load.calls == [
        {
            "path": str(tmp_path / "scan.h5"),
            "beamline": "APS_8IDI",
            "begin_idx": 0,
            "num_frames": 0,
        }
    ]
    kw = spy_render[0]
    assert kw["image_registration"] == "registered"
    assert kw["image_note"] == f"{tmp_path / 'scan.h5'}, frames [0, 1200) of 1200"
    assert kw["input_paths"] == [str(saved_file), *fake_load.input_paths]
    assert kw["replace"] is False


def test_report_dataset_range_is_passed_through_and_shown(
    tmp_path, saved_file, fake_load, spy_render
):
    argv = [
        "qmap-report",
        str(saved_file),
        *DATASET(tmp_path),
        "--begin-idx",
        "100",
        "--num-frames",
        "50",
        "-o",
        str(tmp_path / "r.pdf"),
    ]
    assert run_report(argv) == 0
    assert fake_load.calls[0]["begin_idx"] == 100
    assert fake_load.calls[0]["num_frames"] == 50
    assert spy_render[0]["image_note"].endswith("frames [100, 150) of 1200")


def test_report_prints_the_reader_notes(
    tmp_path, saved_file, fake_load, spy_render, capsys
):
    fake_load.override = {"notes": ["n1", "n2"]}
    argv = ["qmap-report", str(saved_file), *DATASET(tmp_path)]
    assert run_report([*argv, "-o", str(tmp_path / "r.pdf")]) == 0
    assert capsys.readouterr().err == "qmap-report: n1. n2\n"


@pytest.mark.parametrize(
    "override,expected",
    [
        # a 2-D source: no range, empty note
        ({"frame_range": None, "frame_count": None}, "single image"),
        # e.g. a Timepix average: the reader's note
        (
            {"frame_range": None, "frame_note": "averaged frame range unknown"},
            "averaged frame range unknown",
        ),
    ],
)
def test_report_prints_the_frame_note_and_never_guesses(
    tmp_path, saved_file, fake_load, spy_render, override, expected
):
    fake_load.override = override
    argv = [
        "qmap-report",
        str(saved_file),
        *DATASET(tmp_path),
        "-o",
        str(tmp_path / "r.pdf"),
    ]
    assert run_report(argv) == 0
    assert spy_render[0]["image_note"] == f"{tmp_path / 'scan.h5'}, {expected}"


@pytest.mark.parametrize("n", ["0", "-1"])
def test_report_num_frames_below_one_is_a_usage_error(
    tmp_path, saved_file, fake_load, n
):
    with pytest.raises(SystemExit) as e:
        parse(
            [
                "qmap-report",
                str(saved_file),
                *DATASET(tmp_path),
                "--num-frames",
                n,
            ]
        )
    assert e.value.code == 2
    assert fake_load.calls == []


def test_report_refuses_to_overwrite_the_raw_metadata_sidecar(
    tmp_path, saved_file, fake_load, capsys
):
    sidecar = Path(fake_load.input_paths[1])
    sidecar.write_bytes(b"sidecar")
    argv = [
        "qmap-report",
        str(saved_file),
        *DATASET(tmp_path),
        "-o",
        str(sidecar),
        "--overwrite",
    ]
    assert run_report(argv) == 1
    assert sidecar.read_bytes() == b"sidecar"
    assert "input file" in capsys.readouterr().err


def test_report_with_registered_swung_dataset(
    tmp_path, fake_load, spy_render
):  # file centre on-image, reader centre unswung
    swung = tmp_path / "s.h5"
    write_partition_file(
        swung_record(make_record(cols=slice(0, 200), n0=2, shape=(100, 200))), swung
    )
    fake_load.meta = dict(SWUNG)
    fake_load.shape = (100, 200)
    argv = [
        "qmap-report",
        str(swung),
        *DATASET(tmp_path),
        "-o",
        str(tmp_path / "r.pdf"),
    ]
    assert run_report(argv) == 0
    assert spy_render[0]["image_registration"] == "registered"


def test_report_unregistered_dataset_refused_unless_accepted(
    tmp_path, saved_file, fake_load, spy_render, capsys
):
    fake_load.meta = fake_load.meta | {"det_dist": 4000.0}
    argv = [
        "qmap-report",
        str(saved_file),
        *DATASET(tmp_path),
        "-o",
        str(tmp_path / "r.pdf"),
    ]
    assert run_report(argv) == 1
    assert "detector_distance_m" in capsys.readouterr().err
    assert not (tmp_path / "r.pdf").exists()
    assert run_report([*argv, "--accept-unregistered-image"]) == 0
    assert spy_render[-1]["image_registration"] == "accepted-unregistered"
    assert "detector_distance_m" in spy_render[-1]["registration_note"]


def test_report_unwritable_directory(tmp_path, saved_file, capsys):
    assert (
        run_report(
            ["qmap-report", str(saved_file), "-o", str(tmp_path / "missing" / "r.pdf")]
        )
        == 1
    )
    assert capsys.readouterr().err.strip() != ""
    assert not list(tmp_path.glob(".*.tmp"))


def test_cli_smoke_subprocess(tmp_path, two_files, saved_file):
    """One successful run per command through the real dispatch; the artifact exists."""
    out = tmp_path / "c.h5"
    rep = tmp_path / "r.pdf"
    for argv, artifact in (
        (["combine-qmap", *two_files, "-o", str(out)], out),
        (["qmap-report", str(saved_file), "-o", str(rep)], rep),
    ):
        done = subprocess.run(
            [sys.executable, "-m", "xpcsviewer.cli_main", *argv], capture_output=True
        )
        assert done.returncode == 0 and artifact.stat().st_size > 0


def test_dispatcher_exit_codes_and_one_line_diagnostics(tmp_path, two_files):
    cases = (
        (["combine-qmap", two_files[0], "-o", str(tmp_path / "c.h5")], 2),
        (["combine-qmap", *two_files, "-o", two_files[0], "--overwrite"], 1),
        (["qmap-report", str(tmp_path / "none.h5")], 1),
        (["qmap-report", two_files[0], "-o", str(tmp_path / "r.svg")], 1),
    )
    for argv, status in cases:
        done = subprocess.run(
            [sys.executable, "-m", "xpcsviewer.cli_main", *argv],
            capture_output=True,
            text=True,
        )
        assert done.returncode == status, (argv, done.stderr)
        line = [t for t in done.stderr.splitlines() if t.startswith(argv[0] + ":")]
        assert len(line) == 1, (argv, done.stderr)


# ----------------------------------------------------------------------------
# Step 3b / 3c: raw-load inputs, the incomplete inventory, links, placeholders
# ----------------------------------------------------------------------------


def _vds_qmap(tmp_path, name="v.h5", cols=slice(0, 8), n0=2):
    """A Q-map whose image is a virtual dataset: its source list is incomplete."""
    path = tmp_path / name
    write_partition_file(with_image(make_record(cols=cols, n0=n0)), path)
    source = tmp_path / f"{path.stem}_source.h5"
    with h5py.File(source, "w") as f:
        f["img"] = np.full((8, 8), 10.0, np.float32)
    with h5py.File(path, "r+") as f:
        del f["/qmap/scattering"]
        layout = h5py.VirtualLayout(shape=(8, 8), dtype="f4")
        layout[...] = h5py.VirtualSource(source.name, "img", shape=(8, 8))
        f["/qmap"].create_virtual_dataset("scattering", layout)
    return path


def _linked(tmp_path, name, backing):
    """A file whose /qmap is an external link to /qmap of ``backing``."""
    path = tmp_path / name
    with h5py.File(path, "w") as f:
        f["/qmap"] = h5py.ExternalLink(Path(backing).name, "/qmap")
    return path


def test_report_bad_suffix_is_checked_before_anything_is_read(
    tmp_path, saved_file, fake_load, monkeypatch
):
    reads = []
    real = qmap_tools.read_partition_with_inputs

    def reader(*a, **kw):
        reads.append(a)
        return real(*a, **kw)

    monkeypatch.setattr(qmap_tools, "read_partition_with_inputs", reader)
    argv = ["qmap-report", str(saved_file), *DATASET(tmp_path), "-o", "r.svg"]
    assert run_report(argv) == 1
    assert reads == [] and fake_load.calls == []


def test_report_existing_output_is_refused_before_the_dataset_is_loaded(
    tmp_path, saved_file, fake_load, capsys
):
    existing = tmp_path / "r.pdf"
    existing.write_bytes(b"old")
    argv = ["qmap-report", str(saved_file), *DATASET(tmp_path), "-o", str(existing)]
    assert run_report(argv) == 1
    assert fake_load.calls == [] and existing.read_bytes() == b"old"
    assert "--overwrite" in capsys.readouterr().err


def test_report_incomplete_raw_load_refuses_overwrite_but_not_a_new_name(
    tmp_path, saved_file, fake_load, capsys
):
    fake_load.override = {"inputs_complete": False}
    existing = tmp_path / "r.pdf"
    existing.write_bytes(b"old")
    base = ["qmap-report", str(saved_file), *DATASET(tmp_path)]
    assert run_report([*base, "-o", str(existing), "--overwrite"]) == 1
    assert "cannot all be determined" in capsys.readouterr().err
    assert existing.read_bytes() == b"old"
    assert run_report([*base, "-o", str(tmp_path / "new.pdf")]) == 0
    assert (tmp_path / "new.pdf").read_bytes()[:4] == b"%PDF"


def test_report_passes_every_input_identity(
    tmp_path, saved_file, fake_load, spy_render
):
    fake_load.override = {"input_ids": ((1, 2),)}
    argv = [
        "qmap-report",
        str(saved_file),
        *DATASET(tmp_path),
        "-o",
        str(tmp_path / "r.pdf"),
    ]
    assert run_report(argv) == 0
    assert spy_render[0]["input_identities"] == [*file_ids([saved_file]), (1, 2)]


def test_report_without_dataset_passes_the_qmap_as_the_only_input(
    tmp_path, saved_file, spy_render
):
    assert (
        run_report(["qmap-report", str(saved_file), "-o", str(tmp_path / "r.pdf")]) == 0
    )
    kw = spy_render[0]
    assert kw["input_paths"] == [str(saved_file)]
    assert kw["input_identities"] == list(file_ids([saved_file]))
    assert kw["scattering"] is None and kw["image_registration"] is None
    assert kw["title"] == "q.h5"


def test_report_renaming_the_qmap_onto_the_report_is_refused_without_dataset(
    tmp_path, saved_file, monkeypatch, capsys
):
    rep = tmp_path / "r.pdf"
    rep.write_bytes(b"old")
    original = saved_file.read_bytes()
    real = qmap_tools.read_partition_with_inputs

    def read_then_rename(*a, **kw):
        found = real(*a, **kw)  # the reader's own post-parse check has passed
        saved_file.replace(rep)
        return found

    monkeypatch.setattr(qmap_tools, "read_partition_with_inputs", read_then_rename)
    assert (
        run_report(["qmap-report", str(saved_file), "-o", str(rep), "--overwrite"]) == 1
    )
    assert (
        rep.read_bytes() == original
    )  # the Q-map, moved there; not replaced by the PDF
    assert "input file" in capsys.readouterr().err


def test_report_vds_qmap_refuses_overwrite_but_not_a_new_name(tmp_path, capsys):
    vds = _vds_qmap(tmp_path)
    existing = tmp_path / "unrelated.pdf"
    existing.write_bytes(b"old")
    assert (
        run_report(["qmap-report", str(vds), "-o", str(existing), "--overwrite"]) == 1
    )
    assert "cannot all be determined" in capsys.readouterr().err
    assert existing.read_bytes() == b"old"
    assert run_report(["qmap-report", str(vds), "-o", str(tmp_path / "new.pdf")]) == 0
    assert (tmp_path / "new.pdf").read_bytes()[:4] == b"%PDF"


def test_combine_vds_input_refuses_overwrite_but_not_a_new_name(
    tmp_path, two_files, capsys
):
    vds = _vds_qmap(tmp_path, "v.h5", cols=slice(0, 4), n0=2)
    other = two_files[1]
    existing = tmp_path / "unrelated.h5"
    existing.write_bytes(b"old")
    argv = ["combine-qmap", str(vds), other, "-o"]
    assert run_combine([*argv, str(existing), "--overwrite"]) == 1
    assert "v.h5" in capsys.readouterr().err
    assert existing.read_bytes() == b"old"
    assert run_combine([*argv, str(tmp_path / "new.h5")]) == 0
    assert read_partition_file(tmp_path / "new.h5").dynamic_num_pts == (5, 1)


def test_unrelated_existing_output_is_replaced_with_overwrite(
    tmp_path, two_files, saved_file
):
    existing = tmp_path / "unrelated.h5"
    existing.write_bytes(b"old")
    assert (
        run_combine(["combine-qmap", *two_files, "-o", str(existing), "--overwrite"])
        == 0
    )
    assert read_partition_file(existing).dynamic_num_pts == (5, 1)
    pdf = tmp_path / "unrelated.pdf"
    pdf.write_bytes(b"old")
    assert (
        run_report(["qmap-report", str(saved_file), "-o", str(pdf), "--overwrite"]) == 0
    )
    assert pdf.read_bytes()[:4] == b"%PDF"


def test_combine_needs_two_inputs_before_any_read(tmp_path, two_files, capsys):
    out = tmp_path / "c.h5"
    assert run_combine(["combine-qmap", two_files[0], "-o", str(out)]) == 2
    assert "needs at least two inputs" in capsys.readouterr().err
    assert not out.exists()
    # a missing single input is still a usage error, not a read error
    assert run_combine(["combine-qmap", str(tmp_path / "none.h5"), "-o", str(out)]) == 2


def test_missing_and_dangling_qmap_objects_exit_1_naming_the_file(
    tmp_path, two_files, capsys
):
    bare = tmp_path / "bare.h5"
    with h5py.File(bare, "w") as f:
        f["other"] = 1
    dangling = _write(tmp_path, "dang.h5", cols=slice(4, 8), n0=3)
    with h5py.File(dangling, "r+") as f:
        del f["/qmap/mask"]
        f["/qmap/mask"] = h5py.ExternalLink("nowhere.h5", "/mask")
    missing = tmp_path / "none.h5"
    for bad in (bare, dangling, missing):
        out = tmp_path / f"c_{bad.stem}.h5"
        assert (
            run_combine(["combine-qmap", two_files[0], str(bad), "-o", str(out)]) == 1
        )
        err = capsys.readouterr().err
        assert bad.name in err and err.count("\n") == 1 and not out.exists()
        rep = tmp_path / f"r_{bad.stem}.pdf"
        assert run_report(["qmap-report", str(bad), "-o", str(rep)]) == 1
        err = capsys.readouterr().err
        assert bad.name in err and err.count("\n") == 1 and not rep.exists()


def test_report_of_the_qmap_over_itself_is_refused(tmp_path, capsys):
    q = _write(
        tmp_path, "q.pdf", cols=slice(0, 8), n0=2
    )  # an HDF5 file named like a report
    before = q.read_bytes()
    assert run_report(["qmap-report", str(q), "-o", str(q), "--overwrite"]) == 1
    assert q.read_bytes() == before
    assert "input file" in capsys.readouterr().err


def test_placeholder_dataset_is_refused_unless_accepted(
    tmp_path, saved_file, fake_load, spy_render, capsys, monkeypatch
):
    fake_load.override = {  # metadata equals the file's
        "metadata_is_placeholder": True,
        "notes": ["no metadata read: why"],
    }
    argv = [
        "qmap-report",
        str(saved_file),
        *DATASET(tmp_path),
        "-o",
        str(tmp_path / "r.pdf"),
    ]
    assert run_report(argv) == 1
    err = capsys.readouterr().err
    assert "--accept-unregistered-image" in err and "no metadata read: why" in err
    assert not (tmp_path / "r.pdf").exists()
    texts: list[str] = []
    real_savefig = matplotlib.figure.Figure.savefig

    def capture(self, target, *a, **kw):
        texts.extend(t.get_text() for t in self.texts)
        return real_savefig(self, target, *a, **kw)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", capture)
    assert run_report([*argv, "--accept-unregistered-image"]) == 0
    kw = spy_render[-1]
    assert kw["image_registration"] == "accepted-unregistered"
    assert kw["registration_note"] == "placeholder metadata"
    assert any(
        "image not registered to partition geometry (placeholder metadata)" in t
        for t in texts
    )


def test_a_qmap_linked_to_the_report_name_is_protected(tmp_path, two_files):
    backing = _write(tmp_path, "backing.pdf", cols=slice(0, 4), n0=2)
    linked = _linked(tmp_path, "q.h5", backing)
    before = backing.read_bytes()
    assert (
        run_report(["qmap-report", str(linked), "-o", str(backing), "--overwrite"]) == 1
    )
    assert backing.read_bytes() == before
    backing_h5 = _write(tmp_path, "backing.h5", cols=slice(0, 4), n0=2)
    linked_h5 = _linked(tmp_path, "l.h5", backing_h5)
    before = backing_h5.read_bytes()
    argv = ["combine-qmap", str(linked_h5), two_files[1], "-o", str(backing_h5)]
    assert run_combine([*argv, "--overwrite"]) == 1
    assert backing_h5.read_bytes() == before


@pytest.mark.parametrize("add_parser", [add_build_qmap_parser, add_qmap_report_parser])
def test_9idd_is_offered_on_the_cli(add_parser):
    parser = add_parser(argparse.ArgumentParser().add_subparsers(dest="cmd"))
    action = next(a for a in parser._actions if a.dest == "beamline")
    assert "APS_9IDD" in READERS
    assert "APS_9IDD" in action.choices
    assert "APS_9IDD" in SUPPORTED_BEAMLINES


def test_parsers_follow_the_reader_registry():
    sub = argparse.ArgumentParser().add_subparsers(dest="cmd")
    parser = add_qmap_report_parser(sub)
    action = next(a for a in parser._actions if a.dest == "beamline")
    assert tuple(action.choices) == SUPPORTED_BEAMLINES


@pytest.mark.parametrize(
    "argv",
    [
        ["qmap-report", "q.h5", "--crop-half-size", "0"],
        ["qmap-report", "q.h5", "--orientation", "square"],
        ["combine-qmap", "a.h5", "b.h5", "-o", "c.h5", "--assume-length-unit", "km"],
    ],
)
def test_bad_option_values_are_usage_errors(argv):
    with pytest.raises(SystemExit) as e:
        parse(argv)
    assert e.value.code == 2


def test_parsers_and_dispatcher_import_without_qt():
    code = (
        "import sys, runpy\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('PySide6', 'pyqtgraph', 'shiboken6'):\n"
        "            raise ImportError('blocked ' + name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import xpcsviewer.cli.qmap_tools, xpcsviewer.cli.build_qmap\n"
        "heavy = [m for m in ('xpcsviewer.simplemask.partition_report',\n"
        "                     'xpcsviewer.simplemask.partition_combine',\n"
        "                     'xpcsviewer.simplemask.raw_file_worker') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
        "sys.argv = ['xpcsviewer', '--help']\n"
        "try:\n"
        "    runpy.run_module('xpcsviewer.cli_main', run_name='__main__')\n"
        "except SystemExit as e:\n"
        "    sys.exit(e.code)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    assert "combine-qmap" in r.stdout and "qmap-report" in r.stdout


@pytest.mark.parametrize("command", ["combine-qmap", "qmap-report"])
def test_interrupt_exits_130(command):
    runner = {"combine-qmap": "run_combine_qmap", "qmap-report": "run_qmap_report"}
    code = (
        "import sys\n"
        "import xpcsviewer.cli.qmap_tools as m\n"
        "def interrupted(args):\n"
        "    raise KeyboardInterrupt\n"
        f"m.{runner[command]} = interrupted\n"
        f"sys.argv = ['xpcsviewer', '{command}', 'x.h5', 'y.h5', '-o', 'z.h5']\n"
        "from xpcsviewer import cli_main\n"
        "cli_main.main()\n"
    )
    if command == "qmap-report":
        code = code.replace("'x.h5', 'y.h5', '-o', 'z.h5'", "'x.h5'")
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 130, r.stderr[-500:]
    assert f"{command}: interrupted" in r.stderr


# ------------------------------------------------- review round 1


def test_report_empty_output_name_is_refused_not_defaulted(
    tmp_path, saved_file, capsys
):
    assert run_report(["qmap-report", str(saved_file), "-o", ""]) == 1
    assert not saved_file.with_suffix(".pdf").exists()
    assert "qmap-report: report file name must end in" in capsys.readouterr().err


@pytest.mark.parametrize("name", [".", "..", "sub/"])
def test_report_input_without_a_derivable_name_exits_one(
    tmp_path, name, capsys, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    assert run_report(["qmap-report", name]) == 1
    err = capsys.readouterr().err
    assert err.startswith("qmap-report: "), err
    assert len(err.strip().splitlines()) == 1, err
    assert list(tmp_path.glob("*.pdf")) == []


def test_report_dot_input_through_the_real_entry_point(tmp_path):
    done = subprocess.run(
        [sys.executable, "-m", "xpcsviewer.cli_main", "qmap-report", "."],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert done.returncode == 1, done.stderr
    assert done.stderr.startswith("qmap-report: ")


# ------------------------------------------------- review round 2


def test_report_empty_dataset_is_refused_through_the_entry_point(tmp_path, saved_file):
    rep = tmp_path / "r.pdf"
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "xpcsviewer.cli_main",
            "qmap-report",
            str(saved_file),
            "--dataset",
            "",
            "-o",
            str(rep),
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1, done.stderr
    assert done.stderr.startswith("qmap-report: "), done.stderr
    assert not rep.exists()


# ------------------------------------------------- review round 3


def _dangling(tmp_path, name):
    """``name`` a symlink to a file that does not exist; returns (link, target)."""
    from tests.unit.simplemask.conftest import symlink_or_skip

    target = tmp_path / f"{name}.target"
    link = tmp_path / name
    symlink_or_skip(link, target)
    return link, target


@pytest.mark.parametrize("spelling", ["/", "/."])
def test_report_destination_spelled_as_a_directory_is_refused(
    tmp_path, saved_file, capsys, spelling
):
    link, target = _dangling(tmp_path, "r.pdf")
    before = sorted(p.name for p in tmp_path.iterdir())
    assert run_report(["qmap-report", str(saved_file), "-o", f"{link}{spelling}"]) == 1
    assert not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert "qmap-report: " in capsys.readouterr().err


@pytest.mark.parametrize("spelling", ["/", "/."])
def test_combine_destination_spelled_as_a_directory_is_refused(
    tmp_path, two_files, capsys, spelling
):
    link, target = _dangling(tmp_path, "c.h5")
    before = sorted(p.name for p in tmp_path.iterdir())
    assert run_combine(["combine-qmap", *two_files, "-o", f"{link}{spelling}"]) == 1
    assert not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert "combine-qmap: " in capsys.readouterr().err


# ------------------------------------------------- review round 6


_LEXICAL_DOTDOT = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Win32 collapses 'name/..' lexically before the file system sees it, so "
    "no walk into 'name' happens",
)


@_LEXICAL_DOTDOT
def test_report_destination_through_a_missing_parent_is_refused(
    tmp_path, saved_file, capsys
):
    link, target = _dangling(tmp_path, "r.pdf")
    before = sorted(p.name for p in tmp_path.iterdir())
    spelled = f"{tmp_path}/missing/../r.pdf"
    assert run_report(["qmap-report", str(saved_file), "-o", spelled]) == 1
    assert not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert "missing" in capsys.readouterr().err


@_LEXICAL_DOTDOT
def test_combine_destination_through_a_missing_parent_is_refused(
    tmp_path, two_files, capsys
):
    link, target = _dangling(tmp_path, "c.h5")
    before = sorted(p.name for p in tmp_path.iterdir())
    spelled = f"{tmp_path}/missing/../c.h5"
    assert run_combine(["combine-qmap", *two_files, "-o", spelled]) == 1
    assert not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert "missing" in capsys.readouterr().err


def test_destinations_with_a_real_parent_still_export(
    tmp_path, saved_file, two_files, monkeypatch
):
    from tests.unit.simplemask.conftest import symlink_or_skip

    (tmp_path / "sub").mkdir()
    (tmp_path / "real").mkdir()
    symlink_or_skip(tmp_path / "linkdir", tmp_path / "real")
    monkeypatch.chdir(tmp_path)
    for out in (
        f"{tmp_path}/sub/../a.pdf",
        f"{tmp_path}/linkdir/b.pdf",
        "sub/../c.pdf",  # a relative path with a real ..
        "d.pdf",  # parent is the working directory
    ):
        assert run_report(["qmap-report", str(saved_file), "-o", out]) == 0, out
    assert run_combine(["combine-qmap", *two_files, "-o", "sub/../c.h5"]) == 0
    for name in ("a.pdf", "c.pdf", "d.pdf", "c.h5"):
        assert (tmp_path / name).stat().st_size > 0
    assert (tmp_path / "real" / "b.pdf").stat().st_size > 0


def _qmap_as(tmp_path, name, kind):
    """A file whose ``/qmap`` is a dataset (kind "dataset") or a soft link to a
    group ("soft") or absent ("missing")."""
    path = tmp_path / name
    with h5py.File(path, "w") as f:
        if kind == "dataset":
            f["qmap"] = np.zeros(3)
        elif kind == "soft":
            f["elsewhere"] = np.zeros(1)  # a soft link to a dataset
            f["qmap"] = h5py.SoftLink("/elsewhere")
        else:
            f.create_group("other")
    return path


@pytest.mark.parametrize("kind", ["dataset", "soft", "missing"])
def test_a_non_group_qmap_is_refused_naming_the_file(tmp_path, two_files, capsys, kind):
    bad = _qmap_as(tmp_path, f"{kind}.h5", kind)
    assert run_report(["qmap-report", str(bad), "-o", str(tmp_path / "r.pdf")]) == 1
    err = capsys.readouterr().err
    assert f"{kind}.h5" in err and "/qmap" in err and "AttributeError" not in err
    assert run_combine(["combine-qmap", two_files[0], str(bad), "-o", "c.h5"]) == 1
    err = capsys.readouterr().err
    assert f"{kind}.h5" in err and "/qmap" in err and "AttributeError" not in err
    assert not (tmp_path / "r.pdf").exists()


@pytest.mark.parametrize("kind", ["dataset", "soft", "missing"])
def test_read_with_inputs_refuses_a_non_group_qmap_naming_the_file(tmp_path, kind):
    from xpcsviewer.simplemask.partition_file import read_partition_with_inputs
    from xpcsviewer.simplemask.utils import PartitionValidationError

    bad = _qmap_as(tmp_path, f"{kind}.h5", kind)
    with pytest.raises(
        PartitionValidationError, match=rf"{kind}\.h5.*/qmap|/qmap.*{kind}\.h5"
    ):
        read_partition_with_inputs(bad)


def test_a_soft_link_to_a_group_qmap_still_reads(tmp_path, saved_file):
    from xpcsviewer.simplemask.partition_file import read_partition_with_inputs

    path = tmp_path / "soft_group.h5"
    with h5py.File(path, "w") as f:
        f.create_group("holder")
        f["holder/qmap"] = h5py.ExternalLink(saved_file.name, "/qmap")
        f["qmap"] = h5py.SoftLink("/holder/qmap")
    record, paths, _, _ = read_partition_with_inputs(path)
    assert record.mask.shape == (8, 8) and str(saved_file) in paths


def test_report_destination_that_is_a_directory_is_refused(
    tmp_path, saved_file, capsys
):
    dest = tmp_path / "r.pdf"
    dest.mkdir()
    argv = ["qmap-report", str(saved_file), "-o", str(dest), "--overwrite"]
    assert run_report(argv) == 1
    assert "is a directory" in capsys.readouterr().err
    assert list(dest.iterdir()) == []


def test_combine_destination_that_is_a_directory_is_refused(
    tmp_path, two_files, capsys
):
    dest = tmp_path / "c.h5"
    dest.mkdir()
    argv = ["combine-qmap", *two_files, "-o", str(dest), "--overwrite"]
    assert run_combine(argv) == 1
    assert "is a directory" in capsys.readouterr().err
    assert list(dest.iterdir()) == []


# ------------------------------------------------- review round 10


def _through_a_file(tmp_path, name):
    """``name`` a symlink to ``spare/.`` where ``spare`` is a regular file: the OS
    cannot open the link (ENOTDIR), a lexical ``realpath`` names ``spare``."""
    from tests.unit.simplemask.conftest import symlink_or_skip

    spare = tmp_path / f"spare-{name}"
    spare.write_bytes(b"precious")
    symlink_or_skip(tmp_path / name, f"{spare.name}/.")
    return tmp_path / name, spare


def test_report_through_a_link_that_leads_into_a_file_is_refused(
    tmp_path, saved_file, capsys
):
    link, spare = _through_a_file(tmp_path, "r.pdf")
    before = sorted(p.name for p in tmp_path.iterdir())
    assert (
        run_report(["qmap-report", str(saved_file), "-o", str(link), "--overwrite"])
        == 1
    )
    assert spare.read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert "qmap-report: " in capsys.readouterr().err


def test_combine_through_a_link_that_leads_into_a_file_is_refused(
    tmp_path, two_files, capsys
):
    link, spare = _through_a_file(tmp_path, "c.h5")
    before = sorted(p.name for p in tmp_path.iterdir())
    assert (
        run_combine(["combine-qmap", *two_files, "-o", str(link), "--overwrite"]) == 1
    )
    assert spare.read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert "combine-qmap: " in capsys.readouterr().err


# ------------------------------------------------- review round 11


def _walks_through_a_file(tmp_path, name):
    """``alias/../name`` where the OS walks ``alias -> other/sub``, ``..`` to
    ``other`` and ``other/name -> ../name/.`` into a regular file: ENOTDIR, while
    ``realpath`` and ``abspath`` both collapse to the file ``name``."""
    from tests.unit.simplemask.conftest import symlink_or_skip

    (tmp_path / "other" / "sub").mkdir(parents=True)
    symlink_or_skip(tmp_path / "alias", "other/sub")
    symlink_or_skip(tmp_path / "other" / name, f"../{name}/.")
    victim = tmp_path / name
    victim.write_bytes(b"precious")
    return f"{tmp_path}/alias/../{name}", victim


@_LEXICAL_DOTDOT
def test_report_through_a_walk_into_a_file_is_refused(tmp_path, saved_file, capsys):
    spelled, victim = _walks_through_a_file(tmp_path, "r.pdf")
    before = sorted(p.name for p in tmp_path.iterdir())
    assert (
        run_report(["qmap-report", str(saved_file), "-o", spelled, "--overwrite"]) == 1
    )
    assert victim.read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert "qmap-report: " in capsys.readouterr().err


@_LEXICAL_DOTDOT
def test_combine_through_a_walk_into_a_file_is_refused(tmp_path, two_files, capsys):
    spelled, victim = _walks_through_a_file(tmp_path, "c.h5")
    before = sorted(p.name for p in tmp_path.iterdir())
    assert run_combine(["combine-qmap", *two_files, "-o", spelled, "--overwrite"]) == 1
    assert victim.read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert "combine-qmap: " in capsys.readouterr().err


# ------------------------------------------------- review round 12


@pytest.mark.parametrize("variant", LINK_VARIANTS)
def test_report_over_a_standing_link_with_an_unopenable_target_is_refused(
    tmp_path, saved_file, capsys, variant
):
    link = standing_link(tmp_path, "r.pdf", variant)
    before = sorted(p.name for p in tmp_path.iterdir())
    argv = ["qmap-report", str(saved_file), "-o", str(link), "--overwrite"]
    assert run_report(argv) == 1
    assert (tmp_path / "keep").read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert not (tmp_path / "missing").exists() and not (tmp_path / "nodir").exists()


@pytest.mark.parametrize("variant", LINK_VARIANTS)
def test_combine_over_a_standing_link_with_an_unopenable_target_is_refused(
    tmp_path, two_files, capsys, variant
):
    link = standing_link(tmp_path, "c.h5", variant)
    before = sorted(p.name for p in tmp_path.iterdir())
    assert (
        run_combine(["combine-qmap", *two_files, "-o", str(link), "--overwrite"]) == 1
    )
    assert (tmp_path / "keep").read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert not (tmp_path / "missing").exists() and not (tmp_path / "nodir").exists()


_EVIL = "a\nb\rc"
_NEEDS_LINE_BREAK_NAME = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows forbids a line break in a file name, so the case cannot create it",
)


@pytest.mark.parametrize(
    "case",
    [
        "report_missing_input",
        pytest.param("report_existing_output", marks=_NEEDS_LINE_BREAK_NAME),
        "report_bad_suffix",
        "report_dataset",
        pytest.param("report_directory", marks=_NEEDS_LINE_BREAK_NAME),
        "combine_missing_input",
        pytest.param("combine_existing_output", marks=_NEEDS_LINE_BREAK_NAME),
        pytest.param("combine_directory", marks=_NEEDS_LINE_BREAK_NAME),
    ],
)
def test_report_and_combine_failures_stay_on_one_line_for_names_with_line_breaks(
    tmp_path, saved_file, two_files, capsys, case
):
    evil = tmp_path / _EVIL
    if case == "report_missing_input":
        argv, runner = ["qmap-report", str(tmp_path / f"{_EVIL}.h5")], run_report
    elif case == "report_existing_output":
        (tmp_path / f"{_EVIL}.pdf").write_bytes(b"x")
        argv = ["qmap-report", str(saved_file), "-o", str(tmp_path / f"{_EVIL}.pdf")]
        runner = run_report
    elif case == "report_bad_suffix":
        argv = ["qmap-report", str(saved_file), "-o", str(tmp_path / f"{_EVIL}.txt")]
        runner = run_report
    elif case == "report_dataset":
        argv = ["qmap-report", str(saved_file), "--dataset", _EVIL]
        runner = run_report
    elif case == "report_directory":
        evil.mkdir()
        argv = ["qmap-report", str(saved_file), "-o", str(evil), "--overwrite"]
        runner = run_report
    elif case == "combine_missing_input":
        argv = ["combine-qmap", two_files[0], str(tmp_path / f"{_EVIL}.h5")]
        argv += ["-o", str(tmp_path / "c.h5")]
        runner = run_combine
    elif case == "combine_existing_output":
        (tmp_path / f"{_EVIL}.h5").write_bytes(b"x")
        argv = ["combine-qmap", *two_files, "-o", str(tmp_path / f"{_EVIL}.h5")]
        runner = run_combine
    else:
        evil.mkdir()
        argv = ["combine-qmap", *two_files, "-o", str(evil), "--overwrite"]
        runner = run_combine
    assert runner(argv) != 0
    one_line(capsys)


# ------------------------------------------------- review round 13


def _snapshot(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


@pytest.mark.parametrize("variant", DEEP_VARIANTS)
def test_report_beyond_the_symlink_limit_is_refused(
    tmp_path, saved_file, capsys, variant
):
    spelled = deep_links(tmp_path, "r.pdf", variant)
    before = _snapshot(tmp_path)
    argv = ["qmap-report", str(saved_file), "-o", spelled, "--overwrite"]
    assert run_report(argv) == 1
    assert (tmp_path / "real" / "keep").read_bytes() == b"precious"
    assert _snapshot(tmp_path) == before and not (tmp_path / "new.pdf").exists()
    assert not (tmp_path / "real" / "new.pdf").exists()


@pytest.mark.parametrize("variant", DEEP_VARIANTS)
def test_combine_beyond_the_symlink_limit_is_refused(
    tmp_path, two_files, capsys, variant
):
    spelled = deep_links(tmp_path, "c.h5", variant)
    before = _snapshot(tmp_path)
    assert run_combine(["combine-qmap", *two_files, "-o", spelled, "--overwrite"]) == 1
    assert (tmp_path / "real" / "keep").read_bytes() == b"precious"
    assert _snapshot(tmp_path) == before and not (tmp_path / "new.pdf").exists()
    assert not (tmp_path / "real" / "new.pdf").exists()


# ------------------------------------------------- review round 14


def test_combine_output_that_differs_from_an_input_only_in_case_is_refused(
    tmp_path, two_files, capsys
):
    expected = case_clash_message(tmp_path)  # "letter case", or the input itself
    before = _snapshot(tmp_path)
    out = tmp_path / Path(two_files[0]).name.upper()
    assert run_combine(["combine-qmap", *two_files, "-o", str(out), "--overwrite"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and expected in err
    assert _snapshot(tmp_path) == before


def test_report_that_differs_from_its_input_only_in_case_is_refused(
    tmp_path, saved_file, capsys
):
    named = tmp_path / "data.pdf"  # an input partition whose name looks like a report
    named.write_bytes(saved_file.read_bytes())
    expected = case_clash_message(tmp_path)  # "letter case", or the input itself
    before = _snapshot(tmp_path)
    argv = ["qmap-report", str(named), "-o", str(tmp_path / "DATA.pdf"), "--overwrite"]
    assert run_report(argv) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and expected in err
    assert _snapshot(tmp_path) == before


def test_report_over_a_forty_link_chain_replaces_the_target_and_forty_one_is_refused(
    tmp_path, saved_file, capsys
):
    limit = symlink_limit(tmp_path)  # 40 on Linux; macOS follows only 32
    (tmp_path / "t.pdf").write_bytes(b"old")
    forty = final_chain(tmp_path, "r40.pdf", limit, "t.pdf")
    argv = ["qmap-report", str(saved_file), "-o", str(forty), "--overwrite"]
    assert run_report(argv) == 0
    assert (tmp_path / "t.pdf").read_bytes().startswith(b"%PDF")
    forty_one = final_chain(tmp_path, "r41.pdf", limit + 1, "t.pdf")
    argv = ["qmap-report", str(saved_file), "-o", str(forty_one), "--overwrite"]
    assert run_report(argv) == 1


# ------------------------------------------------- review round 15


def test_combine_and_report_two_spellings_of_one_directory_are_refused(
    tmp_path, two_files, saved_file, capsys, monkeypatch
):
    from tests.unit.simplemask.conftest import symlink_or_skip

    (tmp_path / "Results").mkdir()
    symlink_or_skip(tmp_path / "results", "Results")
    monkeypatch.chdir(tmp_path)
    # an input in one spelling of the directory, the output in another
    inside = tmp_path / "Results" / "a.pdf"
    inside.write_bytes(saved_file.read_bytes())
    before = _snapshot(tmp_path)
    argv = ["qmap-report", "Results/a.pdf", "-o", "results/a.pdf", "--overwrite"]
    assert run_report(argv) == 1
    assert _snapshot(tmp_path) == before


# ------------------------------------------------- review round 19


def test_combine_empty_output_name_is_refused_before_any_input_is_read(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    before = _snapshot(tmp_path)
    # the inputs do not exist: reading one would be a different message
    argv = ["combine-qmap", "nope1.h5", "nope2.h5", "-o", ""]
    assert run_combine(argv) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "empty file name" in err
    assert _snapshot(tmp_path) == before


def test_report_empty_output_name_with_a_missing_input_keeps_the_format_message(
    tmp_path, capsys
):
    assert run_report(["qmap-report", str(tmp_path / "nope.h5"), "-o", ""]) == 1
    assert "report file name must end in" in capsys.readouterr().err


@pytest.mark.parametrize("names", [("eq", "ephi"), ("ephi", "eq"), ("q", "ephi")])
def test_combine_refuses_ellipse_inputs_in_any_axis_order(tmp_path, capsys, names):
    paths = []
    for name, cols, n0 in (("a.h5", slice(0, 4), 2), ("b.h5", slice(4, 8), 3)):
        record = dataclasses.replace(make_record(cols=cols, n0=n0), map_names=names)
        write_partition_file(record, tmp_path / name)
        paths.append(str(tmp_path / name))
    out = tmp_path / "c.h5"
    assert run_combine(["combine-qmap", *paths, "-o", str(out)]) == 1
    assert "ellipse" in capsys.readouterr().err and not out.exists()


@pytest.mark.parametrize("exists", [False, True], ids=["dangling", "to-a-file"])
def test_combine_cli_does_not_follow_a_link_made_during_the_combine(
    tmp_path, two_files, capsys, monkeypatch, exists
):
    from tests.unit.simplemask.conftest import symlink_or_skip
    from xpcsviewer.simplemask import partition_combine

    out, target = tmp_path / "c.h5", tmp_path / "elsewhere.h5"
    if exists:
        target.write_bytes(b"theirs")
    combine = partition_combine.combine_partition_records

    def combine_then_link(*args, **kwargs):
        result = combine(*args, **kwargs)
        symlink_or_skip(out, target)  # after the absence check, before publication
        return result

    monkeypatch.setattr(
        partition_combine, "combine_partition_records", combine_then_link
    )
    assert run_combine(["combine-qmap", *two_files, "-o", str(out)]) == 1
    assert "exists" in capsys.readouterr().err
    assert out.is_symlink() and target.exists() == exists
    assert not exists or target.read_bytes() == b"theirs"
    assert not list(tmp_path.glob(".*.tmp"))


# ------------------------------------------------- review-pr: the combine note


def _image_pair(tmp_path, second_fill):
    paths = []
    for name, cols, n0, fill in (
        ("a.h5", slice(0, 4), 2, 10.0),
        ("b.h5", slice(4, 8), 3, second_fill),
    ):
        record = make_record(cols=cols, n0=n0)
        record = dataclasses.replace(
            record, scattering=np.full(record.mask.shape, fill)
        )
        path = tmp_path / name
        write_partition_file(record, path)
        paths.append(str(path))
    return paths


def test_combine_cli_says_when_the_inputs_images_were_not_kept(tmp_path, capsys):
    pair = _image_pair(tmp_path, 20.0)
    assert run_combine(["combine-qmap", *pair, "-o", str(tmp_path / "c.h5")]) == 0
    out, err = capsys.readouterr()
    assert out == ""
    assert err == (
        "combine-qmap: scattering image not kept (the inputs' images differ or are "
        "missing)\n"
    )
    assert read_partition_file(tmp_path / "c.h5").scattering is None


def test_combine_cli_is_silent_when_the_image_is_kept(tmp_path, capsys):
    pair = _image_pair(tmp_path, 10.0)
    assert run_combine(["combine-qmap", *pair, "-o", str(tmp_path / "c.h5")]) == 0
    assert capsys.readouterr() == ("", "")
    assert read_partition_file(tmp_path / "c.h5").scattering is not None


def test_combine_cli_is_silent_when_no_input_had_an_image(tmp_path, two_files, capsys):
    assert run_combine(["combine-qmap", *two_files, "-o", str(tmp_path / "c.h5")]) == 0
    assert capsys.readouterr() == ("", "")


# ------------------------------------------------- review-pr: CLI gaps


def _versionless_pair(tmp_path):
    a = _write(tmp_path, "a.h5", cols=slice(0, 4), n0=2)
    b = _write(tmp_path, "b.h5", cols=slice(4, 8), n0=3)
    make_versionless(b)  # metres, no unit attributes, no layout_version
    return [str(a), str(b)]


def test_combine_cli_needs_the_unit_a_versionless_input_lacks(tmp_path, capsys):
    pair = _versionless_pair(tmp_path)
    out = str(tmp_path / "c.h5")
    assert run_combine(["combine-qmap", *pair, "-o", out]) == 1
    err = capsys.readouterr().err
    assert err.startswith("combine-qmap: ") and "length_unit" in err
    assert err.count("\n") == 1 and not (tmp_path / "c.h5").exists()
    argv = ["combine-qmap", *pair, "-o", out, "--assume-length-unit", "m"]
    assert run_combine(argv) == 0
    assert capsys.readouterr() == ("", "")
    entries = json.loads(read_partition_file(out).attrs["combined_from"])
    assert [e["length_unit_source"] for e in entries] == [
        "file",
        "assumed by caller: m",
    ]


def test_report_cli_needs_the_unit_a_versionless_input_lacks(tmp_path, capsys):
    path = _write(tmp_path, "q.h5", cols=slice(0, 8), n0=2)
    make_versionless(path)
    out = str(tmp_path / "r.pdf")
    assert run_report(["qmap-report", str(path), "-o", out]) == 1
    err = capsys.readouterr().err
    assert err.startswith("qmap-report: ") and "length_unit" in err
    assert err.count("\n") == 1 and not (tmp_path / "r.pdf").exists()
    argv = ["qmap-report", str(path), "-o", out, "--assume-length-unit", "m"]
    assert run_report(argv) == 0
    assert (tmp_path / "r.pdf").read_bytes()[:4] == b"%PDF"


def test_report_cli_passes_orientation_and_crop_to_the_renderer(
    tmp_path, saved_file, spy_render
):
    assert (
        run_report(["qmap-report", str(saved_file), "-o", str(tmp_path / "d.pdf")]) == 0
    )
    assert (spy_render[-1]["orientation"], spy_render[-1]["crop_half_size"]) == (
        "landscape",
        100,
    )
    argv = ["qmap-report", str(saved_file), "-o", str(tmp_path / "p.pdf")]
    argv += ["--orientation", "portrait", "--crop-half-size", "7"]
    assert run_report(argv) == 0
    assert (spy_render[-1]["orientation"], spy_render[-1]["crop_half_size"]) == (
        "portrait",
        7,
    )


def test_report_cli_failure_is_one_line_with_the_reason(
    tmp_path, saved_file, capsys, monkeypatch
):
    def disk_full(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(qmap_tools, "render_partition_report", disk_full)
    out = tmp_path / "r.pdf"
    assert run_report(["qmap-report", str(saved_file), "-o", str(out)]) == 1
    assert capsys.readouterr() == ("", "qmap-report: disk full\n")
    assert not out.exists()


def test_combine_cli_refuses_a_per_group_partition_in_one_line(tmp_path, capsys):
    ok = _write(tmp_path, "a.h5", cols=slice(0, 4), n0=2)
    grouped = make_record(cols=slice(4, 8), n0=3)
    options = json.loads(grouped.attrs.get("partition_options", "{}"))
    grouped = dataclasses.replace(
        grouped,
        attrs=dict(
            grouped.attrs, partition_options=json.dumps(options | {"per_group": True})
        ),
    )
    write_partition_file(grouped, tmp_path / "b.h5")
    out = tmp_path / "c.h5"
    argv = ["combine-qmap", str(ok), str(tmp_path / "b.h5"), "-o", str(out)]
    assert run_combine(argv) == 1
    assert capsys.readouterr() == (
        "",
        "combine-qmap: b.h5: per-group partition cannot be combined\n",
    )
    assert not out.exists()
