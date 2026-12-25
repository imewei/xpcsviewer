import dataclasses
import json
import os
import re
import subprocess
import sys
import time

import h5py
import matplotlib.figure
import matplotlib.text
import numpy as np
import pytest

from xpcsviewer.simplemask.partition_combine import combine_partition_files
from xpcsviewer.simplemask.partition_file import (
    partition_digest,
    read_partition_file,
    write_partition_file,
)
from xpcsviewer.simplemask.partition_report import (
    _crop_window,
    build_report_figure,
    check_image_registration,
    describe_frames,
    for_report,
    image_beam_center,
    render_partition_report,
    report_format,
)
from xpcsviewer.simplemask.reader.io_utils import file_ids
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel
from xpcsviewer.simplemask.utils import PartitionValidationError
from xpcsviewer.utils.atomic_publish import file_identity
from xpcsviewer.utils.export_guard import ExportCollisionError

from .partition_helpers import (
    DEEP_VARIANTS,
    LINK_VARIANTS,
    SWUNG,
    deep_links,
    final_chain,
    kernel_meta,
    make_record,
    make_versionless,
    standing_link,
    swung_record,
    symlink_limit,
)


def _texts(fig):
    return [t.get_text() for t in fig.findobj(matplotlib.text.Text)]


FIG = dict(
    scattering=None,
    image_registration=None,
    registration_note=None,
    image_note=None,
    crop_half_size=100,
    orientation="landscape",
    title=None,
)
LOG_TITLE = "scattering x mask (log10)"
CROP_TITLE = "beam-centre crop"
NO_IMAGE = "not available: no scattering image in file; pass --dataset"


def _text(rec, **kw):
    return "\n".join(_texts(build_report_figure(rec, **(FIG | kw))))


def _panel(fig, title):
    (ax,) = [a for a in fig.axes if a.get_title() == title]
    return ax


def _inside(fig):
    """Every header, footer and panel-title text lies within the figure."""
    renderer = fig.canvas.get_renderer()
    width, height = fig.bbox.width, fig.bbox.height
    for t in [*fig.texts, *(a.title for a in fig.axes)]:
        if not t.get_text():
            continue
        e = t.get_window_extent(renderer)
        assert -0.5 <= e.x0 and e.x1 <= width + 0.5, (t.get_text(), e)
        assert -0.5 <= e.y0 and e.y1 <= height + 0.5, (t.get_text(), e)


def _wide(**kw):
    return make_record(cols=slice(0, 200), n0=2, shape=(100, 200), **kw)


@pytest.fixture
def record():
    return make_record(cols=slice(0, 8), n0=2)  # swing 0


@pytest.fixture
def record_without_scattering(record):
    return dataclasses.replace(record, scattering=None)


@pytest.fixture
def combined_record(tmp_path, save):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    combine_partition_files([a, b], tmp_path / "c.h5")
    return read_partition_file(tmp_path / "c.h5")


@pytest.fixture
def upstream_record(tmp_path, save, record):
    path = save(record, "u.h5")
    make_versionless(path)  # metres, no unit attrs, no layout_version, no digest
    return read_partition_file(path, length_unit="m")


def test_pdf_and_png_are_written(record, tmp_path):
    assert (
        render_partition_report(record, tmp_path / "r.pdf").read_bytes()[:4] == b"%PDF"
    )
    assert (
        render_partition_report(record, tmp_path / "r.png").read_bytes()[:8]
        == b"\x89PNG\r\n\x1a\n"
    )


def test_unknown_suffix_is_refused(record, tmp_path):
    with pytest.raises(ValueError, match=r"\.pdf or \.png"):
        render_partition_report(record, tmp_path / "r.svg")


def test_header_uses_file_units(record):
    rec = dataclasses.replace(
        record,
        geometry=dict(record.geometry)
        | {"detector_distance_m": 5.0, "pixel_size_m": 75e-6, "energy_kev": 10.0},
    )
    text = _text(rec)
    # file units, 4 significant digits
    assert "distance: 5 m" in text
    assert "pixel size: 75.0 µm" in text
    assert "energy: 10 keV" in text


def test_missing_scattering_is_stated(record_without_scattering):
    fig = build_report_figure(record_without_scattering, **FIG)
    text = "\n".join(_texts(fig))
    assert len(fig.axes) >= 6
    # the scattering x mask panel and the beam-centre crop
    assert text.count(NO_IMAGE) == 2


def test_six_axes_and_footer_fields(record):
    fig = build_report_figure(record, **FIG)
    text = "\n".join(_texts(fig))
    assert len(fig.axes) >= 6
    assert partition_digest(record)[:16] in text
    assert "layout_version" in text
    assert "partition_options" in text


def test_footer_shows_the_averaged_frame_range(record):
    frames = '{"begin": 100, "end": 150, "total": 1200}'
    own = dataclasses.replace(record, attrs=dict(record.attrs, source_frames=frames))
    assert "frames [100, 150) of 1200" in _text(own)
    note = (
        "scan.h5, frames [0, 1200) of 1200"  # what the CLI passes for an external image
    )
    shown = _text(
        record,
        scattering=np.ones(record.mask.shape),
        image_registration="registered",
        image_note=note,
    )
    assert note in shown


def test_footer_prints_a_stored_frame_note(record, save):
    unknown = "averaged frame range unknown"
    no_range = {k: v for k, v in record.attrs.items() if k != "source_frames"}
    stored = dataclasses.replace(record, attrs=no_range, frame_note=unknown)
    text = _text(stored)
    assert unknown in text
    assert "single image" not in text
    assert "no frame range recorded" not in text
    # from disk: 01 persists and reads the note
    assert unknown in _text(read_partition_file(save(stored, "n.h5")))
    # image_note describes the image shown and wins
    assert unknown not in _text(stored, image_note="scan.h5, frames [0, 10) of 10")


def test_footer_never_guesses_single_image(record):
    bare = dataclasses.replace(
        record, attrs={k: v for k, v in record.attrs.items() if k != "source_frames"}
    )
    text = _text(bare)
    # absent attr: not recorded, not "single image"
    assert "no frame range recorded" in text
    assert "single image" not in text
    unknown = (
        "scan.h5, averaged frame range unknown"  # RawLoad.frame_note, from the CLI
    )
    assert unknown in _text(bare, image_note=unknown)
    assert "single image" not in _text(bare, image_note=unknown)


@pytest.mark.parametrize(
    "rng,count,note,expected",
    [
        ((0, 1200), 1200, "", "frames [0, 1200) of 1200"),
        ((100, 150), 1200, "", "frames [100, 150) of 1200"),
        ((0, 10), None, "", "frames [0, 10)"),
        ((0, 10), 10, "approximate", "frames [0, 10) of 10 (approximate)"),
        (None, None, "", "single image"),  # a 2-D source: no range and no note
        (None, None, "averaged frame range unknown", "averaged frame range unknown"),
        # unknown range of a stack: never "single image"
        (None, 1200, "averaged frame range unknown", "averaged frame range unknown"),
    ],
)
def test_describe_frames(rng, count, note, expected):
    assert describe_frames(rng, count, note) == expected


def test_existing_output_needs_replace(record, tmp_path):
    dest = tmp_path / "r.pdf"
    dest.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        render_partition_report(record, dest)
    assert dest.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [dest]
    assert (
        render_partition_report(record, dest, replace=True).read_bytes()[:4] == b"%PDF"
    )


def test_file_appearing_during_the_write_survives(record, tmp_path, monkeypatch):
    dest = tmp_path / "r.pdf"
    real = matplotlib.figure.Figure.savefig

    def savefig_then_race(self, fname, *a, **k):
        real(self, fname, *a, **k)
        dest.write_bytes(b"theirs")

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", savefig_then_race)
    with pytest.raises(FileExistsError):
        render_partition_report(record, dest)
    assert dest.read_bytes() == b"theirs"
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize("as_iterable", [list, iter])
def test_output_may_not_alias_an_input(record, tmp_path, as_iterable):
    # publish_file materializes input_paths once; a generator must still protect them
    inp = tmp_path / "scan_metadata.pdf"
    inp.write_bytes(b"input")  # stand-in for a raw file's metadata sidecar
    link = tmp_path / "l.pdf"
    link.symlink_to(inp)
    for dest in (inp, link):
        with pytest.raises(ExportCollisionError):
            render_partition_report(
                record, dest, replace=True, input_paths=as_iterable([str(inp)])
            )
    assert inp.read_bytes() == b"input"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["l.pdf", "scan_metadata.pdf"]
    # a plain new file passes the recheck
    out = render_partition_report(
        record, tmp_path / "ok.pdf", input_paths=as_iterable([str(inp)])
    )
    assert out.read_bytes()[:4] == b"%PDF"


def test_combined_file_lists_inputs(combined_record):
    text = _text(combined_record)
    entries = json.loads(combined_record.attrs["combined_from"])
    assert len(entries) == 2
    assert "combined from" in text
    for e in entries:
        assert os.path.basename(e["path"]) in text
        assert e["content_sha256"][:16] in text


def test_assumed_units_are_flagged(upstream_record, record):
    assert "length_unit_source: assumed by caller: m" in _text(upstream_record)
    assert "length_unit_source: file" in _text(record)


def test_registration_mismatch_is_refused(record):
    check_image_registration(record, kernel_meta(record))
    with pytest.raises(PartitionValidationError, match="detector_distance_m"):
        check_image_registration(record, kernel_meta(record) | {"det_dist": 4000.0})


def test_image_beam_center_matches_the_kernel():
    k = SimpleMaskKernel()
    k.read_data(np.ones((100, 200)), SWUNG)
    part = k.compute_partition()
    assert image_beam_center(SWUNG) == pytest.approx(
        (part["beam_center_x"], part["beam_center_y"]), abs=1e-9
    )
    # about 1263.7
    assert image_beam_center(SWUNG)[0] == pytest.approx(
        100 + 5000.0 / 0.075 * np.tan(np.deg2rad(1.0))
    )


def test_missing_geometry_in_image_metadata_is_not_defaulted():
    with pytest.raises(KeyError, match="det_dist"):
        image_beam_center({k: v for k, v in SWUNG.items() if k != "det_dist"})


def test_swung_acquisition_registers_with_itself():
    swung = swung_record(_wide())
    on_image_x = swung.geometry["beam_center_x"]
    check_image_registration(swung, SWUNG)  # no raise
    with pytest.raises(
        PartitionValidationError, match="beam_center_x"
    ):  # offset acquisition
        check_image_registration(swung, SWUNG | {"bcx": SWUNG["bcx"] + 3.0})
    with pytest.raises(
        PartitionValidationError, match="beam_center_x"
    ):  # swing applied twice
        check_image_registration(swung, SWUNG | {"bcx": on_image_x})
    with pytest.raises(
        PartitionValidationError, match="swing_angle_horizontal"
    ):  # swing before centre
        check_image_registration(swung, SWUNG | {"swing_angle_horizontal": 0.5})
    with pytest.raises(PartitionValidationError, match="stype"):
        check_image_registration(swung, SWUNG | {"stype": "Reflection"})


def test_extra_geometry_key_must_match_image_metadata(record):
    # stand-in for a project 06 field
    extra = dataclasses.replace(
        record, geometry=dict(record.geometry) | {"incident_angle": 0.2}
    )
    with pytest.raises(PartitionValidationError, match="incident_angle"):
        check_image_registration(extra, kernel_meta(record))
    check_image_registration(extra, kernel_meta(record) | {"incident_angle": 0.2})


def test_unregistered_image_is_labelled(record):
    image = np.ones(record.mask.shape)
    note = "scan.h5, frames [0, 10) of 10"
    label = "image not registered to partition geometry"
    assert label in _text(
        record,
        scattering=image,
        image_registration="accepted-unregistered",
        image_note=note,
    )
    assert label not in _text(
        record, scattering=image, image_registration="registered", image_note=note
    )


def test_scattering_shape_mismatch_is_refused(record, tmp_path):
    wrong = np.ones((3, 3))
    with pytest.raises(ValueError, match=r"scattering shape \(3, 3\).*\(8, 8\)"):
        render_partition_report(
            record,
            tmp_path / "r.pdf",
            scattering=wrong,
            image_registration="registered",
        )
    assert list(tmp_path.iterdir()) == []  # refused before any file is created


@pytest.mark.parametrize("suffix", [".pdf", ".png"])
def test_failed_render_keeps_old_file_and_leaves_no_temp(
    record, tmp_path, monkeypatch, suffix
):
    dest = tmp_path / f"r{suffix}"
    dest.write_bytes(b"old")

    def boom(self, *a, **k):
        raise OSError("disk full")

    # the one write path for both formats
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", boom)
    with pytest.raises(OSError, match="disk full"):
        render_partition_report(record, dest, replace=True)
    assert dest.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [dest]
    with pytest.raises(OSError, match="disk full"):
        render_partition_report(record, tmp_path / f"new{suffix}")
    assert list(tmp_path.iterdir()) == [dest]


def test_does_not_import_pyplot(record, tmp_path, save):
    src = save(record, "r.h5")
    code = (
        "import sys\n"
        "from xpcsviewer.simplemask.partition_file import read_partition_file\n"
        "from xpcsviewer.simplemask.partition_report import render_partition_report\n"
        "rec = read_partition_file(sys.argv[1])\n"
        "for out in sys.argv[2:]: render_partition_report(rec, out)\n"
        "assert 'matplotlib.pyplot' not in sys.modules, 'pyplot imported'\n"
    )
    subprocess.run(  # fresh process
        [
            sys.executable,
            "-I",
            "-c",
            code,
            str(src),
            str(tmp_path / "r.png"),
            str(tmp_path / "r.pdf"),
        ],
        check=True,
    )


# ---------------------------------------------------------------- Step 3b: crop clipping


def test_swung_centre_off_the_detector_leaves_the_crop_unavailable():
    swung = swung_record(_wide())  # centre about (1264, -532) on a 200 x 100 detector
    fig = build_report_figure(
        swung,
        **(
            FIG
            | dict(
                scattering=np.ones((100, 200)),
                image_registration="registered",
                image_note="n",
            )
        ),
    )
    crop = _panel(fig, CROP_TITLE)
    assert "not available: beam centre outside the detector" in [
        t.get_text() for t in crop.texts
    ]
    assert not crop.images  # no pixels from a negative slice
    assert _panel(fig, LOG_TITLE).images


def test_crop_near_a_corner_is_the_intersection_with_the_detector():
    rec = _wide(beam_center_x=5.0, beam_center_y=3.0)
    img = np.arange(1.0, 20001.0).reshape(100, 200)
    fig = build_report_figure(
        rec,
        **(
            FIG
            | dict(
                scattering=img,
                image_registration="registered",
                image_note="n",
                crop_half_size=10,
            )
        ),
    )
    shown = _panel(fig, CROP_TITLE).images[0].get_array()
    # rows [0, 3 + 10), columns [0, 5 + 10): smaller than 2 * crop_half_size
    assert shown.shape == (13, 15)
    np.testing.assert_allclose(shown.filled(np.nan), np.log10(img[:13, :15]))
    assert tuple(_panel(fig, CROP_TITLE).images[0].get_extent()) == (
        -0.5,
        14.5,
        12.5,
        -0.5,
    )


def test_crop_near_the_far_corner_is_clipped_to_the_detector():
    rec = _wide(beam_center_x=196.0, beam_center_y=97.0)
    img = np.arange(1.0, 20001.0).reshape(100, 200)
    fig = build_report_figure(
        rec,
        **(
            FIG
            | dict(
                scattering=img,
                image_registration="registered",
                image_note="n",
                crop_half_size=10,
            )
        ),
    )
    crop = _panel(fig, CROP_TITLE).images[0]
    # columns [186, 200), rows [87, 100)
    assert crop.get_array().shape == (13, 14)
    assert tuple(crop.get_extent()) == (185.5, 199.5, 99.5, 86.5)
    np.testing.assert_allclose(
        crop.get_array().filled(np.nan), np.log10(img[87:, 186:])
    )


@pytest.mark.parametrize(
    "centre,cols",
    [(4.49, (3, 5)), (4.5, (4, 6)), (4.75, (4, 6)), (-0.4, (0, 1))],
)
def test_crop_is_centred_on_the_pixel_containing_the_beam(centre, cols):
    # ci = floor(centre + 0.5); crop_half_size 1 takes pixels ci - 1 and ci
    rec = make_record(cols=slice(0, 8), n0=2, beam_center_x=centre, beam_center_y=3.5)
    img = np.arange(1.0, 65.0).reshape(8, 8)
    fig = build_report_figure(
        rec,
        **(
            FIG
            | dict(
                scattering=img,
                image_registration="registered",
                image_note="n",
                crop_half_size=1,
            )
        ),
    )
    shown = _panel(fig, CROP_TITLE).images[0].get_array()
    np.testing.assert_allclose(
        shown.filled(np.nan), np.log10(img[3:5, cols[0] : cols[1]])
    )


def test_crop_with_the_pixel_just_off_the_detector_is_unavailable():
    rec = make_record(cols=slice(0, 8), n0=2, beam_center_x=-0.6, beam_center_y=3.5)
    fig = build_report_figure(
        rec,
        **(
            FIG
            | dict(
                scattering=np.ones((8, 8)),
                image_registration="registered",
                image_note="n",
                crop_half_size=1,
            )
        ),
    )
    crop = _panel(fig, CROP_TITLE)
    assert not crop.images
    assert "not available: beam centre outside the detector" in [
        t.get_text() for t in crop.texts
    ]


# ------------------------------------------------ Step 3c: registration, overflow, provenance


def test_invalid_record_is_refused_before_any_file(record, tmp_path):
    mask = record.mask.copy()
    mask[0, 0] = 0  # a labelled pixel outside the mask
    with pytest.raises(PartitionValidationError):
        render_partition_report(
            dataclasses.replace(record, mask=mask), tmp_path / "r.pdf"
        )
    assert list(tmp_path.iterdir()) == []


def test_combined_footer_keeps_the_range_through_reopen(tmp_path, save):
    frames = '{"begin": 0, "end": 10, "total": 10}'

    def with_image(cols, n0):
        r = make_record(cols=cols, n0=n0)
        return dataclasses.replace(
            r,
            scattering=np.ones(r.mask.shape, np.float32),
            attrs=dict(r.attrs, source_frames=frames),
        )

    a = save(with_image(slice(0, 4), 2), "a.h5")
    b = save(with_image(slice(4, 8), 3), "b.h5")
    combine_partition_files([a, b], tmp_path / "c.h5")
    assert "frames [0, 10) of 10" in _text(read_partition_file(tmp_path / "c.h5"))


def test_beam_centre_tolerance_is_absolute_001_px(record):
    meta = kernel_meta(record)
    check_image_registration(record, meta | {"bcx": meta["bcx"] + 0.005})
    check_image_registration(record, meta | {"bcy": meta["bcy"] - 0.005})
    with pytest.raises(PartitionValidationError, match="beam_center_x"):
        check_image_registration(record, meta | {"bcx": meta["bcx"] + 0.02})
    with pytest.raises(PartitionValidationError, match="beam_center_y"):
        check_image_registration(record, meta | {"bcy": meta["bcy"] + 0.02})


def test_beam_centre_error_is_refused_at_an_89_degree_swing():
    meta = SWUNG | {"swing_angle_horizontal": 89.0}
    cx, cy = image_beam_center(meta)
    assert cx > 3e6  # millions of pixels off the detector
    rec = dataclasses.replace(
        _wide(),
        geometry=dict(_wide().geometry)
        | {
            "beam_center_x": cx,
            "beam_center_y": cy,
            "swing_angle_horizontal": 89.0,
            "swing_angle_vertical": -0.5,
        },
    )
    check_image_registration(rec, meta)
    with pytest.raises(PartitionValidationError, match="beam_center_x"):
        check_image_registration(rec, meta | {"bcx": meta["bcx"] + 3})  # a 3 px error


@pytest.mark.parametrize(
    "field,key",
    [
        ("pixel_size_m", "pix_dim"),
        ("detector_distance_m", "det_dist"),
        ("energy_kev", "energy"),
    ],
)
def test_relative_tolerance_is_1e6_per_field(record, field, key):
    meta = kernel_meta(record)
    check_image_registration(record, meta | {key: meta[key] * (1 + 0.5e-6)})
    with pytest.raises(PartitionValidationError, match=field):
        check_image_registration(record, meta | {key: meta[key] * (1 + 2e-6)})


@pytest.mark.parametrize("key", ["swing_angle_horizontal", "swing_angle_vertical"])
def test_swing_tolerance_is_1e9_degrees(record, key):
    meta = kernel_meta(record)
    check_image_registration(record, meta | {key: 0.5e-9})
    with pytest.raises(PartitionValidationError, match=key):
        check_image_registration(record, meta | {key: 2e-9})


def test_stype_is_compared_exactly(record):
    with pytest.raises(PartitionValidationError, match="stype"):
        check_image_registration(
            record, kernel_meta(record) | {"stype": "transmission"}
        )


def test_legacy_qmap_without_geometry_attrs_is_refused_by_field(record):
    legacy = dataclasses.replace(
        record,
        geometry={
            k: v
            for k, v in record.geometry.items()
            if k not in ("stype", "swing_angle_horizontal", "swing_angle_vertical")
        },
    )
    with pytest.raises(PartitionValidationError, match="stype missing in the Q-map"):
        check_image_registration(legacy, kernel_meta(record))


@pytest.mark.parametrize(
    "key", ["bcx", "bcy", "det_dist", "pix_dim", "energy", "stype"]
)
def test_missing_image_metadata_is_a_refusal_not_a_default(record, key):
    meta = {k: v for k, v in kernel_meta(record).items() if k != key}
    with pytest.raises(PartitionValidationError, match=f"{key} missing in the image"):
        check_image_registration(record, meta)


@pytest.mark.parametrize("orientation", ["landscape", "portrait"])
def test_line_breaks_in_the_title_stay_on_one_line(record, orientation):
    fig = build_report_figure(
        record, **(FIG | dict(orientation=orientation, title="a\nb\tc\x07" * 12))
    )
    assert all("\n" not in t for t in _texts(fig))
    assert "a\\nb\\tc\\x07" in "\n".join(_texts(fig))
    _inside(fig)


def test_scattering_without_a_positive_finite_pixel_is_stated(record, tmp_path):
    img = np.array([0.0, -1.0, np.nan, np.inf, -np.inf, 0.0, -2.0, np.nan])
    img = np.tile(img, (8, 1))
    fig = build_report_figure(
        record, **(FIG | dict(scattering=img, image_registration="registered"))
    )
    message = "not available: no positive finite scattering inside the mask"
    assert message in [t.get_text() for t in _panel(fig, LOG_TITLE).texts]
    assert not _panel(fig, LOG_TITLE).images
    render_partition_report(
        record, tmp_path / "r.pdf", scattering=img, image_registration="registered"
    )


def test_log_panel_draws_exactly_the_finite_positive_pixels_inside_the_mask():
    rec = make_record(cols=slice(0, 6), n0=2)  # columns 6, 7 are outside the mask
    img = np.arange(1.0, 65.0).reshape(8, 8)
    img[0, 0], img[1, 1], img[2, 2], img[3, 3] = 0.0, -5.0, np.nan, np.inf
    img[4, 7] = 100.0  # positive but outside the mask
    chosen = rec.mask.astype(bool) & np.isfinite(img) & (img > 0)
    fig = build_report_figure(
        rec, **(FIG | dict(scattering=img, image_registration="registered"))
    )
    shown = _panel(fig, LOG_TITLE).images[0].get_array()
    assert (~np.ma.getmaskarray(shown) == chosen).all()
    np.testing.assert_allclose(shown.compressed(), np.log10(img[chosen]))


@pytest.mark.parametrize("name", ["combined_from", "partition_options"])
@pytest.mark.parametrize(
    "value",
    [
        7,
        np.array([1, 2]),
        "{",
        "null",
        "7",
        "[1, 2]",
        '{"a": 1, "a": 2}',
        "[" * 2000 + "]" * 2000,
        "{" * 2000 + "}" * 2000,
    ],
    ids=[
        "int",
        "array",
        "bad-json",
        "null",
        "number",
        "array-json",
        "duplicate",
        "deep-list",
        "deep-dict",
    ],
)
def test_unreadable_optional_provenance_is_marked_through_a_saved_file(
    record, save, tmp_path, name, value
):
    path = save(record, "p.h5")
    with h5py.File(path, "r+") as f:
        f["/qmap"].attrs[name] = value
    loaded = read_partition_file(path)
    assert f"provenance unreadable: {name}" in _text(loaded)
    out = render_partition_report(loaded, tmp_path / "r.pdf")
    assert out.read_bytes()[:4] == b"%PDF"


@pytest.mark.parametrize(
    "text",
    [
        "[{}]",
        "null",
        '[{"path": 7, "content_sha256": null}]',
        "[]",
        '[{"path": "a"}]',
        '["a"]',
    ],
)
def test_combined_from_that_is_not_a_list_of_entries_is_marked(record, text):
    rec = dataclasses.replace(record, attrs=dict(record.attrs, combined_from=text))
    assert "provenance unreadable: combined_from" in _text(rec)


@pytest.mark.parametrize("name", ["combined_from", "partition_options"])
@pytest.mark.parametrize("shape", ["list", "dict"])
def test_nesting_deeper_than_the_parser_allows_is_marked(record, name, shape):
    # the parser's own recursion limit is hit (RecursionError, not ValueError)
    depth = 200_000
    text = (
        "[" * depth + "]" * depth
        if shape == "list"
        else '{"a":' * depth + "1" + "}" * depth
    )
    rec = dataclasses.replace(record, attrs=dict(record.attrs, **{name: text}))
    assert f"provenance unreadable: {name}" in _text(rec)


def test_malformed_combined_from_in_a_record_still_renders(record, tmp_path):
    rec = dataclasses.replace(record, attrs=dict(record.attrs, combined_from="{"))
    assert render_partition_report(rec, tmp_path / "r.pdf").exists()
    assert "provenance unreadable: combined_from" in _text(rec)


def test_valid_partition_options_are_displayed_and_readable_ones_not_marked(record):
    text = _text(record)
    assert "q-phi" in text
    assert "provenance unreadable" not in text


def test_a_combined_file_with_30_long_inputs_lists_six(record):
    def path(i):
        base = f"f{i:02d}_" + "n" * 47 + ".h5"  # 54 characters, longer than 40
        return "/data/" + "d" * (120 - len("/data/") - 1 - len(base)) + "/" + base

    entries = [{"path": path(i), "content_sha256": f"{i:02x}" * 32} for i in range(30)]
    assert all(len(e["path"]) == 120 for e in entries)
    rec = dataclasses.replace(
        record, attrs=dict(record.attrs, combined_from=json.dumps(entries))
    )
    fig = build_report_figure(rec, **FIG)
    texts = _texts(fig)
    lines = [t for t in texts if t.startswith("combined from:")]
    assert len(lines) == 6
    for line in lines:
        name = re.fullmatch(r"combined from: (.*) \([0-9a-f]{16}\)", line).group(1)
        assert len(name) <= 40
    assert "and 24 more (see combined_from)" in texts
    _inside(fig)


@pytest.mark.parametrize("orientation", ["landscape", "portrait"])
def test_long_footer_strings_fit_the_page(record, orientation):
    options = json.dumps({"mode": "q-phi", "extra": "x" * 600})
    rec = dataclasses.replace(
        record,
        source_file="/data/" + "s" * 500 + ".h5",
        attrs=dict(record.attrs, partition_options=options),
    )
    fig = build_report_figure(
        rec,
        **(FIG | dict(orientation=orientation, image_note="n" * 500, title="t" * 500)),
    )
    _inside(fig)
    assert any("…" in t for t in _texts(fig))  # truncated, not wrapped
    assert "n" * 500 not in "\n".join(_texts(fig))


def test_wide_glyphs_fit_a_portrait_page(record):
    rec = dataclasses.replace(record, source_file="/data/" + "W" * 200 + ".h5")
    _inside(
        build_report_figure(
            rec, **(FIG | dict(orientation="portrait", title="W" * 200))
        )
    )


@pytest.mark.parametrize("orientation", ["landscape", "portrait"])
def test_thirty_newlines_in_a_basename_stay_on_one_footer_line(record, orientation):
    rec = dataclasses.replace(record, source_file="/data/" + "\n" * 30 + "scan.h5")
    fig = build_report_figure(rec, **(FIG | dict(orientation=orientation)))
    footer = [t for t in _texts(fig) if t.startswith("source_file:")]
    assert len(footer) == 1
    assert all("\n" not in t for t in _texts(fig))
    _inside(fig)


@pytest.mark.parametrize("suffix", [".pdf", ".png"])
def test_mathtext_in_names_and_provenance_is_literal(record, tmp_path, suffix):
    name = r"$\unknowncommand$.h5"
    entries = [{"path": "/d/" + name, "content_sha256": "a" * 64}]
    rec = dataclasses.replace(
        record,
        map_names=(name, "phi"),
        source_file="/data/" + name,
        attrs=dict(
            record.attrs,
            combined_from=json.dumps(entries),
            partition_options=json.dumps({"mode": name}),
        ),
    )
    out = render_partition_report(
        rec, tmp_path / f"r{suffix}", title=name, image_note=name
    )
    assert out.stat().st_size > 0
    assert name in _text(rec, title=name)


def test_2048_square_record_without_scattering_exports_to_png(tmp_path):
    rec = make_record(cols=slice(0, 2048), n0=2, shape=(2048, 2048))
    fig = build_report_figure(rec, **FIG)
    assert "\n".join(_texts(fig)).count(NO_IMAGE) == 2
    out = render_partition_report(rec, tmp_path / "r.png")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_report_format_is_one_function_for_the_suffix(tmp_path):
    for bad in (".pdf", ".png", "r", "r.svg", "r.pdf.bak", tmp_path / "x"):
        with pytest.raises(ValueError, match=r"\.pdf or \.png"):
            report_format(bad)
    assert report_format("R.PDF") == "pdf"
    assert report_format("r.png") == "png"
    assert report_format(tmp_path / "Dir.pdf" / "r.PNG") == "png"


def test_dangling_symlink_output_is_refused_before_staging(record, tmp_path):
    target = tmp_path / "t.pdf"
    link = tmp_path / "r.pdf"
    os.symlink(target, link)
    with pytest.raises(FileExistsError):
        render_partition_report(record, link)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == [link]


def test_generator_input_paths_protect_the_inputs_through_the_renderer(
    record, tmp_path, monkeypatch
):
    src = tmp_path / "in.bin"
    src.write_bytes(b"input")
    dest = tmp_path / "r.pdf"
    real = matplotlib.figure.Figure.savefig

    def savefig_then_alias(self, fname, *a, **k):
        real(self, fname, *a, **k)
        os.link(src, dest)  # an alias of the input appears at the destination

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", savefig_then_alias)
    with pytest.raises(ExportCollisionError):
        render_partition_report(record, dest, input_paths=(p for p in [str(src)]))
    assert src.read_bytes() == b"input"
    assert dest.read_bytes() == b"input"  # not replaced
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.bin", "r.pdf"]


def test_swung_report_with_a_registered_image_of_the_same_shape(tmp_path):
    swung = swung_record(_wide())
    check_image_registration(swung, SWUNG)
    out = render_partition_report(
        swung,
        tmp_path / "r.png",
        scattering=np.ones((100, 200)),
        image_registration="registered",
        image_note="scan.h5, frames [0, 10) of 10",
    )
    assert out.exists()
    # matching metadata does not excuse another detector shape
    with pytest.raises(
        ValueError, match=r"scattering shape \(100, 100\).*\(100, 200\)"
    ):
        render_partition_report(
            swung,
            tmp_path / "w.png",
            scattering=np.ones((100, 100)),
            image_registration="registered",
        )
    assert [p.name for p in tmp_path.iterdir()] == ["r.png"]


@pytest.mark.parametrize(
    "registration,note,expected",
    [
        (
            "accepted-unregistered",
            "placeholder metadata",
            "image not registered to partition geometry (placeholder metadata)",
        ),
        (
            "accepted-unregistered",
            "swing_angle_horizontal differs",
            "image not registered to partition geometry (swing_angle_horizontal differs)",
        ),
    ],
)
def test_registration_note_is_shown_on_the_registration_line(
    record, registration, note, expected
):
    text = _text(
        record,
        scattering=np.ones(record.mask.shape),
        image_registration=registration,
        registration_note=note,
        image_note="n",
    )
    assert expected in text
    assert "accepted-unregistered" not in text


@pytest.mark.parametrize("registration", [None, "file"])
def test_external_image_needs_a_registration_state(record, tmp_path, registration):
    with pytest.raises(ValueError, match="image_registration"):
        render_partition_report(
            record,
            tmp_path / "r.pdf",
            scattering=np.ones(record.mask.shape),
            image_registration=registration,
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "registration", ["registered", "accepted-unregistered", "other"]
)
def test_registration_state_without_an_image_is_refused(record, tmp_path, registration):
    with pytest.raises(ValueError, match="image_registration"):
        render_partition_report(
            record, tmp_path / "r.pdf", image_registration=registration
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("registration", [None, "file"])
def test_the_records_own_image_renders_with_none_or_file(
    record, tmp_path, registration
):
    rec = dataclasses.replace(record, scattering=np.ones((8, 8), np.float32))
    out = render_partition_report(
        rec, tmp_path / "r.pdf", image_registration=registration
    )
    assert out.exists()


@pytest.mark.parametrize("registration", ["registered", "accepted-unregistered"])
def test_registered_states_render_with_an_external_image(
    record, tmp_path, registration
):
    out = render_partition_report(
        record,
        tmp_path / "r.pdf",
        scattering=np.ones((8, 8)),
        image_registration=registration,
    )
    assert out.exists()


def test_external_image_never_shows_the_records_own_frame_range(record):
    frames = '{"begin": 100, "end": 150, "total": 1200}'
    own = dataclasses.replace(record, attrs=dict(record.attrs, source_frames=frames))
    text = _text(own, scattering=np.ones((8, 8)), image_registration="registered")
    assert "image: frame provenance unavailable (external image)" in text
    assert "frames [100, 150)" not in text


@pytest.mark.parametrize("bad", [0, -1, 1.5, 100.0, True, "5"])
def test_bad_crop_half_size_is_refused_before_any_write(record, tmp_path, bad):
    with pytest.raises(ValueError, match="crop_half_size"):
        render_partition_report(record, tmp_path / "r.pdf", crop_half_size=bad)
    assert list(tmp_path.iterdir()) == []


def test_crop_half_size_one_renders(record, tmp_path):
    assert render_partition_report(
        record, tmp_path / "r.pdf", crop_half_size=1
    ).exists()


def test_unknown_orientation_is_refused(record, tmp_path):
    with pytest.raises(ValueError, match="orientation"):
        render_partition_report(record, tmp_path / "r.pdf", orientation="square")


def test_for_report_adds_the_writers_layout_version(partitioned, tmp_path):
    rec = partitioned.build_partition_record()
    assert "layout_version" not in rec.attrs
    out = tmp_path / "q.h5"
    write_partition_file(rec, out)
    stored = read_partition_file(out).attrs["layout_version"]
    shown = for_report(rec)
    assert shown.attrs["layout_version"] == stored
    assert "layout_version" not in rec.attrs  # a copy
    assert f"layout_version: {int(stored)}" in _text(shown)


REFLECTION = {"alpha_i_deg": 0.2, "specular_x": 5.0, "specular_y": 3.0}


def _reflection(record):
    geometry = {**record.geometry, "stype": "Reflection", **REFLECTION}
    return dataclasses.replace(record, geometry=geometry)


def test_for_report_adds_version_2_for_a_reflection_record(record):
    shown = for_report(_reflection(record))
    assert shown.attrs["layout_version"] == 2
    assert "layout_version: 2" in _text(shown)


@pytest.mark.parametrize("key", list(REFLECTION))
def test_registration_compares_each_reflection_key(record, key):
    rec = _reflection(record)
    meta = kernel_meta(rec) | REFLECTION
    check_image_registration(rec, meta)
    with pytest.raises(PartitionValidationError, match=f"{key} differs"):
        check_image_registration(rec, meta | {key: meta[key] + 0.5})
    with pytest.raises(PartitionValidationError, match=f"{key} missing"):
        check_image_registration(rec, {k: v for k, v in meta.items() if k != key})


# ------------------------------------------------------------- Step 4b: identities


def test_confirmed_identity_replaces_the_confirmed_file(record, tmp_path):
    dest = tmp_path / "r.pdf"
    dest.write_bytes(b"old")
    out = render_partition_report(
        record, dest, replace=True, confirmed_identity=file_identity(dest)
    )
    assert out.read_bytes()[:4] == b"%PDF"


def test_a_file_replaced_after_confirmation_is_not_overwritten(record, tmp_path):
    dest = tmp_path / "r.pdf"
    dest.write_bytes(b"old")
    identity = file_identity(dest)
    other = tmp_path / "other"
    other.write_bytes(b"theirs")
    os.replace(other, dest)
    with pytest.raises(FileExistsError):
        render_partition_report(record, dest, replace=True, confirmed_identity=identity)
    assert dest.read_bytes() == b"theirs"
    assert list(tmp_path.iterdir()) == [dest]


def test_confirmed_identity_needs_replace(record, tmp_path):
    dest = tmp_path / "r.pdf"
    dest.write_bytes(b"old")
    with pytest.raises(ValueError, match="confirmed_identity"):
        render_partition_report(record, dest, confirmed_identity=file_identity(dest))
    assert dest.read_bytes() == b"old"


def test_a_destination_renamed_from_an_input_is_refused(record, tmp_path):
    src = tmp_path / "in.bin"
    src.write_bytes(b"input")
    ids = file_ids([str(src)])
    dest = tmp_path / "r.pdf"
    os.rename(src, dest)
    with pytest.raises(ExportCollisionError):
        render_partition_report(record, dest, replace=True, input_identities=ids)
    assert dest.read_bytes() == b"input"


def test_a_malformed_combined_from_on_an_input_does_not_stop_a_combine(tmp_path, save):
    # combine never consumes an input's own combined_from
    first = make_record(cols=slice(0, 4), n0=2)
    first = dataclasses.replace(first, attrs=dict(first.attrs, combined_from="{"))
    a = save(first, "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    combine_partition_files([a, b], tmp_path / "c.h5")
    entries = json.loads(read_partition_file(tmp_path / "c.h5").attrs["combined_from"])
    assert len(entries) == 2


def test_a_legacy_qmap_renders_with_an_accepted_unregistered_image(record, tmp_path):
    legacy = dataclasses.replace(
        record,
        geometry={
            k: v
            for k, v in record.geometry.items()
            if k not in ("stype", "swing_angle_horizontal", "swing_angle_vertical")
        },
    )
    with pytest.raises(PartitionValidationError, match="stype missing in the Q-map"):
        check_image_registration(legacy, kernel_meta(record))
    out = render_partition_report(
        legacy,
        tmp_path / "r.pdf",
        scattering=np.ones(record.mask.shape),
        image_registration="accepted-unregistered",
        registration_note="stype missing in the Q-map",
    )
    assert out.read_bytes()[:4] == b"%PDF"


@pytest.mark.parametrize("bad", [np.ones((8, 8), complex), np.full((8, 8), "x")])
def test_a_non_real_scattering_image_is_refused(record, tmp_path, bad):
    with pytest.raises(ValueError, match="scattering must be real"):
        render_partition_report(
            record, tmp_path / "r.pdf", scattering=bad, image_registration="registered"
        )
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------- review round 1


def test_detector_images_ignore_the_image_origin_rcparam():
    import matplotlib

    rec = make_record(cols=slice(0, 8), n0=2, beam_center_x=3.5, beam_center_y=3.5)
    img = np.ones((8, 8))
    img[3, :] = 10.0  # row 3 bright, row 4 dim: asymmetric crop of rows 3 and 4
    img[4, :] = 1.0
    kw = FIG | dict(
        scattering=img,
        image_registration="registered",
        image_note="n",
        crop_half_size=1,
    )
    with matplotlib.rc_context({"image.origin": "lower"}):
        fig = build_report_figure(rec, **kw)
        fig.canvas.draw()
    shown = [im for ax in fig.axes for im in ax.images]
    assert len(shown) >= 5
    assert {im.origin for im in shown} == {"upper"}
    crop = _panel(fig, CROP_TITLE)
    rgba = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(float)

    def pixel(x, y):  # data coordinates -> rendered colour (y down on screen)
        px, py = crop.transData.transform((x, y))
        return rgba[int(round(fig.bbox.height - py)), int(round(px))]

    # the first crop row (3, bright) is the upper one on screen
    assert pixel(3.0, 3.0).sum() > pixel(3.0, 4.0).sum() + 100
    # and the marker sits between the rows, where the geometry says
    mx, my = crop.lines[0].get_xydata()[0]
    assert (mx, my) == (3.5, 3.5)


@pytest.mark.parametrize("bad", [float("inf"), float("-inf")])
@pytest.mark.parametrize("key", ["energy", "det_dist", "pix_dim"])
def test_registration_refuses_nonfinite_numeric_fields(record, key, bad):
    with pytest.raises(PartitionValidationError):
        check_image_registration(record, kernel_meta(record) | {key: bad})


@pytest.mark.parametrize("bad", [float("inf"), float("-inf")])
def test_registration_refuses_nonfinite_extra_geometry(record, bad):
    extra = dataclasses.replace(
        record, geometry=dict(record.geometry) | {"incident_angle": 0.2}
    )
    with pytest.raises(PartitionValidationError, match="incident_angle"):
        check_image_registration(extra, kernel_meta(record) | {"incident_angle": bad})


# ------------------------------------------------- review round 2


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
    reason="longdouble is float64 on this platform",
)
def test_log_panel_takes_the_logarithm_in_the_input_precision(record):
    img = np.ones(record.mask.shape, np.longdouble)
    img[2, 3] = np.longdouble("1e400")  # finite as longdouble, inf as float64
    assert record.mask[2, 3]
    fig = build_report_figure(
        record, **(FIG | dict(scattering=img, image_registration="registered"))
    )
    shown = _panel(fig, LOG_TITLE).images[0].get_array()
    assert not np.ma.getmaskarray(shown)[2, 3] and shown[2, 3] == pytest.approx(400.0)
    assert shown[0, 0] == 0.0


@pytest.mark.parametrize("suffix", [".pdf", ".png"])
def test_usetex_rcparam_does_not_reach_the_report(record, tmp_path, suffix):
    import matplotlib

    # a title that is not valid TeX: with usetex active it fails the render
    with matplotlib.rc_context({"text.usetex": True}):
        out = render_partition_report(
            record, tmp_path / f"r{suffix}", title=r"$\unknowncommand$ 50% & _x_"
        )
        assert matplotlib.rcParams["text.usetex"] is True  # the caller's is restored
    assert out.stat().st_size > 0


# ------------------------------------------------- review round 3


@pytest.mark.parametrize("spelling", ["/", "/.", "/.."])
def test_report_destination_spelled_as_a_directory_is_refused(
    record, tmp_path, spelling
):
    from tests.unit.simplemask.conftest import symlink_or_skip

    link, target = tmp_path / "r.pdf", tmp_path / "r.target"
    symlink_or_skip(link, target)
    with pytest.raises(ValueError, match="spelled as a directory"):
        report_format(f"{link}{spelling}")
    with pytest.raises(ValueError, match="spelled as a directory"):
        render_partition_report(record, f"{link}{spelling}")
    assert not target.exists() and [p.name for p in tmp_path.iterdir()] == ["r.pdf"]


def test_check_file_name_accepts_ordinary_names():
    from xpcsviewer.utils.atomic_publish import check_file_name

    for ok in ("r.pdf", "../r.pdf", "a/b.h5", "./x.png", "a..b"):
        check_file_name(ok)
    for bad in ("a/", ".", "..", "a/.", "a/..", "x.pdf/"):
        with pytest.raises(ValueError):
            check_file_name(bad)


def test_dark_rcparams_do_not_hide_the_report_text(record, tmp_path):
    import matplotlib
    from PIL import Image

    dark = {"savefig.facecolor": "black", "figure.facecolor": "black"}
    with matplotlib.rc_context(dark):
        png = render_partition_report(record, tmp_path / "r.png", title="TITLE")
        pdf = render_partition_report(record, tmp_path / "r.pdf", title="TITLE")
    assert pdf.read_bytes()[:4] == b"%PDF"
    pixels = np.asarray(Image.open(png).convert("RGB")).astype(int)
    assert (pixels[0, 0] == 255).all()  # the page corner is the report background
    # black text on it: some pixels are dark, so the text is distinguishable
    assert (pixels.sum(axis=2) < 150).any()


# ------------------------------------------------- review round 4


def _dark_styles():
    import matplotlib
    import matplotlib.style

    return {
        "dark_background": dict(matplotlib.style.library["dark_background"]),
        "white_text_black_page": {
            "text.color": "white",
            "axes.labelcolor": "white",
            "axes.titlecolor": "white",
            "xtick.color": "white",
            "ytick.color": "white",
            "savefig.facecolor": "black",
            "figure.facecolor": "black",
        },
    }


@pytest.mark.parametrize("style", ["dark_background", "white_text_black_page"])
def test_report_text_stays_dark_on_the_light_page_under_a_dark_style(
    record, tmp_path, style
):
    import matplotlib
    from matplotlib.colors import to_rgb
    from PIL import Image

    rc = _dark_styles()[style]
    with matplotlib.rc_context(rc):
        fig = build_report_figure(record, **(FIG | dict(title="TITLE")))
        png = render_partition_report(record, tmp_path / "r.png", title="TITLE")
        pdf = render_partition_report(record, tmp_path / "r.pdf", title="TITLE")
    assert pdf.read_bytes()[:4] == b"%PDF"
    # the colour of every text artist, whichever backend draws it
    artists = [*fig.texts]
    for ax in fig.axes:
        artists += [ax.title, *ax.get_xticklabels(), *ax.get_yticklabels()]
    for t in artists:
        if t.get_text():
            assert sum(to_rgb(t.get_color())) / 3 < 0.5, (t.get_text(), t.get_color())
    # the header and footer lines of the PNG hold dark pixels on a light page
    pixels = np.asarray(Image.open(png).convert("L")).astype(int)
    assert pixels[0, 0] == 255
    fig.canvas.draw()
    height = pixels.shape[0]
    for t in fig.texts:
        if not t.get_text():
            continue
        e = t.get_window_extent(fig.canvas.get_renderer())
        rows = slice(max(0, int(height - e.y1)), int(height - e.y0) + 1)
        cols = slice(max(0, int(e.x0)), int(e.x1) + 1)
        assert (pixels[rows, cols] < 100).any(), t.get_text()


# ------------------------------------------------- review round 6


def test_check_destination_requires_the_parent_to_resolve_as_spelled(
    tmp_path, monkeypatch
):
    from xpcsviewer.utils.atomic_publish import check_destination as check_file_name

    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path)
    for ok in ("r.pdf", "sub/r.pdf", "sub/../r.pdf", f"{tmp_path}/sub/../r.pdf"):
        check_file_name(ok)
    bad_spellings = ["missing/r.pdf"]
    if sys.platform != "win32":
        # Win32 collapses "missing/.." lexically before the file system sees it, so
        # "missing/../r.pdf" is simply "r.pdf" there; POSIX walks into "missing"
        # first and fails, while the publisher's realpath collapses it
        bad_spellings += ["missing/../r.pdf", f"{tmp_path}/missing/../r.pdf"]
    for bad in bad_spellings:
        with pytest.raises(ValueError, match="missing"):
            check_file_name(bad)


def test_check_destination_refuses_an_existing_directory(tmp_path):
    from xpcsviewer.utils.atomic_publish import check_destination

    (tmp_path / "d.pdf").mkdir()
    with pytest.raises(ValueError, match="is a directory"):
        check_destination(tmp_path / "d.pdf")
    check_destination(tmp_path / "f.pdf")


def test_renderer_refuses_a_directory_destination(record, tmp_path):
    (tmp_path / "d.pdf").mkdir()
    with pytest.raises(ValueError, match="is a directory"):
        render_partition_report(record, tmp_path / "d.pdf", replace=True)
    assert list(tmp_path.iterdir()) == [tmp_path / "d.pdf"]


@pytest.mark.parametrize("key", ["swing_angle_horizontal", "swing_angle_vertical"])
@pytest.mark.parametrize("bad", ["", "0", None, [], False, {}, b""])
def test_a_supplied_non_numeric_swing_is_refused_not_read_as_zero(record, key, bad):
    meta = kernel_meta(record)
    check_image_registration(record, meta)  # zero swing, key absent: registers
    with pytest.raises(PartitionValidationError, match=key):
        check_image_registration(record, meta | {key: bad})
    with pytest.raises(PartitionValidationError, match=key):
        image_beam_center(meta | {key: bad})


def test_numeric_and_absent_swings_still_register(record):
    meta = kernel_meta(record)
    check_image_registration(record, meta | {"swing_angle_horizontal": 0})
    check_image_registration(record, meta | {"swing_angle_vertical": np.float32(0.0)})


# ------------------------------------------------- review round 8

# Digest of make_record(cols=slice(0, 8), n0=2), taken before the errstate isolation.
PINNED_DIGEST = "2769182f02b5508edb19626bff24bf2460ad2a423cf606a04f76f9b5560d4b5b"


def _big_float64(record):
    image = np.full(record.mask.shape, 5.0)
    image[2, 3] = 1e40  # finite float64, inf as float32
    return dataclasses.replace(record, scattering=image)


def test_digest_of_a_fixed_record_is_pinned(record):
    assert partition_digest(record) == PINNED_DIGEST


def test_digest_ignores_the_callers_numpy_error_state(record):
    big = _big_float64(record)
    with np.errstate(all="ignore"):
        expected = partition_digest(big)
    with np.errstate(all="raise"):
        assert partition_digest(big) == expected
    with np.errstate(all="raise"):
        assert partition_digest(record) == PINNED_DIGEST


@pytest.mark.parametrize("suffix", [".pdf", ".png"])
def test_report_renders_under_strict_numpy_errors(record, tmp_path, suffix):
    big = _big_float64(record)
    with np.errstate(all="raise"):
        out = render_partition_report(big, tmp_path / f"r{suffix}")
    assert out.stat().st_size > 0


def test_writer_casts_the_image_whatever_the_callers_numpy_error_state(
    record, tmp_path
):
    big = _big_float64(record)
    with np.errstate(all="ignore"):
        write_partition_file(big, tmp_path / "d.h5")
    with np.errstate(all="raise"):
        write_partition_file(big, tmp_path / "s.h5")
    a = read_partition_file(tmp_path / "d.h5").scattering
    b = read_partition_file(tmp_path / "s.h5").scattering
    assert np.isinf(b[2, 3]) and np.array_equal(a, b)


@pytest.mark.parametrize("orientation", ["portrait", "landscape"])
@pytest.mark.parametrize(
    "rc",
    [{"font.weight": "bold"}, {"font.weight": "bold", "font.style": "italic"}],
)
def test_footer_is_measured_with_the_font_it_is_drawn_in(record, orientation, rc):
    import matplotlib

    from xpcsviewer.simplemask.partition_report import _MARGIN, _REPORT_RC

    long = dataclasses.replace(record, source_file="/data/" + "W" * 400 + ".h5")
    with matplotlib.rc_context(rc):
        fig = build_report_figure(long, **(FIG | dict(orientation=orientation)))
        # drawn as an export draws: under the report's own rc, inside the caller's
        with matplotlib.rc_context(_REPORT_RC):
            fig.canvas.draw()
            _inside(fig)
            renderer = fig.canvas.get_renderer()
            edge = fig.bbox.width - _MARGIN * fig.dpi  # the fitter's budget
            for t in fig.texts:
                assert t.get_window_extent(renderer).x1 <= edge + 0.5, t.get_text()
    with matplotlib.rc_context({}):
        plain = build_report_figure(long, **(FIG | dict(orientation=orientation)))
    # the caller's style does not change the footer
    assert [t.get_text() for t in fig.texts] == [t.get_text() for t in plain.texts]


_EXTREME = [1e308, -1e308, 1e-310, 5e-324, 0.0, 90.0, 1e19, np.nan, np.inf]


def _outcome(fn):
    try:
        return ("ok", repr(fn()))  # repr: nan != nan
    except Exception as exc:  # the type and the message are part of the outcome
        return (type(exc).__name__, str(exc))


@pytest.mark.parametrize(
    "key",
    [
        "det_dist",
        "pix_dim",
        "energy",
        "bcx",
        "bcy",
        "swing_angle_horizontal",
        "swing_angle_vertical",
    ],
)
def test_registration_is_the_same_under_strict_numpy_errors(record, key):
    meta = kernel_meta(record)
    for value in _EXTREME:
        for wrap in (float, np.float64, np.float32):
            try:
                bad = meta | {key: wrap(value)}
            except OverflowError:
                continue
            with np.errstate(all="ignore"):
                want = _outcome(lambda: check_image_registration(record, bad))
                centre = _outcome(lambda: image_beam_center(bad))
            with np.errstate(all="raise"):
                assert _outcome(lambda: check_image_registration(record, bad)) == want
                assert _outcome(lambda: image_beam_center(bad)) == centre


def test_record_with_extreme_geometry_registers_under_strict_numpy_errors(record):
    for key, value in [("detector_distance_m", 1e300), ("pixel_size_m", 1e-300)]:
        geometry = dict(record.geometry) | {key: value}
        rec = dataclasses.replace(record, geometry=geometry)
        meta = kernel_meta(record)
        with np.errstate(all="ignore"):
            want = _outcome(lambda: check_image_registration(rec, meta))
        with np.errstate(all="raise"):
            assert _outcome(lambda: check_image_registration(rec, meta)) == want


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64, np.uint8])
def test_rendering_extreme_images_is_the_same_under_strict_numpy_errors(
    record, tmp_path, dtype
):
    values = [v for v in _EXTREME if np.isfinite(v) or np.dtype(dtype).kind == "f"]
    for value in values:
        image = np.full(record.mask.shape, 2, np.float64)
        try:
            image[1, 1] = value
            image = image.astype(dtype)
        except (OverflowError, ValueError):
            continue
        rec = dataclasses.replace(record, scattering=image)
        names = {}
        for state in ("ignore", "raise"):
            with np.errstate(all=state):
                names[state] = _outcome(
                    lambda: render_partition_report(
                        rec, tmp_path / f"{state}.png", replace=True
                    ).read_bytes()
                )
        assert names["ignore"] == names["raise"], (dtype, value)


_CALLER_STYLES = {
    "constrained": {"figure.constrained_layout.use": True},
    "autolayout": {"figure.autolayout": True},
    "tight": {"savefig.bbox": "tight", "savefig.pad_inches": 1.0},
    "dpi": {"savefig.dpi": 300, "figure.dpi": 50, "figure.figsize": (3.0, 2.0)},
}
_PAGES = {"portrait": (8.5, 11.0), "landscape": (11.0, 8.5)}


def _bands(fig):
    """(panel boxes, header boxes, footer boxes) in display pixels, drawn."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.texts if t.get_text()]
    mid = fig.bbox.height / 2
    boxes = [(t, t.get_window_extent(renderer)) for t in texts]
    return (
        [a.get_window_extent(renderer) for a in fig.axes],
        [e for t, e in boxes if e.y0 > mid],
        [e for t, e in boxes if e.y1 <= mid],
    )


@pytest.mark.parametrize("orientation", ["portrait", "landscape"])
@pytest.mark.parametrize("style", sorted(_CALLER_STYLES))
def test_panels_keep_their_place_whatever_layout_the_caller_asks_for(
    record, orientation, style
):
    import matplotlib

    kw = FIG | dict(orientation=orientation)
    plain = build_report_figure(record, **kw)
    with matplotlib.rc_context(_CALLER_STYLES[style]):
        fig = build_report_figure(record, **kw)
        fig.canvas.draw()
    assert tuple(fig.get_size_inches()) == _PAGES[orientation]
    panels, header, footer = _bands(fig)
    assert header and footer and len(panels) == 6
    for e in panels:
        assert e.y0 >= max(f.y1 for f in footer) - 0.5
        assert e.y1 <= min(h.y0 for h in header) + 0.5
        assert 0 <= e.x0 and e.x1 <= fig.bbox.width and 0 <= e.y0
    _inside(fig)
    for mine, theirs in zip(panels, _bands(plain)[0], strict=True):
        assert np.allclose(mine.extents, theirs.extents, atol=0.5)


@pytest.mark.parametrize("orientation", ["portrait", "landscape"])
@pytest.mark.parametrize("style", sorted(_CALLER_STYLES))
def test_exported_page_is_exactly_the_page_whatever_the_callers_savefig_style(
    record, tmp_path, orientation, style
):
    import matplotlib
    from PIL import Image

    width, height = _PAGES[orientation]
    with matplotlib.rc_context(_CALLER_STYLES[style]):
        png = render_partition_report(
            record, tmp_path / "r.png", orientation=orientation
        )
        pdf = render_partition_report(
            record, tmp_path / "r.pdf", orientation=orientation
        )
    assert Image.open(png).size == (round(width * 150), round(height * 150))
    box = re.search(rb"/MediaBox\s*\[([^\]]*)\]", pdf.read_bytes())
    assert box is not None
    x0, y0, x1, y1 = (float(v) for v in box.group(1).split())
    assert (x1 - x0, y1 - y0) == (width * 72, height * 72)


_HOSTILE = {
    "axes.grid": True,
    "axes.linewidth": 3,
    "axes.titlepad": 30,
    "axes.labelpad": 30,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelweight": "bold",
    "axes.axisbelow": False,
    "axes.spines.top": False,
    "axes.formatter.use_mathtext": True,
    "axes.titlesize": 30,
    "axes.xmargin": 0.4,
    "xaxis.labellocation": "left",
    "xtick.direction": "in",
    "xtick.major.size": 12,
    "xtick.major.width": 3,
    "xtick.major.pad": 12,
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "xtick.labelsize": 20,
    "font.sans-serif": ["DejaVu Serif"],
    "font.size": 20,
    "font.weight": "bold",
    "text.antialiased": False,
    "patch.antialiased": False,
    "path.sketch": (1, 100, 2),
    "image.cmap": "gray",
    "image.interpolation": "bilinear",
    "image.origin": "lower",
    "lines.linewidth": 5,
    "mathtext.fontset": "stix",
    "figure.frameon": False,
    "figure.dpi": 30,
    "figure.figsize": (2, 2),
    "figure.constrained_layout.use": True,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.transparent": True,
    "pdf.compression": 0,
    "pdf.use14corefonts": True,
    "pdf.inheritcolor": True,
    "pdf.fonttype": 42,
}


@pytest.mark.parametrize("suffix", [".png", ".pdf"])
def test_report_bytes_do_not_depend_on_the_callers_rc_params(record, tmp_path, suffix):
    import matplotlib
    from cycler import cycler

    image = np.random.default_rng(0).uniform(1, 100, record.mask.shape)
    rec = dataclasses.replace(record, scattering=image)

    def render(name, rc):
        with matplotlib.rc_context(rc):
            data = render_partition_report(rec, tmp_path / name).read_bytes()
        return re.sub(rb"/(CreationDate|ModDate|ID)[^\n]*", b"", data)

    plain = render("plain" + suffix, {})
    hostile = render(
        "hostile" + suffix, _HOSTILE | {"axes.prop_cycle": cycler(color=["r", "g"])}
    )
    assert hostile == plain


# ------------------------------------------------- review round 10


def test_report_through_a_link_that_leads_into_a_file_is_refused(record, tmp_path):
    from tests.unit.simplemask.conftest import symlink_or_skip

    spare = tmp_path / "spare"
    spare.write_bytes(b"precious")
    symlink_or_skip(tmp_path / "r.pdf", "spare/.")
    with pytest.raises(ValueError):
        render_partition_report(record, tmp_path / "r.pdf", replace=True)
    assert spare.read_bytes() == b"precious"


def test_check_destination_keeps_the_valid_spellings(tmp_path):
    from tests.unit.simplemask.conftest import symlink_or_skip
    from xpcsviewer.utils.atomic_publish import check_destination

    (tmp_path / "sub").mkdir()
    (tmp_path / "real").mkdir()
    (tmp_path / "file.pdf").write_bytes(b"x")
    symlink_or_skip(tmp_path / "linkdir", tmp_path / "real")
    symlink_or_skip(tmp_path / "tolink.pdf", tmp_path / "file.pdf")
    symlink_or_skip(tmp_path / "dangling.pdf", tmp_path / "nowhere.pdf")
    for ok in (
        "new.pdf",
        "file.pdf",
        "tolink.pdf",  # a link to an existing regular file
        "dangling.pdf",  # refused later, by the no-clobber rule, not here
        "sub/../new.pdf",
        "linkdir/new.pdf",
    ):
        check_destination(tmp_path / ok)


# ------------------------------------------------- review round 11


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Win32 collapses 'alias/../r.pdf' lexically to 'r.pdf' before the file "
    "system sees it, so no walk through the link or into the file happens",
)
def test_report_through_a_walk_into_a_file_is_refused(record, tmp_path):
    from tests.unit.simplemask.conftest import symlink_or_skip

    (tmp_path / "other" / "sub").mkdir(parents=True)
    symlink_or_skip(tmp_path / "alias", "other/sub")
    symlink_or_skip(tmp_path / "other" / "r.pdf", "../r.pdf/.")
    (tmp_path / "r.pdf").write_bytes(b"precious")
    with pytest.raises(ValueError):
        render_partition_report(record, f"{tmp_path}/alias/../r.pdf", replace=True)
    assert (tmp_path / "r.pdf").read_bytes() == b"precious"


def test_check_destination_refuses_what_realpath_reaches_but_the_os_does_not(
    tmp_path,
):
    from tests.unit.simplemask.conftest import symlink_or_skip
    from xpcsviewer.utils.atomic_publish import check_destination

    (tmp_path / "exists.pdf").write_bytes(b"x")
    # a dangling link whose target realpath collapses onto an existing file
    symlink_or_skip(tmp_path / "via.pdf", "missing/../exists.pdf")
    with pytest.raises(ValueError):
        check_destination(tmp_path / "via.pdf")
    for ok in ("new.pdf", "exists.pdf"):
        check_destination(tmp_path / ok)
    # round 19: "" was accepted here (a nonexistent working-directory file name);
    # an empty output name is now refused up front
    with pytest.raises(ValueError, match="empty file name"):
        check_destination("")


# ------------------------------------------------- review round 12


@pytest.mark.parametrize("variant", LINK_VARIANTS)
def test_report_over_a_standing_link_with_an_unopenable_target_is_refused(
    record, tmp_path, variant
):
    link = standing_link(tmp_path, "r.pdf", variant)
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(ValueError):
        render_partition_report(record, link, replace=True)
    assert (tmp_path / "keep").read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_link_chains_keep_their_valid_forms_and_refuse_loops(tmp_path):
    from tests.unit.simplemask.conftest import symlink_or_skip
    from xpcsviewer.utils.atomic_publish import check_destination

    (tmp_path / "sub").mkdir()
    (tmp_path / "file.pdf").write_bytes(b"x")
    symlink_or_skip(tmp_path / "to_file", "file.pdf")  # relative, existing file
    symlink_or_skip(tmp_path / "abs_file", tmp_path / "file.pdf")  # absolute
    symlink_or_skip(tmp_path / "to_new", "new.pdf")  # a new name, parent exists
    symlink_or_skip(tmp_path / "abs_new", tmp_path / "sub" / "new.pdf")
    # relative to its own dir; native separators, since Windows cannot resolve a link
    # target spelled with "/" (stat fails with EINVAL)
    symlink_or_skip(tmp_path / "sub" / "up", os.path.join("..", "file.pdf"))
    symlink_or_skip(tmp_path / "two_hops", "to_new")
    symlink_or_skip(tmp_path / "linkdir", tmp_path / "sub")
    symlink_or_skip(tmp_path / "linkdir" / "inner", "new.pdf")
    for ok in (
        "to_file",
        "abs_file",
        "to_new",
        "abs_new",
        "sub/up",
        "two_hops",
        "linkdir/new.pdf",
        "linkdir/inner",
    ):
        check_destination(tmp_path / ok)
    symlink_or_skip(tmp_path / "a", "b")
    symlink_or_skip(tmp_path / "b", "a")
    with pytest.raises(ValueError, match="loop"):
        check_destination(tmp_path / "a")
    previous = "end"
    for i in range(45):  # a chain longer than the hop cap
        symlink_or_skip(tmp_path / f"h{i}", previous)
        previous = f"h{i}"
    with pytest.raises(ValueError, match="hops"):
        check_destination(tmp_path / previous)


def test_parent_spellings_through_links(tmp_path):
    from tests.unit.simplemask.conftest import symlink_or_skip
    from xpcsviewer.utils.atomic_publish import check_destination

    (tmp_path / "real").mkdir()
    (tmp_path / "file").write_bytes(b"x")
    symlink_or_skip(tmp_path / "into_file", "file")  # a parent that is a file
    if sys.platform != "win32":  # a "." component in a link target is not a path there
        symlink_or_skip(tmp_path / "dot_dir", "real/.")  # a directory spelled with /.
        check_destination(tmp_path / "dot_dir" / "new.pdf")
    with pytest.raises(ValueError, match="not an existing directory"):
        check_destination(tmp_path / "into_file" / "new.pdf")
    with pytest.raises(ValueError, match="not an existing directory"):
        check_destination(tmp_path / "file" / "new.pdf")


# ------------------------------------------------- review round 13


@pytest.mark.parametrize("variant", DEEP_VARIANTS)
def test_report_beyond_the_symlink_limit_is_refused_by_the_renderer(
    record, tmp_path, variant
):
    spelled = deep_links(tmp_path, "r.pdf", variant)
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    with pytest.raises(ValueError):
        render_partition_report(record, spelled, replace=True)
    assert (tmp_path / "real" / "keep").read_bytes() == b"precious"
    after = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert after == before


# ------------------------------------------------- review round 14


def test_a_chain_of_exactly_forty_links_is_valid_and_forty_one_is_not(record, tmp_path):
    from xpcsviewer.utils.atomic_publish import check_destination

    # the OS's own limit (Linux 40, macOS 32): _MAX_LINK_HOPS (40) is only an upper
    # cap on our lstat walk, and the stat probe in check_destination refuses what
    # the kernel cannot follow ("cannot be opened"), so the boundary is the OS's
    limit = symlink_limit(tmp_path)
    (tmp_path / "t.pdf").write_bytes(b"old")
    forty = final_chain(tmp_path, "r40.pdf", limit, "t.pdf")
    check_destination(forty)  # the kernel follows `limit` links to the regular file
    assert render_partition_report(record, forty, replace=True).exists()
    assert (tmp_path / "t.pdf").read_bytes().startswith(b"%PDF")
    assert forty.is_symlink()  # the link stays; its target was replaced

    with pytest.raises(ValueError, match="hops|cannot be opened"):
        check_destination(final_chain(tmp_path, "r41.pdf", limit + 1, "t.pdf"))


def test_a_chain_of_forty_one_links_is_refused_by_the_hop_cap(tmp_path):
    from xpcsviewer.utils.atomic_publish import check_destination

    # our own lstat walk, so the same on every OS (the OS limit is not involved)
    (tmp_path / "t.pdf").write_bytes(b"old")
    with pytest.raises(ValueError, match="hops"):
        check_destination(final_chain(tmp_path, "r41.pdf", 41, "t.pdf"))


def test_a_chain_of_forty_links_to_an_absent_target_creates_it(record, tmp_path):
    from xpcsviewer.utils.atomic_publish import check_destination

    forty = final_chain(tmp_path, "r.pdf", symlink_limit(tmp_path), "new.pdf")
    check_destination(forty)
    render_partition_report(record, forty, replace=True)
    assert (tmp_path / "new.pdf").read_bytes().startswith(b"%PDF")


# ------------------------------------------------- review round 15


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= 52, reason="longdouble is no wider than float64"
)
@pytest.mark.parametrize(("theirs", "same"), [("2e-400", False), ("1e-400", True)])
def test_registration_compares_extended_range_extra_geometry_unnarrowed(
    record, theirs, same
):
    """1e-400 and 2e-400 both read 0.0 in float64: a 50% difference must stay one."""
    extra = dataclasses.replace(
        record, geometry=dict(record.geometry) | {"extra": np.longdouble("1e-400")}
    )
    meta = kernel_meta(record) | {"extra": np.longdouble(theirs)}
    if same:
        check_image_registration(extra, meta)
    else:
        with pytest.raises(PartitionValidationError, match="extra"):
            check_image_registration(extra, meta)


# ------------------------------------------------- review round 16


@pytest.mark.parametrize(
    ("path", "shown"),
    [
        ("/tmp/run\\left.h5", "run\\left.h5"),  # POSIX: a backslash is a name character
        ("C:\\data\\left.h5", "left.h5"),
        ("\\\\server\\share\\left.h5", "left.h5"),
        ("/tmp/r\u00fcn\\l\u00e9ft.h5", "r\u00fcn\\l\u00e9ft.h5"),
        ("/tmp/dir/left.h5", "left.h5"),
    ],
)
def test_footer_shows_the_basename_by_the_paths_own_rules(combined_record, path, shown):
    entries = json.loads(combined_record.attrs["combined_from"])
    entries[0]["path"] = path
    record = dataclasses.replace(
        combined_record,
        attrs=dict(combined_record.attrs, combined_from=json.dumps(entries)),
    )
    texts = _texts(build_report_figure(record, **FIG))
    # the whole basename, then the digest; nothing of the directory before it
    assert any(
        re.fullmatch(rf"combined from: {re.escape(shown)} \([0-9a-f]{{16}}\)", t)
        for t in texts
    )


# ------------------------------------------------- review round 18


@pytest.mark.parametrize(
    ("a", "b", "close"),
    [
        (2.0**-1055, 2.0**-1055 + 2.0**-1074, False),  # 1.91e-6 apart: outside 1e-6
        (1.0, 1.0 * (1 + 0.9e-6), True),  # just inside
        (1.0, 1.0 * (1 + 1.1e-6), False),  # just outside
        (2.0**-1055, 2.0**-1055, True),  # equal subnormals
        (0.0, 0.0, True),
        (0.0, 2.0**-1074, False),
        (1e308, 1e308 * (1 + 1e-9), True),
        (np.inf, np.inf, False),  # both must be finite
        (np.nan, 1.0, False),
    ],
)
@pytest.mark.parametrize("state", ["ignore", "raise"])
def test_relatively_close_divides_so_a_subnormal_ulp_is_not_hidden(a, b, close, state):
    from xpcsviewer.simplemask.partition_report import _relatively_close

    with np.errstate(all=state):
        assert _relatively_close(a, b, 1e-6) is close
        assert _relatively_close(b, a, 1e-6) is close


def test_registration_refuses_a_subnormal_energy_ulp_difference(record):
    a = 2.0**-1055
    mine = dataclasses.replace(record, geometry=dict(record.geometry, energy_kev=a))
    meta = kernel_meta(record) | {"energy": a + 2.0**-1074}
    with pytest.raises(PartitionValidationError, match="energy_kev"):
        check_image_registration(mine, meta)
    check_image_registration(mine, kernel_meta(record) | {"energy": a})


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Python 3.12 st_ctime is the creation time on Windows, so a same-size "
    "rewrite with the mtime put back leaves every FileIdentity field unchanged",
)
def test_a_report_rewritten_in_place_with_its_mtime_restored_is_not_replaced(
    record, tmp_path
):
    dest = tmp_path / "r.pdf"
    dest.write_bytes(b"old")
    identity = file_identity(dest)
    before = os.stat(dest)
    time.sleep(0.05)  # ctime has the kernel's coarse tick granularity
    dest.write_bytes(b"NEW")  # same length, different bytes
    os.utime(dest, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(FileExistsError, match="changed after you confirmed"):
        render_partition_report(record, dest, replace=True, confirmed_identity=identity)
    assert dest.read_bytes() == b"NEW" and list(tmp_path.iterdir()) == [dest]


# ------------------------------------------------ _crop_window half-pixel rounding


@pytest.mark.parametrize(
    ("centre", "half", "size", "window"),
    [
        (0.49999999999999994, 1, 2, (0, 1)),  # just below the half: pixel 0
        (0.5, 1, 2, (0, 2)),  # ties round up: pixel 1
        (1.4999999999999998, 1, 3, (0, 2)),  # pixel 1
        (1.5, 1, 3, (1, 3)),  # pixel 2
        (-0.5, 1, 2, (0, 1)),  # tie rounds up to pixel 0
        (-0.49999999999999994, 1, 2, (0, 1)),
        (-0.5000000000000001, 1, 2, None),  # pixel -1: window [-2, 0)
        (-0.5000000000000001, 2, 2, (0, 1)),  # pixel -1: window [-3, 1)
        (2.0**52 - 0.5, 1, 10, None),  # far beyond the image
        (1e300, 1, 10, None),
        (-1e300, 1, 10, None),
        (float("nan"), 1, 10, None),
        (float("inf"), 1, 10, None),
    ],
)
def test_crop_window_rounds_the_centre_to_its_pixel(centre, half, size, window):
    assert _crop_window(centre, half, size) == window


def test_crop_window_rounds_to_the_nearest_pixel_at_every_magnitude():
    for k in (0, 1, 7, 1000, 2**30):
        below = float(np.nextafter(k + 0.5, 0.0))
        assert _crop_window(below, 1, 2**31) == (max(0, k - 1), k + 1)  # pixel k
        assert _crop_window(k + 0.5, 1, 2**31) == (k, k + 2)  # pixel k + 1


@pytest.mark.parametrize("exists", [False, True], ids=["dangling", "to-a-file"])
def test_a_link_made_while_the_figure_is_built_is_not_followed(
    record, tmp_path, monkeypatch, exists
):
    """The absence check passed; the figure takes long; a link appears at the name."""
    from tests.unit.simplemask.conftest import link_text, symlink_or_skip
    from xpcsviewer.simplemask import partition_report

    dest, target = tmp_path / "r.pdf", tmp_path / "missing.pdf"
    if exists:
        target.write_bytes(b"theirs")
    build = partition_report.build_report_figure

    def build_then_link(*args, **kwargs):
        fig = build(*args, **kwargs)
        symlink_or_skip(dest, target)
        return fig

    monkeypatch.setattr(partition_report, "build_report_figure", build_then_link)
    with pytest.raises(FileExistsError):
        render_partition_report(record, dest)
    assert dest.is_symlink() and link_text(dest) == str(target)
    assert target.exists() == exists
    assert not exists or target.read_bytes() == b"theirs"
    assert not list(tmp_path.glob(".*.tmp"))


def test_a_report_spelling_that_stops_opening_is_not_published(
    record, tmp_path, monkeypatch
):
    from tests.unit.simplemask.conftest import symlink_or_skip
    from xpcsviewer.simplemask import partition_report

    link, spare = tmp_path / "report.pdf", tmp_path / "spare.pdf"
    spare.write_bytes(b"theirs")
    symlink_or_skip(link, spare)
    identity = file_identity(link)
    build = partition_report.build_report_figure

    def build_with_a_hostile_save(*args, **kwargs):
        fig = build(*args, **kwargs)
        save = fig.savefig

        def savefig(path, **kw):
            save(path, **kw)
            link.unlink()
            symlink_or_skip(link, "spare.pdf/.")

        fig.savefig = savefig
        return fig

    monkeypatch.setattr(
        partition_report, "build_report_figure", build_with_a_hostile_save
    )
    with pytest.raises(FileExistsError, match="no longer resolves"):
        render_partition_report(record, link, replace=True, confirmed_identity=identity)
    assert spare.read_bytes() == b"theirs"
    assert not list(tmp_path.glob(".*.tmp"))


def test_a_report_parent_spelling_that_stops_opening_is_not_published(
    record, tmp_path, monkeypatch
):
    from tests.unit.simplemask.conftest import symlink_or_skip
    from xpcsviewer.simplemask import partition_report

    base, alias = tmp_path / "base", tmp_path / "alias"
    base.mkdir()
    symlink_or_skip(alias, base)
    build = partition_report.build_report_figure

    def build_with_a_hostile_save(*args, **kwargs):
        fig = build(*args, **kwargs)
        save = fig.savefig

        def savefig(path, **kw):
            save(path, **kw)
            alias.unlink()
            symlink_or_skip(alias, "missing/../base")

        fig.savefig = savefig
        return fig

    monkeypatch.setattr(
        partition_report, "build_report_figure", build_with_a_hostile_save
    )
    with pytest.raises(FileExistsError, match="no longer resolves"):
        render_partition_report(record, alias / "r.pdf")
    assert list(base.iterdir()) == []


def test_a_report_leaf_link_re_pointed_to_a_non_file_spelling_is_not_published(
    record, tmp_path, monkeypatch
):
    from tests.unit.simplemask.conftest import symlink_or_skip
    from xpcsviewer.simplemask import partition_report

    link = tmp_path / "r.pdf"
    symlink_or_skip(link, "missing")
    build = partition_report.build_report_figure

    def build_with_a_hostile_save(*args, **kwargs):
        fig = build(*args, **kwargs)
        save = fig.savefig

        def savefig(path, **kw):
            save(path, **kw)
            link.unlink()
            symlink_or_skip(link, "missing/.")

        fig.savefig = savefig
        return fig

    monkeypatch.setattr(
        partition_report, "build_report_figure", build_with_a_hostile_save
    )
    with pytest.raises(FileExistsError, match="no longer resolves"):
        render_partition_report(record, link, replace=True)
    assert not (tmp_path / "missing").exists()
    assert not list(tmp_path.glob(".*.tmp"))


def test_a_report_spelling_that_hits_eloop_during_the_save_is_not_published(
    record, tmp_path, monkeypatch
):
    import errno
    import sys

    from xpcsviewer.simplemask import partition_report

    if not sys.platform.startswith("linux"):
        pytest.skip("the 40-traversal limit is Linux's")
    base = tmp_path / "b"
    base.mkdir()
    previous = base
    for i in range(39):
        link = tmp_path / f"d{i}"
        try:
            os.symlink(previous, link)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not available here")
        previous = link
    leaf = base / "r.pdf"
    os.symlink("new.pdf", leaf)
    given = previous / "r.pdf"
    errors = []
    build = partition_report.build_report_figure

    def build_with_a_hostile_save(*args, **kwargs):
        fig = build(*args, **kwargs)
        save = fig.savefig

        def savefig(path, **kw):
            save(path, **kw)
            leaf.unlink()
            os.symlink("next.pdf", leaf)
            os.symlink("new.pdf", base / "next.pdf")
            try:  # 41 traversals: the precondition of the scenario
                os.stat(given)
            except OSError as exc:
                errors.append(exc.errno)

        fig.savefig = savefig
        return fig

    monkeypatch.setattr(
        partition_report, "build_report_figure", build_with_a_hostile_save
    )
    with pytest.raises(FileExistsError, match="no longer resolves"):
        render_partition_report(record, given, replace=True)
    assert not (base / "new.pdf").exists()
    assert errors == [errno.ELOOP]


def test_a_report_through_a_cross_directory_dangling_link_is_written(record, tmp_path):
    from tests.unit.simplemask.conftest import symlink_or_skip

    (tmp_path / "reports").mkdir()
    link = tmp_path / "r.pdf"
    # native separators: Windows cannot resolve a link target spelled with "/"
    to = os.path.join("reports", "new.pdf")
    symlink_or_skip(link, to)
    render_partition_report(record, link, replace=True)
    assert (tmp_path / "reports" / "new.pdf").read_bytes()[:4] == b"%PDF"
    assert os.readlink(link) == to


def test_the_combine_note_has_its_own_footer_line(combined_record):
    note = "scattering image not kept (the inputs' images differ or are missing)"
    marked = dataclasses.replace(
        combined_record, attrs=dict(combined_record.attrs, combine_note=note)
    )
    lines = _text(marked).splitlines()
    assert f"combined: {note}" in lines
    # the image line is the chain's own, and true: the combined file has no range
    assert "image: no frame range recorded" in lines
    # an old combined file (no note) has no such line
    assert not any(
        t.startswith("combined: ") for t in _text(combined_record).splitlines()
    )


def _two_image_inputs(save, first_note):
    frames = '{"begin": 0, "end": 10, "total": 10}'
    a = make_record(cols=slice(0, 4), n0=2)
    b = make_record(cols=slice(4, 8), n0=3)
    image = np.ones(a.mask.shape, np.float32)
    a = dataclasses.replace(a, scattering=image, frame_note=first_note)
    b = dataclasses.replace(
        b, scattering=image, attrs=dict(b.attrs, source_frames=frames)
    )
    return save(a, "a.h5"), save(b, "b.h5")


def test_a_frame_note_and_a_combine_note_both_reach_the_footer(tmp_path, save):
    unknown = "averaged frame range unknown"
    a, b = _two_image_inputs(save, unknown)
    combine_partition_files([a, b], tmp_path / "c.h5")
    back = read_partition_file(tmp_path / "c.h5")
    lines = _text(back).splitlines()
    assert f"image: {unknown}" in lines
    assert any(t.startswith("combined: source_frames omitted") for t in lines), lines


@pytest.mark.parametrize("raw", [np.bytes_(b"\xff"), np.bytes_(b"a\xff\xfe"), 7])
def test_an_unreadable_combine_note_is_marked_and_the_report_renders(
    tmp_path, save, raw
):
    a, b = _two_image_inputs(save, "")
    combine_partition_files([a, b], tmp_path / "c.h5")
    with h5py.File(tmp_path / "c.h5", "r+") as f:
        del f["/qmap"].attrs["combine_note"]
        f["/qmap"].attrs.create("combine_note", raw)  # not text: non-UTF-8 bytes or 7
    back = read_partition_file(tmp_path / "c.h5")
    assert "provenance unreadable: combine_note" in _text(back)
    out = render_partition_report(back, tmp_path / "r.pdf")
    assert out.read_bytes()[:4] == b"%PDF"


@pytest.mark.parametrize("orientation", ["landscape", "portrait"])
def test_a_long_combine_note_fits_the_page(combined_record, orientation):
    rec = dataclasses.replace(
        combined_record, attrs=dict(combined_record.attrs, combine_note="n" * 600)
    )
    fig = build_report_figure(rec, **(FIG | dict(orientation=orientation)))
    _inside(fig)
    assert "n" * 600 not in "\n".join(_texts(fig))
    assert any(t.startswith("combined: n") and "…" in t for t in _texts(fig))


def test_a_combine_note_that_reads_back_with_a_lone_surrogate_is_marked(tmp_path, save):
    a, b = _two_image_inputs(save, "")
    combine_partition_files([a, b], tmp_path / "c.h5")
    with h5py.File(tmp_path / "c.h5", "r+") as f:
        del f["/qmap"].attrs["combine_note"]
        f["/qmap"].attrs.create(  # variable-length UTF-8 holding the byte 0xff
            "combine_note",
            np.array(b"\xff", dtype=object),
            dtype=h5py.string_dtype("utf-8"),
        )
    back = read_partition_file(tmp_path / "c.h5")
    assert back.attrs["combine_note"] == "\udcff"  # what h5py reads back
    assert "provenance unreadable: combine_note" in _text(back)
    out = render_partition_report(back, tmp_path / "r.pdf")
    assert out.read_bytes()[:4] == b"%PDF"
