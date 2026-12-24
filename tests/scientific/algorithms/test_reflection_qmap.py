"""Scientific check of the reflection (GISAXS) Q-map at instrument scale."""

import pytest

from scripts.validation import validate_reflection_qmap

pytestmark = pytest.mark.scientific


def test_engine_matches_the_ray_vector_reference(capsys):
    assert validate_reflection_qmap.main(["--binning", "10"]) == 0
    assert capsys.readouterr().out.count("max |q - reference|") == 3


def test_a_wrong_map_is_reported(monkeypatch):
    reference = validate_reflection_qmap._reference_q
    monkeypatch.setattr(
        validate_reflection_qmap,
        "_reference_q",
        lambda *args: reference(*args) + 1e-9,
    )
    assert validate_reflection_qmap.main(["--binning", "10"]) == 1
