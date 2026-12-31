"""Reference fits for the lower bound of ``f`` in the double-exponential g2 model.

Each case records what the GUI's Fit action returns for a known curve; only
bookkeeping is asserted, never fit quality.
"""

import json
import sys

import numpy as np
import pytest

import xpcsviewer.fitting as fitting
from tests.unit.test_review_r3_fit_status import _write_file
from xpcsviewer.xpcs_file import XpcsFile
from xpcsviewer.xpcs_file.fitting import double_exp_all

pytestmark = [pytest.mark.scientific, pytest.mark.slow]
# `xpcs_file.py` is loaded under the name XpcsFile.__module__ (see xpcs_file/__init__.py)
_positive_delay_fit_data = sys.modules[XpcsFile.__module__]._positive_delay_fit_data

SOLVER = "fit_g2_robust"  # what the Fit action runs; recorded in every row
DOUBLE_ORDER = (
    "a",
    "b1",
    "c1",
    "d",
    "b2",
    "c2",
    "f",
)  # argument order of double_exp_all
SIGMA = 0.01  # g2_err written by _write_file
TAU = np.logspace(-3, 1.5, 60)  # s; all positive, spans both components
# Both labellings are inside the GUI default bounds (b1 <= 100, b2 <= 1) for every f below.
TRUTH = {
    "b1<b2": dict(a=0.2, b1=0.01, c1=1.0, d=1.0, b2=0.5, c2=1.0),
    "b1>b2": dict(a=0.2, b1=0.5, c1=1.0, d=1.0, b2=0.01, c2=1.0),
}


def gui_bounds(
    f_lower,
):  # xpcs.ui defaults, order DOUBLE_ORDER; row 0 minima, row 1 maxima
    return np.array(
        [
            [0.04, 1e-5, 0.5, 0.95, 1e-5, 0.5, f_lower],
            [0.8, 100.0, 2.0, 1.05, 1.0, 2.0, 1.0],
        ]
    )


def swapped(p):  # the equivalent parameter set with the components exchanged
    return p | {
        "b1": p["b2"],
        "c1": p["c2"],
        "b2": p["b1"],
        "c2": p["c1"],
        "f": 1 - p["f"],
    }


def model(p, t=TAU):
    return np.asarray(double_exp_all(t, *(p[k] for k in DOUBLE_ORDER)))


def distance(
    p, q
):  # worst relative error over the seven parameters (truths are non-zero)
    return max(abs(p[k] - q[k]) / abs(q[k]) for k in DOUBLE_ORDER)


def test_model_is_symmetric_under_the_label_swap():
    p = TRUTH["b1<b2"] | {"f": 0.3}
    np.testing.assert_allclose(model(p), model(swapped(p)), rtol=1e-12)


@pytest.mark.parametrize("order", TRUTH)
@pytest.mark.parametrize("f", [0.3, 0.5, 0.7, 0.9])
def test_both_labellings_are_inside_the_gui_bounds(order, f):
    lo, hi = gui_bounds(0.0)
    for p in (TRUTH[order] | {"f": f}, swapped(TRUTH[order] | {"f": f})):
        v = np.array([p[k] for k in DOUBLE_ORDER])
        assert ((v >= lo) & (v <= hi)).all()


@pytest.mark.parametrize("f_true", [0.3, 0.5, 0.7, 0.9])
@pytest.mark.parametrize("order", TRUTH)
@pytest.mark.parametrize("f_lower", [0.501, 0.0])
def test_f_bound_reference(
    f_true, order, f_lower, record_property, tmp_path, monkeypatch, caplog
):
    sequential = {"calls": 0, "raised": False}
    real_sequential = fitting.fit_with_fixed_sequential

    def spy(*args, **kwargs):
        sequential["calls"] += 1
        try:
            return real_sequential(*args, **kwargs)
        except Exception:
            sequential["raised"] = True
            raise

    monkeypatch.setattr(fitting, "fit_with_fixed_sequential", spy)
    truth = TRUTH[order] | {"f": f_true}
    rng = np.random.default_rng(20261208)
    _write_file(
        tmp_path / "s.h5",
        TAU,
        g2=(model(truth) + rng.normal(0, SIGMA, TAU.size))[:, None],
        q=(0.1,),
    )
    xf = XpcsFile(str(tmp_path / "s.h5"))
    # the GUI Fit action's call: g2mod.pg_plot -> fit_g2_robust(..., enable_diagnostics=False, force_refit=True)
    s = xf.fit_g2_robust(
        None,
        None,
        gui_bounds(f_lower),
        [True] * 7,
        "double",
        enable_diagnostics=False,
        force_refit=True,
    )
    # the robust path really ran: no memory-pressure downgrade, no exception fallback to fit_with_fixed
    assert sequential == {"calls": 1, "raised": False}
    ok = bool(s["fit_success"][0])
    rec = {
        "solver": SOLVER,
        "f_true": f_true,
        "order": order,
        "f_lower": f_lower,
        "converged": ok,
        "reason": None,
        "chi2_red": None,  # undefined for a failed fit
        "truth_reachable": f_true >= f_lower or 1 - f_true >= f_lower,
    }  # f = 0.5 is not, at 0.501
    if ok:
        p = dict(zip(DOUBLE_ORDER, map(float, s["fit_val"][0, 0, :])))
        _, t_el, y, sig, _ = xf.get_g2_data(qrange=None, trange=None)
        t_el, y, sig = _positive_delay_fit_data(
            t_el, y, sig
        )  # the samples the fit used
        y, sig = y[:, 0], sig[:, 0]
        keep = np.isfinite(y) & np.isfinite(sig) & (sig > 0)
        n_obs = int(keep.sum())
        chi2 = float(np.sum(((y - model(p, t_el))[keep] / sig[keep]) ** 2))
        rec |= {
            **p,
            "n_obs": n_obs,
            "chi2_red": chi2 / (n_obs - 7) if n_obs > 7 else None,
            "dist_labelled": distance(p, truth),
            "dist_swapped": distance(p, swapped(truth)),
            "reached_swapped": distance(p, swapped(truth)) < distance(p, truth),
            "f_on_bound": bool(
                np.isclose(p["f"], f_lower, atol=1e-6)
                or np.isclose(p["f"], 1.0, atol=1e-6)
            ),
        }
        # undefined (None) without degrees of freedom; finite whenever it is defined
        assert (rec["chi2_red"] is None) == (n_obs <= 7)
        assert rec["chi2_red"] is None or np.isfinite(rec["chi2_red"])
    else:
        assert np.isnan(s["fit_val"][0]).all()  # a failed Q is NaN, never a placeholder
        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        rec["reason"] = "; ".join(warnings) or "non-finite parameters or errors"
    record_property("result", json.dumps(rec, default=float))
