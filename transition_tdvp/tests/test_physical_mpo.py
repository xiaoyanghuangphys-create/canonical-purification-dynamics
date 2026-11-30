import numpy as np

from factor_tdvp.tangent_solver import tn
from transition_tdvp.physical_mpo import MPOCheckpoint, davidson_interval
from transition_tdvp.physical_mpo_check import check, one_walker
from transition_tdvp.swssb import SWSSBModel, make_swssb


def test_mpo_only_interval_tracks_density_and_root_with_dense_paths_disabled(monkeypatch):
    def forbid(*args, **kwargs):
        raise AssertionError("Dense chain evolution or export")

    monkeypatch.setattr(tn.MPS, "dense", forbid)
    monkeypatch.setattr(SWSSBModel, "rhs", forbid)
    monkeypatch.setattr(SWSSBModel, "reference", forbid)
    result = check()
    assert result["status"] == "accepted" and result["reached"] == result["dt"]
    assert result["physical_target_error"] < 2e-9 and result["cp_error"] < 2e-9
    assert any(not step["accepted"] for step in result["physical_attempts"])


def test_failed_physical_budget_does_not_advance_any_checkpoint_state():
    p = np.array([.22, .25, .25, .28])
    state = MPOCheckpoint(1., one_walker(p), one_walker(np.sqrt(p)), one_walker(p**.25))
    model = make_swssb(4, 0.)
    result, audit = davidson_interval(state, model.mpo_rhs, .25, 4,
                                      physical_options=dict(bond=1, max_trials=1))
    assert result is state and audit["status"] == "physical_budget_exhausted"
    assert audit["physical"]["accepted_steps"] == 0


def test_witness_never_vetoes_an_accurate_density_update():
    p = np.array([.2, .3, .5])
    initial = MPOCheckpoint(0., one_walker(p), one_walker(np.sqrt(p)), one_walker(p*0))
    zero_rhs = lambda rho: tn.scale(rho, 0.)
    final, audit = davidson_interval(initial, zero_rhs, .1, 4, witness_updates=0)
    assert audit["status"] == "accepted" and final.time == .1
    assert not audit["positivity_within_tolerance"]
    assert tn.distance(final.root, initial.root) < 1e-12
