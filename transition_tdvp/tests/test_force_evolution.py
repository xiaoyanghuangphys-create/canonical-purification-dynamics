import numpy as np

from transition_tdvp.benchmarks import get_model
from transition_tdvp.davidson import davidson_force
from transition_tdvp.evolution import Settings, evolve, matrix, psd_root


def test_davidson_diagonal_and_complex_singular_gauge():
    x = np.diag([1., .6, .2])
    rng = np.random.default_rng(213)
    f = rng.normal(size=(3,3)) + 1j*rng.normal(size=(3,3))
    f += f.conj().T.copy()
    result, info = davidson_force(x, x@f + f@x, rtol=1e-11)
    assert info['iterations'] == 1 and info['status'] == 'converged'
    np.testing.assert_allclose(result, f, atol=2e-12)
    q, _ = np.linalg.qr(rng.normal(size=(3,3)) + 1j*rng.normal(size=(3,3)))
    x = (q * [1., .2, 0.]) @ q.conj().T
    k = np.outer(q[:, -1], q[:, -1].conj())
    result, info = davidson_force(x, x@f + f@x + .01*k, rtol=1e-10)
    assert info['status'] == 'incompatible_kernel'
    np.testing.assert_allclose(info['null_forcing'], .01, atol=2e-12)
    np.testing.assert_allclose(result, f-k@f@k, atol=1e-9)


def test_both_monitoring_fits_leave_entire_trajectory_invariant():
    m = get_model('s120', 3, None)
    for method in ('I','II'):
        settings = dict(method=method, chi=4, rtol=1e-6, maxiter=35)
        a, _ = evolve(m, [.02,.03,.04], Settings(**settings, witness_steps=0))
        b, history = evolve(m, [.02,.03,.04], Settings(**settings, witness_steps=3))
        np.testing.assert_allclose(matrix(a), matrix(b), atol=2e-13)
        negative = np.linalg.norm(np.minimum(np.linalg.eigvalsh(matrix(b)), 0))
        assert negative <= history[-1]['witness']['witness_distance'] + 1e-11


def test_endpoint_refinement_uses_independent_physical_path(monkeypatch):
    model = get_model('swssb', 4, .44)
    target = psd_root(model.reference(.4))
    def forbidden(*args):
        raise AssertionError("the update used the benchmark oracle")
    monkeypatch.setattr(model, 'reference', forbidden)
    times = [0., .2, .4]
    x, history = evolve(model, times, Settings('I', 4, rtol=1e-9))
    uncorrected, _ = evolve(model, times, Settings('I', 4, rtol=1e-9, corrections=0))
    assert np.linalg.norm(matrix(x) - target) < .01 * np.linalg.norm(matrix(uncorrected) - target)
    assert all(np.all(np.diff(row['correction_residuals']) < 0) for row in history)


def test_rank_opening_bridge_consumes_one_interval_only():
    for name in ('fermion','s120'):
        m = get_model(name, 3, None)
        for method in ('A','I','II'):
            cfg = Settings(method, 4)
            x, history = evolve(m, [0.,.005], cfg)
            assert len(history) == 1 and history[0]['startup'] == 'finite_channel_root'
            assert history[0]['null_forcing'] > 1 and history[0]['solves'] == []
            np.testing.assert_allclose(matrix(x), psd_root(m.reference(.005)), atol=1e-8)
