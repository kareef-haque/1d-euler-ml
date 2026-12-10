import numpy as np
import pytest

from euler1d.solver import EulerSolver
from euler1d.neural import evaluate as ev
from euler1d.neural.adapter import NFVFlux
from euler1d.neural.model import NFVModel
from euler1d.neural.pairwise import PairModel
from infrastructure.solver_config import EulerConfig


def sod(N_ghost=3, dt=1e-6, N=50):
    IC = np.empty((3, N))
    IC[:, :N // 2] = np.array([1.0, 0.0, 1e5 / 0.4])[:, None]
    IC[:, N // 2:] = np.array([0.125, 0.0, 1e4 / 0.4])[:, None]
    return EulerConfig(domain_size=N * 1e-3, N_cells=N, IC=IC, N_ghost=N_ghost, t_max=10 * dt, dt=dt)


def test_classical_any_ghost_count():
    a = EulerSolver(sod(3), verbose=False).Q_hist[-1]
    b = EulerSolver(sod(6), verbose=False).Q_hist[-1]
    assert np.allclose(a, b, rtol=0, atol=1e-12)


def test_transport_model_needs_trained_dt():
    m = PairModel(k=5, mode='transport', cfl=4.0)
    with pytest.raises(ValueError, match='dt'):
        EulerSolver(sod(m.g, dt=1e-6), flux='NFV', nfv=NFVFlux(m), verbose=False)
    EulerSolver(sod(m.g, dt=m.r0 * 1e-3), flux='NFV', nfv=NFVFlux(m), verbose=False)


def test_require_cfl05():
    m = NFVModel()
    ev.require_cfl05(m)
    m.extra = dict(cfl=4.0, dt_mode='global')
    with pytest.raises(ValueError):
        ev.require_cfl05(m)
