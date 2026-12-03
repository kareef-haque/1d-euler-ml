import numpy as np
import torch

from euler1d.neural import waves as wv
from euler1d.neural.baseline import first_order
from infrastructure.nfv_dataset import from_states, sample_specs


def _states(n, seed=0):
    pl, pr, _ = sample_specs(n, np.random.default_rng(seed))
    c = lambda s: torch.as_tensor(np.stack([s[:, 0], s[:, 0] * s[:, 1], s[:, 2] / 0.4 + 0.5 * s[:, 0] * s[:, 1]**2]),
                                  dtype=torch.float64).T[..., None]
    return c(pl), c(pr)


def _f(Q):
    r, u, p = wv.prim(Q)
    return torch.stack([Q[:, 1], Q[:, 1] * u + p, u * (Q[:, 2] + p)], 1)


def test_waves_sum_and_rankine_hugoniot():
    QL, QR = _states(200)
    for sp in ('davis', 'einfeldt'):
        W, S = wv.waves(QL, QR, speeds=sp)
        assert torch.allclose(W.sum(1), QR - QL, rtol=1e-12, atol=1e-9)
        assert torch.allclose((S[:, :, None] * W).sum(1), _f(QR) - _f(QL), rtol=1e-10, atol=1e-6)


def test_deposit_by_hand():
    W = torch.zeros(1, 3, 3, 1, dtype=torch.float64)
    W[0, 2, :, 0] = 1.0
    nu = torch.tensor([[[0.0], [0.0], [2.5]]], dtype=torch.float64)
    d = wv.deposit(W, nu)[0, 0]
    assert torch.allclose(d, torch.tensor([0.0, -1.0], dtype=torch.float64))  # only the 2 cells next to it fit
    Wp = torch.zeros(1, 3, 3, 5, dtype=torch.float64)
    Wp[0, 0, :, 1] = 1.0
    nup = torch.zeros(1, 3, 5, dtype=torch.float64)
    nup[0, 0, 1] = -1.5
    d = wv.deposit(Wp, nup)[0, 0]
    assert torch.allclose(d, torch.tensor([0.5, 1.0, 0, 0, 0, 0], dtype=torch.float64))


def _data(cfl, G, nt=8, n=6):
    pl, pr, xf = sample_specs(n, np.random.default_rng(3))
    return from_states(pl, pr, xf, 30, nt, 1e-3, cfl, G=G, dtype=np.float64)


def test_equals_hllc1_at_cfl_half():
    d = _data(0.5, 3)
    P, mx = wv.rollout(torch.as_tensor(d['Q']), 3, torch.as_tensor(d['dt']), d['dx'])
    B = first_order(d['Q'], 3, d['dt'], d['dx'])
    assert mx <= 1
    assert np.allclose(P.numpy(), B, rtol=1e-11, atol=1e-8)


def test_uniform_flow_exact():
    Q = torch.tensor([1.2, 1.2 * 300.0, 8e4 / 0.4 + 0.5 * 1.2 * 300.0**2], dtype=torch.float64)
    Qp = Q.view(1, 3, 1).expand(2, 3, 40).clone()
    new, _ = wv.step(Qp, torch.full((2, 1, 1), 4.0 / 1500.0, dtype=torch.float64))
    assert torch.equal(new, Qp)


def test_conservative_at_large_cfl():
    pl, pr = (1.0, 0.0, 1e5), (0.125, 0.0, 1e4)
    d = from_states(pl, pr, 0.5, 40, 1, 1e-3, 3.0, G=6, dtype=np.float64)
    Qp = torch.as_tensor(d['Q'][:, 0])
    r = torch.as_tensor(d['dt']).view(-1, 1, 1) / d['dx']
    new, mx = wv.step(Qp, r)
    assert 1 < mx < 6  # Davis speeds: SR = 374 m/s vs exact shock 693 m/s, so nu = 1.62 at CFL 3
    jump = r[0, 0, 0] * (_f(Qp[..., -1:]) - _f(Qp[..., :1]))[0, :, 0]
    assert torch.allclose((new - Qp)[0].sum(-1), -jump, rtol=1e-12, atol=1e-6)


def test_near_vacuum_fallback_positive_and_conservative():
    # LTS alone gives p < 0 here in one step at CFL 4 (strong train set states; interface 3/4 into a cell)
    pl, pr = (0.4716, -7304.0, 52442.0), (0.1315, 3978.5, 710170.0)
    d = from_states(pl, pr, 0.5 + 0.75 / 60, 60, 1, 1e-3, 4.0, G=12, dtype=np.float64)
    Qp = torch.as_tensor(d['Q'][:, 0])
    r = torch.as_tensor(d['dt']).view(-1, 1, 1) / d['dx']
    wv.STATS.update(steps=0, sub=0)
    new, _ = wv.step(Qp, r, speeds='einfeldt', G=12)
    assert wv.STATS['sub'] == 1
    rho, _, p = wv.prim(new[..., 12:-12])
    assert (rho > 0).all() and (p > 0).all()
    jump = r[0, 0, 0] * (_f(Qp[..., -1:]) - _f(Qp[..., :1]))[0, :, 0]
    assert torch.allclose((new - Qp)[0].sum(-1), -jump, rtol=1e-12, atol=1e-6)


def test_gradients_flow():
    d = _data(2.0, 5, nt=3, n=2)
    Q = torch.as_tensor(d['Q']).requires_grad_(True)
    P, _ = wv.rollout(Q, 5, torch.as_tensor(d['dt']), d['dx'])
    P.sum().backward()
    assert torch.isfinite(Q.grad).all() and Q.grad.abs().sum() > 0
