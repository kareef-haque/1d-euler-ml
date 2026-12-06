import numpy as np
import torch

from euler1d.neural import waves as wv, recon as rc
from infrastructure.nfv_dataset import from_states, make_set


def _f(Q):
    r, u, p = wv.prim(Q)
    return torch.stack([Q[:, 1], Q[:, 1] * u + p, u * (Q[:, 2] + p)], 1)


def _sod(k=3, C=4.0, G=12):
    '''exact Sod cell means after k steps (rarefaction fan spans cells, so slopes are nonzero)'''
    d = from_states((1.0, 0.0, 1e5), (0.125, 0.0, 1e4), 0.5, 80, k, 1e-3, C, G=G, dtype=np.float64)
    return torch.as_tensor(d['Q'][:, k]), torch.as_tensor(d['dt']).view(-1, 1, 1) / d['dx']


def test_limiters_tvd():
    x = torch.linspace(0, 1, 9, dtype=torch.float64)
    Q = torch.stack([1 + x, 2 * x, (x - 0.5)**2], 0)[None]  # linear, linear, extremum at the centre
    c = rc.limiters(Q)
    assert torch.allclose(c[0, 1:, 0, 1:-1], torch.full_like(c[0, 1:, 0, 1:-1], 1 / 8))  # all = slope on linear data
    assert (c[0, :, 2, 4] == 0).all() and (c[:, :, :, [0, -1]] == 0).all()
    a, b = Q[..., 1:-1] - Q[..., :-2], Q[..., 2:] - Q[..., 1:-1]
    m = torch.minimum(a.abs(), b.abs())
    assert (c[..., 1:-1].abs() <= 2 * m + 1e-15).all() and (c[..., 1:-1] * a >= 0).all()


def test_zero_slopes_equal_plain_step():
    Qp, r = _sod()
    a, _ = wv.step(Qp, r, speeds='einfeldt', G=12, recon=torch.zeros_like)
    b, _ = wv.step(Qp, r, speeds='einfeldt', G=12)
    assert torch.allclose(a, b, rtol=1e-13, atol=1e-9)


def test_conservative_with_limiters_at_cfl4():
    Qp, r = _sod()
    for k in range(1, 4):
        sig = rc.fixed(k)(Qp)
        assert sig.abs().max() > 0
        new, _ = wv.step(Qp, r, speeds='einfeldt', G=12, recon=rc.fixed(k))
        jump = r[0, 0, 0] * (_f(Qp[..., -1:]) - _f(Qp[..., :1]))[0, :, 0]
        assert torch.allclose((new - Qp)[0].sum(-1), -jump, rtol=1e-12, atol=1e-6)


def test_model_rollout_valid_gradients_and_waves_init():
    d = make_set(8, 30, 3, 1e-3, 'train', 0, 4.0, G=12, dtype=np.float64, strong=True)
    Q, dt = torch.as_tensor(d['Q']), torch.as_tensor(d['dt'])
    torch.manual_seed(0)
    m = rc.ReconModel(4.0, emb=8, waves=1, dk=4).double()
    P, _ = wv.rollout(Q, 12, dt, 1e-3, speeds='einfeldt', recon=m, net=m.wave)
    P0, _ = wv.rollout(Q, 12, dt, 1e-3, speeds='einfeldt', recon=m)
    assert torch.equal(P, P0)  # zero-initialised wave head: d = 0
    rho, _, p = wv.prim(P.flatten(0, 1))
    assert torch.isfinite(P).all() and (rho > 0).all() and (p > 0).all()
    P.pow(2).mean().log().backward()
    g = [p.grad for p in m.net.parameters() if p.grad is not None]
    assert g and all(torch.isfinite(x).all() for x in g) and sum(x.abs().sum() for x in g) > 0


def test_save_load(tmp_path):
    m = rc.ReconModel(4.0, emb=8, init=2).double()
    torch.nn.init.normal_(m.net[-1].weight)
    m.save(tmp_path / 'm.pt', step=3)
    m2, net, rec, speeds = rc.load(tmp_path / 'm.pt')
    Qp, _ = _sod()
    assert net is None and rec is m2 and speeds == 'einfeldt' and torch.equal(m(Qp), m2(Qp))
