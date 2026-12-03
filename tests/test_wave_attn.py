import numpy as np
import torch

from euler1d.neural import waves as wv
from euler1d.neural.wave_attn import WaveAttn
from infrastructure.nfv_dataset import from_states, make_set


def _model(seed=0, random_head=True):
    torch.manual_seed(seed)
    m = WaveAttn(4.0, emb=8, dk=4).double()
    if random_head:
        torch.nn.init.normal_(m.head[-1].weight, std=1.0)
    return m


def _f(Q):
    r, u, p = wv.prim(Q)
    return torch.stack([Q[:, 1], Q[:, 1] * u + p, u * (Q[:, 2] + p)], 1)


def _sod(C=4.0, G=12):
    d = from_states((1.0, 0.0, 1e5), (0.125, 0.0, 1e4), 0.5, 40, 1, 1e-3, C, G=G, dtype=np.float64)
    return torch.as_tensor(d['Q'][:, 0]), torch.as_tensor(d['dt']).view(-1, 1, 1) / d['dx']


def test_untrained_equals_classical():
    Qp, r = _sod()
    a, _ = wv.step(Qp, r, speeds='einfeldt', net=_model(random_head=False))
    b, _ = wv.step(Qp, r, speeds='einfeldt')
    assert torch.equal(a, b)


def test_conservative_with_random_head():
    Qp, r = _sod()
    m = _model()
    W, S = wv.waves(Qp[..., :-1], Qp[..., 1:], speeds='einfeldt')
    assert m(Qp, W, S, S * r).abs().max() > 0.05
    new, _ = wv.step(Qp, r, speeds='einfeldt', net=m)
    jump = r[0, 0, 0] * (_f(Qp[..., -1:]) - _f(Qp[..., :1]))[0, :, 0]
    assert torch.allclose((new - Qp)[0].sum(-1), -jump, rtol=1e-12, atol=1e-6)


def test_uniform_flow_exact_with_random_head():
    Q = torch.tensor([1.2, 1.2 * 3000.0, 8e4 / 0.4 + 0.5 * 1.2 * 3000.0**2], dtype=torch.float64)
    Qp = Q.view(1, 3, 1).expand(2, 3, 40).clone()
    new, _ = wv.step(Qp, torch.full((2, 1, 1), 1e-3, dtype=torch.float64), speeds='einfeldt', net=_model())
    assert ((new - Qp) / Qp).abs().max() < 1e-14  # star states carry round-off (S* = u), as in the classical step


def test_rollout_gradients_and_validity_on_strong_set():
    d = make_set(8, 30, 3, 1e-3, 'train', 0, 4.0, G=12, dtype=np.float64, strong=True)
    m = _model()
    P, _ = wv.rollout(torch.as_tensor(d['Q']), 12, torch.as_tensor(d['dt']), 1e-3, speeds='einfeldt', net=m)
    assert torch.isfinite(P).all()
    P.pow(2).mean().log().backward()
    g = [p.grad for p in m.parameters() if p.grad is not None]
    assert g and all(torch.isfinite(x).all() for x in g) and sum(x.abs().sum() for x in g) > 0


def test_save_load(tmp_path):
    m = _model()
    m.save(tmp_path / 'm.pt', step=3)
    m2, ck = WaveAttn.load(tmp_path / 'm.pt')
    assert ck['step'] == 3 and all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
