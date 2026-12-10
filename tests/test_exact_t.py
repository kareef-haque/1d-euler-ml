import numpy as np
import torch

from euler1d.neural import exact_t as ex
from infrastructure.exact import ExactRiemannSolver
from infrastructure.nfv_dataset import sample_specs, sample_strong
from lts_check import STRONG

G = 1.4


def compare(pl, pr, k=401):
    '''max relative error of p*, and of (rho, u, p) sampled at k speeds across the whole fan'''
    t = lambda i, s: torch.tensor(s[:, i], dtype=torch.float64)
    L, R = [t(i, pl) for i in range(3)], [t(i, pr) for i in range(3)]
    st = ex.star(*L, *R, G)
    assert st[4].all()
    refs = [ExactRiemannSolver(a, b, 0.0, G) for a, b in zip(pl, pr)]
    sm = np.array([r.smax() for r in refs])
    xi = np.linspace(-1.2, 1.2, k)[None] * sm[:, None]
    out = ex.sample(*L, *R, torch.tensor(xi), G, st)
    # scaled by max(pL, pR): the reference's brentq has an absolute xtol of 1e-12, too coarse when p* ~ 1e-9
    ep = np.abs(st[0].numpy() - [r.P_star for r in refs]) / np.maximum(pl[:, 2], pr[:, 2])
    e = []
    for i, r in enumerate(refs):
        ref = r.sample(xi[i], 1.0)
        a = np.sqrt(G * max(pl[i, 2] / pl[i, 0], pr[i, 2] / pr[i, 0]))
        sc = (max(pl[i, 0], pr[i, 0]), np.abs(ref[1]).max() + a, max(pl[i, 2], pr[i, 2]))
        e.append(max(np.abs(o[i].numpy() - f).max() / s for o, f, s in zip(out, ref, sc)))
    return ep.max(), max(e)


def test_random_standard():
    pl, pr, _ = sample_specs(1000, np.random.default_rng(0))
    ep, e = compare(pl, pr)
    assert ep < 1e-10 and e < 1e-10, (ep, e)


def test_random_strong():
    pl, pr, _ = sample_strong(1000, np.random.default_rng(1), G)
    ep, e = compare(pl, pr)
    assert ep < 1e-12 and e < 1e-9, (ep, e)


def test_strong_suite():
    pl = np.array([v[0] for v in STRONG.values()])
    pr = np.array([v[1] for v in STRONG.values()])
    ep, e = compare(pl, pr)
    assert ep < 1e-10 and e < 1e-10, (ep, e)


def test_vacuum():
    one = torch.ones(1, dtype=torch.float64)
    a = np.sqrt(G)
    P, uSL, uSR, vac, ok = ex.star(one, -7 * one, one, one, 7 * one, one, G)
    assert vac.all() and ok.all() and P.item() == 0
    assert abs(uSL.item() - (-7 + 2 * a / (G - 1))) < 1e-12 and abs(uSR.item() - (7 - 2 * a / (G - 1))) < 1e-12
    xi = torch.linspace(-8, 8, 801, dtype=torch.float64)[None]
    r, u, p = ex.sample(one, -7 * one, one, one, 7 * one, one, xi, G)
    gap = (xi > uSL) & (xi < uSR)
    assert (r[gap] == 0).all() and (p[gap] == 0).all()
    assert (r >= 0).all() and (p >= 0).all() and torch.isfinite(u).all()
    assert (r.diff().abs() < 0.05).all()  # continuous through both fans to the vacuum


def test_uniform_and_symmetry():
    one = torch.ones(3, dtype=torch.float64)
    r, u, p = one * torch.tensor([0.5, 1.0, 2.0]), one * torch.tensor([-300.0, 0.0, 700.0]), one * 1e5
    xi = torch.linspace(-2000, 2000, 101, dtype=torch.float64)[None].expand(3, -1)
    R, U, P = ex.sample(r, u, p, r, u, p, xi, G)
    assert torch.allclose(R, r[:, None].expand_as(R)) and torch.allclose(U, u[:, None].expand_as(U))
    assert torch.allclose(P, p[:, None].expand_as(P))
    # mirror: (L, R) -> (R', L') with u -> -u gives rho(xi) -> rho(-xi)
    rl, ul, pl, rr, ur, pr = (torch.tensor([v], dtype=torch.float64) for v in (1.0, 50.0, 1e5, 0.125, -20.0, 1e4))
    x = torch.linspace(-1500, 1500, 301, dtype=torch.float64)[None]
    a = ex.sample(rl, ul, pl, rr, ur, pr, x, G)
    b = ex.sample(rr, -ur, pr, rl, -ul, pl, -x, G)
    assert torch.allclose(a[0], b[0]) and torch.allclose(a[1], -b[1]) and torch.allclose(a[2], b[2])
