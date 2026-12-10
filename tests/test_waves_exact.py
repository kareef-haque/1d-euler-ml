import math
import numpy as np
import torch

from euler1d.neural import exact_t as ex, waves as wv
from infrastructure.nfv_dataset import sample_specs, sample_strong

G = 1.4
T = lambda a: torch.as_tensor(a, dtype=torch.float64)


def _row(prims, pad):
    '''primitive states (B, k, 3) -> conserved Qp (B, 3, k + 2 pad), end states repeated pad times'''
    p = torch.cat([prims[:, :1].expand(-1, pad, -1), prims, prims[:, -1:].expand(-1, pad, -1)], 1)
    return ex.cons(p[..., 0], p[..., 1], p[..., 2], G)


def _rand(B, k, seed=0, strong=False):
    rng = np.random.default_rng(seed)
    f = (lambda n: sample_strong(n, rng, G)) if strong else (lambda n: sample_specs(n, rng))
    return T(f(B * k)[0]).view(B, k, 3)


def _r(Qp, C):
    '''dt/dx giving max |nu| = C'''
    L, R = ex.prim(Qp[..., :-1], G), ex.prim(Qp[..., 1:], G)
    lo, hi = ex.ends(*L, *R, G)
    return (C / torch.maximum(lo.abs(), hi.abs()).amax(-1)).view(-1, 1, 1)


def _godunov(Qp):
    L, R = ex.prim(Qp[..., :-1], G), ex.prim(Qp[..., 1:], G)
    s = ex.sample(*L, *R, torch.zeros(*L[0].shape, 1, dtype=torch.float64), G)
    return ex.flux(*(t[..., 0] for t in s), G)


def test_conservative_any_cfl():
    for C in (0.5, 4.0, 10.0):
        for strong in (False, True):
            Qp = _row(_rand(8, 12, 1, strong), 12)
            r = _r(Qp, C)
            dQ, nu = wv.exact_deposit(Qp, r, G)
            assert math.ceil(wv._amax(nu)) <= 12
            f = ex.flux(*ex.prim(Qp, G), G)
            want = -r[:, 0] * (f[..., -1] - f[..., 0])
            sc = Qp.abs().amax(-1)
            assert ((dQ.sum(-1) - want).abs() / sc).max() < 1e-11, (C, strong)


def test_uniform_flow():
    p = T([[0.7, 250.0, 6e4]]).expand(2, 9, 3)
    Qp = _row(p, 0)
    dQ, _ = wv.exact_deposit(Qp, T(0.004).view(1, 1, 1).expand(2, 1, 1), G)
    assert (dQ.abs() / Qp.abs()).max() < 1e-12


def test_godunov_below_cfl_one():
    Qp = _row(_rand(16, 20, 2), 2)
    r = _r(Qp, 0.9)
    dQ, _ = wv.exact_deposit(Qp, r, G)
    F = _godunov(Qp)
    want = -r * (F[..., 1:] - F[..., :-1])
    assert ((dQ[..., 1:-1] - want).abs() / Qp[..., 1:-1].abs()).max() < 1e-11


def test_contact_moves_exactly_at_integer_nu():
    rho = T([1.0, 1.0, 1.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    p = torch.stack([rho, torch.full_like(rho, 300.0), torch.full_like(rho, 1e5)], -1)[None]
    Qp = _row(p, 0)
    new, _, _, _, sb = wv.classical(Qp, T(2.0 / 300.0).view(1, 1, 1), G, 'exact')
    assert not sb.any()
    assert torch.allclose(new[..., 5:-2], Qp[..., 3:-4], rtol=1e-12, atol=0)


def test_single_riemann_problem_is_exact():
    '''one step from one jump = exact cell averages, at CFL 4 (fans included)'''
    for pl, pr in (((1.0, 0.0, 1e5), (0.125, 0.0, 1e4)), ((1.0, -1500.0, 1e5), (1.0, 1500.0, 1e5)),
                   ((1.0, 0.0, 1e7), (1.0, 0.0, 1e2))):
        p = torch.stack([T(pl)] * 12 + [T(pr)] * 12)[None]
        Qp = _row(p, 0)
        r = _r(Qp, 4.0)
        dQ, _ = wv.exact_deposit(Qp, r, G)
        m = 100003  # midpoint reference: error ~ jump / m in the shock cell; a round m can alias
        x = (torch.arange(24 * m, dtype=torch.float64) + 0.5) / m - 12  # cell units, interface at 0
        s = ex.sample(*(T([v]) for v in pl), *(T([v]) for v in pr), (x / r[0, 0])[None], G)
        ref = ex.cons(*s, G)[0].view(3, 24, m).mean(-1)
        new = (Qp + dQ)[0]
        err = ((new - ref).abs() / ref.abs().amax(-1, keepdim=True)).max()
        assert err < 2e-5, (pl, pr, err)


def test_rollout_runs_and_positive():
    Qp = _row(_rand(4, 6, 3, strong=True), 30)
    r = _r(Qp, 4.0)
    q = Qp
    for _ in range(5):
        q, _ = wv.step(q, r, G, 'exact', G=10)
    rr, _, pp = wv.prim(q)
    assert torch.isfinite(q).all() and (rr > 0).all() and (pp > 0).all()


def test_bands_conservative_and_uniform():
    for lim in ('minmod', 'mc', 'thetas'):
        Qp = _row(_rand(6, 10, 4, strong=True), 14)
        r = _r(Qp, 4.0)
        dQ = wv.band_deposit(Qp, r, lim, G)
        assert (dQ.sum(-1).abs() / Qp.abs().amax(-1)).max() < 1e-12, lim
        U = _row(T([[0.7, 250.0, 6e4]]).expand(1, 9, 3), 0)
        assert (wv.band_deposit(U, T(0.004).view(1, 1, 1), lim, G).abs() / U.abs()).max() < 1e-14


def test_bands_density_wave_exact_at_integer_nu():
    '''contact-family data (u, p constant): cell means + ramps moved 2 cells = the means shifted by 2'''
    N = 40
    x = (torch.arange(N, dtype=torch.float64) + 0.5) / N
    rho = 1 + 0.3 * torch.sin(2 * math.pi * x)
    Q = ex.cons(rho, torch.full_like(x, 100.0), torch.full_like(x, 1e5), G)[None]
    P = 12
    pad = torch.cat([Q[..., -P:], Q, Q[..., :P]], -1)
    for lim in ('minmod', 'thetas'):
        new = wv.classical(pad, T(2 / 100.0).view(1, 1, 1), G, 'exact', P, lim)[0][..., P:-P]
        assert torch.allclose(new, Q.roll(2, -1), rtol=1e-11, atol=0), lim


def test_band_model():
    '''learned limiter: one-hot weights = classical band limiter; conservative; finite gradients through a rollout'''
    from euler1d.neural import recon as rc
    torch.manual_seed(0)
    m = rc.BandModel(4.0, 8).double()
    Qp = _row(_rand(4, 10, 5, strong=True), 14)
    r = _r(Qp, 4.0)
    with torch.no_grad():
        m.net[-1].bias.view(4, 3)[2] = 60.0
    assert torch.allclose(wv.band_deposit(Qp, r, m, G), wv.band_deposit(Qp, r, 'mc', G), rtol=0, atol=1e-9 * Qp.abs().max())
    with torch.no_grad():
        m.net[-1].bias.view(4, 3)[2] = math.log(27.0)
        m.net[-1].weight.normal_(0, 0.3)
    dQ = wv.band_deposit(Qp, r, m, G)
    assert (dQ.sum(-1).abs() / Qp.abs().amax(-1)).max() < 1e-12
    Q = _row(_rand(4, 3, 6), 0)
    Q = torch.cat([Q[..., :1].expand(-1, -1, 30), Q[..., 1:2].expand(-1, -1, 20), Q[..., 2:].expand(-1, -1, 30)], -1)
    Qh = Q[:, None].expand(-1, 4, -1, -1)
    dt = 4e-3 / 1500 * torch.ones(4, dtype=torch.float64)
    P = wv.rollout(Qh, 12, dt, 1e-3, G, 'exact', bands=m)[0]
    P.pow(2).mean().backward()
    g = torch.cat([p.grad.flatten() for p in m.parameters()])
    assert torch.isfinite(P).all() and torch.isfinite(g).all() and g.abs().sum() > 0


def test_exact_waves_tokens():
    '''jumps sum to QR - QL; Rankine-Hugoniot S [Q] = [f] on every shock and contact'''
    for strong in (False, True):
        Qp = _row(_rand(64, 2, 8, strong), 0)
        W, S, disc = wv.exact_waves(Qp, G)
        QL, QR = Qp[..., :-1], Qp[..., 1:]
        vac = ex.star(*ex.prim(QL, G), *ex.prim(QR, G), G)[3][:, None]
        assert ((W.sum(1) - (QR - QL)).abs() * ~vac).max() < 1e-10 * Qp.abs().max()
        st = [QL, QL + W[:, 0], QR - W[:, 2], QR]
        f = [ex.flux(*ex.prim(q, G), G) for q in st]
        for k in range(3):
            res = (S[:, k, None] * W[:, k] - (f[k + 1] - f[k])).abs() / f[0].abs().amax(1, keepdim=True).clamp(min=1)
            assert (res * disc[:, k, None]).max() < 1e-8, (strong, k)
        assert (disc[:, 1] | vac[:, 0]).all()


def test_exact_wave_attn():
    '''zero head = exact core (with and without bands); random d conservative; finite gradients'''
    from euler1d.neural.wave_attn import WaveAttn
    torch.manual_seed(0)
    net = WaveAttn(4.0, emb=8, dk=4, speeds='exact').double()
    Qp = _row(_rand(6, 10, 9), 14)
    r = _r(Qp, 4.0)
    for b in (None, 'mc'):
        ref = wv.classical(Qp, r, G, 'exact', 14, b)[0]
        assert torch.equal(wv.step(Qp, r, G, 'exact', net, 14, bands=b)[0], ref)
    with torch.no_grad():
        net.head[-1].weight.normal_(0, 0.5)
    for b in (None, 'mc'):
        new, cls = wv.step(Qp, r, G, 'exact', net, 14, bands=b)[0], wv.classical(Qp, r, G, 'exact', 14, b)[0]
        assert (new - cls).abs().max() > 1e-3 * Qp.abs().max()
        assert ((new - cls).sum(-1).abs() / Qp.abs().amax(-1)).max() < 1e-11
    Q = _row(_rand(4, 3, 6), 0)
    Q = torch.cat([Q[..., :1].expand(-1, -1, 30), Q[..., 1:2].expand(-1, -1, 20), Q[..., 2:].expand(-1, -1, 30)], -1)
    dt = 4e-3 / 1500 * torch.ones(4, dtype=torch.float64)
    P = wv.rollout(Q[:, None].expand(-1, 4, -1, -1), 12, dt, 1e-3, G, 'exact', net=net, bands='mc')[0]
    P.pow(2).mean().backward()
    g = torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
    assert torch.isfinite(P).all() and torch.isfinite(g).all() and g.abs().sum() > 0
