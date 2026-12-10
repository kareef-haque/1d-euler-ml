'''
Large-time-step (LTS) Godunov with HLLC waves (LeVeque 1985), torch, differentiable.

Interface m (between cells m and m+1) gives 3 waves from the HLLC fan:
  W1 = QL* - QL at SL, W2 = QR* - QL* at S*, W3 = QR - QR* at SR, sum = QR - QL, sum_k S_k W_k = f(QR) - f(QL).
A wave moves nu = S dt/dx cells. The part of each cell it sweeps changes by -W (nu > 0) or +W (nu < 0), in
proportion to the swept fraction. Waves from different interfaces are superposed linearly (no interaction).
At |nu| <= 1 this is exactly first-order HLLC (fluctuation form). Conservative for any nu.
speeds: 'davis' (as schemes/flux/hllc.py), 'einfeldt' (Roe averages), or 'exact' (exact Riemann solutions,
exact_deposit; wave tokens from exact_waves for net; no recon).
LTS is not positivity preserving at |nu| > 1 (a CFL-4 near-vacuum problem went negative in one step); samples
that go negative are redone with substeps at |nu| <= 0.5 (classical, counted in STATS).
'''
import math
import torch
from torch import nn

from euler1d.neural import exact_t as ex

GAMMA = 1.4
EPS = 1e-14


def prim(Q, gamma=GAMMA):
    rho = Q[:, 0]
    u = Q[:, 1] / rho
    return rho, u, (gamma - 1) * (Q[:, 2] - 0.5 * Q[:, 1] * u)


def waves(QL, QR, gamma=GAMMA, speeds='davis'):
    '''QL, QR (B, 3, n) -> W (B, 3 waves, 3 vars, n), S (B, 3, n)'''
    rL, uL, pL = prim(QL, gamma)
    rR, uR, pR = prim(QR, gamma)
    aL = torch.sqrt(gamma * pL.clamp(min=EPS) / rL)
    aR = torch.sqrt(gamma * pR.clamp(min=EPS) / rR)
    if speeds == 'einfeldt':
        sl, sr = rL.sqrt(), rR.sqrt()
        ut = (sl * uL + sr * uR) / (sl + sr)
        at = torch.sqrt((sl * aL**2 + sr * aR**2) / (sl + sr) + 0.5 * sl * sr / (sl + sr)**2 * (uR - uL)**2)
        SL, SR = torch.minimum(uL - aL, ut - at), torch.maximum(uR + aR, ut + at)
    else:
        SL, SR = torch.minimum(uL - aL, uR - aR), torch.maximum(uL + aL, uR + aR)
    Ss = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR))

    def star(Q, r, u, p, S):
        d = S - Ss
        d = torch.where(d >= 0, d.clamp(min=EPS), d.clamp(max=-EPS))
        c = r * (S - u) / d
        return c[:, None] * torch.stack([torch.ones_like(c), Ss, Q[:, 2] / r + (Ss - u) * (Ss + p / (r * (S - u)))], 1)

    QLs, QRs = star(QL, rL, uL, pL, SL), star(QR, rR, uR, pR, SR)
    return torch.stack([QLs - QL, QRs - QLs, QR - QRs], 1), torch.stack([SL, Ss, SR], 1)


def deposit(W, nu):
    '''W (B, 3, 3, n), nu (B, 3, n) in cells -> dQ (B, 3, n + 1) for the cells on both sides of the n interfaces'''
    B, _, _, n = W.shape
    a = nu.detach().abs()
    # non-finite samples stay non-finite through W; waves past the window leave it either way
    K = min(n + 1, max(1, math.ceil(torch.where(torch.isfinite(a), a, 0).max().item())))
    dQ = W.new_zeros(B, 3, n + 1 + 2 * K)
    pos, neg = nu.clamp(min=0), (-nu).clamp(min=0)
    for o in range(K):
        dQ[..., K + 1 + o:K + 1 + o + n] -= ((pos - o).clamp(0, 1)[:, :, None] * W).sum(1)
        dQ[..., K - o:K - o + n] += ((neg - o).clamp(0, 1)[:, :, None] * W).sum(1)
    return dQ[..., K:K + n + 1]


def exact_deposit(Qp, r, gamma=GAMMA):
    '''LTS-Godunov with exact Riemann solutions (LeVeque 1985), superposed linearly.
    H(xi) = xi Q - f(Q) has dH/dxi = Q in fans and is continuous across shocks and contacts (RH), so the part of
    cell [s1, s2] (in cells from the interface) covered by one interface's solution changes by
    r [H(s2 / r) - H(s1 / r)] - Q0 (r = dt/dx). Exact fans, conservative for any CFL, = Godunov at |nu| <= 1.
    -> dQ (B, 3, n + 1), nu (B, 2, n) of the slowest and fastest waves'''
    L, R = ex.prim(Qp[..., :-1], gamma), ex.prim(Qp[..., 1:], gamma)
    st = ex.star(*L, *R, gamma)
    nu = torch.stack(ex.ends(*L, *R, gamma, st), 1) * r
    B, n = L[0].shape
    K = min(n + 1, max(1, math.ceil(_amax(nu))))
    xi = (torch.arange(-K, K + 1, dtype=Qp.dtype, device=Qp.device) / r).expand(B, n, 2 * K + 1)
    s = ex.sample(*L, *R, xi, gamma, st)
    H = (xi[:, :, None] * ex.cons(*s, gamma) - ex.flux(*s, gamma)).transpose(1, 2)
    dH = r[..., None] * H.diff(dim=-1)  # (B, 3, n, 2K): edge pair j spans s in [j - K, j - K + 1]
    dQ = Qp.new_zeros(B, 3, n + 1 + 2 * K)
    for o in range(K):
        dQ[..., K + 1 + o:K + 1 + o + n] += dH[..., K + o] - Qp[..., 1:]
        dQ[..., K - o:K - o + n] += dH[..., K - 1 - o] - Qp[..., :-1]
    return dQ[..., K:K + n + 1], nu


def exact_waves(Qp, gamma=GAMMA):
    '''exact-solution wave tokens: W (B, 3 waves, 3 vars, n) jumps across the 1-wave, contact, 3-wave (sum = QR - QL),
    S (B, 3, n) speeds (fans: middle of head and tail), disc (B, 3, n) shocks and contacts (False under vacuum)'''
    L, R = ex.prim(Qp[..., :-1], gamma), ex.prim(Qp[..., 1:], gamma)
    st = ex.star(*L, *R, gamma)
    P, uSL, uSR, vac, _ = st
    rsL, rsR, S, shL, shR = ex.tokens(*L, *R, gamma, st)
    QLs, QRs = ex.cons(rsL, uSL, P, gamma), ex.cons(rsR, uSR, P, gamma)
    W = torch.stack([QLs - Qp[..., :-1], QRs - QLs, Qp[..., 1:] - QRs], 1)
    disc = torch.stack([shL, torch.ones_like(shL), shR], 1) & ~vac[:, None]
    return torch.where(vac[:, None, None], torch.zeros_like(W), W), S, disc


def _update(Qp, r, gamma, speeds):
    '''-> dQ, W, S, nu (W, S are None for exact)'''
    if speeds == 'exact':
        dQ, nu = exact_deposit(Qp, r, gamma)
        return dQ, None, None, nu
    W, S = waves(Qp[..., :-1], Qp[..., 1:], gamma, speeds)
    return deposit(W, S * r), W, S, S * r


def eig(Q, gamma=GAMMA):
    '''Euler eigen-system at Q (B, 3, M) -> speeds (B, 3, M), right eigenvectors R (B, M, 3 vars, 3 families), L = R^-1'''
    r, u, p = prim(Q, gamma)
    c = torch.sqrt(gamma * p.clamp(min=EPS) / r)
    H = (Q[:, 2] + p) / r
    one = torch.ones_like(u)
    R = torch.stack([torch.stack([one, u - c, H - u * c], -1), torch.stack([one, u, 0.5 * u * u], -1),
                     torch.stack([one, u + c, H + u * c], -1)], -1)
    return torch.stack([u - c, u, u + c], 1), R, torch.linalg.inv(R)


def _minmod(a, b):
    return torch.sign(a) * (a * b > 0) * torch.minimum(a.abs(), b.abs())


BAND_LIM = {'minmod': _minmod,
            'mc': lambda a, b: torch.sign(a) * (a * b > 0) * torch.minimum(2 * torch.minimum(a.abs(), b.abs()), (a + b).abs() / 2),
            'superbee': lambda a, b: torch.sign(a) * (a * b > 0) * torch.maximum(torch.minimum(2 * a.abs(), b.abs()),
                                                                                   torch.minimum(a.abs(), 2 * b.abs())),
            # Liu & Dong (2020) eq. 36: central slope unless one side is more than S_THETA x the other
            'thetas': lambda a, b: torch.where(S_THETA * torch.minimum(a.abs(), b.abs()) >= torch.maximum(a.abs(), b.abs()),
                                               (a + b) / 2, _minmod(a, b))}
S_THETA = 8.0


def _ramp(y):
    '''integral of the zero-mean unit ramp g(x) = x on [-1/2, 1/2] from -inf to y'''
    return torch.where(y.abs() <= 0.5, 0.5 * (y * y - 0.25), torch.zeros_like(y))


def band_deposit(Qp, r, lim='minmod', gamma=GAMMA):
    '''second-order part: the limited slope of each cell, split into characteristic families at the cell state, is a
    zero-mean ramp moved rigidly at that family's speed (nu = lambda r cells); its exact averages over the cells it
    reaches are added. Zero-mean, so conservative for any slope and CFL; for linear advection the cell means plus the
    ramps are the transported reconstruction (time-centred, exact at integer nu). Slopes are 0 in the end cells.
    lim: name in BAND_LIM, or a callable lim(Qp, a, b, nu) -> slopes (B, 3, M - 2) from the characteristic differences
    a (left), b (right) of the interior cells (recon.BandModel). -> dQ (B, 3, M)'''
    lam, R, L = eig(Qp, gamma)
    d = Qp[..., 1:] - Qp[..., :-1]
    ch = lambda x: torch.einsum('bmkv,bvm->bkm', L[:, 1:-1], x)
    a, b = ch(d[..., :-1]), ch(d[..., 1:])
    nu = lam * r
    al = nn.functional.pad(BAND_LIM[lim](a, b) if isinstance(lim, str) else lim(Qp, a, b, nu), (1, 1))
    # Liu & Dong eq. 5: a family's slope is dropped where its characteristics from neighbouring cells cross
    # within the step (bands entering a shock do not keep their strength)
    dn = (nu[..., 1:] - nu[..., :-1]).detach() + 1
    al = al * ((nn.functional.pad(dn, (1, 0), value=1) >= 0) & (nn.functional.pad(dn, (0, 1), value=1) >= 0))
    B, _, M = Qp.shape
    K = math.ceil(_amax(nu)) + 1
    dQ = Qp.new_zeros(B, 3, M + 2 * K)
    for o in range(-K, K + 1):
        w = (_ramp(o + 0.5 - nu) - _ramp(o - 0.5 - nu)) * al
        dQ[..., K + o:K + o + M] += torch.einsum('bmvk,bkm->bvm', R, w)
    return dQ[..., K:K + M]


def _amax(nu):
    a = nu.detach().abs()
    return torch.where(torch.isfinite(a), a, 0).max().item()


def _ok(Q, R, gamma=GAMMA):
    '''trust region around the classical step R: rho, p > 0, > EPS_LIM x R's, p / rho < T_MAX x R's
    (tiny rho at moderate p gives huge sound speeds next step)'''
    (r, _, p), (rr, _, pr) = prim(Q, gamma), prim(R, gamma)
    return (r > 0) & (p > 0) & (r > EPS_LIM * rr) & (p > EPS_LIM * pr) & (p * rr < T_MAX * pr * r)


EPS_LIM, T_MAX = 0.1, 10.0
SUB_NU = 0.5
STATS = dict(steps=0, sub=0, first=0)  # sample-steps, those that needed the substep fallback, band samples redone first-order


def _inner(m, G):
    '''mask (B, M) -> False on the G outer cells per side (they miss waves from outside the window)'''
    if G:
        m = m.clone()
        m[:, :G], m[:, -G:] = False, False
    return m


def classical(Qp, r, gamma=GAMMA, speeds='davis', G=0, bands=None):
    '''LTS step; samples left with rho or p <= 0 in the interior are redone with substeps at |nu| <= SUB_NU
    (first-order HLLC, positive with Einfeldt speeds; exact Godunov for speeds='exact').
    Returns new, W, S, nu, mask of redone samples'''
    dQ, W, S, nu = _update(Qp, r, gamma, speeds)
    neg = lambda Q: _inner(~((lambda r_, u_, p_: (r_ > 0) & (p_ > 0))(*prim(Q, gamma))), G).any(-1)
    new = Qp + dQ
    if bands is not None:
        hi = new + band_deposit(Qp, r, bands, gamma)
        with torch.no_grad():
            nb = neg(hi)
        STATS['first'] += int(nb.sum())
        new = torch.where(nb[:, None, None], new, hi)  # first-order step for samples the bands make negative
    with torch.no_grad():
        sb = neg(new)
    STATS['steps'] += Qp.shape[0]
    if sb.any():
        i = sb.nonzero()[:, 0]
        STATS['sub'] += len(i)
        q, ri = Qp[i], r[i]
        n = max(1, math.ceil(_amax(nu[i]) / SUB_NU))
        for _ in range(n):
            q = q + _update(q, ri / n, gamma, speeds)[0]
        new = new.index_put((i,), q)
    return new, W, S, nu, sb


SLOPE_LIM = 2.0


def safe_slopes(Qp, sig, gamma=GAMMA):
    '''zero the slope of cells whose half-cell states Q -/+ sig/2 leave rho, p > cell / SLOPE_LIM and
    p / rho within SLOPE_LIM x the cell's (conserved-variable slopes can give hot, fast half-cells: max nu 14.5
    instead of 5.4 with superbee at CFL 4 under the looser step trust region)'''
    def ok(Q):
        (r, _, p), (rr, _, pr) = prim(Q, gamma), prim(Qp, gamma)
        return (r * SLOPE_LIM > rr) & (p * SLOPE_LIM > pr) & (p * rr < SLOPE_LIM * pr * r) & (p * rr * SLOPE_LIM > pr * r)
    ok = ok(Qp - sig / 2) & ok(Qp + sig / 2)
    return torch.where(ok[:, None], sig, torch.zeros_like(sig))


def step(Qp, r, gamma=GAMMA, speeds='davis', net=None, G=0, recon=None, bands=None):
    '''Qp (B, 3, M) padded state, r (B, 1, 1) dt/dx -> (new Qp, max |nu|); outer cells are only valid as far
    as waves from outside the window cannot reach; G outer cells per side are ignored by the checks.
    net(Qp, W, S, nu) -> d (B, 3, n): wave speed x e^d, strength x e^-d (S W unchanged, so still conservative).
    speeds='exact': tokens are the exact waves (exact_waves); d acts on shocks and contacts only, fans stay exact;
    works with bands (the learned move is added to the exact + band step).
    Fallback (trust region): interfaces that can reach a cell made invalid vs the classical step use d = 0;
    samples that needed classical substeps use the classical result.
    recon(Qp) -> slopes sig (B, 3, M): the step runs on half-cells Q -/+ sig/2 (nu doubles) and is averaged back,
    so it stays conservative; sig = 0 gives the plain step. net then acts on the half-cell waves.'''
    if recon is not None:
        sig = recon(Qp)
        h = torch.stack([Qp - sig / 2, Qp + sig / 2], -1).flatten(-2)
        new, mx = step(h, 2 * r, gamma, speeds, net, 2 * G)
        return new.unflatten(-1, (-1, 2)).mean(-1), mx / 2
    if speeds == 'exact' and recon is not None:
        raise NotImplementedError('exact core: use bands, not recon')
    cls, W, S, nu, sb = classical(Qp, r, gamma, speeds, G, bands)
    if net is None:
        return cls, _amax(nu)
    keep = sb[:, None, None]
    if speeds == 'exact':
        # a shock or contact contributes exactly deposit(W, nu) to the exact deposit: move it, keep S W (stage 6)
        W, S, disc = exact_waves(Qp, gamma)
        nu = S * r
        base = deposit(W, nu)
        d = net(Qp, W, S, nu) * disc

        def apply(d):
            return torch.where(keep, cls, cls + (deposit(W * torch.exp(-d)[:, :, None], nu * torch.exp(d)) - base))
    else:
        d = net(Qp, W, S, nu)

        def apply(d):
            return torch.where(keep, cls, Qp + deposit(W * torch.exp(-d)[:, :, None], nu * torch.exp(d)))

    new = apply(d)
    # reverting can lengthen a wave and break another cell, so repeat; then whole samples
    for it in range(4):
        with torch.no_grad():
            bad = _inner(~_ok(new, cls, gamma), G)
            if not bad.any():
                break
            if it < 3:
                K = min(d.shape[-1] + 1, max(1, math.ceil(max(_amax(nu * torch.exp(d)), _amax(nu)))))
                # interface m reaches cells m-K+1 .. m+K
                hit = nn.functional.max_pool1d(nn.functional.pad(bad[:, None].double(), (K - 1, K)), 2 * K, 1)[:, 0, :-1] > 0
            else:
                hit = bad.any(-1, keepdim=True).expand(-1, d.shape[-1])
        d = torch.where(hit[:, None], torch.zeros_like(d), d)
        new = apply(d)
    return new, _amax(nu * torch.exp(d))


def rollout(Q, G, dt, dx, gamma=GAMMA, speeds='davis', sub=1, net=None, recon=None, bands=None):
    '''same protocol as baseline.first_order: exact ghost cells from the slice at the start of each step,
    held over sub substeps. Q (B, T, 3, N + 2G) -> (B, T, 3, N), max |nu| over the rollout'''
    B, T, _, M = Q.shape
    N = M - 2 * G
    r = torch.as_tensor(dt, dtype=Q.dtype, device=Q.device).reshape(-1, 1, 1) / dx / sub
    cur, out, mx = Q[:, 0, :, G:G + N], [Q[:, 0, :, G:G + N]], 0.0
    for k in range(1, T):
        for _ in range(sub):
            pad = torch.cat([Q[:, k - 1, :, :G], cur, Q[:, k - 1, :, G + N:]], -1)
            new, m = step(pad, r, gamma, speeds, net, G, recon, bands)
            cur, mx = new[..., G:G + N], max(mx, m)
        out.append(cur)
    return torch.stack(out, 1), mx
