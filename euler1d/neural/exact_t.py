'''
Exact Riemann solver for the 1D Euler equations (Toro ch. 4), torch, vectorised over any batch shape.
star(): p*, u* by safeguarded Newton (bracketed, falls back to bisection); vacuum generation handled.
sample(): primitive (rho, u, p) of the self-similar solution at xi = x / t.
'''
import torch

GAMMA = 1.4
TOL = 1e-14
CONV = 1e-12  # relative Newton step; 1e-14 sits at round-off and never stops
ITERS = 100


def prim(Q, gamma=GAMMA):
    '''Q (..., 3, ...) on dim -2 -> rho, u, p'''
    r, m, E = Q.unbind(-2)
    u = m / r
    return r, u, (gamma - 1) * (E - 0.5 * m * u)


def cons(r, u, p, gamma=GAMMA):
    return torch.stack([r, r * u, p / (gamma - 1) + 0.5 * r * u * u], -2)


def flux(r, u, p, gamma=GAMMA):
    E = p / (gamma - 1) + 0.5 * r * u * u
    return torch.stack([r * u, r * u * u + p, u * (E + p)], -2)


def _pw(x, k):
    '''x ** k for x >= 0 (0 at x <= 0) with finite gradients at 0'''
    pos = x > 0
    return torch.where(pos, torch.where(pos, x, torch.ones_like(x)) ** k, torch.zeros_like(x))


def _fk(P, r, p, a, g):
    '''Toro (4.6)-(4.7): velocity change across the K wave and its derivative'''
    A, B = 2 / ((g + 1) * r), (g - 1) / (g + 1) * p
    sh = P > p
    q = torch.sqrt(A / (P + B))
    fs, ds = (P - p) * q, q * (1 - (P - p) / (2 * (B + P)))
    x = (P.clamp(min=0) / p)
    fr = 2 * a / (g - 1) * (_pw(x, (g - 1) / (2 * g)) - 1)
    dr = x.clamp(min=TOL) ** (-(g + 1) / (2 * g)) / (r * a)
    return torch.where(sh, fs, fr), torch.where(sh, ds, dr)


def _guess(rL, uL, pL, aL, rR, uR, pR, aR, g):
    '''Toro's adaptive initial guess (PVRS, two-rarefaction, two-shock)'''
    pv = (0.5 * (pL + pR) - 0.125 * (uR - uL) * (rL + rR) * (aL + aR)).clamp(min=TOL)
    pmin, pmax = torch.minimum(pL, pR), torch.maximum(pL, pR)
    z = (g - 1) / (2 * g)
    tr = ((aL + aR - 0.5 * (g - 1) * (uR - uL)).clamp(min=TOL) / (aL / pL**z + aR / pR**z)) ** (1 / z)
    gl = torch.sqrt(2 / ((g + 1) * rL) / (pv + (g - 1) / (g + 1) * pL))
    gr = torch.sqrt(2 / ((g + 1) * rR) / (pv + (g - 1) / (g + 1) * pR))
    ts = ((gl * pL + gr * pR - (uR - uL)) / (gl + gr)).clamp(min=TOL)
    pvrs = (pmax / pmin <= 2) & (pv >= pmin) & (pv <= pmax)
    return torch.where(pvrs, pv, torch.where(pv < pmin, tr, ts))


def star(rL, uL, pL, rR, uR, pR, gamma=GAMMA):
    '''-> p*, u*L, u*R, vacuum mask, converged mask. Without vacuum u*L = u*R = u*; with vacuum p* = 0 and
    u*L, u*R are the vacuum-front speeds of the two rarefactions'''
    g = gamma
    aL, aR = torch.sqrt(g * pL / rL), torch.sqrt(g * pR / rR)
    du = uR - uL
    vac = 2 * (aL + aR) / (g - 1) <= du

    def f(P):
        (a, da), (b, db) = _fk(P, rL, pL, aL, g), _fk(P, rR, pR, aR, g)
        return a + b + du, da + db

    with torch.no_grad():  # iterate off the graph: brackets / bisection would give NaN gradients
        lo = torch.zeros_like(pL)
        hi = torch.maximum(torch.maximum(pL, pR), _guess(rL, uL, pL, aL, rR, uR, pR, aR, g))
        for _ in range(200):
            up = (f(hi)[0] < 0) & ~vac
            if not up.any():
                break
            hi = torch.where(up, hi * 10, hi)
        P = _guess(rL, uL, pL, aL, rR, uR, pR, aR, g).clamp(max=hi)
        ok = vac.clone()
        for _ in range(ITERS):
            F, dF = f(P)
            lo, hi = torch.where(F < 0, P, lo), torch.where(F > 0, P, hi)
            N = P - F / dF
            mid = torch.where(lo > 0, torch.sqrt(lo * hi), 0.5 * hi)
            N = torch.where((N >= lo) & (N <= hi) & torch.isfinite(N), N, mid)
            P, ok = torch.where(ok, P, N), ok | (2 * (N - P).abs() <= CONV * (N + P)) | (F == 0)
            if ok.all():
                break
    if torch.is_grad_enabled():  # one Newton step on the graph = implicit-function gradient at the root
        F, dF = f(P)
        P = torch.where(vac | (P <= 0), P, P - F / torch.where(vac | (P <= 0), torch.ones_like(dF), dF))
    P = torch.where(vac, torch.zeros_like(P), P)
    us = 0.5 * (uL + uR) + 0.5 * (_fk(P, rR, pR, aR, g)[0] - _fk(P, rL, pL, aL, g)[0])
    uSL = torch.where(vac, uL + 2 * aL / (g - 1), us)
    uSR = torch.where(vac, uR - 2 * aR / (g - 1), us)
    return P, uSL, uSR, vac, ok


def _side(s, r, u, p, a, us, ps, g):
    '''left-wave solution at speed s (only valid for s left of the contact); right side by mirroring'''
    x = ps / p
    sh = ps > p
    S = u - a * torch.sqrt(((g + 1) / (2 * g) * x + (g - 1) / (2 * g)).clamp(min=0))
    rsh = r * (x + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * x + 1)
    rra = r * _pw(x, 1 / g)
    head, tail = u - a, us - a * _pw(x, (g - 1) / (2 * g))
    af = (2 / (g + 1) * (a + (g - 1) / 2 * (u - s))).clamp(min=0)
    fr, fu, fp = r * _pw(af / a, 2 / (g - 1)), 2 / (g + 1) * (a + (g - 1) / 2 * u + s), p * _pw(af / a, 2 * g / (g - 1))
    rs = torch.where(sh, rsh, rra)
    pre = torch.where(sh, s < S, s <= head)
    fan = ~sh & (s > head) & (s <= tail)
    one = torch.ones_like(s)
    R = torch.where(pre, r * one, torch.where(fan, fr, rs * one))
    U = torch.where(pre, u * one, torch.where(fan, fu, us * one))
    P = torch.where(pre, p * one, torch.where(fan, fp, ps * one))
    return R, U, P


def sample(rL, uL, pL, rR, uR, pR, xi, gamma=GAMMA, st=None):
    '''states (shape X), xi (shape X + (k,)) -> rho, u, p (shape X + (k,)); st = star(...) to reuse'''
    g = gamma
    P, uSL, uSR, vac, _ = st if st is not None else star(rL, uL, pL, rR, uR, pR, g)
    e = lambda t: t[..., None]
    aL, aR = torch.sqrt(g * pL / rL), torch.sqrt(g * pR / rR)
    l = _side(xi, e(rL), e(uL), e(pL), e(aL), e(uSL), e(P), g)
    rr, ur, pr = _side(-xi, e(rR), -e(uR), e(pR), e(aR), -e(uSR), e(P), g)
    left = xi < e(0.5 * (uSL + uSR))
    gap = e(vac) & (xi > e(uSL)) & (xi < e(uSR))
    z = torch.zeros_like(xi)
    R = torch.where(gap, z, torch.where(left, l[0], rr))
    U = torch.where(gap, xi, torch.where(left, l[1], -ur))
    Pp = torch.where(gap, z, torch.where(left, l[2], pr))
    return R, U, Pp



def ends(rL, uL, pL, rR, uR, pR, gamma=GAMMA, st=None):
    '''slowest and fastest wave speeds (shock speed or rarefaction head)'''
    g = gamma
    P = (st if st is not None else star(rL, uL, pL, rR, uR, pR, g))[0]
    aL, aR = torch.sqrt(g * pL / rL), torch.sqrt(g * pR / rR)
    q = lambda x: torch.sqrt(((g + 1) / (2 * g) * x + (g - 1) / (2 * g)).clamp(min=0))
    lo = torch.where(P > pL, uL - aL * q(P / pL), uL - aL)
    hi = torch.where(P > pR, uR + aR * q(P / pR), uR + aR)
    return lo, hi


def tokens(rL, uL, pL, rR, uR, pR, gamma=GAMMA, st=None):
    '''wave tokens of the exact solution: star densities rsL, rsR, speeds (B, 3 waves) S1, S2, S3 (fans: middle of
    head and tail) and shock flags shL, shR. Vacuum: star states are 0 (use the vac mask from star)'''
    g = gamma
    P, uSL, uSR, vac, _ = st if st is not None else star(rL, uL, pL, rR, uR, pR, g)

    def side(r, u, p, us):
        a, x = torch.sqrt(g * p / r), P / p
        sh = P > p
        S = u - a * torch.sqrt(((g + 1) / (2 * g) * x + (g - 1) / (2 * g)).clamp(min=0))
        rs = torch.where(sh, r * (x + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * x + 1), r * _pw(x, 1 / g))
        fan = 0.5 * ((u - a) + (us - a * _pw(x, (g - 1) / (2 * g))))
        return rs, torch.where(sh, S, fan), sh

    rsL, S1, shL = side(rL, uL, pL, uSL)
    rsR, S3, shR = side(rR, -uR, pR, -uSR)
    return rsL, rsR, torch.stack([S1, 0.5 * (uSL + uSR), -S3], 1), shL, shR
