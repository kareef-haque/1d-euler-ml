'''
Stage 4 validation of the band (second-order) LTS step against Liu & Dong (2020):
density wave rho = 1 + 0.2 sin(pi x), u = p = 1, periodic x in [0, 2], t = 2 (their Table 4, 2000 cells), and its
convergence order at CFL 4.5 (their Table 1 is scalar advection: LTS-WA2 minmod 1.65, Theta_s 2.15); Sod (Table 3,
2000 cells, t = 0.2, x in [-0.5, 0.5]); a smooth nonlinear acoustic pulse (self-convergence, no exact solution).
CFL as in the paper: max(|u| + c) dt / dx.
python stage4_check.py
'''
import math
import torch

from euler1d.neural import exact_t as ex, waves as wv

G = 1.4
T = lambda a: torch.as_tensor(a, dtype=torch.float64)


def run(Q, dx, t_end, C, bands, periodic=True):
    '''Q (3, N) -> state at t_end; fixed dt from the initial max |u| + c; returns Q, number of fallback samples'''
    r_, u, p = wv.prim(Q[None])
    dt0 = C * dx / (u.abs() + torch.sqrt(G * p / r_)).max().item()
    n = math.ceil(t_end / dt0 - 1e-9)
    r = T(t_end / n / dx).view(1, 1, 1)
    P = math.ceil(C) + 4
    q = Q[None]
    wv.STATS.update(steps=0, sub=0, first=0)
    for _ in range(n):
        pad = torch.cat([q[..., -P:], q, q[..., :P]], -1) if periodic else \
            torch.cat([q[..., :1].expand(-1, -1, P), q, q[..., -1:].expand(-1, -1, P)], -1)
        q = wv.classical(pad, r, G, 'exact', P, bands)[0][..., P:-P]
    return q[0], wv.STATS['sub'] + wv.STATS['first']


def dens_wave(N):
    dx = 2 / N
    x = (torch.arange(N, dtype=torch.float64) + 0.5) * dx
    rho = 1 + 0.2 * (torch.cos(math.pi * (x - dx / 2)) - torch.cos(math.pi * (x + dx / 2))) / (math.pi * dx)
    one = torch.ones_like(x)
    return ex.cons(rho, one, one, G), rho, dx


def l2(e):
    return e.pow(2).mean().sqrt().item()


def main():
    print('density wave, 2000 cells, t = 2: L2 density error (paper Table 4, LTS-WA2 minmod / Theta_s:')
    print('  CFL 1 1.71e-5 / 7.6e-7, CFL 4 3.38e-6 / 4.29e-7, CFL 10 1.39e-6 / 1.85e-7)')
    Q, rho, dx = dens_wave(2000)
    for C in (1.0, 4.0, 10.0):
        row = []
        for b in (None, 'minmod', 'mc', 'thetas'):
            q, sub = run(Q, dx, 2.0, C, b)
            row.append(f'{b or "first"} {l2(q[0] - rho):.2e}' + (f' (sub {sub})' if sub else ''))
        print(f'  CFL {C:g}: ' + '   '.join(row))
    print('\ndensity wave convergence at CFL 4.5, t = 2 (L2 error, order):')
    for b in (None, 'minmod', 'thetas'):
        prev, out = None, []
        for N in (20, 40, 80, 160, 320):
            Q, rho, dx = dens_wave(N)
            e = l2(run(Q, dx, 2.0, 4.5, b)[0][0] - rho)
            out.append(f'{e:.2e}' + (f' ({math.log2(prev / e):.2f})' if prev else ''))
            prev = e
        print(f'  {b or "first":7s} ' + '  '.join(out))

    print('\nnonlinear acoustic pulse (u = 2 (c - 1) / (g - 1) simple wave), self-convergence at CFL 4, t = 0.1:')
    for b in (None, 'minmod', 'thetas'):
        sols = []
        for N in (100, 200, 400, 800):
            dx = 2 / N
            x = (torch.arange(N, dtype=torch.float64) + 0.5) * dx
            rho = 1 + 0.1 * torch.exp(-((x - 1) / 0.15) ** 2)
            p = rho ** G
            c = torch.sqrt(G * p / rho)
            u = 2 * (c - c.min()) / (G - 1)
            sols.append(run(ex.cons(rho, u, p, G), dx, 0.1, 4.0, b)[0][0])
        av = lambda a: a.view(-1, 2).mean(-1)
        e = [l2(av(sols[i + 1]) - sols[i]) for i in range(3)]
        print(f'  {b or "first":7s} diffs ' + '  '.join(f'{v:.2e}' for v in e) +
              f'   orders {math.log2(e[0] / e[1]):.2f} {math.log2(e[1] / e[2]):.2f}')

    print('\nSod, 2000 cells, t = 0.2: L2 density error vs exact (paper Table 3, minmod / Theta_s:')
    print('  CFL 1 3.98e-3 / 3.04e-3, CFL 4 3.17e-3 / 2.67e-3, CFL 10 2.60e-3 / 2.25e-3; their L2 norm is unstated)')
    N = 2000
    dx = 1 / N
    x = (torch.arange(N, dtype=torch.float64) + 0.5) * dx - 0.5
    L, R = x < 0, x >= 0
    Q = ex.cons(torch.where(L, 1.0, 0.125).double(), torch.zeros_like(x), torch.where(L, 1.0, 0.1).double(), G)
    m = 50
    xs = (x[:, None] + ((torch.arange(m) + 0.5) / m - 0.5) * dx).reshape(1, -1)
    one = lambda v: T([v])
    ref = ex.sample(one(1.0), one(0.0), one(1.0), one(0.125), one(0.0), one(0.1), xs / 0.2, G)[0].view(N, m).mean(-1)
    for C in (1.0, 4.0, 10.0):
        row = []
        for b in (None, 'minmod', 'thetas'):
            q, sub = run(Q, dx, 0.2, C, b, periodic=False)
            row.append(f'{b or "first"} {l2(q[0] - ref):.2e}' + (f' (sub {sub})' if sub else ''))
        print(f'  CFL {C:g}: ' + '   '.join(row))


if __name__ == '__main__':
    main()
