'''
Pressure test: the antisymmetric exchanges P of PairModel 'transport' / 'attn' alone (no fractions T), on linear acoustics
  p_t + v_x = 0,  v_t + p_x = 0   (sound speed 1, v = rho0 c0 u: momentum in pressure units)
p and v cannot be separated: each drives the other. Waves move at +-1, step C = STEP['adv'] cells, periodic, dx = 1.
IC = square wave from the Euler Riemann data. Exact: p + v moves right, p - v moves left.
Baselines: 'lts' = large-step Godunov (both waves shifted by hat(C)), 'sub' = Godunov with substeps at CFL 0.5.
'''
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch import nn

from infrastructure.nfv_dataset import sample_specs
from scalar_transport import run as st

RHO0, P0 = 1.3, 6.75e4  # middle of the data ranges
Z0 = math.sqrt(st.GAMMA * P0 * RHO0)
C = st.STEP['adv']
VARS = ('p', 'v')


def ics(n, rng):
    pl, pr, xf = sample_specs(n, rng)
    return [np.stack([s[:, 2], Z0 * s[:, 1]], 1) for s in (pl, pr)] + [xf]


def split(u):
    return u[..., 0, :] + u[..., 1, :], u[..., 0, :] - u[..., 1, :]


def join(wp, wm):
    return np.stack([(wp + wm) / 2, (wp - wm) / 2], -2)


def flip(f):
    '''left-moving wave = mirrored right-moving wave'''
    return lambda w: f(w[..., ::-1])[..., ::-1]


def exact(a, b, xf, nx, nt):
    '''cell means (n, nt+1, 2, nx)'''
    (ap, am), (bp, bm) = [(s[:, 0] + s[:, 1], s[:, 0] - s[:, 1]) for s in (a, b)]
    return join(st.exact(ap, bp, xf, 'adv', nx, nt), st.exact(bm, am, 1 - xf, 'adv', nx, nt)[..., ::-1])


def classical(f):
    def step(u):
        wp, wm = split(u)
        return join(f(wp), flip(f)(wm))
    return step


class Base(nn.Module):
    def __init__(self, k, mu, sd):
        super().__init__()
        self.k, self.mu, self.sd = k, mu, sd

    def scaled(self, u):
        return torch.stack([u[:, 0] - self.mu, u[:, 1]], 1) / self.sd

    def forward(self, u):
        A = C * self.sd * self.rates(self.scaled(u))
        for d in range(1, self.k + 1):
            u = u - A[:, d - 1] + torch.roll(A[:, d - 1], d, -1)
        return u

    def flux(self, u):
        '''flux through i+1/2, so u_new = u - C (F_i - F_{i-1})'''
        A = self.sd * self.rates(self.scaled(u))
        return sum(torch.roll(A[:, d - 1], s, -1) for d in range(1, self.k + 1) for s in range(d))


class Trans(Base):
    def __init__(self, k, mu, sd, hidden=15, depth=6):
        super().__init__(k, mu, sd)
        L = [nn.Conv1d(2, hidden, 4 * k + 1, padding=2 * k, padding_mode='circular'), nn.ELU()]
        for _ in range(depth - 1):
            L += [nn.Conv1d(hidden, hidden, 1), nn.ELU()]
        L.append(nn.Conv1d(hidden, 2 * k, 1))
        self.net = nn.Sequential(*L)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def rates(self, x):
        return self.net(x).view(len(x), self.k, 2, -1)


class Attn(Base):
    '''pressure part of mode 'attn': P[i, i+d] = g(h_i, h_{i+d}, e_d) - g(h_{i+d}, h_i, e_{-d})'''

    def __init__(self, k, mu, sd, emb=16, ed=4):
        super().__init__(k, mu, sd)
        self.enc = nn.Sequential(nn.Conv1d(2, emb, 2 * k + 1, padding=k, padding_mode='circular'), nn.ELU(),
                                 nn.Conv1d(emb, emb, 1), nn.ELU(), nn.Conv1d(emb, emb, 1), nn.ELU())
        self.off = nn.Parameter(0.1 * torch.randn(2 * k + 1, ed))
        self.pg = nn.Sequential(nn.Conv1d(2 * emb + ed, emb, 1), nn.ELU(), nn.Conv1d(emb, 2, 1))
        nn.init.zeros_(self.pg[-1].weight)

    def rates(self, x):
        H = self.enc(x)

        def g(a, b, d):
            e = self.off[d + self.k].view(1, -1, 1).expand(len(x), -1, x.shape[-1])
            return self.pg(torch.cat([a, b, e], 1))
        P = []
        for d in range(1, self.k + 1):
            J = torch.roll(H, -d, -1)
            P.append(g(H, J, d) - g(J, H, -d))
        return torch.stack(P, 1)


ARCH = dict(trans=Trans, attn=Attn)


def serr(U, R, sd):
    return ((U - R) / sd) ** 2


def train(arch, seed, k, stages, out, batch=32, log=250):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    a, b, _ = ics(20000, np.random.default_rng(100))
    v = np.concatenate([a[:, 0], b[:, 0]])
    m = ARCH[arch](k, float(v.mean()), float(v.std()))
    hist, t0 = [], time.time()
    for steps, lr, nx, nt in stages:
        opt = torch.optim.Adam(m.parameters(), lr)
        for it in range(steps):
            R = torch.tensor(exact(*ics(batch, rng), nx, nt), dtype=torch.float32)
            loss = serr(st.roll_model(m, R[:, 0], nt), R, m.sd)[:, 1:].mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f'non-finite loss: {arch} nt{nt} it{it}')
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if it % log == 0 or it == steps - 1:
                hist.append(loss.item())
                print(f'{arch} nx{nx} nt{nt} it{it} loss {hist[-1]:.3e} {time.time() - t0:.0f}s', flush=True)
    torch.save(dict(state=m.state_dict(), arch=arch, k=k, mu=m.mu, sd=m.sd, hist=hist),
               os.path.join(out, f'pressure_{arch}.pt'))
    return m, hist


def weights(m, R, reach=8):
    '''d(flux of p, v)/d(v, p of cell i+j), j = -reach+1..reach, sampled interfaces; exact sum over all cells = 1'''
    u = torch.tensor(R[:, 5], dtype=torch.float32, requires_grad=True)
    n, F = u.shape[-1], m.flux(u)
    J = np.empty((2, 10, len(u), n))
    for c in (0, 1):
        for q, i in enumerate(range(0, n, n // 10)):
            g, = torch.autograd.grad(F[:, c, i].sum(), u, retain_graph=True)
            J[c, q] = np.roll(g[:, 1 - c].numpy(), n // 2 - i, -1)
    J = J.reshape(2, -1, n)
    return J[..., n // 2 - reach + 1:n // 2 + reach + 1], J.sum(-1)


def lts_weights(reach=8):
    w = np.clip(C - np.arange(reach), 0, 1) / (2 * C)
    return np.concatenate([w[::-1], w])


def evaluate(m, n=100):
    nx, nt = st.EVAL
    R = exact(*ics(n, np.random.default_rng(2)), nx, nt)
    w = st.kernel('adv', m.k)
    with torch.no_grad():
        M = st.roll_model(m, torch.tensor(R[:, 0], dtype=torch.float32), nt).double().numpy()
    U = dict(model=M, lts=st.roll_np(R[:, 0], nt, classical(lambda u: st.apply_kernel(u, w))),
             sub=st.roll_np(R[:, 0], nt, classical(lambda u: st.sub(u, 'adv'))))
    return R, U, {key: serr(u, R, m.sd) for key, u in U.items()}


def plot(m, hist, R, U, E, path, arch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = dict(p='pressure', v=r'momentum ($\rho_0 c_0 u$)')
    J, S = weights(m, R)
    i = int(np.argmax(np.ptp(R[:, 0, 0], axis=-1)))  # largest pressure jump in the test set
    x, j = np.arange(R.shape[-1]) + 0.5, np.arange(-7, 9)
    fig, ax = plt.subplots(2, 5, figsize=(22, 7.4))
    for c, (row, var) in enumerate(zip(ax, VARS)):
        for a, t in zip(row, (10, R.shape[1] - 1)):
            a.plot(x, R[i, t, c], 'k', lw=2, label='exact')
            for name, u in U.items():
                a.plot(x, u[i, t, c], lw=1.2, label=name)
            a.set_title(f'{arch} {names[var]}: step {t} (test problem {i})', fontsize=10)
            a.legend(fontsize=8)
        for name, e in E.items():
            cur = e[:, 1:, c].mean((0, 2))
            row[2].semilogy(np.arange(1, len(cur) + 1), cur, label=f'{name} (mean {cur.mean():.2e})')
        row[2].set_title('scaled MSE vs step (100 test problems)')
        row[2].set_xlabel('step')
        row[2].legend(fontsize=8)
        row[3].bar(j - 0.2, lts_weights(), 0.4, label='lts')
        row[3].bar(j + 0.2, J[c].mean(0), 0.4, yerr=J[c].std(0), label='learned (mean, std over interfaces)')
        row[3].set_title(f'd({var} flux)/d({VARS[1 - c]} of cell i+j): sum {S[c].mean():.3f} +- {S[c].std():.3f} (exact 1)',
                         fontsize=9)
        row[3].set_xlabel('j (interface between 0 and 1)')
        row[3].legend(fontsize=8)
        row[4].semilogy(hist)
        row[4].set_title('training loss, p + v (every 250 steps; nt 2/6/12)', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return S


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arch', default='trans', choices=list(ARCH))
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='scalar_transport/out_pressure')
    p.add_argument('--steps', type=float, default=1.0, help='scale the stage lengths')
    p.add_argument('--nt', type=int, default=0, help='no training: plot the saved model after nt steps')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.nt:
        c = torch.load(os.path.join(a.out, f'pressure_{a.arch}.pt'))
        m = ARCH[a.arch](c['k'], c['mu'], c['sd'])
        m.load_state_dict(c['state'])
        st.EVAL = (st.EVAL[0], a.nt)
        plot(m, c['hist'], *evaluate(m), os.path.join(a.out, f'pressure_{a.arch}_{a.nt}.png'), a.arch)
        return
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    stages = [(max(1, int(s * a.steps)), lr, nx, nt) for s, lr, nx, nt in st.STAGES]
    m, hist = train(a.arch, a.seed, a.k, stages, a.out)
    R, U, E = evaluate(m)
    S = plot(m, hist, R, U, E, os.path.join(a.out, f'pressure_{a.arch}.png'), a.arch)
    summ = dict(params=sum(q.numel() for q in m.parameters()))
    for T in (12, R.shape[1] - 1):
        for c, var in enumerate(VARS):
            e = {key: x[:, 1:T + 1, c].mean((1, 2)) for key, x in E.items()}
            summ[f'{var}_{T}'] = dict({f'mse_{key}': float(x.mean()) for key, x in e.items()},
                                      ratio_lts=float(e['lts'].mean() / e['model'].mean()),
                                      ratio_sub=float(e['sub'].mean() / e['model'].mean()),
                                      wins_lts=float((e['model'] < e['lts']).mean()),
                                      wins_sub=float((e['model'] < e['sub']).mean()),
                                      flux_sum=[float(S[c].mean()), float(S[c].std())])
    with open(os.path.join(a.out, f'summary_{a.arch}.json'), 'w') as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == '__main__':
    main()
