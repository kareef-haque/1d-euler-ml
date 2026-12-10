'''
Scalar test of the transport scheme (PairModel mode 'transport' or 'attn' (--arch), density part): each cell sends fractions
T[i -> i+d], d = -k..k (softmax incl. stay, CNN on cells i-2k..i+2k), so u_new_j = sum_i T[i -> j] u_i.
One conserved variable (rho, m = rho u or E) at a time, under one linear PDE at a time:
  adv:  u_t + u_x = 0,      step C = dt/dx    (fixed, non-integer)
  diff: u_t = u_xx,         step D = dt/dx^2
Periodic domain, dx = 1. IC = square wave from the Euler Riemann data (left/right value of the variable).
Exact cell means analytic (antiderivatives). Baselines per step:
  adv:  'lts' = linear-interpolation split hat(C) (classical transport), 'sub' = upwind with substeps at CFL 0.5
  diff: 'gauss' = discrete Gaussian kernel of variance 2D on |d| <= k,  'sub' = FTCS with substeps at D 0.25
'''
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch import nn
from scipy.special import ndtr

from infrastructure.nfv_dataset import sample_specs

GAMMA = 1.4
STEP = dict(adv=3.5, diff=2.0)
P_STAY = 0.9
STAGES = [(1500, 1e-3, 50, 2), (1500, 5e-4, 50, 6), (1500, 2e-4, 100, 12)]
EVAL = (200, 50)


def ics(n, var, rng):
    pl, pr, xf = sample_specs(n, rng)
    out = []
    for s in (pl, pr):
        r, u, p = s.T
        out.append(dict(rho=r, m=r * u, E=p / (GAMMA - 1) + 0.5 * r * u ** 2)[var])
    return out[0], out[1], xf


def exact(a, b, xf, pde, nx, nt):
    '''cell means (n, nt+1, nx); value a on [0, xf L), b on [xf L, L), periodic'''
    L = nx
    e = np.arange(nx + 1, dtype=float)[None, :]
    a, b, x1 = a[:, None], b[:, None], (xf * L)[:, None]
    out = np.empty((len(a), nt + 1, nx))
    for t in range(nt + 1):
        T = t * STEP[pde]
        if pde == 'adv':
            y = e - T
            q, r = np.floor(y / L), np.mod(y, L)
            U = q * (a * x1 + b * (L - x1)) + a * np.minimum(r, x1) + b * np.maximum(r - x1, 0)
        else:
            s = math.sqrt(2 * T) if T > 0 else 1e-12

            def I(z):  # antiderivative of Phi times s
                return s * (z * ndtr(z) + np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi))
            U = a * e
            for j in range(-3, 4):
                U = U + (b - a) * (I((e - x1 - j * L) / s) - I((e - L - j * L) / s))
        out[:, t] = np.diff(U, axis=1)
    return out


class Transport(nn.Module):
    def __init__(self, k, mu, sd, hidden=15, depth=6):
        super().__init__()
        self.k, self.mu, self.sd = k, mu, sd
        L = [nn.Conv1d(1, hidden, 4 * k + 1, padding=2 * k, padding_mode='circular'), nn.ELU()]
        for _ in range(depth - 1):
            L += [nn.Conv1d(hidden, hidden, 1), nn.ELU()]
        L.append(nn.Conv1d(hidden, 2 * k + 1, 1))
        self.net = nn.Sequential(*L)
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()
            self.net[-1].bias[k] = math.log(P_STAY * 2 * k / (1 - P_STAY))

    def fractions(self, u):
        return self.net(((u - self.mu) / self.sd)[:, None]).softmax(1)

    def forward(self, u):
        T = self.fractions(u)
        return sum(torch.roll(T[:, self.k + d] * u, d, -1) for d in range(-self.k, self.k + 1))


class Attn(Transport):
    '''PairModel mode 'attn' (T part, no prior): encoder -> h_j; score q_i.k_j / sqrt(dk) + b_{j-i}, softmax over j'''

    def __init__(self, k, mu, sd, emb=16, dk=8):
        nn.Module.__init__(self)
        self.k, self.mu, self.sd, self.dk = k, mu, sd, dk
        self.enc = nn.Sequential(nn.Conv1d(1, emb, 2 * k + 1, padding=k, padding_mode='circular'), nn.ELU(),
                                 nn.Conv1d(emb, emb, 1), nn.ELU(), nn.Conv1d(emb, emb, 1), nn.ELU())
        self.wq = nn.Conv1d(emb, dk, 1, bias=False)
        self.wk = nn.Conv1d(emb, dk, 1, bias=False)
        self.rel = nn.Parameter(torch.zeros(2 * k + 1))
        with torch.no_grad():
            self.wq.weight.zero_()
            self.rel[k] = math.log(P_STAY * 2 * k / (1 - P_STAY))

    def fractions(self, u):
        H = self.enc(((u - self.mu) / self.sd)[:, None])
        q, K = self.wq(H), self.wk(H)
        s = torch.stack([(q * torch.roll(K, -d, -1)).sum(1) for d in range(-self.k, self.k + 1)], 1)
        return (s / math.sqrt(self.dk) + self.rel.view(1, -1, 1)).softmax(1)


ARCH = dict(trans=Transport, attn=Attn)


def kernel(pde, k):
    d = np.arange(-k, k + 1)
    if pde == 'adv':
        w = np.maximum(0, 1 - np.abs(d - STEP['adv']))
    else:
        w = np.exp(-d ** 2 / (4 * STEP['diff']))
    return w / w.sum()


def apply_kernel(u, w):
    k = len(w) // 2
    return sum(w[k + d] * np.roll(u, d, -1) for d in range(-k, k + 1))


def sub(u, pde):
    if pde == 'adv':
        n = math.ceil(STEP['adv'] / 0.5)
        for _ in range(n):
            u = u - STEP['adv'] / n * (u - np.roll(u, 1, -1))
    else:
        n = math.ceil(STEP['diff'] / 0.25)
        for _ in range(n):
            u = u + STEP['diff'] / n * (np.roll(u, 1, -1) - 2 * u + np.roll(u, -1, -1))
    return u


def roll_np(u0, nt, f):
    out = [u0]
    for _ in range(nt):
        out.append(f(out[-1]))
    return np.stack(out, 1)


def roll_model(m, u0, nt):
    out = [u0]
    for _ in range(nt):
        out.append(m(out[-1]))
    return torch.stack(out, 1)


def mse(U, R, sd):
    '''per-problem scaled MSE over steps 1..nt'''
    return (((U[:, 1:] - R[:, 1:]) / sd) ** 2).mean((1, 2))


def train(pde, var, seed, k, out, arch='trans', batch=32, log=250):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    a, b, _ = ics(20000, var, np.random.default_rng(100))
    v = np.concatenate([a, b])
    mu, sd = float(v.mean()), float(v.std())
    m = ARCH[arch](k, mu, sd)
    hist = []
    t0 = time.time()
    for steps, lr, nx, nt in STAGES:
        # attn's position bias starts at 4.5 for "stay"; at the base lr Adam cannot move it far enough
        opt = torch.optim.Adam([dict(params=[p], lr=lr * (20 if n == 'rel' else 1)) for n, p in m.named_parameters()])
        for it in range(steps):
            R = torch.tensor(exact(*ics(batch, var, rng), pde, nx, nt), dtype=torch.float32)
            loss = mse(roll_model(m, R[:, 0], nt), R, sd).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if it % log == 0 or it == steps - 1:
                hist.append(dict(step=len(hist), nx=nx, nt=nt, loss=loss.item(), t=time.time() - t0))
                print(f'{arch} {pde} {var} nx{nx} nt{nt} it{it} loss {loss.item():.3e} {time.time() - t0:.0f}s', flush=True)
    torch.save(dict(state=m.state_dict(), arch=arch, k=k, mu=mu, sd=sd, hist=hist), os.path.join(out, f'{pde}_{var}.pt'))
    return m, hist


def evaluate(m, pde, var, n=100):
    nx, nt = EVAL
    a, b, xf = ics(n, var, np.random.default_rng(2))
    R = exact(a, b, xf, pde, nx, nt)
    w = kernel(pde, m.k)
    with torch.no_grad():
        M = roll_model(m, torch.tensor(R[:, 0], dtype=torch.float32), nt).double().numpy()
    U = dict(model=M, **{'lts' if pde == 'adv' else 'gauss': roll_np(R[:, 0], nt, lambda u: apply_kernel(u, w)),
                         'sub': roll_np(R[:, 0], nt, lambda u: sub(u, pde))})
    err = {key: mse(u, R, m.sd) for key, u in U.items()}
    curve = {key: (((u - R) / m.sd) ** 2).mean((0, 2)) for key, u in U.items()}
    with torch.no_grad():
        T = m.fractions(torch.tensor(R[:, 0], dtype=torch.float32)).double().numpy()
    return R, U, err, curve, T, w


def plot(res, out, arch='trans'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = dict(rho=r'$\rho$', m=r'$\rho u$', E='$E$')
    for pde in ('adv', 'diff'):
        keys = [r for r in res if r[0] == pde]
        if not keys:
            continue
        fig, ax = plt.subplots(len(keys), 4, figsize=(18, 3.6 * len(keys)), squeeze=False)
        for row, key in zip(ax, keys):
            R, U, err, curve, T, w, hist = res[key]
            var = key[1]
            i = int(np.argmax(R[:, 0].max(1) - R[:, 0].min(1)))  # largest jump in the test set
            x = np.arange(R.shape[-1]) + 0.5
            t = R.shape[1] - 1
            row[0].plot(x, R[i, t], 'k', lw=2, label='exact')
            for name, u in U.items():
                row[0].plot(x, u[i, t], lw=1.2, label=name)
            row[0].set_title(f'{arch} {pde}, {names[var]}: step {t} (test problem {i})')
            row[0].legend(fontsize=8)
            for name, c in curve.items():
                row[1].semilogy(np.arange(1, len(c)), c[1:], label=f'{name} (mean {err[name].mean():.2e})')
            row[1].set_title('scaled MSE vs step (100 test problems)')
            row[1].set_xlabel('step')
            row[1].legend(fontsize=8)
            d = np.arange(-(len(w) // 2), len(w) // 2 + 1)
            Tm = T.mean((0, 2))
            row[2].bar(d - 0.2, w, 0.4, label='lts hat' if pde == 'adv' else 'gauss')
            row[2].bar(d + 0.2, Tm, 0.4, yerr=T.std((0, 2)), label='learned (mean, std over cells)')
            mean_hop = (T * d[None, :, None]).sum(1)
            var_hop = (T * d[None, :, None] ** 2).sum(1) - mean_hop ** 2
            row[2].set_title(f'T[i->i+d]: hop mean {mean_hop.mean():.3f}, var {var_hop.mean():.3f} '
                             f'(exact {STEP["adv"] if pde == "adv" else 0}, {0 if pde == "adv" else 2 * STEP["diff"]})',
                             fontsize=9)
            row[2].set_xlabel('d')
            row[2].legend(fontsize=8)
            row[3].semilogy([h['loss'] for h in hist])
            row[3].set_title('training loss (every 250 steps; stages nt 2/6/12)')
        fig.tight_layout()
        fig.savefig(os.path.join(out, f'{pde}.png'), dpi=110)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pdes', default='adv,diff')
    p.add_argument('--vars', default='rho,m,E')
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--arch', default='trans', choices=list(ARCH))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='scalar_transport/out')
    p.add_argument('--steps', type=float, default=1.0, help='scale the stage lengths')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global STAGES
    STAGES = [(max(1, int(s * a.steps)), lr, nx, nt) for s, lr, nx, nt in STAGES]
    torch.set_num_threads(os.cpu_count())
    res, summ = {}, {}
    for pde in a.pdes.split(','):
        for var in a.vars.split(','):
            m, hist = train(pde, var, a.seed, a.k, a.out, a.arch)
            R, U, err, curve, T, w = evaluate(m, pde, var)
            res[(pde, var)] = (R, U, err, curve, T, w, hist)
            base = 'lts' if pde == 'adv' else 'gauss'
            summ[f'{pde}_{var}'] = {f'ratio_{b}': float(err[b].mean() / err['model'].mean()) for b in U if b != 'model'}
            summ[f'{pde}_{var}'].update({f'mse_{b}': float(e.mean()) for b, e in err.items()},
                                        wins=float((err['model'] < err[base]).mean()))
            print(a.arch, pde, var, summ[f'{pde}_{var}'], flush=True)
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=1)
    plot(res, a.out, a.arch)


if __name__ == '__main__':
    main()
