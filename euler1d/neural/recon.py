'''
Learned sub-cell reconstruction for the LTS scheme (wave-token attention, milestone 3).

Slope per cell and conserved variable = convex combination of 4 limited slopes: 0 (first order), minmod, MC,
superbee. Each lies in the TVD slope region (0 at extrema; between 0 and 2 min(|a|, |b|) with the sign of a, b), the
region is convex, so any blend does too. Weights: softmax from a CNN on dimensionless neighbour features of cells
i-2..i+2 (log rho and log p ratios, du / c) and the normalised one-sided differences. Half-cells Q -/+ sig/2 go
through waves.step (conservative for any slope; sig = 0 is milestone 1). Optional wave attention (WaveAttn) acts on
the half-cell waves (--waves 1).
'''
import math
import torch
from torch import nn

from euler1d.neural import waves as wv
from euler1d.neural.wave_attn import WaveAttn

NAMES = ('first', 'minmod', 'mc', 'superbee')
NF = 18
P_INIT = 0.9
TINY = 1e-12


def cands(a, b):
    '''one-sided differences a, b -> candidate slopes stacked on dim 1 (NAMES order)'''
    s = torch.sign(a) * (a * b > 0)
    A, Bb = a.abs(), b.abs()
    return torch.stack([torch.zeros_like(a), s * torch.minimum(A, Bb),
                        s * torch.minimum(torch.minimum(2 * A, 2 * Bb), (A + Bb) / 2),
                        s * torch.maximum(torch.minimum(2 * A, Bb), torch.minimum(A, 2 * Bb))], 1)


def limiters(Qp):
    '''Qp (B, 3, M) -> candidate slopes (B, 4, 3, M); 0 in the two end cells'''
    return nn.functional.pad(cands(Qp[..., 1:-1] - Qp[..., :-2], Qp[..., 2:] - Qp[..., 1:-1]), (1, 1))


def fixed(k, gamma=wv.GAMMA):
    '''classical reconstruction with limiter k (index into NAMES)'''
    return lambda Qp: wv.safe_slopes(Qp, limiters(Qp)[:, k], gamma)


def features(Qp, gamma=wv.GAMMA):
    r, u, p = wv.prim(Qp, gamma)
    c = torch.sqrt(gamma * (p / r).clamp(min=TINY))
    pad = lambda x: nn.functional.pad(x[:, None], (2, 2), mode='replicate')[:, 0]
    R, U, P = pad(r), pad(u), pad(p)
    M = r.shape[-1]
    lg = lambda x, y: torch.log(x.clamp(min=TINY) / y.clamp(min=TINY))
    f = []
    for o in (0, 1, 3, 4):
        f += [lg(R[..., o:o + M], r), lg(P[..., o:o + M], p), (U[..., o:o + M] - u) / c]
    a = nn.functional.pad(Qp[..., 1:] - Qp[..., :-1], (1, 0))
    b = nn.functional.pad(Qp[..., 1:] - Qp[..., :-1], (0, 1))
    n = a.abs() + b.abs() + TINY * Qp.abs().clamp(min=TINY)
    x = torch.cat([torch.stack(f, 1), a / n, b / n], 1)
    return torch.nan_to_num(x, 0.0, 20.0, -20.0).clamp(-20, 20)


class ReconModel(nn.Module):
    kind = 'recon'

    def __init__(self, cfl=4.0, emb=32, init=1, waves=0, speeds='einfeldt', gamma=wv.GAMMA, **wave_kw):
        super().__init__()
        self.cfg = dict(cfl=cfl, emb=emb, init=init, waves=waves, speeds=speeds, gamma=gamma, **wave_kw)
        self.speeds, self.gamma = speeds, gamma
        self.net = nn.Sequential(nn.Conv1d(NF, emb, 1), nn.ELU(), nn.Conv1d(emb, emb, 1), nn.ELU(),
                                 nn.Conv1d(emb, 4 * 3, 1))
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.view(4, 3).zero_()[init] = math.log(P_INIT * 3 / (1 - P_INIT))
        # wave attention on the half-cell grid: twice the cells per step
        self.wave = WaveAttn(2 * cfl, speeds=speeds, gamma=gamma, **wave_kw) if waves else None

    def weights(self, Qp):
        B, _, M = Qp.shape
        return self.net(features(Qp, self.gamma)).view(B, 4, 3, M).softmax(1)

    def forward(self, Qp):
        return wv.safe_slopes(Qp, (self.weights(Qp) * limiters(Qp)).sum(1), self.gamma)

    def save(self, path, **extra):
        torch.save(dict(kind=self.kind, cfg=self.cfg, state=self.state_dict(), **extra), path)


class BandModel(nn.Module):
    '''learned limiter for the exact-core LTS bands (waves.band_deposit): per cell and characteristic family, a softmax
    blend of the NAMES slopes of the characteristic differences. Inputs: features (18), family nu (3), normalised
    characteristic differences (6). Stage 5 of the exact-solver plan.'''
    kind = 'band'
    speeds = 'exact'

    def __init__(self, cfl=4.0, emb=32, init=2, gamma=wv.GAMMA):
        super().__init__()
        self.cfg = dict(cfl=cfl, emb=emb, init=init, gamma=gamma)
        self.cfl, self.gamma = cfl, gamma
        self.net = nn.Sequential(nn.Conv1d(NF + 9, emb, 1), nn.ELU(), nn.Conv1d(emb, emb, 1), nn.ELU(),
                                 nn.Conv1d(emb, 4 * 3, 1))
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.view(4, 3).zero_()[init] = math.log(P_INIT * 3 / (1 - P_INIT))

    def weights(self, Qp, a, b, nu):
        n = a.abs() + b.abs() + TINY
        x = torch.cat([features(Qp, self.gamma)[..., 1:-1], (nu[..., 1:-1] / self.cfl).clamp(-5, 5), a / n, b / n], 1)
        B, _, M = a.shape
        return self.net(x).view(B, 4, 3, M).softmax(1)

    def forward(self, Qp, a, b, nu):
        return (self.weights(Qp, a, b, nu) * cands(a, b)).sum(1)

    def save(self, path, **extra):
        torch.save(dict(kind=self.kind, cfg=self.cfg, state=self.state_dict(), **extra), path)


def load(path):
    '''any wave-token checkpoint -> (model, net, recon, speeds) for waves.rollout (band: pass bands=model)'''
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = dict(recon=ReconModel, band=BandModel).get(ck['kind'], WaveAttn)(**ck['cfg']).double()
    m.load_state_dict(ck['state'])
    m.eval()
    if ck['kind'] == 'band':
        return m, None, None, 'exact'
    return (m, m.wave, m, m.speeds) if ck['kind'] == 'recon' else (m, m, None, m.speeds)
