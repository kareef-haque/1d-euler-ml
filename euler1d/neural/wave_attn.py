'''
Wave-token attention (milestone 2). Tokens = the 3 HLLC waves of every interface (waves.py).
Each wave gets one learned number d in [-D_MAX, D_MAX]: speed x e^d, strength x e^-d. The flux it carries (S W)
is unchanged, so the scheme stays exactly conservative for any d; d = 0 is the classical LTS scheme.

Features (dimensionless, frame-relative): jumps across the wave (log rho, log p, du / c), (S - u_mean) / c,
nu = S dt/dx, the same jumps across the whole interface, family one-hot.
Attention: wave w (query) attends to itself and to waves within R interfaces (keys, values) that it would meet
within the step: tau = o / (nu_w - nu_v) > 0, bias -beta relu(tau - 1)^2 (soft beyond dt), plus a family-pair bias.
Output head zero-initialised, so the untrained model is the classical scheme.
speeds='exact' (stage 6): tokens are the exact waves (waves.exact_waves), d acts on shocks and contacts only;
bands: classical band limiter underneath (waves.band_deposit), stored in the checkpoint.
'''
import math
import torch
from torch import nn

from euler1d.neural import waves as wv

D_MAX = 0.5
NF = 11
BIG = 1e4
TINY = 1e-12


def features(Qp, W, S, nu, gamma=wv.GAMMA):
    QL, QR = Qp[..., :-1], Qp[..., 1:]
    st = [wv.prim(q, gamma) for q in (QL, QL + W[:, 0], QR - W[:, 2], QR)]
    (rL, uL, pL), (rR, uR, pR) = st[0], st[3]
    c = torch.sqrt(gamma * torch.maximum(pL / rL, pR / rR).clamp(min=TINY))
    um = 0.5 * (uL + uR)
    lg = lambda b, a: torch.log(b.clamp(min=TINY) / a.clamp(min=TINY)).clamp(-20, 20)
    f = []
    for k in range(3):
        (ra, ua, pa), (rb, ub, pb) = st[k], st[k + 1]
        f.append(torch.stack([lg(rb, ra), lg(pb, pa), (ub - ua) / c, (S[:, k] - um) / c, nu[:, k],
                              lg(rR, rL), lg(pR, pL), (uR - uL) / c], 1))
    x = torch.nan_to_num(torch.stack(f, 2), 0.0, 20.0, -20.0).clamp(-20, 20)
    oh = torch.eye(3, dtype=x.dtype, device=x.device).view(1, 3, 3, 1).expand(x.shape[0], 3, 3, x.shape[-1])
    return torch.cat([x, oh], 1)


def shift(t, o):
    '''t[..., m + o] at m, zero outside'''
    if o == 0:
        return t
    z = torch.zeros_like(t[..., :abs(o)])
    return torch.cat([t[..., o:], z], -1) if o > 0 else torch.cat([z, t[..., :o]], -1)


class WaveAttn(nn.Module):
    kind = 'wave_attn'

    def __init__(self, cfl=4.0, R=None, emb=32, dk=16, speeds='einfeldt', d_max=D_MAX, gamma=wv.GAMMA, bands=None):
        super().__init__()
        self.cfg = dict(cfl=cfl, R=R or 2 * math.ceil(cfl) + 1, emb=emb, dk=dk, speeds=speeds, d_max=d_max,
                        gamma=gamma, bands=bands)
        self.R, self.dk, self.d_max, self.speeds, self.gamma, self.bands = self.cfg['R'], dk, d_max, speeds, gamma, bands
        c = lambda i, o, b=True: nn.Conv2d(i, o, 1, bias=b)
        self.enc = nn.Sequential(c(NF, emb), nn.ELU(), c(emb, emb), nn.ELU())
        self.wq, self.wk, self.wv = c(emb, dk, False), c(emb, dk, False), c(emb, emb)
        self.fam = nn.Parameter(torch.zeros(3, 3))
        self.beta = nn.Parameter(torch.tensor(0.0))
        self.head = nn.Sequential(c(2 * emb, emb), nn.ELU(), c(emb, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, Qp, W, S, nu):
        e = self.enc(features(Qp, W, S, nu, self.gamma))
        q, k, v = self.wq(e), self.wk(e), self.wv(e)
        nd = nu.detach()
        ones = torch.ones_like(nd[:, :1])
        offs = range(-self.R, self.R + 1)
        sc = []
        for o in offs:
            s = torch.einsum('bdkn,bdjn->bkjn', q, shift(k, o)) / math.sqrt(self.dk) + self.fam.view(1, 3, 3, 1)
            if o == 0:
                m = torch.eye(3, dtype=torch.bool, device=s.device).view(1, 3, 3, 1)
                s = torch.where(m, s, s - BIG)
            else:
                dn = nd[:, :, None] - shift(nd, o)[:, None]
                tau = o / torch.where(dn.abs() < 1e-9, torch.full_like(dn, 1e-9), dn)
                valid = shift(ones, o)[:, None] > 0
                pen = nn.functional.softplus(self.beta) * (tau - 1).clamp(min=0, max=100) ** 2
                s = torch.where((tau > 0) & valid, s - pen, s - BIG)
            sc.append(s)
        a = torch.softmax(torch.cat(sc, 2), 2).split(3, 2)
        out = sum(torch.einsum('bkjn,bejn->bekn', ai, shift(v, o)) for ai, o in zip(a, offs))
        return self.d_max * torch.tanh(self.head(torch.cat([e, out], 1))[:, 0])

    def save(self, path, **extra):
        torch.save(dict(kind=self.kind, cfg=self.cfg, state=self.state_dict(), **extra), path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        m = cls(**ck['cfg']).double()
        m.load_state_dict(ck['state'])
        return m, ck
