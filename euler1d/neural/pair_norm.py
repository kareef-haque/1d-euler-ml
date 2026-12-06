'''
PairModel 'transport' or 'attn' (architectures unchanged) on problems of any strength. Its dt is built in (dt/dx = r0), so each
problem is rescaled (Euler is scale invariant): density by its initial maximum, velocity by V = r0 dx / dt.
At CFL C the fastest wave is then A_REF, so the network inputs are O(1).
These checkpoints only make sense through rollout() below, not in train_nfv / sod_plateaus / plot_sod_ablation.
'''
import math
import torch

from euler1d.neural import scaling, stepper
from euler1d.neural.model import NFVModel
from euler1d.neural.pairwise import PairModel
from infrastructure.nfv_dataset import S_GLOBAL


def build(C, mode='transport'):
    return PairModel(math.ceil(C) + 1, mode=mode, cfl=C * S_GLOBAL / scaling.A_REF, dtype=torch.float64)


def load(path):
    '''None if the checkpoint is not a pair model'''
    ck = torch.load(path, map_location='cpu', weights_only=False)
    return NFVModel.load(path, torch.float64) if ck.get('meta', {}).get('kind') == 'pair' else None


def rollout(model, Q, G, dt, dx):
    '''as waves.rollout: Q (B, T, 3, N + 2G) physical units -> (B, T, 3, N)'''
    dt = torch.as_tensor(dt, dtype=Q.dtype, device=Q.device).reshape(-1)
    rho, V = Q[:, 0, 0].amax(-1), model.r0 * dx / dt
    s = torch.stack([rho, rho * V, rho * V**2], 1).view(-1, 1, 3, 1)
    return stepper.rollout(model, Q / s, G, dt * V, dx) * s
