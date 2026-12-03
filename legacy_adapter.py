"""Reuse the previous project's actual network/loss on the new common benchmark.

This is a matched-condition retraining control, not the archived model/result.
The network uses the old soft BC, unscaled outputs, 2*x-1 input and authors' loss.
"""
import torch
from legacy_harandi.pinn import MixedPINN, mixed_loss
from legacy_harandi.physics import Problem


class LegacyModel(MixedPINN):
    def __init__(self,c):
        super().__init__(width=c['width'],layers=c['layers'],hard=False,jacobian_backend='jets')

    def fields(self,xy):
        return self.state(xy,create_graph=torch.is_grad_enabled())


def build_batch(interior,boundary):
    n,nb = len(interior['xy']),len(boundary['xy'])//4
    b = {k:torch.cat((interior[k],boundary[k])) for k in ('xy','E','k')}
    ids = torch.arange(n+4*nb,device=b['xy'].device)
    b.update(body=ids<n,left=(ids>=n)&(ids<n+nb),right=(ids>=n+nb)&(ids<n+2*nb),
             bottom=(ids>=n+2*nb)&(ids<n+3*nb),top=ids>=n+3*nb)
    return b


def legacy_loss(model,b,c,phase):
    active = {'both':'coupled','T':'thermal','M':'mechanical'}[phase]
    p = Problem(geometry='circle',nu=c['nu'],alpha=c['alpha'],T0=c['T0'])
    # The source function gets E,k directly from b; its old analytic circle is unused.
    return mixed_loss(model,b,p,energy='authors',active=active)
