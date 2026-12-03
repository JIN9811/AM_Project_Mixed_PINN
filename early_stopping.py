"""Validation-only model selection. No training-loss threshold or test feedback."""
import numpy as np


def split_indices(count,fraction=.2,seed=20261203):
    ids=np.random.default_rng(seed).permutation(count)
    nv=int(round(count*fraction))
    return np.sort(ids[:nv]),np.sort(ids[nv:])


def group_score(pred,reference,weights):
    scores=[]
    for columns in ([0,1],[2,3,4],[5],[6,7]):
        ref=reference[:,columns]
        diff=pred[:,columns]-ref
        den=float(np.sum(weights[:,None]*ref**2))
        if den<=1e-28:
            raise ValueError('A validation group has zero FEM norm')
        scores.append(float(np.sqrt(np.sum(weights[:,None]*diff**2)/den)))
    return float(np.mean(scores)),dict(zip(('u','sigma','T','q'),scores))


class Monitor:
    def __init__(self,minimum,patience,relative_delta):
        self.minimum=minimum
        self.patience=patience
        self.relative_delta=relative_delta
        self.best=None
        self.anchor=None
        self.bad=0

    def update(self,step,score):
        if not np.isfinite(score):
            raise FloatingPointError('Non-finite validation score')
        improved=self.best is None or score<self.best
        if improved:
            self.best=score
        significant=self.anchor is None or score<self.anchor*(1-self.relative_delta)
        if significant:
            self.anchor=score
            self.bad=0
        elif step>=self.minimum:
            self.bad+=1
        # Before warmup, history cannot consume the stopping patience.
        if step<self.minimum:
            self.bad=0
        return improved,step>=self.minimum and self.bad>=self.patience
