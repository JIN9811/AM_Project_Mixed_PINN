"""Scaled mixed PINN and Q4 evaluation; see IMPLEMENTATION_KO.txt.

The eight independent networks are batched only for computation. FEM values never
enter loss gradients; they do select checkpoints through validation. Forward-mode
first derivatives are exact and differentiable in
network weights, following the earlier project's harandi/jets.py implementation.
"""
from pathlib import Path
import json
import hashlib
import os
import time
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
FIELDS = ('ux', 'uy', 'sxx', 'syy', 'sxy', 'T', 'qx', 'qy')
UNITS = ('paper length unit', 'paper length unit', 'GPa', 'GPa', 'GPa', 'K', 'paper heat-flux unit', 'paper heat-flux unit')


def read_config():
    return json.loads((ROOT/'config.json').read_text(encoding='utf-8'))


def atomic_replace(temporary,path,timeout=10.0):
    """Retry Windows sharing violations from readers, preserving the old file.

    PowerShell/status viewers may briefly open a file without FILE_SHARE_DELETE.
    os.replace is atomic, but must wait for those readers to release their handle.
    Permanent access problems still raise after a bounded retry interval.
    """
    deadline=time.monotonic()+timeout
    delay=.01
    while True:
        try:
            os.replace(temporary,path)
            return
        except PermissionError:
            if time.monotonic()>=deadline:
                raise
            time.sleep(delay)
            delay=min(.25,delay*2)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    atomic_replace(tmp,path)


def scales(c):
    L, dT = c['L'], c['T_left']-c['T_right']
    # Max displacement of the exact homogeneous, restrained plane-strain solution.
    cu = (1+c['nu'])/(8*(1-c['nu']))
    sig = c['E_mat']*c['alpha']*dT/(1-2*c['nu'])
    return dict(T=dT, q=c['k_mat']*dT/L, eps=c['alpha']*dT,
                sig=sig, u=cu*c['alpha']*dT*L,
                eM=sig*c['alpha']*dT*L**2, eT=c['k_mat']*dT**2, c_u=cu)


def recover_phase(a):
    """Invert CP's nodal arithmetic averages, retaining the exact pixel geometry."""
    n = int(round(np.sqrt(len(a))))-1
    ix, iy = np.rint(a[:,2]*n).astype(int), np.rint(a[:,3]*n).astype(int)
    v = np.empty((n+1,n+1))
    v[iy,ix] = (a[:,4]-.5)/.5
    counts = np.zeros_like(v)
    for di,dj in ((0,0),(0,1),(1,0),(1,1)):
        counts[di:di+n,dj:dj+n] += 1
    phase = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            old = (phase[i-1,j] if i else 0)+(phase[i,j-1] if j else 0)+(phase[i-1,j-1] if i and j else 0)
            phase[i,j] = counts[i,j]*v[i,j]-old
    if not np.allclose(phase, np.rint(phase), atol=1e-10) or phase.min() < -1e-10 or phase.max() > 1+1e-10:
        raise ValueError('CP.txt is not invertible to a binary pixel material map')
    phase = np.rint(phase).astype(np.int8)
    recovered = np.zeros_like(v)
    for di,dj in ((0,0),(0,1),(1,0),(1,1)):
        recovered[di:di+n,dj:dj+n] += phase
    error = float(np.max(np.abs(recovered/counts-v)))
    if error > 1e-10:
        raise ValueError('Recovered element material does not reproduce all CP nodes')
    return phase, dict(nodal_reconstruction_max_error=error, inclusion_elements=int(phase.sum()),
                      elements=n*n, material_remap='source 0.5/1.0 phase -> experiment 0.3/1.0')


def elastic_state(strain, T, E, c):
    """Engineering strain [exx, eyy, gamma_xy]; full 3D plane-strain energy."""
    nu = c['nu']
    lam, mu = E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu))
    ex, ey, gamma = strain.unbind(-1)
    eth = c['alpha']*(T-c['T0'])
    beta = (3*lam+2*mu)*eth
    sx, sy, sxy = (lam+2*mu)*ex+lam*ey-beta, lam*ex+(lam+2*mu)*ey-beta, mu*gamma
    sz = lam*(ex+ey)-beta
    energy = .5*(sx*(ex-eth)+sy*(ey-eth)+sxy*gamma-sz*eth)
    return torch.stack((sx,sy,sxy),dim=-1), energy


def region_labels(xy, phase):
    n = len(phase)
    starts, ends = [], []
    for i,j in zip(*np.where(phase[:,:-1] != phase[:,1:])):
        starts.append(((j+1)/n,i/n)); ends.append(((j+1)/n,(i+1)/n))
    for i,j in zip(*np.where(phase[:-1,:] != phase[1:,:])):
        starts.append((j/n,(i+1)/n)); ends.append(((j+1)/n,(i+1)/n))
    distance = np.full(len(xy), np.inf)
    if starts:
        a, b = np.array(starts), np.array(ends)
        d = b-a
        for k in range(0,len(xy),1024):
            p = xy[k:k+1024,None,:]-a[None,:,:]
            t = np.clip((p*d).sum(-1)/(d*d).sum(-1),0,1)
            distance[k:k+1024] = np.sqrt(((p-t[...,None]*d)**2).sum(-1).min(-1))
    labels = np.full(len(xy),'bulk',dtype='<U9')
    labels[np.minimum(xy,1-xy).min(-1) <= 2/n+1e-12] = 'boundary'
    labels[distance <= 2/n+1e-12] = 'interface'
    return labels


def sample_q4(nodal, phase, kind, c):
    """Q4 interpolation/derivatives. Nodes recover separately within each material."""
    n = len(phase)
    if kind == 'gauss2x2':
        v = (1-1/np.sqrt(3))/2
        local = np.array([(v,v),(1-v,v),(1-v,1-v),(v,1-v)])
    elif kind == 'centroids':
        local = np.array([[.5,.5]])
    elif kind == 'nodes':
        local = np.array([[0,0],[1,0],[1,1],[0,1]])
    else:
        raise ValueError(kind)
    nq = len(local)
    iy, ix = np.indices((n,n))
    iy, ix = np.repeat(iy.ravel(),nq), np.repeat(ix.ravel(),nq)
    s,t = np.tile(local,(n*n,1)).T
    xy = np.column_stack(((ix+s)/n,(iy+t)/n))
    N = np.column_stack(((1-s)*(1-t),s*(1-t),s*t,(1-s)*t))
    Nx = n*np.column_stack((t-1,1-t,t,-t))
    Ny = n*np.column_stack((s-1,-s,s,1-s))
    corners = np.stack((nodal[iy,ix],nodal[iy,ix+1],nodal[iy+1,ix+1],nodal[iy+1,ix]),axis=1)
    val = np.einsum('ni,nij->nj',N,corners)
    gx, gy = np.einsum('ni,nij->nj',Nx,corners), np.einsum('ni,nij->nj',Ny,corners)
    p = phase[iy,ix]
    E = np.where(p,c['E_inc'],c['E_mat'])
    k = np.where(p,c['k_inc'],c['k_mat'])
    ex,ey,gamma = gx[:,0],gy[:,1],gy[:,0]+gx[:,1]
    lam = E*c['nu']/((1+c['nu'])*(1-2*c['nu']))
    mu = E/(2*(1+c['nu']))
    beta = E*c['alpha']*(val[:,2]-c['T0'])/(1-2*c['nu'])
    ref = np.column_stack((val[:,:2],(lam+2*mu)*ex+lam*ey-beta,
                           lam*ex+(lam+2*mu)*ey-beta,mu*gamma,val[:,2],-k*gx[:,2],-k*gy[:,2]))
    weights = np.full(len(xy),1/(n*n*nq))
    if kind == 'nodes':
        # Preserve coincident interface nodes on each side, avoiding mixed-material stress averaging.
        node_id = np.rint(xy[:,1]*n).astype(int)*(n+1)+np.rint(xy[:,0]*n).astype(int)
        ids, inverse, counts = np.unique(2*node_id+p,return_inverse=True,return_counts=True)
        def avg(z):
            dst = np.zeros((len(ids),)+z.shape[1:])
            np.add.at(dst,inverse,z)
            return dst/counts.reshape((-1,)+(1,)*(z.ndim-1))
        xy, ref, E, k = avg(xy),avg(ref),avg(E),avg(k)
        weights = counts/(4*n*n)
    return dict(xy=xy,E=E,k=k,reference=ref,weights=weights,region=region_labels(xy,phase))


class ParallelMLP(nn.Module):
    def __init__(self,heads,width,layers):
        super().__init__()
        self.heads = heads
        dims = [2]+[width]*layers+[1]
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        for a,b in zip(dims[:-1],dims[1:]):
            w = nn.Parameter(torch.empty(heads,a,b))
            for h in range(heads):
                nn.init.xavier_normal_(w[h])
            self.weights.append(w)
            self.biases.append(nn.Parameter(torch.zeros(heads,1,b)))

    def jet(self,xy):
        value = xy[None].expand(self.heads,-1,-1)
        points = len(xy)
        jac = torch.eye(2,device=xy.device,dtype=xy.dtype)[None,:,None,:].expand(self.heads,-1,points,-1)
        for i,(w,b) in enumerate(zip(self.weights,self.biases)):
            packed = torch.cat((value[:,None],jac),dim=1).reshape(self.heads,3*points,-1)
            linear = torch.bmm(packed,w).reshape(self.heads,3,points,-1)
            value,jac = linear[:,0]+b,linear[:,1:]
            if i < len(self.weights)-1:
                value = torch.tanh(value)
                jac = (1-value.square())[:,None]*jac
        return value[...,0].T,jac[...,0].permute(2,0,1)


class MixedModel(nn.Module):
    def __init__(self,c):
        super().__init__()
        expected=dict(units='paper',L=1.0,scale_io=True,weighting='nondim',hard_bc=True,
                      energy_M='dem',energy_T='dem',thermal_stress='3D',train_set='gauss2x2')
        unsupported={k:c.get(k) for k,v in expected.items() if c.get(k)!=v}
        if unsupported:
            raise ValueError(f'This executable full model does not implement these switches yet: {unsupported}')
        self.c,self.s = c,scales(c)
        self.mechanical = ParallelMLP(5,c['width'],c['layers'])
        self.thermal = ParallelMLP(3,c['width'],c['layers'])

    def group(self,xy,kind):
        net = self.mechanical if kind == 'M' else self.thermal
        raw,jac = net.jet(xy/self.c['L'])
        jac = jac/self.c['L']
        x,y = (xy/self.c['L']).unbind(-1)
        z = torch.zeros_like(x)
        if kind == 'M':
            factor = torch.stack((x*(1-x),y*(1-y),torch.ones_like(x),torch.ones_like(x),torch.ones_like(x)),1)
            df = torch.stack((torch.stack((1-2*x,z),1),torch.stack((z,1-2*y),1),
                              torch.stack((z,z),1),torch.stack((z,z),1),torch.stack((z,z),1)),1)/self.c['L']
            scale = xy.new_tensor([self.s['u'],self.s['u'],self.s['sig'],self.s['sig'],self.s['sig']])
            return raw*factor*scale,(jac*factor[:,:,None]+raw[:,:,None]*df)*scale[None,:,None]
        factor = torch.stack((x*(1-x),torch.ones_like(x),torch.ones_like(x)),1)
        df = torch.stack((torch.stack((1-2*x,z),1),torch.stack((z,z),1),torch.stack((z,z),1)),1)/self.c['L']
        scale = xy.new_tensor([self.s['T'],self.s['q'],self.s['q']])
        base = torch.stack((self.c['T_left']+(self.c['T_right']-self.c['T_left'])*x,z,z),1)
        db = torch.zeros_like(jac)
        db[:,0,0] = (self.c['T_right']-self.c['T_left'])/self.c['L']
        return base+raw*factor*scale,db+(jac*factor[:,:,None]+raw[:,:,None]*df)*scale[None,:,None]

    def fields(self,xy):
        fm,gm = self.group(xy,'M')
        ft,gt = self.group(xy,'T')
        return torch.cat((fm,ft),1),torch.cat((gm,gt),1)


def interior_terms(model,b,c,phase='both'):
    s = scales(c)
    ft,gt = model.group(b['xy'],'T')
    terms = {}
    if phase in ('both','T'):
        q = -b['k'][:,None]*gt[:,0]
        terms['T.SF'] = ((gt[:,1,0]+gt[:,2,1])/ (s['q']/c['L'])).square().mean()
        terms['T.cnc'] = ((ft[:,1:]-q)/s['q']).square().mean()
        terms['T.EF'] = (.5*b['k']*gt[:,0].square().sum(-1)*b['weights']).sum()/s['eT']
    if phase in ('both','M'):
        fm,gm = model.group(b['xy'],'M')
        eps = torch.stack((gm[:,0,0],gm[:,1,1],gm[:,0,1]+gm[:,1,0]),1)
        sig,energy = elastic_state(eps,ft[:,0].detach(),b['E'],c)
        div = torch.stack((gm[:,2,0]+gm[:,4,1],gm[:,4,0]+gm[:,3,1]),1)
        terms['M.SF'] = (div/(s['sig']/c['L'])).square().mean()
        terms['M.cnc'] = ((fm[:,2:]-sig)/s['sig']).square().mean()
        terms['M.EF'] = (energy*b['weights']).sum()/s['eM']
    return terms


def boundary_batch(c,device,dtype):
    n = c['boundary_points_per_edge']
    t = (torch.arange(n,device=device,dtype=dtype)+.5)/n
    z,o = torch.zeros_like(t),torch.ones_like(t)
    xy = torch.cat((torch.stack((z,t),1),torch.stack((o,t),1),
                    torch.stack((t,z),1),torch.stack((t,o),1))) * c['L']
    return dict(xy=xy,horizontal=torch.arange(4*n,device=device)>=2*n,
                E=torch.full((4*n,),c['E_mat'],device=device,dtype=dtype),
                k=torch.full((4*n,),c['k_mat'],device=device,dtype=dtype))


def boundary_terms(model,b,c,phase='both'):
    s = scales(c)
    terms = {}
    if phase in ('both','M'):
        fm,gm = model.group(b['xy'],'M')
        shear = b['E']/(2*(1+c['nu']))*(gm[:,0,1]+gm[:,1,0])
        terms['M.NBC'] = ((fm[:,4]/s['sig']).square()+(shear/s['sig']).square()).mean()
    if phase in ('both','T'):
        ft,gt = model.group(b['xy'][b['horizontal']],'T')
        qy = -b['k'][b['horizontal']]*gt[:,0,1]
        terms['T.NBC'] = ((ft[:,2]/s['q']).square()+(qy/s['q']).square()).mean()
    return terms


def prepare_material():
    c = read_config()
    source = ROOT/'source/Elasticity_CP.txt'
    phase,diag = recover_phase(np.loadtxt(source))
    if phase.shape != (c['mesh_n'],c['mesh_n']):
        raise ValueError('Config grid and CP grid differ')
    out = ROOT/'reference'
    out.mkdir(exist_ok=True)
    np.save(out/'phase.npy',phase)
    diag.update(source_url='https://github.com/phyml4e/PINNs/blob/main/Elasticity/CP.txt',
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),scales=scales(c))
    save_json(out/'material_provenance.json',diag)
    return diag


def prepare_evaluation():
    c = read_config()
    nodal = np.load(ROOT/'reference/fem_nodal.npz')['nodal']
    phase = np.load(ROOT/'reference/phase.npy')
    for kind in c['eval_sets']:
        d = sample_q4(nodal,phase,kind,c)
        np.savez_compressed(ROOT/f'reference/{kind}.npz',**d)
        print(kind,len(d['xy']), 'quadrature sum',d['weights'].sum())


if __name__ == '__main__':
    import sys
    if '--evaluate' in sys.argv:
        prepare_evaluation()
    else:
        print(json.dumps(prepare_material(),indent=2))
