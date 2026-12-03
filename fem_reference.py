"""Run with WSL's real FEniCS/DOLFIN. Q4 conduction then plane-strain elasticity."""
from pathlib import Path
import json
import time
import numpy as np
import dolfin as df

ROOT = Path(__file__).resolve().parent


def solve(homogeneous=False,n=None):
    c = json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
    phase = np.load(ROOT/'reference/phase.npy')
    if n is None:
        n = len(phase)
    if homogeneous:
        phase = np.zeros((n,n),dtype=int)
    elif n != len(phase):
        raise ValueError('Heterogeneous geometry requires exact CP pixel grid')
    df.set_log_level(40)
    start = time.perf_counter()
    mesh = df.UnitSquareMesh.create([n,n],df.CellType.Type.quadrilateral)
    V,U,W = df.FunctionSpace(mesh,'Q',1),df.VectorFunctionSpace(mesh,'Q',1),df.FunctionSpace(mesh,'DQ',0)
    E,k = df.Function(W),df.Function(W)
    ev,kv = E.vector().get_local(),k.vector().get_local()
    for cell in df.cells(mesh):
        x,y = cell.midpoint().array()[:2]
        p = phase[min(n-1,int(y*n)),min(n-1,int(x*n))]
        idx = W.dofmap().cell_dofs(cell.index())[0]
        ev[idx] = c['E_inc'] if p else c['E_mat']
        kv[idx] = c['k_inc'] if p else c['k_mat']
    E.vector().set_local(ev); k.vector().set_local(kv)
    # Q4 tensor-product integration, at least 2 x 2 Gauss points (degree 3).
    dx = df.Measure('dx',domain=mesh,metadata={'quadrature_degree':3})
    left = 'near(x[0],0.0) && on_boundary'
    right = 'near(x[0],1.0) && on_boundary'
    vertical = '(near(x[0],0.0) || near(x[0],1.0)) && on_boundary'
    horizontal = '(near(x[1],0.0) || near(x[1],1.0)) && on_boundary'
    t,v = df.TrialFunction(V),df.TestFunction(V)
    aT = k*df.dot(df.grad(t),df.grad(v))*dx
    lT = df.Constant(0.)*v*dx
    tbcs = [df.DirichletBC(V,df.Constant(c['T_left']),left),df.DirichletBC(V,df.Constant(c['T_right']),right)]
    AT,bT = df.assemble_system(aT,lT,tbcs)
    T = df.Function(V)
    df.solve(AT,T.vector(),bT,'mumps')
    nu = c['nu']
    mu,lam = E/(2*(1+nu)),E*nu/((1+nu)*(1-2*nu))
    eps = lambda w: df.sym(df.grad(w))
    elastic = lambda w: 2*mu*eps(w)+lam*df.tr(eps(w))*df.Identity(2)
    beta = E*c['alpha']*(T-c['T0'])/(1-2*nu)
    du,w = df.TrialFunction(U),df.TestFunction(U)
    aU = df.inner(elastic(du),eps(w))*dx
    lU = beta*df.tr(eps(w))*dx
    ubcs = [df.DirichletBC(U.sub(0),df.Constant(0.),vertical),df.DirichletBC(U.sub(1),df.Constant(0.),horizontal)]
    AU,bU = df.assemble_system(aU,lU,ubcs)
    u = df.Function(U)
    df.solve(AU,u.vector(),bU,'mumps')
    nodal = np.empty((n+1,n+1,3))
    for j,f in enumerate(list(u.split(deepcopy=True))+[T]):
        xy = f.function_space().tabulate_dof_coordinates().reshape(-1,2)
        ij = np.rint(xy*n).astype(int)
        nodal[ij[:,1],ij[:,0],j] = f.vector().get_local()
    def residual(A,b,z):
        r = b.copy()
        A.mult(z,r); r.axpy(-1,b)
        return r.norm('l2')/max(b.norm('l2'),1e-30)
    raw = df.assemble(aT)
    reaction = T.vector().copy()
    raw.mult(T.vector(),reaction)
    hleft = float(reaction.get_local()[list(tbcs[0].get_boundary_values())].sum())
    hright = float(reaction.get_local()[list(tbcs[1].get_boundary_values())].sum())
    diag = dict(fenics_version=df.__version__,elements=n*n,nodes=(n+1)**2,
                thermal_relative_residual=residual(AT,bT,T.vector()),mechanical_relative_residual=residual(AU,bU,u.vector()),
                heat_left_reaction=hleft,heat_right_reaction=hright,heat_balance=hleft+hright,
                seconds=time.perf_counter()-start,quadrature_degree=3,
                thermal_stress='3D plane strain E alpha (T-T0)/(1-2 nu)',
                reference='FEniCS Q4, elementwise-constant material; raw Q4 derivatives at evaluation points')
    if homogeneous:
        y,x = np.mgrid[0:n+1,0:n+1]/n
        exact_u = (1+nu)/(2*(1-nu))*x*(1-x)
        diag['T_exact_max_error'] = float(np.max(np.abs(nodal[:,:,2]-(1-x))))
        diag['ux_exact_nodal_max_error'] = float(np.max(np.abs(nodal[:,:,0]-exact_u)))
        diag['uy_exact_max_error'] = float(np.max(np.abs(nodal[:,:,1])))
        assert max(diag[q] for q in ('T_exact_max_error','ux_exact_nodal_max_error','uy_exact_max_error')) < 1e-10,diag
    assert diag['thermal_relative_residual'] < 1e-10,diag
    assert diag['mechanical_relative_residual'] < 1e-10,diag
    assert abs(diag['heat_balance']) < 1e-10,diag
    return nodal,diag


if __name__ == '__main__':
    _,patch = solve(homogeneous=True,n=10)
    nodal,diag = solve()
    np.savez_compressed(ROOT/'reference/fem_nodal.npz',nodal=nodal)
    (ROOT/'reference/fem_diagnostics.json').write_text(json.dumps(dict(heterogeneous=diag,homogeneous_patch=patch),indent=2))
    print(json.dumps(dict(heterogeneous=diag,homogeneous_patch=patch),indent=2))
