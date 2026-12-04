"""Controlled FEM checks; run with WSL /usr/bin/python3 (legacy DOLFIN).

The published reference and models are never overwritten. Refinements subdivide
the exact CP pixels, so the material geometry does not change with mesh size.
Odd refinement factors put the original centroids at fine-element centroids.
"""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import dolfin as df

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'cache'


def solve(case, phase, degree=3):
    c = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    n = len(phase)
    start = time.perf_counter()
    mesh = df.UnitSquareMesh.create([n, n], df.CellType.Type.quadrilateral)
    V = df.FunctionSpace(mesh, 'Q', 1)
    U = df.VectorFunctionSpace(mesh, 'Q', 1)
    W = df.FunctionSpace(mesh, 'DQ', 0)
    E, k = df.Function(W), df.Function(W)
    ev, kv = E.vector().get_local(), k.vector().get_local()
    for cell in df.cells(mesh):
        x, y = cell.midpoint().array()[:2]
        p = phase[min(n-1, int(y*n)), min(n-1, int(x*n))]
        dof = W.dofmap().cell_dofs(cell.index())[0]
        ev[dof] = c['E_inc'] if p else c['E_mat']
        kv[dof] = c['k_inc'] if p else c['k_mat']
    E.vector().set_local(ev)
    k.vector().set_local(kv)
    dx = df.Measure('dx', domain=mesh, metadata={'quadrature_degree': degree})
    left = 'near(x[0],0.0) && on_boundary'
    right = 'near(x[0],1.0) && on_boundary'
    vertical = '(near(x[0],0.0) || near(x[0],1.0)) && on_boundary'
    horizontal = '(near(x[1],0.0) || near(x[1],1.0)) && on_boundary'
    t, v = df.TrialFunction(V), df.TestFunction(V)
    aT = k*df.dot(df.grad(t), df.grad(v))*dx
    lT = df.Constant(0.)*v*dx
    tbcs = [df.DirichletBC(V, df.Constant(c['T_left']), left),
            df.DirichletBC(V, df.Constant(c['T_right']), right)]
    AT, bT = df.assemble_system(aT, lT, tbcs)
    T = df.Function(V)
    df.solve(AT, T.vector(), bT, 'mumps')
    nu = c['nu']
    mu, lam = E/(2*(1+nu)), E*nu/((1+nu)*(1-2*nu))
    eps = lambda w: df.sym(df.grad(w))
    elastic = lambda w: 2*mu*eps(w)+lam*df.tr(eps(w))*df.Identity(2)
    beta = E*c['alpha']*(T-c['T0'])/(1-2*nu)
    du, w = df.TrialFunction(U), df.TestFunction(U)
    aU = df.inner(elastic(du), eps(w))*dx
    lU = beta*df.tr(eps(w))*dx
    ubcs = [df.DirichletBC(U.sub(0), df.Constant(0.), vertical),
            df.DirichletBC(U.sub(1), df.Constant(0.), horizontal)]
    AU, bU = df.assemble_system(aU, lU, ubcs)
    u = df.Function(U)
    df.solve(AU, u.vector(), bU, 'mumps')
    nodal = np.empty((n+1, n+1, 3))
    for j, f in enumerate(list(u.split(deepcopy=True))+[T]):
        coords = f.function_space().tabulate_dof_coordinates().reshape(-1, 2)
        ij = np.rint(coords*n).astype(int)
        nodal[ij[:, 1], ij[:, 0], j] = f.vector().get_local()
    # Independent UFL differentiation and DQ0 projection. On affine Q4 cells
    # with constant E/k, these cell averages equal the centroid field values.
    sigma = elastic(u)-beta*df.Identity(2)
    q = -k*df.grad(T)
    Z = df.VectorFunctionSpace(mesh, 'DQ', 0, dim=5)
    projected = df.project(df.as_vector((sigma[0, 0], sigma[1, 1], sigma[0, 1], q[0], q[1])),
                           Z, solver_type='mumps', form_compiler_parameters={'quadrature_degree': 4})
    cell_values = np.empty((n, n, 5))
    for j, f in enumerate(projected.split(deepcopy=True)):
        values = f.vector().get_local()
        for cell in df.cells(mesh):
            x, y = cell.midpoint().array()[:2]
            dof = f.function_space().dofmap().cell_dofs(cell.index())[0]
            cell_values[min(n-1, int(y*n)), min(n-1, int(x*n)), j] = values[dof]
    def residual(A, b, z):
        r = b.copy()
        A.mult(z, r)
        r.axpy(-1, b)
        return r.norm('l2')/max(b.norm('l2'), 1e-30)
    raw = df.assemble(aT)
    reaction = T.vector().copy()
    raw.mult(T.vector(), reaction)
    heat_left = float(reaction.get_local()[list(tbcs[0].get_boundary_values())].sum())
    heat_right = float(reaction.get_local()[list(tbcs[1].get_boundary_values())].sum())
    diag = dict(case=case, mesh_n=n, quadrature_degree=degree,
                thermal_residual=residual(AT, bT, T.vector()),
                mechanical_residual=residual(AU, bU, u.vector()),
                heat_left=heat_left, heat_right=heat_right, heat_balance=heat_left+heat_right,
                inclusion_area=float(phase.mean()), seconds=time.perf_counter()-start,
                dolfin=df.__version__)
    assert max(diag['thermal_residual'], diag['mechanical_residual']) < 1e-9
    assert abs(diag['heat_balance']) < 1e-9
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / (case+'.npz'), nodal=nodal, phase=phase, cell_values=cell_values)
    (OUT / (case+'.json')).write_text(json.dumps(diag, indent=2))
    print(json.dumps(diag), flush=True)


if __name__ == '__main__':
    df.set_log_level(40)
    phase = np.load(ROOT / 'reference/phase.npy')
    for factor in (1, 3, 5):
        solve('cp'+str(50*factor), np.repeat(np.repeat(phase, factor, axis=0), factor, axis=1))
    solve('cp50_q4', phase, degree=4)
    y, x = np.mgrid[:50, :50]
    circle = (((x+.5)/50-.6)**2+((y+.5)/50-.35)**2 < .15**2).astype(np.int8)
    solve('circle50', circle)
    sources = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
               for p in ('config.json', 'reference/phase.npy', 'reference/fem_nodal.npz', 'fem_reference.py', 'experiment.py')}
    (OUT/'input_hashes.json').write_text(json.dumps(sources, indent=2))
