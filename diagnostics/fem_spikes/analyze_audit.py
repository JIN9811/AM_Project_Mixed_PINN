"""Quantify FEM profile differences without changing the published experiment.

Run after solve_audit.py. --legacy-root extracts small, provenance-tracked
profile arrays from the earlier repository; subsequent runs use that snapshot.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiment import sample_q4, read_config, FIELDS

DERIVED = [2, 3, 4, 6, 7]
PLOTFIELDS = [4, 5, 6, 7]
LABELS = [r'$\sigma_{xy}$ (GPa)', r'$T$ (K)', r'$q_x$ ($q_0$)', r'$q_y$ ($q_0$)']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def patch_recover(cell_values):
    """Exact earlier method on equal-area Q4 cells; averages across materials."""
    n = len(cell_values)
    nodal = np.zeros((n+1, n+1, cell_values.shape[-1]))
    counts = np.zeros((n+1, n+1))
    for iy, ix in ((0, 0), (0, 1), (1, 0), (1, 1)):
        nodal[iy:iy+n, ix:ix+n] += cell_values
        counts[iy:iy+n, ix:ix+n] += 1
    return nodal/counts[..., None]


def sample_nodal(values, xy):
    n = values.shape[0]-1
    a = np.clip(xy*n, 0, n)
    ij = np.minimum(a.astype(int), n-1)
    f = a-ij
    ix, iy = ij.T
    x, y = f.T
    return ((1-x)[:, None]*(1-y)[:, None]*values[iy, ix]
            + x[:, None]*(1-y)[:, None]*values[iy, ix+1]
            + x[:, None]*y[:, None]*values[iy+1, ix+1]
            + (1-x)[:, None]*y[:, None]*values[iy+1, ix])


def extract_legacy(folder, report_builder=None):
    folder = Path(folder)
    hashes = {}
    data = {}
    for n in (50, 100):
        rel = f'results/fem_circle_n{n}/solution.npz'
        path = folder/rel
        hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        a = np.load(path)
        for x, key in ((.49, '049'), (.5, '050')):
            idx = np.flatnonzero(np.isclose(a['xy'][:, 0], x))
            idx = idx[np.argsort(a['xy'][idx, 1])]
            assert len(idx) == 101
            data[f'old{n}_recovered_{key}'] = a['fields'][idx]
        if n == 50:
            grid = np.empty((n, n, 5))
            ij = np.floor(a['cell_xy']*n).astype(int)
            grid[ij[:, 1], ij[:, 0]] = a['cell_fields']
            recovered = sample_nodal(patch_recover(grid), a['xy'])
            np.testing.assert_allclose(recovered, a['fields'][:, DERIVED], atol=2e-14, rtol=1e-12)
            data['old50_raw_049'] = grid[:, 24]
            data['old50_cell_fields'] = grid
    for rel in ('harandi/fem.py', 'harandi/physics.py'):
        hashes[rel] = hashlib.sha256((folder/rel).read_bytes()).hexdigest()
    if report_builder:
        hashes['standalone_report/comparison_plots.py'] = hashlib.sha256(Path(report_builder).read_bytes()).hexdigest()
    np.savez_compressed(HERE/'legacy_profiles.npz', **data)
    (HERE/'legacy_source.json').write_text(json.dumps(dict(
        repository='https://github.com/JIN9811/AM_Project_Reproduce',
        relative_source_sha256=hashes, mesh_n=[50, 100], coefficient_mode='sharp',
        geometry='circle: center=(0.6,0.35), radius=0.15',
        recovery='DQ0 cell averages -> area-weighted nodal mean across all materials -> bilinear Q1 interpolation',
        current_report='Earlier standalone English chapter uses ux,sxx,T,qx at x/L=0.5; not sxy or qy',
        old_circle_plot_ranges=dict(ux=[-.012, .244], sxx=[-1.32, .065], T=[-.025, .525], qx=[-.05, 1.05])
    ), indent=2), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--legacy-root', type=Path)
    ap.add_argument('--legacy-report-builder', type=Path)
    args = ap.parse_args()
    if args.legacy_root:
        extract_legacy(args.legacy_root, args.legacy_report_builder)
    c = read_config()
    published = np.load(ROOT/'reference/centroids.npz')
    xy = published['xy']
    yy = (np.arange(50)+.5)/50
    cases, diagnostics, checks = {}, {}, {}
    for name in ('cp50', 'cp150', 'cp250', 'cp50_q4', 'circle50'):
        a = np.load(HERE/'cache'/f'{name}.npz')
        n = len(a['phase'])
        sampled = sample_q4(a['nodal'], a['phase'], 'centroids', c)
        f = sampled['reference'].reshape(n, n, 8)
        delta = float(np.max(abs(f[:, :, DERIVED]-a['cell_values'])))
        assert delta < 1e-10, (name, delta)
        checks[name+'_UFL_projection_max_abs'] = delta
        factor = n//50
        # Odd-factor refinements yield exactly the same physical centroid points.
        coords = sampled['xy'].reshape(n, n, 2)[factor//2::factor, factor//2::factor]
        np.testing.assert_allclose(coords.reshape(-1, 2), xy, atol=2e-16, rtol=0)
        cases[name] = f[factor//2::factor, factor//2::factor]
        diagnostics[name] = read(HERE/'cache'/f'{name}.json')
    raw = cases['cp50']
    assert np.array_equal(raw.reshape(-1, 8), published['reference'])
    checks['saved_reference_exactly_reproduced'] = True
    checks['quadrature_3_vs_4_max_abs'] = float(np.max(abs(raw-cases['cp50_q4'])))
    assert checks['quadrature_3_vs_4_max_abs'] < 1e-10
    recovered = raw.copy()
    recovered[:, :, DERIVED] = sample_nodal(patch_recover(raw[:, :, DERIVED]), xy).reshape(50, 50, 5)
    assert np.array_equal(recovered[:, :, [0, 1, 5]], raw[:, :, [0, 1, 5]])
    checks['primary_fields_unchanged_by_recovery'] = True
    legacy = np.load(HERE/'legacy_profiles.npz')
    delta = float(np.max(abs(cases['circle50'][:, :, DERIVED]-legacy['old50_cell_fields'])))
    assert delta < 1e-10, delta
    checks['legacy_raw_circle50_reproduced_max_abs'] = delta
    old_recovered = sample_nodal(patch_recover(legacy['old50_cell_fields']), xy).reshape(50, 50, 5)
    np.testing.assert_allclose(old_recovered[:, 24], legacy['old50_recovered_049'][1::2, DERIVED], rtol=1e-12, atol=1e-13)
    checks['legacy_patch_recovery_exactly_reproduced'] = True

    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False, 'axes.grid':True, 'grid.alpha':.18})
    def save(fig, name):
        fig.savefig(HERE/f'{name}.png', dpi=200, bbox_inches='tight')
        fig.savefig(HERE/f'{name}.pdf', bbox_inches='tight')
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout='constrained')
    for ax, j, label in zip(axes.flat, PLOTFIELDS, LABELS):
        ax.plot(yy, raw[:, 24, j], color='black', lw=1.5, label='Raw Q4 derivative (current report)')
        ax.plot(yy, recovered[:, 24, j], color='#2665b5', lw=1.8, ls='--', label='Earlier nodal recovery applied to same solve')
        ax.set(xlabel='y/L', ylabel=label, xlim=(0, 1))
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Only postprocessing changes | same CP geometry, FEM50 solution and x/L=0.49')
    save(fig, 'same_solution_postprocessing')

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout='constrained')
    for ax, j, label in zip(axes.flat, PLOTFIELDS, LABELS):
        for name, color, style in [('cp50','black','-'),('cp150','#d36b24','--'),('cp250','#2665b5',':')]:
            ax.plot(yy, cases[name][:, 24, j], color=color, ls=style, lw=1.5, label='FEM '+name[2:]+' x '+name[2:])
        ax.set(xlabel='y/L', ylabel=label, xlim=(0, 1))
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Only mesh changes | fixed CP pixel geometry, raw values at identical coordinates')
    save(fig, 'fixed_geometry_refinement')

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout='constrained')
    for ax, j, title, limits in [(axes[0,0],6,'Same current qx / earlier axis range',(-.05,1.05)),
                                (axes[0,1],6,'Same current qx / detailed axis range',(.20,.52))]:
        ax.plot(yy, raw[:,24,j], color='black', lw=1.6)
        ax.set(xlabel='y/L',ylabel=r'$q_x$ ($q_0$)',title=title,ylim=limits,xlim=(0,1))
    for ax,j,idx,label in [(axes[1,0],4,2,LABELS[0]),(axes[1,1],7,4,LABELS[3])]:
        ax.plot(yy,legacy['old50_raw_049'][:,idx],color='black',lw=1.5,label='Earlier FEM50 raw / x=0.49')
        ax.plot(yy,legacy['old50_recovered_049'][1::2,j],color='#2665b5',ls='--',lw=1.6,label='Earlier FEM50 recovered / x=0.49')
        ax.plot(np.linspace(0,1,101),legacy['old100_recovered_050'][:,j],color='#3d8654',ls=':',lw=1.8,label='Earlier report FEM100 source / x=0.50')
        ax.set(xlabel='y/L',ylabel=label,title='Earlier FEM data also contain peaks',xlim=(0,1))
    axes[1,0].legend(fontsize=7.5)
    fig.suptitle('Display-range control (top: x/L=0.49) and saved earlier FEM data (bottom)')
    save(fig, 'earlier_display_and_raw_data')

    p = np.load(ROOT/'reference/phase.npy')
    old = np.load(HERE/'cache/circle50.npz')['phase']
    fig, axes = plt.subplots(1,3,figsize=(10,3.6),layout='constrained')
    for ax,z,title in zip(axes,[old,p,p-old],['Earlier circle / FEM50','Current CP pixels / FEM50','Current minus earlier phase']):
        im=ax.imshow(z,origin='lower',extent=(0,1,0,1),cmap='RdBu_r' if 'minus' in title else 'Blues',vmin=-1 if 'minus' in title else 0,vmax=1,interpolation='nearest')
        if 'minus' in title:
            cb=fig.colorbar(im,ax=ax,orientation='horizontal',pad=.13,ticks=[-1,0,1],shrink=.85)
            cb.ax.set_xticklabels(['Removed','Unchanged','Added']);cb.ax.tick_params(labelsize=8)
        else:
            cb=fig.colorbar(im,ax=ax,orientation='horizontal',pad=.13,ticks=[0,1],shrink=.85)
            cb.ax.set_xticklabels(['Matrix','Inclusion']);cb.ax.tick_params(labelsize=8)
        ax.axvline(.49,color='#d14836',lw=1,ls='--')
        ax.set(xlabel='x/L',ylabel='y/L',title=title)
    save(fig,'geometry_difference')

    results = dict(checks=checks,cases=diagnostics,profile_x=.49,
                   reference_sampling='Same 2500 physical centroids, no inter-mesh interpolation. Only raw stress/flux values used for refinement.',
                   area=dict(old_circle50=float(old.mean()),current_cp=float(p.mean()),changed_cells=int(np.count_nonzero(old!=p))),
                   profile_peak_comparison={},refinement_relative_L2_percent={},
                   earlier_report_reference_extrema={FIELDS[j]:dict(minimum=float(legacy['old100_recovered_050'][:,j].min()),maximum=float(legacy['old100_recovered_050'][:,j].max())) for j in PLOTFIELDS},
                   input_sha256=read(HERE/'cache/input_hashes.json'))
    for j in PLOTFIELDS:
        r, a, b = [float(np.max(abs(f[:,24,j]))) for f in (raw,recovered,cases['cp250'])]
        results['profile_peak_comparison'][FIELDS[j]] = dict(raw50_max_abs=r,recovered50_max_abs=a,raw250_max_abs=b,
                    recovery_peak_reduction_percent=100*(1-a/r),refinement_peak_reduction_percent=100*(1-b/r))
    for aa,bb in [('cp50','cp250'),('cp150','cp250')]:
        a,b=cases[aa],cases[bb]
        results['refinement_relative_L2_percent'][aa+'_vs_'+bb]={FIELDS[j]:float(100*np.linalg.norm(a[:,:,j]-b[:,:,j])/np.linalg.norm(b[:,:,j])) for j in range(8)}
    (HERE/'analysis.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf-8')
    with (HERE/'profiles.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['case','x/L','y/L',*FIELDS])
        for name,values in {**cases,'cp50_old_recovery':recovered}.items():
            for y,row in zip(yy,values[:,24]):w.writerow([name,.49,y,*row])
    print(json.dumps(dict(checks=checks,profile_peaks=results['profile_peak_comparison'],area=results['area']),indent=2))


if __name__=='__main__':
    main()
