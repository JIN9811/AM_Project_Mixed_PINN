"""Audit completed experiments, export portable evidence, and redraw study figures.

Run after training: python publish_results.py
Redraw a published checkout: python publish_results.py --figures-only
No training or model selection is performed here.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime
import numpy as np
import torch
import experiment as ex
from early_stopping import split_indices
from train import predict

ROOT = Path(__file__).resolve().parent
VARIANTS = ('legacy_matched', 'full')
GROUPS = {'u': [0, 1], 'sigma': [2, 3, 4], 'T': [5], 'q': [6, 7]}
MAPPING = list(range(8)) + [2, 3, 4, 6, 7]
NAMES = list(ex.FIELDS) + ['sxx_derived', 'syy_derived', 'sxy_derived', 'qx_derived', 'qy_derived']
RESULTS = ROOT / 'results'
PAIRS = RESULTS / 'paired_final'
FIGURES = ROOT / 'figures'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def independent_groups(prediction, reference, weights, mask=None):
    """Independent NumPy check; quantities are percentages, not fractions."""
    mask = np.ones(len(prediction), bool) if mask is None else mask
    p, r, w = prediction[mask], reference[mask], weights[mask]
    result = {}
    for name, columns in GROUPS.items():
        numerator = np.einsum('i,ij,ij->', w, p[:, columns] - r[:, columns], p[:, columns] - r[:, columns])
        denominator = np.einsum('i,ij,ij->', w, r[:, columns], r[:, columns])
        result[name] = float(100 * np.sqrt(numerator / denominator))
    result['mean_group'] = float(np.mean(list(result.values())))
    return result


def audit_export(source):
    RESULTS.mkdir(exist_ok=True)
    PAIRS.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    c = ex.read_config()
    ref = dict(np.load(ROOT / 'reference/centroids.npz'))
    vi, ti = split_indices(len(ref['xy']), c['early_stopping']['validation_fraction'], c['early_stopping']['split_seed'])
    assert len(vi) == 500 and len(ti) == 2000
    assert len(np.intersect1d(vi, ti)) == 0
    assert np.array_equal(np.sort(np.r_[vi, ti]), np.arange(2500))
    np.savez_compressed(RESULTS / 'evaluation_split.npz', validation_indices=vi, test_indices=ti)
    reference_sha = digest(ROOT / 'reference/fem_nodal.npz')
    checks, seed_rows, group_rows = [], [], []
    baseline_arrays = {}
    for seed in c['seeds']:
        for variant in VARIANTS:
            name = f'{variant}_seed{seed}'
            run = source / name
            status = read(run / 'status.json')
            assert status['status'] == 'completed', name
            manifest = read(run / 'manifest.json')
            assert manifest['reference_sha256'] == reference_sha
            saved = torch.load(run / 'model_final.pt', map_location='cpu', weights_only=False)
            best = torch.load(run / 'best_validation.pt', map_location='cpu', weights_only=False)
            assert saved['seed'] == seed and saved['config'] == manifest['config']
            assert all(torch.equal(value, best['model'][key]) for key, value in saved['model'].items())
            for key in ('L', 'nu', 'alpha', 'T0', 'E_mat', 'E_inc', 'k_mat', 'k_inc', 'mesh_n', 'train_set',
                        'width', 'layers', 'act', 'adam_steps', 'lbfgs_steps', 'dtype', 'early_stopping'):
                assert saved['config'][key] == c[key], (name, key)
            metrics = read(run / 'evaluation/metrics.json')
            worst_metric_diff = 0.0
            arrays = {}
            for kind in ('nodes', 'centroids', 'gauss2x2', 'centroids_test'):
                a = dict(np.load(run / f'evaluation/{kind}_predictions.npz'))
                arrays[kind] = a
                assert np.isfinite(a['prediction']).all()
                if kind not in baseline_arrays:
                    baseline_arrays[kind] = a
                for key in ('xy', 'reference', 'E', 'k', 'weights', 'region'):
                    assert np.array_equal(a[key], baseline_arrays[kind][key]), (name, kind, key)
                for row in (r for r in metrics if r['eval_set'] == kind):
                    mask = np.ones(len(a['xy']), bool) if row['region'] == 'all' else a['region'] == row['region']
                    assert mask.sum() == row['points']
                    j = NAMES.index(row['field'])
                    w = a['weights'][mask].astype(float)
                    w /= w.sum()
                    f = a['reference'][mask, MAPPING[j]]
                    d = a['prediction'][mask, j] - f
                    rmse = np.sqrt(np.average(d ** 2, weights=w))
                    rms = np.sqrt(np.average(f ** 2, weights=w))
                    expected = dict(relL2_percent=100 * rmse / rms, RMSE=rmse,
                                    MAE=np.average(abs(d), weights=w), max_abs=max(abs(d)), reference_RMS=rms)
                    for metric, value in expected.items():
                        worst_metric_diff = max(worst_metric_diff, abs(float(value) - row[metric]))
                        assert np.isclose(value, row[metric], rtol=1e-11, atol=1e-12), (name, kind, row, metric)
            a = arrays['centroids_test']
            assert np.array_equal(a['xy'], ref['xy'][ti])
            assert np.array_equal(arrays['centroids']['xy'][vi], ref['xy'][vi])
            vscore = independent_groups(arrays['centroids']['prediction'][vi], ref['reference'][vi], ref['weights'][vi])
            assert np.isclose(vscore['mean_group'], status['selected_final_checkpoint']['validation_score_percent'], rtol=2e-6)
            if variant == 'full':
                model = ex.MixedModel(saved['config'])
            else:
                from legacy_adapter import LegacyModel
                model = LegacyModel(saved['config'])
            model.load_state_dict(saved['model'])
            model.eval()
            actual = predict(model, a, saved['config'])
            np.testing.assert_allclose(actual, a['prediction'], rtol=3e-5, atol=3e-6)
            for region in ('all', 'interface', 'boundary', 'bulk'):
                mask = np.ones(len(a['xy']), bool) if region == 'all' else a['region'] == region
                g = independent_groups(a['prediction'], a['reference'], a['weights'], mask)
                group_rows.append(dict(seed=seed, variant=variant, region=region, points=int(mask.sum()), **g))
            g = independent_groups(a['prediction'], a['reference'], a['weights'])
            row = dict(seed=seed, variant=variant, **g, adam_updates=status['adam_actual_steps'],
                       lbfgs_T_updates=status['lbfgs_T']['actual_steps'], lbfgs_M_updates=status['lbfgs_M']['actual_steps'],
                       elapsed_minutes=status['elapsed_seconds'] / 60,
                       selected_phase=status['selected_final_checkpoint']['phase'],
                       selected_step=status['selected_final_checkpoint']['step'],
                       selected_validation_percent=status['selected_final_checkpoint']['validation_score_percent'])
            seed_rows.append(row)
            checks.append(dict(run=name, metric_rows=len(metrics), max_metric_abs_difference=worst_metric_diff,
                               cpu_prediction_max_abs_difference=float(abs(actual-a['prediction']).max()),
                               restored_best_weights_exact=True, validation_recomputed_percent=vscore['mean_group']))
            target = PAIRS / name
            (target / 'evaluation').mkdir(parents=True, exist_ok=True)
            for filename in ('model_final.pt', 'history.jsonl', 'validation_history.jsonl'):
                shutil.copy2(run / filename, target / filename)
            keep = ('status', 'phase', 'seed', 'device', 'started', 'completed', 'elapsed_seconds', 'adam_actual_steps',
                    'adam_stop_reason', 'adam_selected_checkpoint', 'lbfgs_T', 'lbfgs_M', 'selected_final_checkpoint')
            ex.save_json(target / 'status.json', {k: status[k] for k in keep if k in status})
            ex.save_json(target / 'manifest.json', manifest)
            for path in (run / 'evaluation').glob('*'):
                if path.suffix in ('.npz', '.csv', '.json'):
                    shutil.copy2(path, target / 'evaluation' / path.name)
    from compare import compare
    compare(PAIRS)
    write_csv(RESULTS / 'seed_results.csv', seed_rows)
    write_csv(RESULTS / 'group_results_by_region.csv', group_rows)
    summaries = []
    for region in ('all', 'interface', 'boundary', 'bulk'):
        for group in (*GROUPS, 'mean_group'):
            row = dict(region=region, group=group)
            for variant in VARIANTS:
                v = [r[group] for r in group_rows if r['variant'] == variant and r['region'] == region]
                row[variant + '_mean'] = float(np.mean(v))
                row[variant + '_std'] = float(np.std(v, ddof=1))
            row['reduction_percent'] = 100 * (1-row['full_mean']/row['legacy_matched_mean'])
            summaries.append(row)
    timing = {}
    for variant in VARIANTS:
        a = [r['elapsed_minutes'] for r in seed_rows if r['variant'] == variant]
        timing[variant] = dict(mean_minutes=float(np.mean(a)), std_minutes=float(np.std(a, ddof=1)), sum_minutes=float(np.sum(a)))
    time_reduction = 100 * (1 - timing['full']['mean_minutes']/timing['legacy_matched']['mean_minutes'])
    repair_path = source / 'full_seed0/recovery/20261203_170405/repair_record.json'
    repair = read(repair_path) if repair_path.exists() else dict(replayed_updates=0, uncommitted_training_seconds_before_interruption=0)
    summary = dict(seeds=c['seeds'], held_out_points=2000, validation_points=500,
                   groups=summaries, seed_results=seed_rows, timing=timing, mean_time_reduction_percent=time_reduction,
                   units=list(ex.UNITS), scales=ex.scales(c),
                   recovery=dict(run='full_seed0', replayed_updates=repair['replayed_updates'],
                                 extra_compute_seconds=repair['uncommitted_training_seconds_before_interruption'],
                                 note='Accumulated training time excludes replayed work and interruption downtime. It includes validation/checkpoint work; wall times are not controlled speed benchmarks.'),
                   scope='Same geometry; FEM-assisted validation model selection; both methods share Gauss collocation. Combined-method comparison, not isolated ablation or operator generalization.')
    ex.save_json(RESULTS / 'study_summary.json', summary)
    write_csv(RESULTS / 'group_summary.csv', summaries)
    audit = dict(passed=True, checked_at=datetime.now().astimezone().isoformat(), runs=checks,
                 paired_seeds=c['seeds'], validation_test_disjoint=True, partition_complete=True,
                 same_coordinates_material_and_reference=True, metric_rows_checked=sum(r['metric_rows'] for r in checks),
                 reference_sha256=reference_sha, source_code_version='Training source hashes are preserved per-run in manifest.json; packaging changes do not retrain models.')
    (ROOT / 'validation').mkdir(exist_ok=True)
    ex.save_json(ROOT / 'validation/publication_checks.json', audit)
    print(json.dumps(dict(overall=[r for r in summaries if r['region']=='all'], timing=timing,
                          time_reduction_percent=time_reduction, verified_runs=len(checks)), indent=2))


def make_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'savefig.facecolor':'white'})
    FIGURES.mkdir(exist_ok=True)
    summary = read(RESULTS / 'study_summary.json')
    c = ex.read_config()
    ref = dict(np.load(ROOT / 'reference/centroids.npz'))
    n = c['mesh_n']
    color = {'legacy_matched':'#d64a45','full':'#245ac4'}
    labels = {'legacy_matched':'Legacy matched','full':'Scaled mixed PINN'}
    field_labels = [r'$u_x$',r'$u_y$',r'$\sigma_{xx}$',r'$\sigma_{yy}$',r'$\sigma_{xy}$',r'$T$',r'$q_x$',r'$q_y$']
    units = [r'$\ell_0$',r'$\ell_0$','GPa','GPa','GPa','K',r'$q_0$',r'$q_0$']
    predictions = {v:np.stack([np.load(PAIRS / f'{v}_seed{s}/evaluation/centroids_predictions.npz')['prediction'] for s in summary['seeds']]) for v in VARIANTS}
    means = {v:a.mean(0) for v,a in predictions.items()}
    def save(fig, name):
        fig.savefig(FIGURES / (name+'.png'), dpi=220, bbox_inches='tight')
        fig.savefig(FIGURES / (name+'.pdf'), bbox_inches='tight')
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3), layout='constrained')
    phase = np.load(ROOT / 'reference/phase.npy')
    axes[0].imshow(phase, origin='lower', extent=(0,1,0,1), cmap='Blues', vmin=0, vmax=1, interpolation='nearest')
    axes[0].set_title('Element phase (50 x 50)')
    split = np.load(RESULTS / 'evaluation_split.npz')
    for key,col,label in [('test_indices','#b9c5d4','Test: 2,000'),('validation_indices','#c9413e','Validation: 500')]:
        xy=ref['xy'][split[key]]
        axes[1].scatter(xy[:,0],xy[:,1],s=2,c=col,label=label,rasterized=True)
    axes[1].set_title('Fixed centroid partition')
    axes[1].legend(loc='lower left',fontsize=8,framealpha=.95,markerscale=3)
    region=np.select([ref['region']=='interface',ref['region']=='boundary'],[1,2],default=0)
    im=axes[2].imshow(region.reshape(n,n),origin='lower',extent=(0,1,0,1),cmap=matplotlib.colors.ListedColormap(['#e2e7ef','#df906d','#6f9eb5']),vmin=0,vmax=2,interpolation='nearest')
    axes[2].set_title('Bulk / interface / boundary')
    for ax in axes:
        ax.set(xlabel='x/L',ylabel='y/L',xlim=(0,1),ylim=(0,1),aspect='equal')
    save(fig,'geometry_and_split')
    # Eight fields, same physical range for FEM and both ensemble means;
    # paired error maps use identical color limits per field.
    for indices,name in [([0,1],'displacement'),([2,3],'normal_stress'),([4,5],'shear_temperature'),([6,7],'heat_flux')]:
        fig, axes=plt.subplots(4,3,figsize=(8.0,9.7),layout='constrained')
        for block,j in enumerate(indices):
            fieldrow,errrow=2*block,2*block+1
            f=ref['reference'][:,j]
            z=[f,means['legacy_matched'][:,j],means['full'][:,j]]
            norm=Normalize(min(a.min() for a in z),max(a.max() for a in z))
            for col,(a,title) in enumerate(zip(z,('FEM','Legacy matched','Scaled mixed PINN'))):
                im=axes[fieldrow,col].imshow(a.reshape(n,n),origin='lower',extent=(0,1,0,1),cmap='jet',norm=norm,interpolation='nearest')
                axes[fieldrow,col].set_title(title,fontsize=10)
            fig.colorbar(im,ax=axes[fieldrow,:],shrink=.90,aspect=18,pad=.02,label=field_labels[j]+' ('+units[j]+')')
            axes[errrow,0].axis('off')
            axes[errrow,0].text(.05,.94,field_labels[j],fontsize=22,va='top',transform=axes[errrow,0].transAxes)
            axes[errrow,0].text(.05,.64,'Absolute difference\nfrom FEM\n\n5-seed mean field',fontsize=11,va='top',linespacing=1.4,transform=axes[errrow,0].transAxes)
            errors=[abs(a-f) for a in z[1:]]
            enorm=Normalize(0,max(a.max() for a in errors))
            for col,a in enumerate(errors,1):
                eim=axes[errrow,col].imshow(a.reshape(n,n),origin='lower',extent=(0,1,0,1),cmap='jet',norm=enorm,interpolation='nearest')
                axes[errrow,col].set_title('|PINN - FEM|',fontsize=10)
            fig.colorbar(eim,ax=axes[errrow,1:],shrink=.90,aspect=18,pad=.02,label=units[j])
        for ax in axes.flat:
            if ax.axison:
                ax.set(xlabel='x/L',ylabel='y/L',xticks=[0,.5,1],yticks=[0,.5,1])
                ax.tick_params(labelsize=9)
        save(fig,'fields_'+name)
    # The plotted centroid line is x/L=0.49, not a fictitious 0.50 line.
    x=.49
    mask=np.isclose(ref['xy'][:,0],x)
    order=np.argsort(ref['xy'][mask,1]); y=ref['xy'][mask,1][order]
    for indices,name in [([0,1,2,3],'mechanical'),([4,5,6,7],'remaining')]:
        fig,axes=plt.subplots(2,2,figsize=(8.2,6.2),layout='constrained')
        for ax,j in zip(axes.flat,indices):
            ax.plot(y,ref['reference'][mask,j][order],color='black',lw=1.5,label='FEM')
            for variant in VARIANTS:
                a=predictions[variant][:,mask,j][:,order]; m=a.mean(0); sd=a.std(0,ddof=1)
                ax.plot(y,m,color=color[variant],ls='--',lw=1.5,label=labels[variant])
                ax.fill_between(y,m-sd,m+sd,color=color[variant],alpha=.15)
            ax.set(xlabel='y/L',ylabel=field_labels[j]+' ('+units[j]+')',title=field_labels[j]+r' at $x/L=0.49$')
            ax.grid(alpha=.18)
        axes[0,0].legend(fontsize=8)
        save(fig,'profiles_'+name)
    # Component-group errors and paired overall score.
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.6),layout='constrained')
    rows=[r for r in summary['groups'] if r['region']=='all' and r['group']!='mean_group']
    x=np.arange(4)
    for variant,offset in [('legacy_matched',-.18),('full',.18)]:
        axes[0].bar(x+offset,[r[variant+'_mean'] for r in rows],yerr=[r[variant+'_std'] for r in rows],width=.36,color=color[variant],capsize=3,label=labels[variant])
    axes[0].set(xticks=x,xticklabels=['u','stress','T','q'],ylabel='Test relative L2 (%)',title='Group errors: mean +/- sample SD')
    axes[0].legend(fontsize=8)
    for seed in summary['seeds']:
        a=[next(r for r in summary['seed_results'] if r['seed']==seed and r['variant']==v)['mean_group'] for v in VARIANTS]
        axes[1].plot([0,1],a,'o-',color='#7e8999',lw=1,ms=5)
        axes[1].annotate(str(seed),(1,a[1]),xytext=(12,{0:11,1:-11,2:0,3:0,4:0}[seed]),
                         textcoords='offset points',fontsize=8,va='center',arrowprops=dict(arrowstyle='-',lw=.5,color='#7e8999'))
    axes[1].set(xticks=[0,1],xticklabels=['Legacy matched','Scaled mixed PINN'],xlim=(-.15,1.2),ylabel='Mean of four groups (%)',title='Paired seeds (0-4)')
    for ax in axes: ax.grid(axis='y',alpha=.2)
    save(fig,'test_group_comparison')
    fig,axes=plt.subplots(2,1,figsize=(8.3,5.6),layout='constrained')
    for variant in VARIANTS:
        for seed in summary['seeds']:
            run=PAIRS/f'{variant}_seed{seed}'
            h=[json.loads(s) for s in (run/'validation_history.jsonl').read_text(encoding='utf-8').splitlines()]
            a=[r for r in h if r['phase']=='adam']
            axes[0].semilogy([r['phase_step'] for r in a],[r['score_percent'] for r in a],color=color[variant],alpha=.65,lw=1,label=labels[variant] if seed==0 else None)
            axes[1].semilogy([r['elapsed_seconds']/60 for r in h],[r['score_percent'] for r in h],color=color[variant],alpha=.65,lw=1)
            selected=read(run/'status.json')['selected_final_checkpoint']
            best=next(r for r in h if r['phase']==selected['phase'] and r['phase_step']==selected['step'])
            axes[1].plot(best['elapsed_seconds']/60,best['score_percent'],'o',color=color[variant],ms=4)
    axes[0].set(xlabel='Adam updates',ylabel='Validation group mean (%)',title='Adam validation history (all 10 runs)')
    axes[1].set(xlabel='Accumulated elapsed time (min)',ylabel='Validation group mean (%)',title='Adam and L-BFGS; dots mark selected checkpoints')
    axes[0].legend(fontsize=9)
    for ax in axes: ax.grid(alpha=.2)
    save(fig,'validation_convergence')
    # Constitutive-derived fields versus independently predicted output heads.
    stats=read(PAIRS/'comparison/summary.json')['rows']
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.8),sharey=True,layout='constrained')
    for ax,variant in zip(axes,VARIANTS):
        x=np.arange(5)
        for suffix,offset,col in [('',-.18,'#65758a'),('_derived',.18,color[variant])]:
            rr=[next(r for r in stats if r['eval_set']=='centroids_test' and r['region']=='all' and r['field']==f+suffix) for f in ['sxx','syy','sxy','qx','qy']]
            ax.bar(x+offset,[r[variant+'_relL2_percent_mean'] for r in rr],yerr=[r[variant+'_relL2_percent_std'] for r in rr],capsize=2,width=.36,color=col,label='Derived' if suffix else 'Direct head')
        ax.set(xticks=x,xticklabels=[r'$\sigma_{xx}$',r'$\sigma_{yy}$',r'$\sigma_{xy}$',r'$q_x$',r'$q_y$'],ylabel='Test relative L2 (%)',title=labels[variant])
        ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
    save(fig,'direct_vs_derived')
    ex.save_json(FIGURES/'provenance.json',dict(source='Own computed FEM and saved trained PINN arrays; no paper figure extraction.',
                 aggregate='Mean of the five seed prediction fields; metric tables instead average per-seed errors.',
                 common_scales='For each field: common FEM/legacy/full range; common absolute-error range for the two methods. No clipping or amplitude rescaling.',
                 central_line='Actual centroid column x/L=0.49',bands='One sample standard deviation of the five fields, not a confidence interval.',
                 population='Full-field and profile figures use all 2500 centroids; primary metric tables use only 2000 held-out centroids.'))
    from extended_figures import make_extended_figures
    make_extended_figures(ROOT)
    print('Publication figures written:',len(list(FIGURES.glob('*.png'))))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=ROOT/'runs/paired_100k')
    parser.add_argument('--figures-only',action='store_true')
    args=parser.parse_args()
    if not args.figures_only:
        audit_export(args.source)
    make_figures()
