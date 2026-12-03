"""Aggregate completed paired seeds only, without selecting favorable fields/seeds."""
from pathlib import Path
import csv
import json
import numpy as np
import experiment as ex


def compare(root=None):
    root = Path(root or ex.ROOT/'runs/paired_100k')
    groups = {}
    completed = []
    for seed in ex.read_config()['seeds']:
        runs = [root/f'{v}_seed{seed}' for v in ('full','legacy_matched')]
        if not all((r/'status.json').exists() and json.loads((r/'status.json').read_text(encoding='utf-8'))['status']=='completed' for r in runs):
            continue
        completed.append(seed)
        for variant,run in zip(('full','legacy_matched'),runs):
            for row in json.loads((run/'evaluation/metrics.json').read_text(encoding='utf-8')):
                key=(row['eval_set'],row['region'],row['field'])
                groups.setdefault(key,{}).setdefault(variant,[]).append(row)
    out = root/'comparison'
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for key,values in groups.items():
        result = dict(eval_set=key[0],region=key[1],field=key[2],paired_seeds=len(completed))
        for metric in ('relL2_percent','MAE','RMSE','max_abs'):
            for variant in ('full','legacy_matched'):
                a = [r[metric] for r in values[variant] if r[metric] is not None]
                result[variant+'_'+metric+'_mean'] = float(np.mean(a)) if a else None
                result[variant+'_'+metric+'_std'] = float(np.std(a,ddof=1)) if len(a)>1 else None
            old,new=result['legacy_matched_'+metric+'_mean'],result['full_'+metric+'_mean']
            result[metric+'_reduction_percent'] = 100*(old-new)/old if old and new is not None else None
        rows.append(result)
    ex.save_json(out/'summary.json',dict(completed_paired_seeds=completed,planned_paired_seeds=ex.read_config()['seeds'],
                                        status='complete' if len(completed)==5 else 'partial_or_waiting',
                                        interpretation='Positive reduction means lower error; negative means worse. With one seed, sample std is undefined.',rows=rows))
    if rows:
        with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        make_plots(root,out,completed,rows)
    return completed


def make_plots(root,out,seeds,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(ex.FIELDS)
    selection={r['field']:r for r in rows if r['eval_set']=='centroids_test' and r['region']=='all'}
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    x=np.arange(8)
    for variant,shift,color in [('legacy_matched',-.18,'#777777'),('full',.18,'#245ab2')]:
        ax.bar(x+shift,[selection[n][variant+'_relL2_percent_mean'] for n in names],width=.36,color=color,label=variant)
    ax.set_xticks(x,names);ax.set_ylabel('Relative L2 difference from FEM (%)')
    ax.set_title(f'Held-out Q4 centroid test (80%); {len(seeds)} paired seeds')
    ax.legend();ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'paired_errors.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,field in zip(axes.flat,('ux','sxx','T','qx')):
        for variant,color in [('legacy_matched','#777777'),('full','#245ab2')]:
            for seed in seeds:
                p=root/f'{variant}_seed{seed}/validation_history.jsonl'
                if not p.exists():continue
                history=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]
                times,errors=[],[]
                for h in history:
                    r=next(r for r in h['metrics'] if r['region']=='all' and r['field']==field)
                    times.append(h['elapsed_seconds']/60);errors.append(r['relL2_percent'])
                ax.semilogy(times,errors,color=color,alpha=.7,label=variant if seed==seeds[0] else None)
        ax.set(title=field,xlabel='Training time (min)',ylabel='Validation relative L2 (%)');ax.legend();ax.grid(alpha=.2)
    fig.savefig(out/'convergence_vs_time.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    for variant,color in [('legacy_matched','#777777'),('full','#245ab2')]:
        for seed in seeds:
            p=root/f'{variant}_seed{seed}/validation_history.jsonl'
            if not p.exists():continue
            history=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]
            h=[r for r in history if r['phase']=='adam']
            ax.semilogy([r['phase_step'] for r in h],[r['score_percent'] for r in h],color=color,
                        alpha=.7,marker='.',label=variant if seed==seeds[0] else None)
    ax.set(xlabel='Adam epoch',ylabel='Mean group relative L2 on validation (%)',
           title='Validation convergence and actual early stopping by paired seed')
    ax.legend();ax.grid(alpha=.2)
    fig.savefig(out/'convergence_vs_epoch.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    print('Completed paired seeds:',compare())
