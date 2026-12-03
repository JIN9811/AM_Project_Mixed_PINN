"""GPU training, resumable checkpoints, independent FEM evaluation and figures."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import platform
import time
import traceback
from datetime import datetime
import numpy as np
import torch
import experiment as ex
from early_stopping import Monitor, split_indices, group_score


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def make_batch(data,device,dtype):
    return {k:torch.as_tensor(data[k],device=device,dtype=dtype) for k in ('xy','E','k','weights')}


def predict(model,data,c,chunk=2048):
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    values = []
    with torch.no_grad():
        for start in range(0,len(data['xy']),chunk):
            sl = slice(start,start+chunk)
            b = make_batch({k:data[k][sl] for k in ('xy','E','k','weights')},device,dtype)
            f,g = model.fields(b['xy'])
            eps = torch.stack((g[:,0,0],g[:,1,1],g[:,0,1]+g[:,1,0]),1)
            sig,_ = ex.elastic_state(eps,f[:,5],b['E'],c)
            q = -b['k'][:,None]*g[:,5]
            values.append(torch.cat((f,sig,q),1).cpu().numpy())
    return np.concatenate(values)


def evaluate(model,c,out,kinds=None,figures=False):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    names = list(ex.FIELDS)+['sxx_derived','syy_derived','sxy_derived','qx_derived','qy_derived']
    mapping = list(range(8))+[2,3,4,6,7]
    for kind in (kinds or c['eval_sets']+['centroids_test']):
        source_kind = 'centroids' if kind.startswith('centroids_') else kind
        with np.load(ex.ROOT/f'reference/{source_kind}.npz') as a:
            data = dict(a)
        if kind in ('centroids_validation','centroids_test'):
            es=c['early_stopping']
            validation,test=split_indices(len(data['xy']),es['validation_fraction'],es['split_seed'])
            indices=validation if kind=='centroids_validation' else test
            data={k:v[indices] for k,v in data.items()}
        pred = predict(model,data,c)
        if not np.isfinite(pred).all():
            raise FloatingPointError('Non-finite evaluated fields')
        np.savez_compressed(out/f'{kind}_predictions.npz',prediction=pred,names=names,**data)
        for region in ('all','interface','boundary','bulk'):
            mask = np.ones(len(pred),bool) if region=='all' else data['region']==region
            if not mask.any():
                continue
            w = data['weights'][mask].astype(float)
            w /= w.sum()
            for j,name in enumerate(names):
                ref = data['reference'][mask,mapping[j]]
                diff = pred[mask,j]-ref
                rmse = float(np.sqrt(np.dot(w,diff*diff)))
                refnorm = float(np.sqrt(np.dot(w,ref*ref)))
                rows.append(dict(eval_set=kind,region=region,field=name,points=int(mask.sum()),
                                 relL2_percent=100*rmse/refnorm if refnorm>1e-14 else None,
                                 MAE=float(np.dot(w,np.abs(diff))),RMSE=rmse,max_abs=float(np.max(np.abs(diff))),
                                 reference_RMS=refnorm))
        if figures and kind=='centroids':
            plot_fields(data,pred,out,c)
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    ex.save_json(out/'metrics.json',rows)
    return rows


def plot_fields(data,pred,out,c):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    n = c['mesh_n']
    for indices,label in (([5,6,7],'thermal'),([0,1,2,3,4],'mechanical')):
        fig,ax = plt.subplots(len(indices),3,figsize=(10,2.75*len(indices)),layout='constrained')
        for row,j in enumerate(indices):
            ref,estimate = data['reference'][:,j],pred[:,j]
            vmin,vmax = float(min(ref.min(),estimate.min())),float(max(ref.max(),estimate.max()))
            norm = Normalize(vmin,vmax)
            for col,z in enumerate((ref,estimate,np.abs(estimate-ref))):
                im = ax[row,col].imshow(z.reshape(n,n),origin='lower',extent=(0,1,0,1),
                                        cmap='jet' if col<2 else 'magma',norm=norm if col<2 else None,
                                        interpolation='nearest',aspect='equal')
                fig.colorbar(im,ax=ax[row,col],shrink=.78)
                ax[row,col].set_title(f'{ex.FIELDS[j]} | '+('FEM','PINN output','Absolute difference')[col])
                ax[row,col].set_xlabel('x'); ax[row,col].set_ylabel('y')
        fig.suptitle(c['variant']+' / FEniCS Q4 (50 x 50)\nActual experiment data; common FEM/PINN color range')
        fig.savefig(out/f'{label}_fields.png',dpi=170)
        plt.close(fig)
    # Plot the nearest available centroid column; label its actual coordinate.
    xvalues = np.unique(data['xy'][:,0])
    x = xvalues[np.argmin(np.abs(xvalues-.5))]
    mask = np.isclose(data['xy'][:,0],x)
    order = np.argsort(data['xy'][mask,1])
    fig,axes = plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for ax,j in zip(axes.flat,(0,2,5,6)):
        y = data['xy'][mask,1][order]
        ax.plot(y,data['reference'][mask,j][order],'k-',label='FEM Q4')
        ax.plot(y,pred[mask,j][order],'b--',label=c['variant']+' (output)')
        if j in (2,6):
            derived = 8 if j==2 else 11
            ax.plot(y,pred[mask,derived][order],'r:',label=c['variant']+' (derived)')
        ax.set(xlabel='y',ylabel=ex.FIELDS[j],title=f'{ex.FIELDS[j]} at x={x:.2f}')
        ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.savefig(out/'line_comparison.png',dpi=170)
    plt.close(fig)


def plot_history(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [json.loads(s) for s in (out/'history.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    fig,ax = plt.subplots(figsize=(10,5),layout='constrained')
    for key in ('T.SF','T.cnc','T.NBC','T.EF','M.SF','M.cnc','M.NBC','M.EF'):
        r = [v for v in rows if key in v['terms']]
        ax.semilogy([v['elapsed_seconds']/60 for v in r],[max(v['terms'][key],1e-18) for v in r],label=key)
    ax.set(xlabel='Elapsed training time (min)',ylabel='Dimensionless loss term',
           title='Training history (DEM energies have nonzero minima)')
    ax.legend(ncol=4); ax.grid(alpha=.2)
    fig.savefig(out/'loss_history.png',dpi=170); plt.close(fig)


def atomic_checkpoint(path,payload):
    tmp = path.with_suffix('.tmp')
    torch.save(payload,tmp)
    ex.atomic_replace(tmp,path)


def train(args):
    c = ex.read_config()
    c['variant'] = args.variant
    if args.variant=='legacy_matched':
        c.update(scale_io=False,weighting='ones',hard_bc=False,energy_M='authors',energy_T='authors',
                 training='legacy_coupled_adam_then_common_block_lbfgs')
    if args.adam_steps is not None:
        c['adam_steps'] = args.adam_steps
    if args.lbfgs_steps is not None:
        c['lbfgs_steps'] = args.lbfgs_steps
        c['lbfgs_thermal_steps'] = args.lbfgs_steps//2
        c['lbfgs_mechanical_steps'] = args.lbfgs_steps-c['lbfgs_thermal_steps']
    if args.checkpoint_every:
        c['checkpoint_every'] = args.checkpoint_every
    torch.set_num_threads(c['threads'])
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required but unavailable; refusing silent CPU fallback')
    device = torch.device(args.device)
    dtype = getattr(torch,c['dtype'])
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type=='cuda':
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32=False
    if args.variant=='legacy_matched':
        from legacy_adapter import LegacyModel,build_batch,legacy_loss
        model = LegacyModel(c).to(device=device,dtype=dtype)
    else:
        model = ex.MixedModel(c).to(device=device,dtype=dtype)
    adam = torch.optim.Adam(model.parameters(),lr=c['lr'])
    out = Path(args.output).resolve()
    if out.exists() and not args.resume:
        raise FileExistsError(f'Use a fresh run directory, or --resume: {out}')
    out.mkdir(parents=True,exist_ok=True)
    ck = None
    if args.resume:
        ck = torch.load(out/'latest.pt',map_location=device,weights_only=False)
        if ck['config'] != c or ck['seed']!=args.seed:
            raise ValueError('Resume must use the exact saved configuration and seed')
        model.load_state_dict(ck['model'])
        adam.load_state_dict(ck['adam'])
        torch.set_rng_state(ck['torch_rng'].cpu())
        np.random.set_state(ck['numpy_rng'])
        if device.type=='cuda' and ck.get('cuda_rng'):
            torch.cuda.set_rng_state_all([t.cpu() for t in ck['cuda_rng']])
    manifest = dict(created=now(),config=c,scales=ex.scales(c),seed=args.seed,device=str(device),
                    gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,
                    python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                    source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ex.ROOT.glob('*.py')},
                    reference_sha256=hashlib.sha256((ex.ROOT/'reference/fem_nodal.npz').read_bytes()).hexdigest(),
                    evaluation_note='No FEM labels in gradients. A fixed 20% of centroids supplies FEM validation for early stopping/model selection. The other 80% is the primary held-out test; all-centroid/node/Gauss summaries are supplementary. Gauss evaluation reuses collocation locations. Same fixed geometry, not operator generalization.',
                    completion_note='Iteration budgets are maxima for L-BFGS; stopping criteria and actual counts are logged.')
    if not args.resume:
        ex.save_json(out/'manifest.json',manifest)
    dataset = dict(np.load(ex.ROOT/'reference/gauss2x2.npz'))
    b = make_batch(dataset,device,dtype)
    boundary = ex.boundary_batch(c,device,dtype)
    legacy_batch = build_batch(b,boundary) if args.variant=='legacy_matched' else None
    start = time.perf_counter()
    elapsed_before = ck['elapsed_seconds'] if ck else 0.
    state = dict(status='running',phase='adam',pid=os.getpid(),started=now(),updated=now(),seed=args.seed,
                 adam_steps=c['adam_steps'],lbfgs_max_steps=c['lbfgs_steps'],device=str(device))
    if ck and ck.get('training_state'):
        state.update(ck['training_state'])
        state.update(status='running',pid=os.getpid(),updated=now(),resumed=now())
    adam_step = ck['adam_step'] if ck else 0
    phase_step = ck['phase_step'] if ck else 0
    current_phase = ck['phase'] if ck else 'adam'
    lbfgs = None
    last = {}
    early=c['early_stopping']
    monitors={name:Monitor(early['adam_min_steps'] if name=='adam' else early['lbfgs_min_steps'],
                           early['adam_patience_evaluations'] if name=='adam' else early['lbfgs_patience_evaluations'],
                           early['relative_min_delta']) for name in ('adam','lbfgs_T','lbfgs_M')}
    best_score=None
    last_evaluation=None
    if ck and ck.get('early_state'):
        saved=ck['early_state']
        best_score=saved['best_score']
        last_evaluation=saved['last_evaluation']
        for k,v in saved['monitors'].items():
            monitors[k].__dict__.update(v)

    def elapsed():
        return elapsed_before+time.perf_counter()-start

    def backward(phase):
        if args.variant=='legacy_matched':
            terms = legacy_loss(model,legacy_batch,c,phase)
            if not torch.isfinite(terms['total']):
                raise FloatingPointError('Non-finite legacy loss')
            terms['total'].backward()
            labels = {'equilibrium':'SF','connection':'cnc','neumann':'NBC','dirichlet':'DBC','energy':'EF'}
            return {key[0]+'.'+labels[key[2:]]:float(v.detach()) for key,v in terms.items() if key.startswith(('M_','T_'))}
        values = {}
        total_points = len(b['xy'])
        for k in range(0,total_points,c['chunk_size']):
            sl = slice(k,k+c['chunk_size'])
            batch = {key:v[sl] for key,v in b.items()}
            terms = ex.interior_terms(model,batch,c,phase)
            fraction = len(batch['xy'])/total_points
            terms = {key:v if key.endswith('EF') else v*fraction for key,v in terms.items()}
            loss = sum(terms.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite interior loss at {current_phase} {phase_step}')
            loss.backward()
            for key,value in terms.items():
                values[key] = values.get(key,0.)+float(value.detach())
        terms = ex.boundary_terms(model,boundary,c,phase)
        loss = sum(terms.values())
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite boundary loss')
        loss.backward()
        values.update({k:float(v.detach()) for k,v in terms.items()})
        return values

    def record(terms,extra=None):
        row = dict(time=now(),phase=current_phase,phase_step=phase_step,adam_step=adam_step,
                   elapsed_seconds=elapsed(),terms=terms,total=sum(terms.values()))
        if extra:
            row.update(extra)
        with (out/'history.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
        state.update(updated=now(),phase=current_phase,phase_step=phase_step,adam_step=adam_step,
                     elapsed_seconds=row['elapsed_seconds'],loss=row['total'])
        ex.save_json(out/'status.json',state)
        print(f"{current_phase} {phase_step} | loss={row['total']:.7g} | elapsed={row['elapsed_seconds']:.1f}s",flush=True)

    def checkpoint(archive=False):
        nonlocal best_score,last_evaluation
        metrics = evaluate(model,c,out/'latest_validation',kinds=['centroids_validation'])
        with np.load(out/'latest_validation/centroids_validation_predictions.npz') as a:
            score,groups=group_score(a['prediction'],a['reference'],a['weights'])
        stop=False
        key=f'{current_phase}:{phase_step}'
        if key!=last_evaluation:
            _,stop=monitors[current_phase].update(phase_step,score)
            last_evaluation=key
            if best_score is None or score<best_score:
                best_score=score
                atomic_checkpoint(out/'best_validation.pt',dict(model=model.state_dict(),config=c,seed=args.seed,
                                  phase=current_phase,phase_step=phase_step,score=score,groups=groups))
            with (out/'validation_history.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(dict(time=now(),phase=current_phase,phase_step=phase_step,adam_step=adam_step,
                                       elapsed_seconds=elapsed(),score_percent=100*score,group_relative_L2=groups,
                                       best_score_percent=100*best_score,bad_evaluations=monitors[current_phase].bad,
                                       early_stop=bool(stop),metrics=metrics),allow_nan=False)+'\n')
        state.update(validation_score_percent=100*score,best_validation_score_percent=100*best_score,
                     validation_bad_evaluations=monitors[current_phase].bad,updated=now())
        ex.save_json(out/'status.json',state)
        payload = dict(model=model.state_dict(),adam=adam.state_dict(),
                       lbfgs=lbfgs.state_dict() if lbfgs is not None else None,
                       config=c,seed=args.seed,phase=current_phase,phase_step=phase_step,adam_step=adam_step,
                       elapsed_seconds=elapsed(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),
                       cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,
                       training_state=dict(state),early_state=dict(best_score=best_score,last_evaluation=last_evaluation,
                                        monitors={k:v.__dict__ for k,v in monitors.items()}))
        atomic_checkpoint(out/'latest.pt',payload)
        if archive:
            d = out/'checkpoints'
            d.mkdir(exist_ok=True)
            # Keep full Adam state; L-BFGS history is large, so archive weights only.
            archive_payload = payload if current_phase=='adam' else {
                k:payload[k] for k in ('model','config','seed','phase','phase_step','adam_step','elapsed_seconds')}
            atomic_checkpoint(d/f'{current_phase}_{phase_step:06d}.pt',archive_payload)
        return stop and early['enabled']

    def restore_best():
        best=torch.load(out/'best_validation.pt',map_location=device,weights_only=False)
        model.load_state_dict(best['model'])
        return dict(phase=best['phase'],step=best['phase_step'],validation_score_percent=100*best['score'])

    ex.save_json(out/'status.json',state)
    try:
        if current_phase=='adam':
            adam_reason='iteration_budget'
            already_stopped=early['enabled'] and monitors['adam'].bad>=early['adam_patience_evaluations']
            if already_stopped:
                adam_reason='validation_patience'
            final_adam=adam_step if already_stopped else c['adam_steps']
            for adam_step in range(adam_step+1,final_adam+1):
                phase_step = adam_step
                adam.zero_grad(set_to_none=True)
                last = backward('both')
                adam.step()
                if adam_step==1 or adam_step % c['log_every']==0:
                    record(last)
                if adam_step % c['checkpoint_every']==0:
                    if checkpoint(archive=True):
                        adam_reason='validation_patience'
                        print(f'ADAM EARLY STOP at {adam_step}: validation plateau',flush=True)
                        break
            checkpoint(archive=True)
            state['adam_actual_steps']=adam_step
            state['adam_stop_reason']=adam_reason
            state['adam_selected_checkpoint']=restore_best()
        # Strong-Wolfe L-BFGS needs an actual scalar objective. Optimize heat first,
        # then mechanics at the frozen temperature, avoiding a non-conservative
        # joint pseudo-gradient induced by stop-gradient on mechanical temperature.
        order = ['adam','lbfgs_T','lbfgs_M','complete']
        for phase,key in [('T','lbfgs_thermal_steps'),('M','lbfgs_mechanical_steps')]:
            name = 'lbfgs_'+phase
            if order.index(current_phase)>order.index(name):
                continue
            begin = phase_step if current_phase==name else 0
            current_phase = name
            params = list((model.thermal if phase=='T' else model.mechanical).parameters())
            lbfgs = torch.optim.LBFGS(params,lr=c['lbfgs_lr'],max_iter=1,max_eval=25,
                                     history_size=c['lbfgs_history_size'],line_search_fn='strong_wolfe',
                                     tolerance_grad=c['lbfgs_tolerance_grad'],tolerance_change=c['lbfgs_tolerance_change'])
            if ck and ck['phase']==name and ck.get('lbfgs'):
                lbfgs.load_state_dict(ck['lbfgs'])
            stagnant = 0
            reason = 'iteration_budget'
            for phase_step in range(begin+1,c[key]+1):
                previous = torch.cat([p.detach().flatten() for p in params])
                def closure():
                    nonlocal last
                    model.zero_grad(set_to_none=True)
                    last = backward(phase)
                    return torch.tensor(sum(last.values()),device=device,dtype=dtype)
                lbfgs.step(closure)
                change = float((torch.cat([p.detach().flatten() for p in params])-previous).abs().max())
                grad = max(float(p.grad.abs().max()) for p in params if p.grad is not None)
                stagnant = stagnant+1 if change<=c['lbfgs_tolerance_change'] else 0
                if phase_step==1 or phase_step%c['log_every']==0:
                    record(last,dict(max_parameter_change=change,max_gradient=grad))
                if phase_step%c['lbfgs_checkpoint_every']==0:
                    if checkpoint(archive=True):
                        reason='validation_patience'
                        break
                if grad<=c['lbfgs_tolerance_grad'] or stagnant>=5:
                    reason = 'gradient_tolerance' if grad<=c['lbfgs_tolerance_grad'] else 'five_stagnant_updates'
                    break
            if c[key]==0:
                phase_step = 0
            if last:
                record(last,dict(stop_reason=reason,maximum_steps=c[key]))
            checkpoint(archive=True)
            state[name] = dict(actual_steps=phase_step,maximum_steps=c[key],stop_reason=reason)
            state[name]['selected_checkpoint']=restore_best()
        state['selected_final_checkpoint']=restore_best()
        evaluate(model,c,out/'evaluation',figures=True)
        plot_history(out)
        current_phase='complete'
        atomic_checkpoint(out/'model_final.pt',dict(model=model.state_dict(),config=c,seed=args.seed))
        state.update(status='completed',phase='complete',completed=now(),updated=now(),elapsed_seconds=elapsed())
        ex.save_json(out/'status.json',state)
        print('COMPLETED '+str(out),flush=True)
    except BaseException as exc:
        state.update(status='failed',updated=now(),error=repr(exc),traceback=traceback.format_exc())
        ex.save_json(out/'status.json',state)
        raise


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--variant',choices=['full','legacy_matched'],default='full')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--adam-steps',type=int)
    parser.add_argument('--lbfgs-steps',type=int)
    parser.add_argument('--checkpoint-every',type=int)
    parser.add_argument('--output',required=True)
    parser.add_argument('--resume',action='store_true')
    train(parser.parse_args())
