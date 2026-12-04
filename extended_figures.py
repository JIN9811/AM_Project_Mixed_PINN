"""Additional publication figures from immutable saved predictions and histories.

No training, resampling, favorable-seed selection or new model selection occurs.
Called by publish_results.make_figures and the reproducible notebook.
"""
from pathlib import Path
import json
import numpy as np

EXTENDED_FIGURES = (
    'study_workflow', 'mesh_sampling_detail', 'loss_components', 'component_seed_pairs',
    'regional_improvement', 'interface_signed_difference', 'seed_spatial_variability',
    'fem_prediction_scatter', 'constitutive_consistency', 'cost_and_restoration',
)


def make_extended_figures(root):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm, ListedColormap
    from matplotlib.collections import LineCollection
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    root=Path(root); out=root/'figures'; pairs=root/'results/paired_final'
    def read(path): return json.loads(path.read_text(encoding='utf-8'))
    def history(path):return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
    summary=read(root/'results/study_summary.json'); seeds=summary['seeds']
    variants=('legacy_matched','full'); colors={'legacy_matched':'#d64a45','full':'#245ac4'}
    labels={'legacy_matched':'Legacy matched','full':'Scaled mixed PINN'}
    names=('ux','uy','sxx','syy','sxy','T','qx','qy')
    symbols=[r'$u_x$',r'$u_y$',r'$\sigma_{xx}$',r'$\sigma_{yy}$',r'$\sigma_{xy}$',r'$T$',r'$q_x$',r'$q_y$']
    units=[r'$\ell_0$',r'$\ell_0$','GPa','GPa','GPa','K',r'$q_0$',r'$q_0$']
    allnames=list(names)+['sxx_derived','syy_derived','sxy_derived','qx_derived','qy_derived']
    stats=read(pairs/'comparison/summary.json')['rows']
    bykey={(r['eval_set'],r['region'],r['field']):r for r in stats}
    ref=dict(np.load(root/'reference/centroids.npz'))
    xy=ref['xy']; phase=np.load(root/'reference/phase.npy'); n=len(phase)
    split=dict(np.load(root/'results/evaluation_split.npz')); ti=split['test_indices']
    arrays={v:np.stack([np.load(pairs/f'{v}_seed{s}/evaluation/centroids_predictions.npz')['prediction'] for s in seeds]) for v in variants}
    means={v:a.mean(0) for v,a in arrays.items()}
    metrics={v:[read(pairs/f'{v}_seed{s}/evaluation/metrics.json') for s in seeds] for v in variants}
    diagnostics={'seed_count':len(seeds),'test_points':len(ti),'component_pairs':{},'consistency':{},'restoration':[]}
    provenance={}
    def save(fig,name,source,meaning):
        fig.savefig(out/f'{name}.png',dpi=220,bbox_inches='tight')
        fig.savefig(out/f'{name}.pdf',bbox_inches='tight')
        plt.close(fig)
        provenance[name]={'source':source,'meaning':meaning}
    def phase_edges():
        lines=[]
        for iy,ix in zip(*np.where(phase[:,:-1]!=phase[:,1:])):
            x=(ix+1)/n;lines.append([(x,iy/n),(x,(iy+1)/n)])
        for iy,ix in zip(*np.where(phase[:-1,:]!=phase[1:,:])):
            y=(iy+1)/n;lines.append([(ix/n,y),((ix+1)/n,y)])
        return lines
    edges=phase_edges()
    def boundaries(ax):ax.add_collection(LineCollection(edges,colors='#333333',linewidths=.45,alpha=.7))

    # 1. The flow distinguishes physics optimization from FEM-assisted selection.
    fig,ax=plt.subplots(figsize=(9.2,3.7));ax.set(xlim=(0,10),ylim=(0,4));ax.axis('off')
    def box(x,y,w,h,text,fill='#eef2f7'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.06,rounding_size=.05',facecolor=fill,edgecolor='#9cabbc',lw=1))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10,linespacing=1.35)
    def arrow(start,end,color='#6b788b',style='-'):
        ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',color=color,lw=1.2,linestyle=style))
    box(.12,2.6,1.85,.95,'CP material map\n50 x 50 pixels')
    box(2.75,2.6,2.0,.95,'FEM reference\nQ4 heat\nthen mechanics')
    box(5.55,2.6,2.0,.95,'Validation: 500\nEarly stop + select','#fff1dd')
    box(8.12,2.6,1.65,.95,'Test: 2,000\nFinal evaluation','#e6f1eb')
    box(.12,.65,1.85,.95,'Gauss collocation\n10,000 points')
    box(2.75,.42,2.0,1.4,'Physics training\nLegacy / full\n5 paired seeds')
    box(5.55,.65,2.0,.95,'Restore selected\ncheckpoint')
    box(8.12,.65,1.65,.95,'13 outputs\nFields / errors')
    arrow((1.97,3.08),(2.75,3.08));arrow((4.75,3.08),(5.55,3.08))
    ax.plot([3.75,3.75,8.95],[3.55,3.85,3.85],color='#6b788b',lw=1.2)
    arrow((8.95,3.85),(8.95,3.55));ax.text(6.3,3.94,'Fixed FEM centroid partition',ha='center',fontsize=8.5)
    arrow((1.05,2.6),(1.05,1.6));arrow((1.97,1.1),(2.75,1.1));arrow((4.75,1.1),(5.55,1.1))
    arrow((4.45,1.82),(5.55,2.78),style='--')
    arrow((6.55,2.6),(6.55,1.6),style='--');arrow((7.55,1.1),(8.12,1.1));arrow((8.95,2.6),(8.95,1.6))
    ax.text(4.95,.05,'FEM labels select checkpoints; they do not enter loss gradients.',ha='center',fontsize=10,color='#445265')
    save(fig,'study_workflow',['config.json','train.py','fem_reference.py'],
         'Schematic of the implemented procedure, not a new numerical experiment. The fixed centroid partition yields 500 validation and 2000 test points.')

    # 2. Actual mesh and sampling around the upper material interface.
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.7),layout='constrained')
    zoom=(.48,.66,.44,.60)
    for ax in axes:
        ax.imshow(phase,origin='lower',extent=(0,1,0,1),cmap=ListedColormap(['#e8eef5','#7999bf']),vmin=0,vmax=1,interpolation='nearest')
        boundaries(ax)
        ax.set(xlabel='x/L',ylabel='y/L',aspect='equal')
    axes[0].add_patch(Rectangle((zoom[0],zoom[2]),zoom[1]-zoom[0],zoom[3]-zoom[2],fill=False,edgecolor='#d74938',lw=1.8))
    axes[0].set_title('Q4 phase map and zoom window')
    for x in np.arange(n+1)/n:axes[1].axvline(x,color='white',lw=.6)
    for y in np.arange(n+1)/n:axes[1].axhline(y,color='white',lw=.6)
    gauss=np.load(root/'reference/gauss2x2.npz')['xy']
    def inz(a):return (a[:,0]>=zoom[0])&(a[:,0]<=zoom[1])&(a[:,1]>=zoom[2])&(a[:,1]<=zoom[3])
    gg=gauss[inz(gauss)];axes[1].scatter(gg[:,0],gg[:,1],s=8,c='#596775',label='Training: Gauss',zorder=3)
    for key,col,marker,label in [('validation_indices','#c9413e','x','Validation: center'),('test_indices','#163e83','+','Test: center')]:
        a=xy[split[key]];a=a[inz(a)];axes[1].scatter(a[:,0],a[:,1],s=26,c=col,marker=marker,lw=1.0,label=label,zorder=4)
    axes[1].set(xlim=zoom[:2],ylim=zoom[2:],title='Distinct coordinates inside each element')
    axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.20),ncol=1,fontsize=8.5,frameon=False)
    save(fig,'mesh_sampling_detail',['reference/phase.npy','reference/gauss2x2.npz','results/evaluation_split.npz'],
         'Actual quadrilateral cells, 2x2 Gauss points and fixed centroid split. Both methods use the same locations; not a Gauss-location ablation.')

    # 3. A predetermined seed illustrates term-wise dynamics; no seed pooling.
    fig,axes=plt.subplots(2,2,figsize=(8.8,5.5),layout='constrained')
    terms=[('SF','Equilibrium','#303030'),('cnc','Connection','#3877b5'),('EF','Energy','#bd7731'),('NBC','Natural BC','#589354'),('DBC','Dirichlet BC','#a84b81')]
    for col,v in enumerate(variants):
        hist=[h for h in history(pairs/f'{v}_seed0/history.jsonl') if h['phase']=='adam']
        steps=np.array([h['phase_step'] for h in hist])
        for row,group in enumerate(('M','T')):
            ax=axes[row,col]
            for key,label,color in terms:
                fullkey=group+'.'+key
                if fullkey not in hist[0]['terms']:continue
                values=np.array([h['terms'][fullkey] for h in hist])
                assert np.isfinite(values).all() and (values>=0).all()
                # The present histories have strictly positive recorded terms.
                assert (values>0).all(),(v,fullkey)
                ax.semilogy(steps,values,color=color,lw=1,label=label)
            ax.set(title=labels[v]+' / '+('mechanical' if group=='M' else 'thermal'),xlabel='Adam updates',ylabel='Normalized loss term' if v=='full' else 'Original loss term')
            ax.grid(alpha=.2)
    fig.suptitle('Seed 0 | Adam histories (method scales differ)',fontsize=11)
    fig.legend(handles=[Line2D([],[],color=color,lw=1.4,label=label) for _,label,color in terms],loc='outside lower center',ncol=5,fontsize=8.3)
    save(fig,'loss_components',['results/paired_final/{variant}_seed0/history.jsonl'],
         'Seed 0 chosen by index in advance. Adam only. Raw loss scales differ between methods; curve heights across columns do not measure comparative accuracy. Energy minima need not be zero.')

    # 4. All five paired seeds for every direct output, checked against summaries.
    paired={}
    fig,axes=plt.subplots(2,4,figsize=(8.8,4.6),layout='constrained')
    offsets=np.linspace(-.09,.09,len(seeds))
    for j,ax in enumerate(axes.flat):
        values={}
        for v in variants:
            values[v]=np.array([next(r['relL2_percent'] for r in rows if r['eval_set']=='centroids_test' and r['region']=='all' and r['field']==names[j]) for rows in metrics[v]])
            expected=bykey['centroids_test','all',names[j]][v+'_relL2_percent_mean']
            np.testing.assert_allclose(values[v].mean(),expected,rtol=1e-12)
        for k,s in enumerate(seeds):
            ax.plot([offsets[k],1+offsets[k]],[values[v][k] for v in variants],color='#a6afb9',lw=.75,zorder=1)
        for pos,v in enumerate(variants):ax.scatter(pos+offsets,values[v],s=17,c=colors[v],zorder=2)
        ax.set(xticks=[0,1],xticklabels=['Legacy','Full'],xlim=(-.35,1.35),ylim=(0,None),title=symbols[j],ylabel='Relative L2 (%)')
        ax.grid(axis='y',alpha=.2);ax.tick_params(labelsize=8.5)
        paired[names[j]]={'legacy_matched':values['legacy_matched'].tolist(),'full':values['full'].tolist(),
                          'improved_pairs':int((values['full']<values['legacy_matched']).sum())}
    fig.suptitle('Held-out test | all five paired seeds',fontsize=11)
    diagnostics['component_pairs']=paired
    save(fig,'component_seed_pairs',['results/paired_final/*/evaluation/metrics.json'],
         'Held-out test, all five matched seeds and all eight direct outputs. Each line links the same seed; no favorable-field or seed exclusion.')

    # 5. Signed improvement is retained, including adverse cells.
    regions=('all','interface','boundary','bulk')
    improvement=np.array([[bykey['centroids_test',region,f]['relL2_percent_reduction_percent'] for region in regions] for f in allnames])
    assert np.isfinite(improvement).all()
    lim=max(10.,np.ceil(abs(improvement).max()/10)*10)
    fig,ax=plt.subplots(figsize=(8.3,5.2),layout='constrained')
    im=ax.imshow(improvement,aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim))
    for (i,j),value in np.ndenumerate(improvement):ax.text(j,i,f'{value:+.1f}',ha='center',va='center',fontsize=9.5,color='white' if abs(value)>lim*.63 else '#1a2230')
    ticks=symbols+[symbols[j]+' (derived)' for j in (2,3,4,6,7)]
    ax.set(xticks=range(4),xticklabels=['All','Interface','Boundary','Bulk'],yticks=range(13),yticklabels=ticks)
    ax.axhline(7.5,color='#333333',lw=1)
    fig.colorbar(im,ax=ax,pad=.03,label='Reduction of mean relative L2 (%)')
    save(fig,'regional_improvement',['results/paired_final/comparison/summary.json'],
         '100*(legacy mean-full mean)/legacy mean, per field and region. Negative cells indicate worsening. Symmetric diverging scale; no clipped cells. Component-group metrics are different quantities.')

    # 6. Signed interface differences reveal opposite biases hidden by |error|.
    yy,xx=np.where(phase==1)
    bounds=(max(0,xx.min()/n-2/n),min(1,(xx.max()+1)/n+2/n),max(0,yy.min()/n-2/n),min(1,(yy.max()+1)/n+2/n))
    near=(xy[:,0]>=bounds[0])&(xy[:,0]<=bounds[1])&(xy[:,1]>=bounds[2])&(xy[:,1]<=bounds[3])
    diagnostics['interface_zoom_bounds']=list(bounds)
    fig,axes=plt.subplots(4,2,figsize=(7.6,9.0),layout='constrained')
    for row,j in enumerate((2,4,6,7)):
        differences=[means[v][:,j]-ref['reference'][:,j] for v in variants]
        bound=max(float(abs(a[near]).max()) for a in differences)
        norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound)
        for col,(v,diff) in enumerate(zip(variants,differences)):
            ax=axes[row,col]
            im=ax.imshow(diff.reshape(n,n),origin='lower',extent=(0,1,0,1),cmap='RdBu_r',norm=norm,interpolation='nearest')
            boundaries(ax)
            ax.set(xlim=bounds[:2],ylim=bounds[2:],xlabel='x/L',ylabel='y/L',title=symbols[j]+' / '+labels[v])
        fig.colorbar(im,ax=axes[row,:],shrink=.88,pad=.02,label='Mean PINN - FEM ('+units[j]+')')
    save(fig,'interface_signed_difference',['results/paired_final/*/evaluation/centroids_predictions.npz','reference/phase.npy'],
         'Signed difference of the five-seed mean field in the material bounding box expanded by 2h. Per-field common symmetric limits; black segments are actual pixel interfaces. Full centroids include validation positions.')

    # 7. This is repeatability across random seeds, not calibrated uncertainty.
    fig,axes=plt.subplots(4,2,figsize=(7.6,9.0),layout='constrained')
    for row,j in enumerate((0,5,4,7)):
        sd=[arrays[v][:,:,j].std(0,ddof=1) for v in variants]
        bound=max(float(a.max()) for a in sd);norm=Normalize(0,bound)
        for col,(v,a) in enumerate(zip(variants,sd)):
            ax=axes[row,col]
            im=ax.imshow(a.reshape(n,n),origin='lower',extent=(0,1,0,1),cmap='viridis',norm=norm,interpolation='nearest')
            boundaries(ax)
            ax.set(xlabel='x/L',ylabel='y/L',title=symbols[j]+' / '+labels[v],xticks=[0,.5,1],yticks=[0,.5,1])
        fig.colorbar(im,ax=axes[row,:],shrink=.88,pad=.02,label='Sample SD ('+units[j]+')')
    save(fig,'seed_spatial_variability',['results/paired_final/*/evaluation/centroids_predictions.npz'],
         'Pointwise sample standard deviation across all five seeds for ux,T,sxy,qy. Common scale per field. Not FEM error, confidence interval, or calibrated predictive uncertainty.')

    # 8. All held-out locations, equal axes and identity lines; no fitted trend.
    fig,axes=plt.subplots(2,4,figsize=(8.9,4.6),layout='constrained')
    for j,ax in enumerate(axes.flat):
        f=ref['reference'][ti,j]
        values=[f]+[means[v][ti,j] for v in variants]
        low=min(a.min() for a in values);high=max(a.max() for a in values);pad=(high-low)*.04
        for v in variants:ax.scatter(f,means[v][ti,j],s=3,alpha=.35,c=colors[v],linewidths=0,rasterized=True)
        ax.plot([low-pad,high+pad],[low-pad,high+pad],'k--',lw=.8)
        ax.set(xlim=(low-pad,high+pad),ylim=(low-pad,high+pad),aspect='equal',xlabel='FEM',ylabel='Mean PINN',title=symbols[j]+' ('+units[j]+')')
        ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(3));ax.tick_params(labelsize=8)
    fig.legend(handles=[Line2D([],[],color=colors[v],marker='o',ls='None',ms=4,label=labels[v]) for v in variants],loc='outside upper center',ncol=2,fontsize=9)
    save(fig,'fem_prediction_scatter',['results/paired_final/*/evaluation/centroids_predictions.npz','results/evaluation_split.npz'],
         '2000 held-out coordinates per panel. Red=legacy, blue=full, black=identity. Five-seed mean predictions, not per-seed test scores; each panel has identical x/y limits and no regression fit.')

    # 9. Mixed-output consistency is not the same as agreement with FEM.
    fig,axes=plt.subplots(2,2,figsize=(7.6,5.0),layout='constrained')
    for row,(group,direct,derived,unit) in enumerate([('stress',[2,3,4],[8,9,10],'GPa'),('flux',[6,7],[11,12],r'$q_0$')]):
        maps=[];diagnostics['consistency'][group]={}
        for v in variants:
            diff=arrays[v][:,:,direct]-arrays[v][:,:,derived]
            value=np.sqrt(np.mean(np.sum(diff**2,axis=2),axis=0));maps.append(value)
            weights=ref['weights'][ti];weights=weights/weights.sum()
            rms=np.sqrt(np.sum(weights[None,:,None]*diff[:,ti,:]**2,axis=(1,2)))
            reference=np.sqrt(np.sum(weights[:,None]*ref['reference'][ti][:,direct]**2))
            rel=100*rms/reference
            diagnostics['consistency'][group][v]={'per_seed_RMS':rms.tolist(),'mean_RMS':float(rms.mean()),'sample_std_RMS':float(rms.std(ddof=1)),
                                                  'mean_normalized_percent':float(rel.mean()),'sample_std_normalized_percent':float(rel.std(ddof=1))}
            # Explicit loop check uses independent per-seed vector norms.
            for k in range(len(seeds)):
                expected=np.sqrt(np.average(np.linalg.norm(diff[k,ti],axis=1)**2,weights=weights))
                np.testing.assert_allclose(rms[k],expected,rtol=3e-6)
        bound=max(float(a.max()) for a in maps)
        for col,(v,a) in enumerate(zip(variants,maps)):
            im=axes[row,col].imshow(a.reshape(n,n),origin='lower',extent=(0,1,0,1),cmap='magma',vmin=0,vmax=bound,interpolation='nearest')
            axes[row,col].set(title=group.title()+' / '+labels[v],xlabel='x/L',ylabel='y/L',xticks=[0,.5,1],yticks=[0,.5,1])
        fig.colorbar(im,ax=axes[row,:],shrink=.85,pad=.02,label='Direct - derived RMS ('+unit+')')
    save(fig,'constitutive_consistency',['results/paired_final/*/evaluation/centroids_predictions.npz'],
         'At each point: sqrt(mean_seed(sum_components((direct-derived)^2))). Stress uses unweighted xx,yy,xy component norm, not tensor Frobenius norm. Separate test RMS values are exported to figure_diagnostics.json.')

    # 10. Pairwise cost versus accuracy and the actual role of restoration.
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.7),layout='constrained')
    for s in seeds:
        rows=[next(r for r in summary['seed_results'] if r['seed']==s and r['variant']==v) for v in variants]
        axes[0].plot([r['elapsed_minutes'] for r in rows],[r['mean_group'] for r in rows],color='#a6afb9',lw=.8,zorder=1)
        for v,r in zip(variants,rows):
            axes[0].scatter(r['elapsed_minutes'],r['mean_group'],s=26,color=colors[v],zorder=2,label=labels[v] if s==0 else None)
            axes[0].annotate(str(s),(r['elapsed_minutes'],r['mean_group']),xytext=(4,4),textcoords='offset points',fontsize=8)
        for offset,v in [(-.12,'legacy_matched'),(.12,'full')]:
            hist=history(pairs/f'{v}_seed{s}/validation_history.jsonl')
            status=read(pairs/f'{v}_seed{s}/status.json')
            assert hist[-1]['phase']=='lbfgs_M'
            assert hist[-1]['phase_step']==status['lbfgs_M']['actual_steps']
            last=hist[-1]['score_percent'];best=status['selected_final_checkpoint']['validation_score_percent']
            assert last+1e-6>=best and best>0
            x=s+offset
            axes[1].plot([x,x],[best,last],color=colors[v],lw=1)
            axes[1].plot(x,best,'o',color=colors[v],ms=4);axes[1].plot(x,last,'x',color=colors[v],ms=6)
            diagnostics['restoration'].append({'variant':v,'seed':s,'last_raw_validation_percent':last,'selected_validation_percent':best})
    axes[0].set(xlabel='Accumulated elapsed time (min)',ylabel='Test group mean (%)',title='Cost and final test accuracy')
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    axes[1].set(xlabel='Seed',ylabel='Validation group mean (%)',title='Last iterate versus selected model',yscale='log',xticks=seeds)
    axes[1].legend(handles=[Line2D([],[],color='black',marker='o',ls='None',label='Selected'),Line2D([],[],color='black',marker='x',ls='None',label='Last raw')],fontsize=8)
    axes[1].grid(alpha=.2)
    save(fig,'cost_and_restoration',['results/study_summary.json','results/paired_final/*/validation_history.jsonl','results/paired_final/*/status.json'],
         'Left: same-seed pairs, final test score vs accumulated time. Right: last raw validation record vs selected validation score, on a log scale. Time includes evaluation/checkpoints and excludes documented full_seed0 replay/downtime; not a controlled hardware speed benchmark.')
    assert len(provenance)==10
    (out/'extended_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    (root/'results/figure_diagnostics.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('Added diagnostic figures:',len(provenance))
