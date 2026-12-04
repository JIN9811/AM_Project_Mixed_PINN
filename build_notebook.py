"""Build a portable notebook: saved-result reproduction by default, training opt-in."""
from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parent
nb=nbf.v4.new_notebook()
cells=[]
def md(text): cells.append(nbf.v4.new_markdown_cell(text))
def code(text): cells.append(nbf.v4.new_code_cell(text))

md(r'''# Mixed PINN: 재현 및 5-seed 비교

공개된 최종 가중치와 실제 FEM 기준해를 사용하여 **직접 예측 → 지표 검산 → 그림 재생성**을 수행한다.
기본 실행은 CPU 추론이며 다시 학습하지 않는다. 아래 선택 셀에서 GPU 학습을 별도로 시작할 수 있다.

- 두 방법: 기존 실제 코드의 공통 조건 재학습(`legacy_matched`) / 무차원화·hard BC·DEM을 결합한 `full`.
- 고정 CP 픽셀 형상, Q4 50×50, 10,000 Gauss 학습점, 검증 500점 / 시험 2,000점.
- 최종 가중치는 검증 최우수 모델이며 마지막 optimizer update와 다를 수 있다.
- FEM은 손실 gradient에 쓰지 않지만 **검증 모델 선택에 사용**한다. 미지 형상 일반화나 FNO/PINO 시험이 아니다.

먼저 저장소 루트에서 `python -m pip install -r requirements.txt`를 실행하고 해당 Python을 Jupyter kernel로 선택한다.
FEniCS는 저장된 결과 재현에 필요하지 않다. FEM 재계산에는 별도 DOLFIN 2019.2 환경이 필요하다.
''')
code('''from pathlib import Path
import sys, json, subprocess, html
import numpy as np
import torch
from IPython.display import display, HTML, Image

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p/'config.json').is_file() and (p/'experiment.py').is_file()), None)
if ROOT is None:
    raise RuntimeError('Open this notebook with the repository root as the working directory.')
sys.path.insert(0, str(ROOT))
import experiment as ex
from train import predict
from early_stopping import split_indices
from publish_results import independent_groups, make_figures
torch.set_num_threads(2)
PAIRS = ROOT/'results/paired_final'
summary = json.loads((ROOT/'results/study_summary.json').read_text(encoding='utf-8'))
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
print('Published paired seeds:', summary['seeds'])

def table(headers, rows):
    def tr(values, tag):
        return '<tr>'+''.join(f'<{tag} style="padding:5px 10px;border-bottom:1px solid #ddd">{html.escape(str(x))}</{tag}>' for x in values)+'</tr>'
    display(HTML('<table>'+tr(headers,'th')+''.join(tr(r,'td') for r in rows)+'</table>'))
''')
md(r'''## 1. 시험점 분리 및 원시 배열 검산

각 그룹 $g\in\{u,\sigma,T,q\}$의 지표는
$E_g=100\sqrt{\sum_iw_i\|\hat f_{g,i}-f_{g,i}^{FEM}\|^2/\sum_iw_i\|f_{g,i}^{FEM}\|^2}$ 이며,
요약값은 $S=(E_u+E_\sigma+E_T+E_q)/4$이다.
표준편차는 seed 5회의 표본 표준편차이다. 양의 개선율은 감소, 음수는 악화를 뜻한다.
''')
code('''ref = dict(np.load(ROOT/'reference/centroids.npz'))
vi, ti = split_indices(2500, .2, 20261203)
assert len(vi)==500 and len(ti)==2000 and not len(np.intersect1d(vi,ti))
scores={v:[] for v in ('legacy_matched','full')}
for seed in summary['seeds']:
    for variant in scores:
        a=dict(np.load(PAIRS/f'{variant}_seed{seed}/evaluation/centroids_test_predictions.npz'))
        np.testing.assert_array_equal(a['xy'],ref['xy'][ti])
        scores[variant].append(independent_groups(a['prediction'],a['reference'],a['weights']))
rows=[]
for group in ('u','sigma','T','q','mean_group'):
    old=np.array([r[group] for r in scores['legacy_matched']])
    new=np.array([r[group] for r in scores['full']])
    stored=next(r for r in summary['groups'] if r['group']==group and r['region']=='all')
    np.testing.assert_allclose([old.mean(),new.mean()],[stored['legacy_matched_mean'],stored['full_mean']],rtol=1e-12)
    rows.append([group,f'{old.mean():.4f} ± {old.std(ddof=1):.4f}',f'{new.mean():.4f} ± {new.std(ddof=1):.4f}',f'{100*(1-new.mean()/old.mean()):.2f}'])
table(['Group','Legacy (%)','Full (%)','Reduction (%)'],rows)
print('Disjoint partition and stored summary verified.')
''')
md('''## 2. 공개 가중치로 10개 모델의 시험 예측 재계산

직접 출력 8개와 구성식 유도 응력·열유속 5개를 모두 다시 계산한다. CPU/GPU float32 반올림 차이를 허용하며 저장된 예측과 비교한다. GPU 환경에서는 `device="cuda"`로 바꿀 수 있다.
''')
code('''device='cpu'
inference_checks=[]
for seed in summary['seeds']:
    for variant in ('legacy_matched','full'):
        run=PAIRS/f'{variant}_seed{seed}'
        saved=torch.load(run/'model_final.pt',map_location='cpu',weights_only=False)
        if variant=='full':
            model=ex.MixedModel(saved['config'])
        else:
            from legacy_adapter import LegacyModel
            model=LegacyModel(saved['config'])
        model.load_state_dict(saved['model']); model.to(device); model.eval()
        a=dict(np.load(run/'evaluation/centroids_test_predictions.npz'))
        prediction=predict(model,a,saved['config'])
        np.testing.assert_allclose(prediction,a['prediction'],rtol=3e-5,atol=3e-6)
        inference_checks.append([variant,seed,f"{abs(prediction-a['prediction']).max():.3e}"])
table(['Method','Seed','Max |CPU - saved|'],inference_checks)
''')
md('''## 3. 모든 성분과 영역의 결과

단일 성분 상대 L²는 FEM 분모가 작을 때 커질 수 있다. 따라서 원 단위 RMSE도 함께 확인한다.
길이와 열유속은 원 benchmark 기준단위이며 SI 환산을 검증한 결과가 아니다.
추가 MAE, 최대 절대 차이, 영역별 결과는 `results/paired_final/comparison/summary.csv`에 모두 포함되어 있다.
''')
code('''stats=json.loads((PAIRS/'comparison/summary.json').read_text(encoding='utf-8'))['rows']
chosen=[r for r in stats if r['eval_set']=='centroids_test' and r['region']=='all']
table(['Field','Legacy (%)','Full (%)','Legacy RMSE','Full RMSE','Reduction (%)'],[
    [r['field'],f"{r['legacy_matched_relL2_percent_mean']:.3f}",f"{r['full_relL2_percent_mean']:.3f}",
     f"{r['legacy_matched_RMSE_mean']:.5g}",f"{r['full_RMSE_mean']:.5g}",f"{r['relL2_percent_reduction_percent']:.2f}"] for r in chosen])
table(['Region','Legacy group mean (%)','Full group mean (%)','Reduction (%)'],[
    [r['region'],f"{r['legacy_matched_mean']:.3f}",f"{r['full_mean']:.3f}",f"{r['reduction_percent']:.2f}"]
    for r in summary['groups'] if r['group']=='mean_group'])
''')
md('''## 4. 논문용 그림 재생성

아래 20종 중 절차도는 실행 코드를, 나머지 수치 그림은 저장된 배열과 이력을 사용한다. 원논문 이미지를 가져온 것이 아니다.
장 그림은 5개 seed의 **평균 예측장**이며 수치 표는 **seed별 오차의 평균**이다. 두 평균은 서로 다른 연산이다.
FEM/두 방법은 물리량별 공통 색상 범위를, 두 차이 그림은 공통 차이 범위를 사용한다.
단면은 실제 요소 중심 열인 $x/L=0.49$이다. 음영은 예측장의 seed 표본 표준편차이다.
''')
code('''make_figures()
for name in ('study_workflow','mesh_sampling_detail','geometry_and_split','test_group_comparison',
             'component_seed_pairs','regional_improvement','validation_convergence','loss_components','cost_and_restoration',
             'fields_displacement','fields_normal_stress','fields_shear_temperature','fields_heat_flux',
             'interface_signed_difference','seed_spatial_variability','profiles_mechanical','profiles_remaining',
             'direct_vs_derived','constitutive_consistency','fem_prediction_scatter'):
    display(Image(filename=str(ROOT/'figures'/f'{name}.png'),width=850))
''')
md('''추가 진단의 정의: seed 공간 편차는 신뢰구간이 아니며, 직접–유도 불일치는 FEM 오차와 별개다.
손실 항은 seed 0의 Adam 이력이고 방법 간 스케일이 다르다. 계면 확대는 두 방법에 같은 영역·색상 범위를 적용한다.
상세 출처: `figures/extended_provenance.json`, 수치: `results/figure_diagnostics.json`.
''')
md('''## 5. 실제 종료량과 선택 모델

학습 시간은 검증·저장을 포함한 누적 경과시간이다. `full_seed0`에서 파일 잠금 복구로 재계산한 1,000 update(60.92초)와 중단 대기는 이 수치에서 제외된다. 통제된 하드웨어 속도 비교로 해석하지 않는다.
L-BFGS가 성능을 악화시킨 경우 앞 단계 모델이 복원된다. 아래 `selected`가 실제 평가 모델이다.
''')
code('''table(['Method','Seed','Adam','LBF T/M','Selected','Time (min)','Test score (%)'],[
    [r['variant'],r['seed'],r['adam_updates'],f"{r['lbfgs_T_updates']}/{r['lbfgs_M_updates']}",
     f"{r['selected_phase']}:{r['selected_step']}",f"{r['elapsed_minutes']:.2f}",f"{r['mean_group']:.4f}"]
    for r in summary['seed_results']])
''')
md('''## 6. 선택 실행: FEM 재계산 및 GPU 재학습

기본값은 모두 `False`이다. 전체 GPU 재학습은 실행 당시 10회 합계 약 11.3시간의 누적 시간이 들었으며 장치·부하에 따라 달라진다.
FEM 재계산은 **Linux/WSL의 DOLFIN 환경**에서 저장소 루트를 작업 경로로 하여 다음 순서로 실행한다.

```bash
python experiment.py                 # phase map
/usr/bin/python3 fem_reference.py     # actual DOLFIN FEM
python experiment.py --evaluate      # evaluation arrays
```

WSL에서는 저장소 경로가 `/mnt/c/...`로 보인다. 현재 notebook의 Python과 DOLFIN Python은 별개일 수 있다.
저장된 기준해가 함께 제공되므로 FEM 재계산 없이 학습할 수도 있다.
''')
code('''RUN_TESTS=False
RUN_GPU_TRAINING=False
if RUN_TESTS:
    subprocess.run([sys.executable,'-m','unittest','test_science','test_early_stopping','test_checkpoint_io','-v'],cwd=ROOT,check=True)
if RUN_GPU_TRAINING:
    assert torch.cuda.is_available(), 'CUDA is required for this training command.'
    subprocess.run([sys.executable,'-u','run_queue.py','--device','cuda','--resume'] if (ROOT/'runs/paired_100k/queue_status.json').exists()
                   else [sys.executable,'-u','run_queue.py','--device','cuda'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'publish_results.py'],cwd=ROOT,check=True)
else:
    print('Full training is disabled. Published-result reproduction above is independent of runs/.')
''')
md('''## 해석 범위

변위·온도의 평균 개선과 계면 응력·열유속의 잔여 차이를 함께 평가한다. `qy` 직접 출력은 평균적으로 소폭 악화되었다.
동일 seed 5회의 그룹 요약값은 모두 감소했지만 개별 성분·모든 위치의 개선이나 통계적 유의성을 뜻하지 않는다.
무차원화, hard BC, DEM, gradient 분리의 효과를 각각 분리하려면 ablation이 필요하다.
FEM 격자 독립성, 별도 형상 일반화, SI 단위계 불변성 및 FNO/PINO 개선은 수행하지 않았다.

상세 방법·수식·한계: `reports/Mixed_PINN_Final_Report_KO.pdf` 및 `IMPLEMENTATION_KO.txt`.
재료 출처: `source/Elasticity_CP.txt`와 `source/AUTHORS_LICENSE`.
''')
nb['cells']=cells
nb['metadata']['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
nb['metadata']['language_info']={'name':'python','version':'3.11'}
nbf.write(nb,ROOT/'Reproduce_Comparison.ipynb')
print('Notebook built; execute all cells to validate the published results.')
