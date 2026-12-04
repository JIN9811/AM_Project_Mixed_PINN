# Mixed PINN: 열–기계 해석 비교

무차원화·입출력 스케일링·hard Dirichlet BC·3D DEM을 결합한 혼합 PINN(`full`)과 이전 프로젝트 실제 코드를 같은 조건으로 재학습한 대조군(`legacy_matched`)의 **5-seed 최종 실험**이다. 실제 FEniCS/DOLFIN Q4 기준해를 사용한다. FNO/PINO 실험과는 별개다.

[한국어 최종 보고서 PDF](reports/Mixed_PINN_Final_Report_KO.pdf) · [Word](reports/Mixed_PINN_Final_Report_KO.docx) · [재현 Notebook](Reproduce_Comparison.ipynb) · [구현 설명](IMPLEMENTATION_KO.txt)

보고서 그림 보강판은 **23쪽, 그림 20종**이다. [그림 목록과 해석 범위](figures/INDEX.md)에서 개별 PNG와 벡터 PDF를 확인할 수 있다. 해석 흐름·표본점 배치, 손실 항 수렴, seed별 대응, 영역별 개선율, 계면 확대, 장의 반복성, FEM 산점도, 출력 간 일치도, 시간·체크포인트 복원을 추가했다. 기존 학습 결과를 사용했으며 모델과 주 평가 지표는 변경하지 않았다.

## 최종 결과

모델 선택에 쓰지 않은 요소 중심 **2,000점**, seed 0–4의 평균 ± 표본 표준편차. 퍼센트는 FEM에 대한 그룹 상대 L²이며 마지막 행은 네 그룹의 동일 비중 평균이다.

| 그룹 | 대조군 (%) | 새 모델 (%) | 감소율 (%) |
|---|---:|---:|---:|
| 변위 u | 2.099 ± 0.378 | 1.287 ± 0.191 | 38.69 |
| 응력 σ | 5.105 ± 0.261 | 4.517 ± 0.295 | 11.50 |
| 온도 T | 1.881 ± 0.397 | 0.261 ± 0.037 | 86.13 |
| 열유속 q | 6.704 ± 0.245 | 6.479 ± 0.260 | 3.35 |
| **그룹 평균** | **3.947 ± 0.304** | **3.136 ± 0.138** | **20.55** |

직접 출력 `qy`는 평균적으로 **1.01% 악화**했다. 계면 띠의 그룹 평균 감소율도 **8.69%**에 그쳤다. 모든 성분·위치가 개선됐다는 결과가 아니다. 직접 출력 8개와 구성식 유도값 5개를 모두 [전체 CSV](results/paired_final/comparison/summary.csv)에 보존했다.

추가 진단에서 `qy`는 대응 seed 5개 중 1개에서만 개선되었다. 시험점에서 직접 출력과 유도값의 불일치 RMS 평균은 열유속에서 47.62% 감소했지만 응력에서는 15.01% 증가했다. 이는 FEM 정확도와 별도의 구성식 일치도이며, 정의와 계산값은 [그림 목록](figures/INDEX.md) 및 [진단 JSON](results/figure_diagnostics.json)에 있다.

![시험 지표](figures/test_group_comparison.png)

학습 누적 시간은 대조군 80.97 ± 18.96분, 새 모델 55.04 ± 11.15분이었다. 실제 update 수가 다르고 검증·저장을 포함하며 GPU 부하를 통제하지 않았으므로 순수 계산 속도 비교로 해석하지 않는다. `full_seed0`의 파일 잠금 복구에서 재계산한 1,000 update / 60.92초와 중단 대기는 이 수치에 포함되지 않는다.

## 빠른 재현: 학습 없이 결과 확인

Python 3.11에서 다음을 실행한다. CPU만으로 공개 최종 모델의 예측과 그림을 재현할 수 있다.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name mixed-pinn --display-name "Mixed PINN"
```

`Reproduce_Comparison.ipynb`를 이 환경의 Jupyter에서 열고 저장소 루트를 작업 경로로 사용하여 전체 셀을 실행한다. Notebook은 10개 모델을 다시 추론하고, 시험 지표를 독립 검산하며, 20개 그림을 다시 그린다. `RUN_GPU_TRAINING=False`가 기본값이다.

그림만 다시 만들려면:

```bash
python publish_results.py --figures-only
```

![학습 과정](figures/validation_convergence.png)

## FEM 재계산

저장소에는 실제 계산한 FEM 배열이 포함되어 있으므로 결과 재현과 학습에 DOLFIN 설치가 필수는 아니다. 기준해를 다시 풀려면 **별도의 Linux/WSL DOLFIN 2019.2 환경**이 필요하다. `fem_reference.py`는 DOLFINx API가 아닌 legacy DOLFIN을 사용한다. 실행한 버전은 `2019.2.0.64.dev0`이다.

```bash
python experiment.py                  # CP에서 요소 phase를 복원
/usr/bin/python3 fem_reference.py      # DOLFIN이 설치된 Python으로 실행
python experiment.py --evaluate       # 학습·평가 위치의 FEM 값 생성
```

50×50 Q4, Q1 온도·변위, DQ0 물성, 2×2 Gauss에 대응하는 구적 차수 3을 사용한다. 열 해석 후 평면변형률 역학을 푼다. 균질 patch, 선형계 잔차, 열 반력 평형을 확인했다. **이종재료 FEM 격자 독립성을 검증한 것은 아니다.**

## GPU 학습 재현

설치된 PyTorch가 해당 GPU용 CUDA를 지원하는지 확인한 후 실행한다. 실행 환경은 PyTorch 2.11.0+cu128 / RTX 3090이었다. CPU wheel만 설치된 경우 GPU 학습은 명시적인 오류로 종료한다.

```bash
python run_queue.py --device cuda
# 중단 후 같은 설정으로 재개:
python run_queue.py --device cuda --resume
# 모든 10회가 끝난 뒤 검산·결과 선별·그림 생성:
python publish_results.py
```

새 학습은 `runs/paired_100k/`에 기록된다. 완료 후 `publish_results.py`는 `results/`와 `figures/`를 새 실행 결과로 갱신한다. 공개된 원래 결과를 보존하려면 별도 clone에서 재학습한다. 실제 과거 실행의 누적 시간 합은 약 11.3시간이었다. 동일한 seed여도 장치·라이브러리 차이에 따른 부동소수점 결과가 완전히 같다고 보장하지 않는다.

Windows 보조 실행기: `./RUN.ps1 -Action status` 또는 `-Action queue|resume|tests|compare|figures`. `-Python`으로 사용할 Python 실행 파일을 지정할 수 있다. 큐의 `--wait-for path/to/status.json`은 다른 작업 완료를 기다려야 할 때만 선택한다.

## 비교 조건과 해석

[FEM 계면 피크 원인 점검](diagnostics/fem_spikes/README.txt): 이전 절점 평균과 현재 원시 미분값, 표시 축·성분, 형상의 차이를 조사했다. 같은 CP 경계를 고정한 FEM50/150/250 재계산과 독립 미분 검산을 포함한다. 이 별도 진단은 기존 학습 모델·주 평가 지표·보고서를 변경하지 않는다.

- 양쪽 모두 CP 기반 50×50 픽셀 형상, 같은 E/k=0.3/1, ν=0.3, α=1, T0=0, 10,000 Gauss점, 변당 경계 400점, 8개 독립 5×40 tanh MLP를 사용한다.
- 최대량은 Adam 100,000 update + 열/역학 L-BFGS 각각 5,000 update이다. 검증과 저장은 각각 1,000 / 100 update마다 수행한다.
- 검증 500점으로 조기 종료와 최종 모델을 선택한다. 나머지 2,000점은 시험 전용이다. FEM은 손실 gradient에 쓰지 않지만 **모델 선택에는 사용**한다.
- 최종 모델은 검증 최우수 가중치다. L-BFGS가 악화시킨 실행에서는 이전 가중치를 복원했다. 선택 단계와 실제 update 수는 [seed 결과](results/seed_results.csv)에 있다.
- `legacy_matched`는 이전 저장 모델이나 원논문 수치의 직접 재현이 아니다. 이전 실제 코드를 공통 조건에서 다시 학습한 대조군이다.
- 여러 변경의 결합 비교이므로 단일 요소의 인과 효과를 주장하지 않는다. 양쪽 모두 Gauss점이므로 위치 효과의 ablation도 아니다.
- 8개 직접 출력과 5개 유도값, 전체·계면·경계·내부의 상대 L², MAE, RMSE, 최대 차이를 모두 제공한다. 단위는 `ℓ0`, GPa, K, `q0`의 benchmark 기준이며 길이·열유속 SI 환산 검증은 수행하지 않았다.
- 원논문 완전 재현, SI 불변성, 개별 ablation, gradient-norm, 새 형상 일반화 및 FNO/PINO 개선은 수행하지 않았다.

## 파일 구성

| 경로 | 내용 |
|---|---|
| `config.json`, `experiment.py`, `train.py` | 물리·모델·학습 구현 |
| `fem_reference.py`, `reference/` | 실제 FEM과 기준해 |
| `legacy_harandi/`, `legacy_adapter.py` | 이전 코드 보존본과 어댑터 |
| `source/` | 원본 CP와 저자 MIT 라이선스 |
| `results/paired_final/` | 10개 최종 가중치·예측·지표·구조화된 이력 |
| `results/study_summary.json` | 최종 그룹·시간·seed 요약 |
| `figures/` | 해석 절차도와 실제 배열·이력에서 만든 PNG / 벡터 PDF 20종 |
| `reports/` | 한국어 Word / PDF 및 렌더링 안내 |
| `validation/` | 독립 검산 및 재현 확인 기록 |
| `runs/` | 로컬 전용 중간 체크포인트와 원시 실행 로그 |

## 검증과 보고서 재생성

```bash
python -m unittest test_science test_early_stopping test_checkpoint_io -v
python test_workflow.py    # CUDA에서 짧은 실제 조기 종료·복원·재개 검사
python build_notebook.py   # 실행 결과가 없는 Notebook 원본 재생성
python build_report.py     # python-docx 필요; Word 생성
```

검산은 10개 실행, 2,080개 평가 행, 고정 분할의 비중복, 최우수 가중치의 실제 복원, CPU 재추론을 포함한다. 자세한 기록은 [publication_checks.json](validation/publication_checks.json)에 있다. Word 수식은 편집 가능한 OMML이다. PDF 생성·검수는 [reports/README.txt](reports/README.txt)를 따른다.

## 출처와 라이선스

CP 데이터: [phyml4e/PINNs — Elasticity/CP.txt](https://github.com/phyml4e/PINNs/blob/main/Elasticity/CP.txt), [원 저자 MIT 고지](source/AUTHORS_LICENSE). CP의 0.5/1.0 값은 phase 복원에만 사용하고 계산 물성은 0.3/1.0으로 대응시켰다. 기존 코드: [AM_Project_Reproduce](https://github.com/JIN9811/AM_Project_Reproduce).

프로젝트 코드는 [MIT](LICENSE)이다. 수치 그림은 본 계산 결과·학습 이력으로 만들었으며 절차도는 실제 구현을 도식화했다. 원논문 figure를 전재하지 않았다. 개인 경로, 전달받은 원문 문서, 인증정보와 중간 가중치는 공개하지 않는다.
