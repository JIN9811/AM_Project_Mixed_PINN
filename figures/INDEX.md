# 보고서 그림 목록

한국어 보고서의 그림 번호 순서다. 각 그림은 PNG와 벡터 PDF를 제공하며, `python publish_results.py --figures-only` 또는 저장소의 재현 Notebook으로 모두 다시 생성할 수 있다. **기존 완료된 10회 학습**의 모델·배열·이력을 사용했다. 원논문 figure를 가져오거나 모델을 다시 선택하지 않았다.

| 그림 | 내용 | PNG | PDF |
|---:|---|---|---|
| 1 | 최종 시험 그룹 지표 | [PNG](test_group_comparison.png) | [PDF](test_group_comparison.pdf) |
| 2 | FEM, 물리 학습, 검증 선택, 시험 평가의 흐름 | [PNG](study_workflow.png) | [PDF](study_workflow.pdf) |
| 3 | 실제 Q4 격자와 계면 주변 표본점 확대 | [PNG](mesh_sampling_detail.png) | [PDF](mesh_sampling_detail.pdf) |
| 4 | 형상과 검증·시험 분할 및 영역 분류 | [PNG](geometry_and_split.png) | [PDF](geometry_and_split.pdf) |
| 5 | 직접 출력 8개 성분의 5-seed 대응 비교 | [PNG](component_seed_pairs.png) | [PDF](component_seed_pairs.pdf) |
| 6 | 직접·유도 출력 13개와 네 영역의 개선율 | [PNG](regional_improvement.png) | [PDF](regional_improvement.pdf) |
| 7 | 모든 seed의 검증 수렴 이력 | [PNG](validation_convergence.png) | [PDF](validation_convergence.pdf) |
| 8 | seed 0의 Adam 손실 항별 수렴 | [PNG](loss_components.png) | [PDF](loss_components.pdf) |
| 9 | 시간–시험 정확도와 최종 가중치 복원의 효과 | [PNG](cost_and_restoration.png) | [PDF](cost_and_restoration.pdf) |
| 10 | 변위장과 FEM 차이 | [PNG](fields_displacement.png) | [PDF](fields_displacement.pdf) |
| 11 | 수직 응력장과 FEM 차이 | [PNG](fields_normal_stress.png) | [PDF](fields_normal_stress.pdf) |
| 12 | 전단응력·온도장과 FEM 차이 | [PNG](fields_shear_temperature.png) | [PDF](fields_shear_temperature.pdf) |
| 13 | 열유속장과 FEM 차이 | [PNG](fields_heat_flux.png) | [PDF](fields_heat_flux.pdf) |
| 14 | 계면 부근의 부호 있는 예측장−FEM 차이 | [PNG](interface_signed_difference.png) | [PDF](interface_signed_difference.pdf) |
| 15 | 위치별 seed 표본 표준편차 | [PNG](seed_spatial_variability.png) | [PDF](seed_spatial_variability.pdf) |
| 16 | 중앙부 단면: 변위·수직 응력 | [PNG](profiles_mechanical.png) | [PDF](profiles_mechanical.pdf) |
| 17 | 중앙부 단면: 전단응력·온도·열유속 | [PNG](profiles_remaining.png) | [PDF](profiles_remaining.pdf) |
| 18 | 직접 출력과 구성식 유도 출력의 FEM 지표 | [PNG](direct_vs_derived.png) | [PDF](direct_vs_derived.pdf) |
| 19 | 직접 출력과 구성식 유도 출력 사이의 일치도 | [PNG](constitutive_consistency.png) | [PDF](constitutive_consistency.pdf) |
| 20 | FEM과 5-seed 평균 예측장의 시험점 산점도 | [PNG](fem_prediction_scatter.png) | [PDF](fem_prediction_scatter.pdf) |

## 비교 범위와 읽는 방법

- 정량 시험 비교는 모델 선택에 사용하지 않은 **2,000개 요소 중심**이다. 전체 장·단면·계면 확대·변동 지도는 검증 500개를 포함한 전체 2,500개 요소 중심을 사용한다.
- 장·산점도는 5개 seed의 평균 예측장이다. 지표 표와 seed 대응 그림은 seed별 오차를 먼저 계산한다. 두 연산은 서로 다르다.
- 같은 물리량의 방법 간 장·차이·표준편차·일치도 지도는 같은 색상 범위를 쓴다. 계면 차이는 0 중심 대칭 범위이며 평균 예측장−FEM의 부호를 유지한다.
- 영역 개선율은 `100 × (대조군 평균 − 새 모델 평균) / 대조군 평균`이다. 음수인 악화 항목도 그대로 표시한다. 서로 다른 성분의 상대 L² 분모가 다르므로 성분 간 높이를 직접 비교하지 않는다.
- seed 표준편차는 `ddof=1`인 표본 표준편차다. FEM 오차, 신뢰구간 또는 보정된 예측 불확실성을 뜻하지 않는다.
- 출력 간 일치도 지도는 위치마다 `sqrt(mean_seed(sum_components((직접−유도)²)))`를 계산한다. 응력 성분은 `(xx, yy, xy)`의 비가중 norm으로, 텐서 Frobenius norm과 다르다. 시험점 요약값은 seed별 가중 공간 RMS를 먼저 구한 뒤 평균한 값이며 FEM 정확도와 별개의 진단이다.
- 손실 항 그림은 성능과 무관하게 seed 번호 0으로 고정했다. 방법별 정규화와 에너지 정의가 달라 방법 사이의 손실 높이를 정확도 비교로 해석할 수 없다.
- 누적 시간에는 검증·저장이 포함된다. 기록된 복구 재계산 60.92초와 중단 대기는 제외되며 통제된 하드웨어 속도 비교가 아니다. 복원 그림의 마지막 값은 마지막 L-BFGS 역학 update의 실제 검증 기록인지 코드에서 확인한다.

추가 진단은 [figure_diagnostics.json](../results/figure_diagnostics.json), 기존 그림의 범위는 [provenance.json](provenance.json), 추가 10종의 개별 출처·정의는 [extended_provenance.json](extended_provenance.json)에 보존한다. 해석 절차도는 실제 구현의 도식이며 나머지 그림은 실제 배열 또는 학습 이력에서 계산했다.
