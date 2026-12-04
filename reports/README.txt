최종 보고서

그림 보강판: 23쪽, 그림 20종, 표 22개, 편집 가능한 수식 9개.
그림 목록과 개별 파일 링크: ../figures/INDEX.md.

Mixed_PINN_Final_Report_KO.docx: 편집 가능한 Word. 수식은 OMML.
Mixed_PINN_Final_Report_KO.pdf: 동일 Word에서 내보낸 최종 열람본.

재생성
1. 저장소 루트에서 python publish_results.py --figures-only
2. python-docx와 lxml이 있는 Python으로 python build_report.py
3. Microsoft Word에서 DOCX를 열어 PDF로 내보낸다.
   Windows 자동화는 export_report.ps1을 사용할 수 있다.

보고서 작성 환경에서는 Codex의 번들 Python/docx를 사용했다.
기본 render_docx.py를 시도했으나 Windows 번들에 LibreOffice 실행기가
없어 실패했다. 설치된 Microsoft Word의 PDF 내보내기를 사용하고,
PDF의 모든 페이지를 PNG로 렌더링하여 한글·수식·표·그림을 확인한다.
최종 검수 기록은 validation/delivery_checks.json에 둔다.

figures/의 벡터 PDF와 PNG는 계산 배열·학습 이력에서 재생성된다.
해석 절차도는 실제 코드의 흐름을 도식화한 것이다.
본문 표는 seed별 지표 평균, 장 그림은 5개 seed 평균 예측장이다.
seed 표준편차는 반복성의 진단이며 신뢰구간이 아니다.
출력 간 일치도는 FEM 오차와 구분한다. 기존 모델과 주 지표는 변경하지 않았다.
