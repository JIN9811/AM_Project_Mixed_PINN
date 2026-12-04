"""Create the Korean academic report from verified result files (native Word math).

python build_report.py
PDF export is a separate rendering step; see reports/README.txt.
"""
from pathlib import Path
import json
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports'; OUT.mkdir(exist_ok=True)
S=json.loads((ROOT/'results/study_summary.json').read_text(encoding='utf-8'))
ROWS=json.loads((ROOT/'results/paired_final/comparison/summary.json').read_text(encoding='utf-8'))['rows']
FEM=json.loads((ROOT/'reference/fem_diagnostics.json').read_text(encoding='utf-8'))
AUDIT=json.loads((ROOT/'validation/publication_checks.json').read_text(encoding='utf-8'))
DIAGNOSTICS=json.loads((ROOT/'results/figure_diagnostics.json').read_text(encoding='utf-8'))
FIGURE_NUMBER=0
DOC=Document()
SEC=DOC.sections[0]
SEC.page_width=Cm(21); SEC.page_height=Cm(29.7)
SEC.top_margin=Cm(1.65); SEC.bottom_margin=Cm(1.6)
SEC.left_margin=Cm(1.8); SEC.right_margin=Cm(1.8)
SEC.header_distance=Cm(.7); SEC.footer_distance=Cm(.7)

def font(run,size=10,bold=False):
    run.font.name='Times New Roman'; run.font.size=Pt(size); run.font.bold=bold
    run.font.color.rgb=RGBColor(0,0,0)
    pr=run._element.get_or_add_rPr(); rf=pr.rFonts
    if rf is None: rf=OxmlElement('w:rFonts'); pr.insert(0,rf)
    rf.set(qn('w:eastAsia'),'맑은 고딕')
    return run

for style in ('Normal','Title','Heading 1','Heading 2','Caption'):
    st=DOC.styles[style];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
    st._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'맑은 고딕')
normal=DOC.styles['Normal'];normal.font.size=Pt(10)
normal.paragraph_format.line_spacing=1.15
normal.paragraph_format.space_after=Pt(4)
for style in DOC.styles:
    for border in list(style.element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
for name,size in [('Title',18),('Heading 1',13),('Heading 2',11)]:
    DOC.styles[name].font.size=Pt(size)
    DOC.styles[name].paragraph_format.space_before=Pt(8)
    DOC.styles[name].paragraph_format.space_after=Pt(8)
    DOC.styles[name].paragraph_format.keep_with_next=True
header=SEC.header.paragraphs[0]
font(header.add_run('MIXED PINN   /   열–기계 연성 해석 비교'),8)
footer=SEC.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
font(footer.add_run('2026.12.04     |     '),8)
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
DOC.core_properties.title='혼합 PINN의 열–기계 해석 비교: 최종 5-seed 연구'
DOC.core_properties.subject='공통 조건 대조군, FEM 기준해, 독립 시험점 평가'
DOC.core_properties.author='Mixed PINN project'
DOC.core_properties.last_modified_by='Mixed PINN project'

def p(text='',size=10,bold=False):
    par=DOC.add_paragraph();font(par.add_run(text),size,bold);return par
def h(text,page=False,level=1):
    par=DOC.add_paragraph(text,style=f'Heading {level}')
    if page: par.paragraph_format.page_break_before=True
    for run in par.runs:font(run,13 if level==1 else 11,True)
    return par
def cap(text):
    global FIGURE_NUMBER
    if re.match(r'^그림 \d+\.',text):
        FIGURE_NUMBER+=1
        text=re.sub(r'^그림 \d+\.',f'그림 {FIGURE_NUMBER}.',text)
    par=p(text,8.5);par.paragraph_format.line_spacing=1.1;par.paragraph_format.space_after=Pt(5)
    return par
def pic(name,width=6.55):
    par=DOC.add_paragraph();par.alignment=WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_after=Pt(3);par.paragraph_format.line_spacing=1
    par.add_run().add_picture(str(ROOT/'figures'/f'{name}.png'),width=Inches(width))
    return par
def table(headers,rows,widths=None,size=8.6):
    t=DOC.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    widths=widths or [17.4/len(headers)]*len(headers)
    for col,w in zip(t.columns,widths): col.width=Cm(w)
    for j,label in enumerate(headers): t.rows[0].cells[j].text=str(label)
    for values in rows:
        cells=t.add_row().cells
        for j,value in enumerate(values):cells[j].text=str(value)
    for i,row in enumerate(t.rows):
        trPr=row._tr.get_or_add_trPr();trPr.append(OxmlElement('w:cantSplit'))
        if i==0:trPr.append(OxmlElement('w:tblHeader'))
        for j,cell in enumerate(row.cells):
            cell.width=Cm(widths[j]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcPr=cell._tc.get_or_add_tcPr()
            borders=OxmlElement('w:tcBorders')
            for edge in ('top','bottom','left','right'):
                e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'3');e.set(qn('w:color'),'C8CDD3');borders.append(e)
            tcPr.append(borders)
            margin=OxmlElement('w:tcMar')
            for side,val in [('top','40'),('bottom','40'),('left','75'),('right','75')]:
                e=OxmlElement('w:'+side);e.set(qn('w:w'),val);e.set(qn('w:type'),'dxa');margin.append(e)
            tcPr.append(margin)
            if i==0:
                sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E9EDF1');tcPr.append(sh)
            for par in cell.paragraphs:
                par.paragraph_format.space_after=Pt(0);par.paragraph_format.line_spacing=1.08
                if j:par.alignment=WD_ALIGN_PARAGRAPH.CENTER
                for run in par.runs:font(run,size,i==0)
    spacer=DOC.add_paragraph();spacer.paragraph_format.space_after=Pt(0)
    spacer.paragraph_format.line_spacing=Pt(2);font(spacer.add_run(''),1)
    return t

def mr(text):
    r=OxmlElement('m:r');pr=OxmlElement('w:rPr');rf=OxmlElement('w:rFonts');rf.set(qn('w:ascii'),'Cambria Math');rf.set(qn('w:hAnsi'),'Cambria Math');pr.append(rf);r.append(pr)
    t=OxmlElement('m:t');t.text=text;r.append(t);return r
def wrap(tag,items):
    e=OxmlElement('m:'+tag)
    for x in items:e.append(x)
    return e
def sub(base,index):return wrap('sSub',[wrap('e',[mr(base)]),wrap('sub',[mr(index)])])
def sup(base,power):return wrap('sSup',[wrap('e',[mr(base)]),wrap('sup',[mr(power)])])
def frac(a,b):return wrap('f',[wrap('num',a),wrap('den',b)])
def sqrt(items):
    e=OxmlElement('m:rad');pr=OxmlElement('m:radPr');hide=OxmlElement('m:degHide');hide.set(qn('m:val'),'1');pr.append(hide);e.append(pr);e.append(OxmlElement('m:deg'));e.append(wrap('e',items));return e
def hatf(index):
    acc=OxmlElement('m:acc');pr=OxmlElement('m:accPr');ch=OxmlElement('m:chr');ch.set(qn('m:val'),'̂');pr.append(ch);acc.append(pr);acc.append(wrap('e',[mr('f')]))
    return wrap('sSub',[wrap('e',[acc]),wrap('sub',[mr(index)])])
def reff(index):
    return wrap('sSubSup',[wrap('e',[mr('f')]),wrap('sub',[mr(index)]),wrap('sup',[mr('FEM')])])
def power(items,n):return wrap('sSup',[wrap('e',items),wrap('sup',[mr(str(n))])])
def summation(items):
    el=OxmlElement('m:nary');pr=OxmlElement('m:naryPr')
    for tag,val in [('chr','∑'),('limLoc','subSup'),('supHide','1')]:
        a=OxmlElement('m:'+tag);a.set(qn('m:val'),val);pr.append(a)
    el.append(pr);el.append(wrap('sub',[mr('i')]));el.append(wrap('sup',[]));el.append(wrap('e',items));return el
def norm2(index,diff=True):
    middle=([hatf(index),mr(' − ')] if diff else [])+[reff(index)]
    return power([mr('‖')]+middle+[mr('‖')],2)
def integral(items):
    el=OxmlElement('m:nary');pr=OxmlElement('m:naryPr')
    for tag,val in [('chr','∫'),('limLoc','subSup'),('supHide','1')]:
        a=OxmlElement('m:'+tag);a.set(qn('m:val'),val);pr.append(a)
    el.append(pr);el.append(wrap('sub',[mr('Ω')]));el.append(wrap('sup',[]));el.append(wrap('e',items));return el
def eq(items,number):
    par=DOC.add_paragraph();par.alignment=WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before=Pt(3);par.paragraph_format.space_after=Pt(7)
    par._p.append(wrap('oMathPara',[wrap('oMath',items+[mr('     ('+number+')')])]))

FLABEL={'ux':'uₓ','uy':'uᵧ','sxx':'σₓₓ','syy':'σᵧᵧ','sxy':'σₓᵧ','T':'T','qx':'qₓ','qy':'qᵧ'}
UNIT={'ux':'ℓ₀','uy':'ℓ₀','sxx':'GPa','syy':'GPa','sxy':'GPa','T':'K','qx':'q₀','qy':'q₀'}
def rfield(f,region='all'):
    return next(r for r in ROWS if r['eval_set']=='centroids_test' and r['region']==region and r['field']==f)
def pm(row,variant,metric='relL2_percent',digits=2):
    return f"{row[variant+'_'+metric+'_mean']:.{digits}f} ± {row[variant+'_'+metric+'_std']:.{digits}f}"
def sci(row,variant,metric='RMSE'):
    return f"{row[variant+'_'+metric+'_mean']:.3g} ± {row[variant+'_'+metric+'_std']:.2g}"
def field_table(fields,number):
    cap(f'표 {number}. 독립 시험점 2,000개에서의 성분별 차이. seed 5회의 평균 ± 표본 표준편차.')
    table(['성분','단위','대조군 (%)','새 모델 (%)','대조군 RMSE','새 모델 RMSE'],[
        [FLABEL[f.replace('_derived','')]+(' 유도' if '_derived' in f else ''),UNIT.get(f,UNIT.get(f.replace('_derived',''))),
         pm(rfield(f),'legacy_matched'),pm(rfield(f),'full'),sci(rfield(f),'legacy_matched'),sci(rfield(f),'full')] for f in fields],
        [1.8,1.0,3.2,3.2,4.1,4.1],8.3)

# 1 — Main result first, without a separate decorative cover.
title=DOC.add_paragraph('무차원화와 강한 경계조건을 적용한\n혼합 PINN의 열–기계 해석 비교',style='Title')
for run in title.runs:font(run,18,True)
p('공통 조건 대조군과 FEM 기준해를 이용한 5-seed 최종 실험',11)
p('최종 평가일: 2026년 12월 4일   ·   full 5회 / legacy_matched 5회   ·   그림 보강판',9)
h('요약')
p('단위 정사각형 이종재료의 정상 열전도–평면변형률 문제에서 무차원화, 입출력 스케일링, 강한 Dirichlet 조건 및 에너지 최소화를 결합한 혼합 PINN을 평가하였다. 대조군은 이전 프로젝트의 실제 코드를 같은 형상·물성·표본점·학습 예산에서 재학습한 모델이다. FEniCS/DOLFIN으로 구한 50×50 Q4 FEM 해를 기준으로, 모델 선택에 사용하지 않은 요소 중심 2,000점에서 비교하였다.')
p('5개 seed 평균의 네 물리량 그룹 상대 L² 요약값은 대조군 3.947%에서 새 모델 3.136%로 20.55% 감소하였다. 온도와 변위의 개선이 컸고 열유속과 계면 영역의 개선은 제한적이었다. 직접 출력 qᵧ는 평균적으로 1.01% 악화되었다. 이 결과는 여러 수정의 결합 효과이며, 개별 구성요소의 인과 효과나 미지 형상 일반화의 증거는 아니다.')
cap('표 1. 시험점 그룹 지표. 각 값은 평균 ± 표본 표준편차이며 개선율은 두 평균의 비율로 계산하였다.')
gr=[r for r in S['groups'] if r['region']=='all']
table(['그룹','대조군 (%)','새 모델 (%)','개선율 (%)'],[
    [{'u':'변위 u','sigma':'응력 σ','T':'온도 T','q':'열유속 q','mean_group':'4개 그룹 평균'}[r['group']],
     f"{r['legacy_matched_mean']:.3f} ± {r['legacy_matched_std']:.3f}",f"{r['full_mean']:.3f} ± {r['full_std']:.3f}",f"{r['reduction_percent']:.2f}"] for r in gr], [4.2,4.6,4.6,4.0],9)
pic('test_group_comparison',6.4)
cap('그림 1. 직접 출력의 그룹별 시험 지표와 seed별 대응 비교. 연결선은 동일 seed의 두 방법을 나타낸다. 수치 그림은 본 프로젝트의 계산 배열과 학습 이력에서 새로 작성하였다.')

# 2 — Given versus selected, explicitly scoped to supplied proposal.
h('1. 문제 설정과 계산 조건',True)
p('이 보고서에서 given은 전달된 프로젝트 개요·의사코드의 제시 조건을 뜻한다. given*는 공개 데이터나 이전 구현에서 확인한 값이다. 원논문 전체의 설정을 독립적으로 검증했다는 의미로 사용하지 않는다. 새 실험의 형상은 공개 CP 자료의 절점 물성 평균을 역산한 50×50 이진 픽셀 맵이다.')
cap('표 2. 주요 제시 조건과 본 실험의 선택. 설명은 표 아래 문단에 제시하였다.')
table(['항목','given','본 실험'],[
 ['영역 크기 L','1','1'],['기지 / 개재물 E','0.3 / 1.0','0.3 / 1.0'],['기지 / 개재물 k','0.3 / 1.0','0.3 / 1.0'],['ν / α / T₀','0.3 / 1 / 0','0.3 / 1 / 0'],
 ['CP 절점 / 픽셀 수','2,601 / 2,500*','2,601 / 2,500'],['개재물 픽셀 수','250*','250'],['FEM 격자','50×50 Q4','50×50 Q4'],['온도 / 변위 근사','—','Q1 / [Q1]²'],['물성 근사','요소별 상수','DQ0'],
 ['열 경계: 좌 / 우 / 상하','1 / 0 / 단열','1 / 0 / 단열'],['역학 경계: 좌우 / 상하','uₓ=0 / uᵧ=0','uₓ=0 / uᵧ=0'],['전체 외곽 전단','σₓᵧ=0','σₓᵧ=0'],
 ['독립 신경망 / 은닉층 / 폭','8 / 5 / 40','8 / 5 / 40'],['활성화','tanh','tanh'],['내부 학습점','2×2 Gauss / 요소','10,000'],['외곽 표본점 / 변','—','400'],['seed 수','5','5 (0–4)'],['계산 정밀도','—','float32']],
 [6.2,5.6,5.6],8.6)
p('50×50 격자는 개요의 FEM 설정과 CP 픽셀 재료를 그대로 대응시키기 위해 선택하였다. 각 요소 내부의 2×2 Gauss점을 공통 학습점으로 사용하여 물성을 명확한 요소값으로 부여하고 에너지 구적을 FEM과 일치시켰다. 대조군에도 같은 위치를 적용했으므로 이번 비교로 Gauss점 배치 자체의 효과를 주장할 수 없다.')
p('변당 400점은 네 변의 자연 경계조건을 균일하게 표본화하기 위한 구현 선택이다. GPU float32와 내부점 전체 배치는 학습 비용을 고려한 선택이며, float64 또는 경계 표본 수에 대한 수렴성 검증은 수행하지 않았다. α=1은 수치 benchmark 조건이므로 실제 재료의 물성으로 해석하지 않는다.')
cap('표 3. 실제 사용 소프트웨어와 장치.')
table(['구성','실행 환경'],[['FEM','FEniCS/DOLFIN 2019.2.0.64.dev0 (WSL Ubuntu)'],['PINN','Python 3.11.9 / PyTorch 2.11.0+cu128'],['배열 / 그림','NumPy 2.4.6 / Matplotlib 3.11.2'],['GPU','NVIDIA GeForce RTX 3090']], [4.0,13.4],9)

h('1.1 해석 절차와 공간 표본의 구성',True)
pic('study_workflow',6.6)
cap('그림 0. 실제 구현의 해석·학습·평가 절차도. FEM 값은 검증과 시험에 공급되며, 학습 손실은 물리식으로 구성된다. 검증점으로 종료 시점과 가중치를 선택한 뒤 시험점에서 최종 성능을 평가하였다.')
p('FEM 기준해, 물리식 학습점, 검증점 및 시험점의 역할을 구별하였다. 최종 모델은 optimizer의 마지막 상태가 아니라 검증으로 선택한 상태이다. 이 절차 때문에 저장된 최우수 모델과 마지막 update를 구분하여 비교해야 한다.')
pic('mesh_sampling_detail',6.45)
cap('그림 0. 실제 픽셀 격자와 계면 부근의 표본점 확대. 작은 점은 학습 Gauss점, ×는 검증 중심점, +는 시험 중심점이다. 빨간 사각형은 확대 범위이며 흰 선은 Q4 요소 경계이다.')
p('Gauss점은 각 요소 내부에 있어 요소 물성을 모호하지 않게 부여할 수 있다. 요소 중심은 다른 좌표에서 평가하는 데 사용하지만 동일한 형상과 주변 재료를 공유한다. 따라서 위치 비중복은 새 형상 일반화의 검증과 같지 않다. 두 방법에 같은 Gauss점과 중심점 분할을 적용한 조건도 그림에서 확인할 수 있다.',9.5)

# 3 — Equations: native OMML, not escaped TeX text.
h('2. 혼합 정식화와 무차원화',True)
p('직접 출력은 uₓ, uᵧ, σₓₓ, σᵧᵧ, σₓᵧ, T, qₓ, qᵧ의 여덟 성분이다. 응력과 열유속을 별도 출력함으로써 평형식에는 1계 공간미분만 필요하다. 구성식 유도값 σ(u,T) 및 q(T)는 직접 출력과 구별하여 평가하였다.')
eq([mr('∇·σ = 0,     ∇·q = 0,     q(T) = −k∇T')],'1')
eq([mr('σ(u,T) = 2με + λ tr(ε)I − '),frac([mr('Eα(T − '),sub('T','0'),mr(')')],[mr('1 − 2ν')]),mr('I')],'2')
p('여기서 ε는 3차원 평면변형률 텐서이며 εzz=0, μ=E/[2(1+ν)], λ=Eν/[(1+ν)(1−2ν)]이다. 공학 전단변형률 γxy=∂ux/∂y+∂uy/∂x에 대해 σxy=μγxy를 사용한다. FEM과 두 PINN은 동일한 3차원 열응력 계수를 적용하였다.')
eq([sub('U','T'),mr(' = '),frac([mr('1')],[mr('2')]),integral([mr('k|∇T|² dΩ')]),mr(',     '),sub('U','M'),mr(' = '),frac([mr('1')],[mr('2')]),integral([mr('σ:'),sup('ε','e'),mr(' dΩ')])],'3')
p('새 모델의 역학 에너지는 εᵉ=ε−α(T−T₀)I로 정의하고 zz 성분의 기여를 포함한다. 역학 손실을 미분할 때 T를 고정하여 열전도에 역방향의 비물리적 gradient가 전달되지 않도록 하였다. 이 에너지들은 정해에서 일반적으로 0이 아니므로 전체 손실의 0 수렴을 종료 조건으로 삼지 않았다.')
cap('표 4. 새 모델의 기준값. 길이는 ℓ₀, 열유속은 q₀로 표시한 benchmark 기준단위를 유지한다.')
table(['기준량','given','본 실험'],[['Tref = ΔT','1','1'],['qref = km ΔT/L','0.3','0.3'],['εref = αΔT','1','1'],['σref = Em αΔT/(1−2ν)','0.75','0.75'],['uref = cu αΔT L','≈0.1','0.232142857'],['eM / eT','0.75 / 0.3','0.75 / 0.3']], [7.8,4.8,4.8],9)
eq([sub('c','u'),mr(' = '),frac([mr('1 + ν')],[mr('8(1 − ν)')]),mr(' = 0.232142857')],'4')
p('변위 기준값은 임의의 근삿값 대신 균질 롤러 구속 문제의 최대 변위를 해석적으로 유도하여 정하였다. 변형률·응력·열유속 잔차는 각각의 기준값으로, 평형 잔차는 응력 또는 열유속 기준값을 L로 나눈 값으로 정규화한다. 에너지 항은 eM=σref εref L², eT=km ΔT²로 나눈다. 모든 정규화 항의 외부 계수는 1이다.')
eq([mr('ξ=x/L, η=y/L,     '),sub('u','x'),mr(' = '),sub('u','ref'),mr('ξ(1−ξ)'),sub('N','x'),mr(',     '),sub('u','y'),mr(' = '),sub('u','ref'),mr('η(1−η)'),sub('N','y')],'5')
eq([mr('T = 1 − ξ + ΔT ξ(1−ξ)'),sub('N','T')],'6')
p('식 (5)–(6)은 Dirichlet 조건을 출력 구조로 만족시킨다. 자연 경계조건은 직접 출력과 구성식 유도값 양쪽의 잔차로 부과한다. 여기서 ℓ₀와 q₀의 SI 환산은 검증하지 않았으며, 응력은 GPa 수치, 온도는 K를 유지하였다.',9.5)

# 4 — Comparison fairness and early stopping.
h('3. 대조군과 학습·선택 절차',True)
p('legacy_matched는 AM_Project_Reproduce의 pinn.py, physics.py, jets.py를 보존하고 어댑터로 새 재료 표본을 공급한 대조군이다. 이전 저장 모델과는 형상·정밀도·표본점이 달라 직접 비교하지 않는다. 두 방법의 폭·깊이·seed 번호는 같지만 성분별 초기 가중치까지 동일하지는 않다.')
cap('표 5. 대조군과 새 모델의 차이. 동일 조건은 표 2와 표 6에 제시하였다.')
table(['항목','legacy_matched','full'],[['입력 좌표','2x/L−1','x/L'],['출력 기준값 곱','없음','있음'],['잔차 스케일','원 수치 / 단위 계수','물리적 기준값'],['Dirichlet 조건','soft penalty','hard constraint'],['에너지 항','기존 authors 구현','3D 탄성 / 전도 DEM'],['역학→온도 gradient (Adam)','전달','차단'],['자연 경계 잔차','직접 출력','직접 출력 + 유도값']], [5.6,5.9,5.9],9)
p('잔차의 성분 합·평균과 경계점 연결 손실의 포함 범위에도 구현 차이가 있다. 이번 결과는 두 구현 전체의 비교이며 개별 수정의 기여를 분리하지 못한다. 평가점과 FEM 기준해는 동일하다.')
cap('표 6. 학습 및 조기 종료 설정. 최대량은 실제 수행량과 구별하였다.')
table(['항목','given','본 실험'],[['Adam 최대 update / 학습률','100,000 / 0.001','100,000 / 0.001'],['L-BFGS 최대 update','—','열 5,000 + 역학 5,000'],['L-BFGS 학습률 / history','—','1.0 / 50'],['L-BFGS 선탐색','—','strong Wolfe'],['검증·체크포인트 간격','—','Adam 1,000 / LBF 100'],['검증 / 시험 분할','—','500 / 2,000'],['분할 seed','—','20261203'],['최소 update','—','Adam 10,000 / LBF 500'],['patience / 상대 개선 기준','—','10회 / 0.2%'],['gradient / 변화 허용치','—','10⁻⁷ / 10⁻⁹']], [7.0,4.6,5.8],8.7)
p('Adam 이후 열→역학 순으로 L-BFGS를 적용한다. 한 방향 gradient 분리와 일관성을 유지하도록 블록 최적화를 선택하고 대조군에도 같은 순서를 적용하였다. 단계 전환과 최종 평가에서는 전체 검증 최우수 가중치를 복원한다.')
p('검증 지표가 patience 기준보다 상대 0.2% 이상 감소하면 대기 횟수를 초기화한다. 0.2% 미만의 감소도 최솟값이면 가중치를 보존한다. L-BFGS는 gradient 기준 또는 5회 연속 미소 변화로 최소 update 전에 종료할 수 있다. 이 정책은 과적합 위험을 감시하지만 방지를 보장하지는 않는다.')
cap('FEM 값은 검증 모델 선택에만 사용하고 손실 gradient에는 포함하지 않았다. 시험점은 모델 선택에서 제외하였다.')

# 5 — FEM and metric definitions.
h('4. FEM 검증과 평가 지표',True)
p('FEM은 요소별 상수 물성을 사용해 열전도 문제를 먼저 풀고 그 온도를 열하중으로 전달하는 순차 선형 해석이다. 온도와 변위는 Q1 근사, 선형계는 MUMPS로 계산하였다. 응력과 열유속은 동일 위치에서 Q4 원시 미분으로 회복하였다. 절점 보조 평가는 재료 양쪽 값을 분리하여 평균하였다.')
cap('표 7. FEM 내부 검증. 잔차와 균질 해 비교는 해석 일관성 점검이며 격자 독립성의 증거는 아니다.')
table(['검사','값'],[['이종재료 열 선형계 상대 잔차','4.18×10⁻¹⁶'],['이종재료 역학 선형계 상대 잔차','2.00×10⁻¹⁴'],['좌 / 우 열 반력','0.3346215617 / −0.3346215617'],['열 반력 불평형 절대값','1.81×10⁻¹⁴'],['균질 T / uₓ / uᵧ 최대 차이','1.11×10⁻¹⁵ / 2.50×10⁻¹⁶ / 1.52×10⁻¹⁶'],['CP 절점 평균 역복원 최대 차이','0']], [8.0,9.4],9)
pic('geometry_and_split',6.6)
cap('그림 2. CP 기반 픽셀 형상, 검증·시험 분할 및 영역 분류. 계면 띠는 실제 픽셀 계면에서 거리 2h 이내이며 우선 분류한다. 외곽 경계 띠는 나머지 중 외곽에서 2h 이내, 내부는 나머지이다. h=1/50.')
eq([sub('E','g'),mr(' = 100 '),sqrt([frac([summation([sub('w','i'),norm2('g,i')])],[summation([sub('w','i'),norm2('g,i',False)])])]),mr(',     S = '),frac([sub('E','u'),mr('+'),sub('E','σ'),mr('+'),sub('E','T'),mr('+'),sub('E','q')],[mr('4')])],'7')
eq([mr('RMSE = '),sqrt([frac([summation([sub('w','i'),power([mr('('),hatf('i'),mr(' − '),reff('i'),mr(')')],2)])],[summation([sub('w','i')])])]),mr(',     MAE = '),frac([summation([sub('w','i'),mr('|'),hatf('i'),mr(' − '),reff('i'),mr('|')])],[summation([sub('w','i')])])],'8')
eq([mr('개선율 = 100 × '),frac([mr('대조군 평균 − 새 모델 평균')],[mr('대조군 평균')]),mr('   [%]')],'9')
p('그룹은 u=(uₓ,uᵧ), σ=(σₓₓ,σᵧᵧ,σₓᵧ), T, q=(qₓ,qᵧ)이며, 단일 성분 상대 L²도 식 (7)과 같은 정의로 계산한다. 주 지표와 산점도는 고정 시험점 2,000개, 전체 장·단면 그림은 요소 중심 2,500개를 사용한다. 전체 중심·절점·Gauss점은 보조 자료이며 Gauss 평가는 학습점과 위치가 같다. 영역별 지표는 각 영역의 FEM norm으로 다시 정규화하므로 전체 지표의 단순 가중합이 아니다.',9.5)

# 6 — All direct fields and regions.
h('5. 최종 시험 결과',True)
field_table(['ux','uy','sxx','syy','sxy','T','qx','qy'],'8')
p('새 모델은 온도 상대 L²를 1.881%에서 0.261%로 낮추었고, 변위 그룹은 2.099%에서 1.287%로 낮추었다. 응력 그룹은 11.50%, 열유속 그룹은 3.35% 감소하여 개선 폭이 상대적으로 작았다. 5개 seed 모두에서 그룹 요약값이 감소했으나 seed 3의 열유속 그룹은 악화되었으며, 모든 성분의 일관된 개선으로 해석하지 않는다.')
p('직접 출력 qᵧ의 상대 L² 평균은 25.541%에서 25.800%로 증가했다. 이에 대응하는 RMSE는 0.008223 q₀에서 0.008306 q₀로, 차이는 0.00008335 q₀이다. 전단응력과 횡방향 열유속은 FEM 성분 norm이 작아 상대값이 크게 나타날 수 있으므로 원 단위 차이를 함께 제시하였다. 상대값을 다른 정규화로 바꾸어 성능이 좋아 보이도록 조정하지 않았다.')
cap('표 9. 영역별 4개 그룹 요약값. 평균 ± 표본 표준편차, 주 시험점만 사용.')
table(['영역','대조군 (%)','새 모델 (%)','개선율 (%)'],[
    [dict(all='전체',interface='계면 띠',boundary='외곽 경계 띠',bulk='내부')[r['region']],
     f"{r['legacy_matched_mean']:.3f} ± {r['legacy_matched_std']:.3f}",f"{r['full_mean']:.3f} ± {r['full_std']:.3f}",f"{r['reduction_percent']:.2f}"]
    for r in S['groups'] if r['group']=='mean_group'],[4.2,4.6,4.6,4.0],9)
p('계면 띠의 요약값은 8.978%에서 8.197%로 8.69% 감소하였다. 외곽 경계 띠의 53.19%, 내부의 47.00% 감소보다 개선 폭이 작다. 이는 이번 수정으로 계면 문제가 해소되었다고 판단하기 어렵다는 근거이다. hard BC가 외곽 변위·온도 조건을 정확히 만족시키더라도 계면의 응력·열유속 및 모든 자연 경계조건이 자동으로 정확해지는 것은 아니다.')
p('물성 불연속과 픽셀 모서리에서 FEM 미분장의 급격한 변화, 매끄러운 tanh 출력의 표현 제약, 손실 항 간의 절충은 잔여 차이에 대한 가능한 설명이다. 개별 요인을 분리한 실험과 격자 수렴 검증이 없으므로 어느 하나를 확정 원인으로 단정하지 않는다.')
p('표의 성능값은 각 seed에서 먼저 계산한 지표를 평균한 것이다. 이후 장 그림은 seed별 예측장을 먼저 평균하여 그린다. 평균장의 차이는 seed별 차이 평균보다 작아질 수 있으므로 그림의 색과 표의 숫자를 같은 연산으로 해석하지 않아야 한다.',9.5)

h('5.1 반복 실험과 영역별 개선의 분포',True)
pic('component_seed_pairs',6.6)
cap('그림 0. 직접 출력 8개 성분의 seed별 대응 비교. 각 패널에 5개 seed를 모두 표시했고 연결선은 같은 seed를 나타낸다. 상대 L²는 독립 시험점에서 계산하였다. 각 성분의 수직축 범위는 다르므로 패널 사이의 높이 자체를 비교하지 않는다.')
pic('regional_improvement',6.5)
cap('그림 0. 13개 출력과 네 영역의 상대 L² 평균 감소율 (%). 0을 중심으로 대칭인 색상 범위를 사용한다. 양수는 개선, 음수는 악화이며 수평선 아래는 구성식 유도 출력이다. 영역마다 FEM 분모가 다르다.')
counts=DIAGNOSTICS['component_pairs']
p(f'그룹 평균의 개선과 성분별 반복성을 구별할 필요가 있다. 예를 들어 qᵧ 직접 출력은 5개 대응 seed 중 {counts["qy"]["improved_pairs"]}개에서 상대 L²가 낮아졌다. 영역별 그림은 전체 평균에서 드러나지 않는 계면·외곽 경계의 차이와 악화 항목을 함께 보여준다. 색은 감소율이며 실제 차이의 단위와 크기는 표 8 및 부록 A에서 확인한다.',9.5)

# 7 — Processing figure and actual selected checkpoints.
h('6. 학습 과정과 최우수 모델 복원',True)
pic('validation_convergence',6.4)
cap('그림 3. 모든 seed의 검증 곡선. 위: Adam update, 아래: Adam과 L-BFGS의 누적 시간. 점은 최종 선택된 가중치의 검증 시점이다. 스케일이 다른 training loss 대신 같은 정의의 검증값을 비교하며 악화 구간도 표시하였다.')
cap('표 10. 실제 수행량과 선택 모델. A/T/M은 Adam / 열 L-BFGS / 역학 L-BFGS이며 각 단계 내 update를 뜻한다.')
table(['방법','seed','Adam','LBF T/M','최종 선택','분','시험 S (%)'],[
    [('새 모델' if r['variant']=='full' else '대조군'),r['seed'],f"{r['adam_updates']:,}",f"{r['lbfgs_T_updates']}/{r['lbfgs_M_updates']}",
     f"{dict(adam='A',lbfgs_T='T',lbfgs_M='M')[r['selected_phase']]} {r['selected_step']:,}",f"{r['elapsed_minutes']:.1f}",f"{r['mean_group']:.3f}"] for r in S['seed_results']],
    [2.1,1.0,2.4,2.8,3.6,2.0,3.5],8.0)
p('새 모델 seed 1–4의 역학 L-BFGS에서는 검증값이 크게 증가하여 이전 최우수 가중치를 복원했다. 이는 추가 최적화가 항상 정확도를 높이지 않음을 보여준다. 최종 모델 10개 모두가 최우수 체크포인트와 정확히 같은 가중치임을 검사하였다. 마지막 status의 순간 검증값을 최종 성능으로 사용하지 않았다.',9)
p('누적 시간은 대조군 80.97±18.96분, 새 모델 55.04±11.15분으로 평균 32.03% 감소했다. 검증·저장 시간이 포함되고 GPU 부하가 통제되지 않았으므로 순수 계산 속도 향상으로 단정하지 않는다. full seed 0의 파일 잠금 복구에서 재계산한 1,000 update(60.92초)와 중단 대기는 위 누적 시간에서 제외하였다.',9)

h('6.1 손실 항의 수렴과 체크포인트 선택',True)
pic('loss_components',5.95)
cap('그림 0. seed 0의 Adam 손실 항 이력. 대표 seed는 성능에 따라 고르지 않고 번호 0으로 고정하였다. 두 방법은 잔차 정규화와 에너지 정의가 달라 열 사이의 손실 높이를 정확도 비교로 사용하지 않는다. 새 모델의 Dirichlet 조건은 hard constraint이므로 해당 penalty 곡선이 없다.')
p('평형·연결·경계 잔차와 에너지 항의 변화 속도를 구분해서 볼 수 있다. 에너지 최소값이 0일 필요는 없으며, 특정 손실이 먼저 작아지는 사실만으로 그 항이 불필요하다고 결론낼 수 없다. 전체 seed의 정확도 변화는 공통 검증 지표로 확인해야 한다.',9.5)
pic('cost_and_restoration',6.1)
cap('그림 0. 왼쪽: seed별 누적 시간과 최종 시험 지표. 오른쪽: 마지막 원시 검증값(×)과 복원된 선택 모델(●). 빨강은 대조군, 파랑은 새 모델이며 오른쪽은 로그축이다. 좌우는 각각 시험·검증 지표이므로 구분하여 읽어야 한다.')
p('시간–정확도 그림은 실제 수행량에서의 결과를 제시한다. 별도의 통제된 속도 실험은 아니다. 마지막 원시 검증값보다 선택 모델의 값이 낮은 실행은 조기 종료와 복원이 최종 평가에 실제 영향을 주었음을 보여준다. 이 관찰을 추가 학습의 악화 원인이 반드시 과적합이라는 증거로 해석하지 않는다.',9.5)

# 8–11 — Each field-map page ends with its numerical table.
fieldpages=[('7.1 변위장','fields_displacement',['ux','uy'],'4','11'),
            ('7.2 수직 응력장','fields_normal_stress',['sxx','syy'],'5','12'),
            ('7.3 전단응력 및 온도장','fields_shear_temperature',['sxy','T'],'6','13'),
            ('7.4 열유속장','fields_heat_flux',['qx','qy'],'7','14')]
for title,name,fields,fnum,tnum in fieldpages:
    h(title,True)
    pic(name,6.25)
    cap(f'그림 {fnum}. FEM과 두 방법의 5-seed 평균장 및 절대 차이. 각 물리량의 세 장은 공통 색상 범위를, 두 차이 지도는 공통 차이 범위를 사용한다. 전체 2,500개 중심점이며 아래 표는 독립 시험점이다.')
    field_table(fields,tnum)

h('7.5 계면 확대와 부호가 있는 차이',True)
pic('interface_signed_difference',5.5)
cap('그림 0. 개재물 경계 상자를 2h 확장한 범위의 부호 있는 차이. 각 행은 σₓₓ, σₓᵧ, qₓ, qᵧ이며 왼쪽은 대조군, 오른쪽은 새 모델이다. 값은 5-seed 평균 예측장−FEM이다. 검은 선은 실제 픽셀 계면이며 각 행의 두 방법은 공통 대칭 색상 범위를 사용한다.')
p('절대 차이 지도에서는 양·음의 편차가 구별되지 않는다. 확대 그림은 계면 양쪽에서 편차의 방향이 바뀌는지, 급격한 FEM 변화가 신경망에서 완만하게 나타나는지를 살펴보기 위한 것이다. 확대 창과 범위는 두 방법에 동일하게 적용하였다. 픽셀 모서리의 영향과 신경망 근사 오차를 분리하려면 추가 FEM 격자 연구가 필요하다.',9.5)

h('7.6 초기화에 따른 장의 변동',True)
pic('seed_spatial_variability',5.5)
cap('그림 0. uₓ, T, σₓᵧ, qᵧ의 위치별 seed 표본 표준편차. 왼쪽은 대조군, 오른쪽은 새 모델이며 같은 물리량은 공통 색상 범위이다. 검은 선은 물성 계면이다. 이 값은 FEM 오차나 통계적 신뢰구간이 아니다.')
p('평균 예측장만으로는 초기화에 따른 변동이 어디에 집중되는지 알기 어렵다. 표준편차가 작아도 공통적인 편향이 남을 수 있으므로 이 그림은 반복성의 보조 진단으로 사용한다. 최종 정확도는 FEM과의 차이로 별도 판단하고, 표준편차를 보정된 예측 불확실성으로 해석하지 않는다.',9.5)

# 12–13 — Profiles and interpretation.
h('8.1 중앙부 단면: 변위와 수직 응력',True)
pic('profiles_mechanical',6.3)
cap('그림 8. x/L=0.49에서의 변위·수직 응력. 검은 실선은 FEM, 빨간 점선은 대조군, 파란 점선은 새 모델이다. 음영은 예측장의 seed 표본 표준편차이며 신뢰구간이 아니다. y축은 동일 패널의 세 곡선에 공통이다.')
p('단면 위치는 중심점 중 실제 존재하는 x/L=0.49이다. x/L=0.50으로 보간했다고 표기하지 않았다. 전체 장과 마찬가지로 값의 평행 이동, 진폭 재조정 또는 유리한 구간 선택을 적용하지 않았다. 따라서 개재물 전후의 기울기와 국소 진폭 차이를 직접 확인할 수 있다.')
p('변위는 두 방법 모두 큰 형태를 재현하며 새 모델은 FEM과의 평균 차이를 줄였다. 수직 응력은 개재물 근방에서 급격히 변하고, 매끄러운 신경망 곡선과 Q4의 요소별 미분장 사이에 차이가 남는다. 단면의 유사한 경향만으로 전 영역의 정량 일치를 판단하지 않고 표 8 및 영역별 지표를 함께 사용하였다.')
cap('표 15. 성분별 상대 L² 평균의 감소율. 음수는 악화이다.')
table(['성분','개선율 (%)','성분','개선율 (%)'],[[FLABEL[a],f"{rfield(a)['relL2_percent_reduction_percent']:.2f}",FLABEL[b],f"{rfield(b)['relL2_percent_reduction_percent']:.2f}"] for a,b in [('ux','uy'),('sxx','syy'),('sxy','T'),('qx','qy')]], [4.3,4.4,4.3,4.4],9)
p('직접 출력 σₓᵧ와 qᵧ는 크기가 작은 부차 성분이면서 계면 변화에 민감하다. 두 항목의 상대값이 크다는 사실과 전체 주 물리량의 경향이 유사하다는 관찰은 동시에 성립할 수 있다. 실제 크기를 판단할 때 RMSE와 차이 지도를 함께 확인해야 한다.',9.5)

h('8.2 중앙부 단면: 전단응력·온도·열유속',True)
pic('profiles_remaining',6.3)
cap('그림 9. x/L=0.49에서의 나머지 네 성분. 직접 출력만 표시한다. 온도는 K, 응력은 GPa이며 열유속은 검증되지 않은 SI 환산 대신 benchmark 기준단위 q₀를 사용하였다.')
p('온도는 가장 큰 상대 개선을 보이지만, 온도 오차가 작아진 비율만큼 직접 출력 열유속이 반드시 개선되는 것은 아니다. 열유속은 독립 출력이며 구성식 연결 손실로 온도 기울기에 맞춰진다. 따라서 T와 q의 정확도는 별도로 검증해야 한다.')
p('본 실험의 qₓ 직접 출력은 평균 4.01% 개선되었고 qᵧ는 1.01% 악화되었다. 이 차이는 두 열유속 성분의 크기와 국소 방향 변화가 다름을 반영할 수 있다. 이를 확인하려면 구성식 유도 열유속과 직접 출력의 비교가 필요하며 다음 절에 두 정의를 함께 제시하였다.')
cap('표 16. 열유속 직접 출력의 절대 차이 평균. 단위는 q₀이며 ±값은 seed 표본 표준편차이다.')
table(['성분','대조군 MAE','새 모델 MAE','대조군 최대 |차이|','새 모델 최대 |차이|'],[[FLABEL[f],sci(rfield(f),'legacy_matched','MAE'),sci(rfield(f),'full','MAE'),sci(rfield(f),'legacy_matched','max_abs'),sci(rfield(f),'full','max_abs')] for f in ['qx','qy']], [1.8,3.9,3.9,3.9,3.9],8.5)
p('각 seed의 최대 절대 차이를 먼저 계산한 뒤 평균했다. 따라서 위 최대값 평균은 평균장의 최대값과 같지 않으며, 표준편차가 국소 좌표의 불확실성을 직접 나타내는 것도 아니다.',9.5)

# 14 — Direct versus derived outputs.
h('9. 구성식 유도 출력의 별도 평가',True)
pic('direct_vs_derived',6.6)
cap('그림 10. 직접 출력과 변위·온도 미분으로 계산한 유도값의 상대 L². 두 패널은 같은 y축 범위를 사용한다. 모든 막대는 시험점에서 계산한 5-seed 평균 ± 표본 표준편차이다.')
field_table(['sxx_derived','syy_derived','sxy_derived','qx_derived','qy_derived'],'17')
p('유도 열유속 qₓ(T), qᵧ(T)의 상대 L² 평균은 각각 61.63%, 66.20% 감소했다. 이는 직접 출력 열유속의 개선율과 뚜렷하게 다르다. q(T)는 온도장과 공간미분의 품질을, q 직접 출력은 독립 네트워크와 연결 손실의 결과를 반영하기 때문이다. 두 값을 섞어서 성능이 좋은 쪽만 대표 결과로 선택하지 않았다.')
p('유도 전단응력의 상대 L² 평균은 42.792%에서 25.726%로 39.88% 감소했지만, 직접 출력 전단응력은 48.224%에서 38.885%로 19.37% 감소했다. 이 차이는 구성식 연결의 잔여 불일치가 해소되지 않았음을 보여준다. 직접·유도값의 차이 자체를 줄이는 후속 손실 설계도 검토할 수 있으나 별도 실험으로 검증해야 한다.')
p('여기까지 8개 직접 출력과 5개 유도 출력 총 13개 정의를 모두 평가하였다. 동일 지표를 전체·계면·외곽 경계·내부 및 보조 평가점에서도 계산했으며 전체 결과는 공개 CSV에 보존하였다.',9.5)

h('9.1 출력 간 일치도와 FEM 대응 관계',True)
pic('constitutive_consistency',5.3)
cap('그림 0. 직접 출력과 유도 출력 사이의 위치별 불일치. 위는 (σₓₓ,σᵧᵧ,σₓᵧ), 아래는 (qₓ,qᵧ)이며 왼쪽은 대조군, 오른쪽은 새 모델이다. 각 위치에서 성분 차이의 제곱합을 seed에 대해 평균한 뒤 제곱근을 취했다. 응력은 세 성분의 비가중 norm이며 텐서 Frobenius norm은 아니다.')
pic('fem_prediction_scatter',6.25)
cap('그림 0. 시험점 2,000개에서 FEM과 5-seed 평균 예측장의 대응. 빨강은 대조군, 파랑은 새 모델, 검은 점선은 일치선이다. 각 패널의 x·y 범위와 축 비율은 같으며 회귀선이나 진폭 보정을 적용하지 않았다. 평균장 산점도와 seed별 오차 평균은 다른 연산이다.')
cs=DIAGNOSTICS['consistency']
stress_change=100*(cs['stress']['full']['mean_RMS']/cs['stress']['legacy_matched']['mean_RMS']-1)
flux_change=100*(1-cs['flux']['full']['mean_RMS']/cs['flux']['legacy_matched']['mean_RMS'])
p(f'시험점의 직접–유도 불일치 RMS 평균은 응력에서 {cs["stress"]["legacy_matched"]["mean_RMS"]:.5f}→{cs["stress"]["full"]["mean_RMS"]:.5f} GPa로 {stress_change:.2f}% 증가했고, 열유속에서는 {cs["flux"]["legacy_matched"]["mean_RMS"]:.5f}→{cs["flux"]["full"]["mean_RMS"]:.5f} q₀로 {flux_change:.2f}% 감소했다. 이는 FEM 오차와 별개의 연결 조건 지표이다. 서로 일치하는 두 출력이 함께 편향될 수도 있으므로 FEM 대응 관계와 함께 판단한다.',9.3)

# 15 — Limits and actionable research agenda.
h('10. 결론과 후속 검증',True)
p('공통 조건으로 재학습한 대조군에 비해 새 모델은 평균적인 변위·온도 일치도와 최종 그룹 지표를 개선하였다. 다만 직접 출력 열유속의 개선은 작고, 계면 띠와 일부 부차 성분에 차이가 남았다. 따라서 이번 결과는 결합 모델의 유효한 개선 사례로 평가하되, 원논문 수치의 완전 재현이나 계면 문제의 해결로 확대해서 해석하지 않는다.')
h('10.1 이번 결과가 뒷받침하는 범위',level=2)
p('동일 CP 형상, 동일 FEM, 동일 평가 분할에서 5개의 대응 seed를 비교하였다. 모든 대응 seed의 그룹 요약값이 감소했고, 원시 예측과 지표를 독립 재계산했다. 그러나 seed 5회는 제한된 반복 수이며 통계적 유의성 검정을 수행하지 않았다. 검증점과 시험점은 분리했어도 한 형상의 가까운 공간 표본이므로 미지 형상에 대한 일반화 시험이 아니다.')
p('FEM의 작은 선형계 잔차와 균질 해석해 일치는 구현 일관성을 뒷받침한다. 이종재료의 50×50 격자에 대한 수렴성을 입증하지는 않는다. 곡면을 픽셀로 표현한 오차, 계면 꼭짓점과 Q4 미분 회복의 영향을 별도로 확인해야 한다.')
p('새 모델에서는 무차원화, 입출력 스케일링, hard BC, 에너지 정의와 역학 gradient 분리를 동시에 바꾸었다. 동일 Gauss점을 두 방법에 사용했으므로 표본 위치의 기여도 확인되지 않았다. 단위계 불변성, gradient-norm 가중치, 원논문 paper 설정, 순차 학습 대안, FNO/PINO 및 새 형상 일반화는 수행하지 않았다.')
h('10.2 다음 실험의 우선순위',level=2)
table(['우선순위','검증 내용','판단 기준'],[['1','계면 표현 및 적응 표본 / 영역 분할','같은 시험점의 계면 σ·q, 최대 차이'],['2','무차원화·hard BC·DEM·gradient 분리 ablation','동일 seed·예산의 단독 기여'],['3','고정 물리 형상의 FEM 격자 세분화','변위·온도·계면 적분량의 수렴'],['4','단위계 변경 및 여러 형상 시험','정확한 단위 환산 후 동등성 / 일반화'],['5','L-BFGS 단계와 연결 손실 재설계','검증 악화, 직접–유도 불일치 감소']], [2.0,7.9,7.5],9)
p('우선 계면 오차를 줄이는 실험을 수행하고, 그 다음 변경 요소를 하나씩 분리하는 것이 현재 결과와 가장 직접적으로 연결된다. 기존 신경망 구조를 그대로 사용한 대조군과 개선 모델을 동일한 시험점에서 평가해야 평가 방식 변경과 실제 학습 개선을 구분할 수 있다.')
h('10.3 재현과 자료 출처',level=2)
p('Reproduce_Comparison.ipynb는 공개 가중치 10개를 CPU로 다시 추론하고 시험 지표와 그림을 생성한다. 전체 학습은 선택적으로 GPU에서 실행한다. 원시 중간 체크포인트는 로컬 runs/에 보존하고 공개 저장소에는 최종 모델·평가 배열·구조화된 학습 이력과 요약을 제공한다.')
p('재료 자료는 phyml4e/PINNs의 Elasticity/CP.txt에서 왔으며 원본 SHA-256과 MIT 고지문을 보존하였다. 이전 구현 파일은 AM_Project_Reproduce의 실제 코드를 사용했다. 수치 그림은 본 계산 결과·학습 이력이며 절차도는 실제 구현을 나타낸다. 원논문 figure를 전재하지 않았다. 전달받은 개요 PDF와 잘린 의사코드 원문은 공개 대상에서 제외하였다.',9.5)

# 16 — Absolute diagnostics without hiding weak components.
h('부록 A. 모든 성분의 절대 차이',True)
cap('표 A1. 독립 시험점의 MAE와 최대 절대 차이. 평균 ± 표본 표준편차, 단위는 성분 옆에 표시하였다.')
fields=list(FLABEL)+['sxx_derived','syy_derived','sxy_derived','qx_derived','qy_derived']
table(['성분 / 단위','대조군 MAE','새 모델 MAE','대조군 최대','새 모델 최대'],[[FLABEL[f.replace('_derived','')]+(' 유도' if '_derived' in f else '')+' / '+UNIT[f.replace('_derived','')],sci(rfield(f),'legacy_matched','MAE'),sci(rfield(f),'full','MAE'),sci(rfield(f),'legacy_matched','max_abs'),sci(rfield(f),'full','max_abs')] for f in fields], [3.0,3.6,3.6,3.6,3.6],8.3)
p('최대 차이는 시험점 중 가장 큰 값을 뜻한다. 연속 영역의 수학적 최댓값이나 FEM 수렴 오차의 상계가 아니다. 단일 위치의 오차 집중을 구체적으로 조사할 때는 공개 예측 배열의 좌표와 함께 확인해야 한다.',9.5)
cap('표 A2. 주 시험점의 영역별 표본 수.')
counts={r['region']:r['points'] for r in json.loads((ROOT/'results/paired_final/full_seed0/evaluation/metrics.json').read_text(encoding='utf-8')) if r['eval_set']=='centroids_test'}
table(['영역','점 수'],[[dict(all='전체',interface='계면 띠',boundary='외곽 경계 띠',bulk='내부')[k],v] for k,v in counts.items()], [9,8.4],9)
p('전체 결과 파일은 4개 평가집합 × 4개 영역 × 13개 성분의 208행을 각 모델에 대해 제공한다. 두 방법의 평균·표준편차와 개선율은 results/paired_final/comparison/summary.csv에 들어 있다. MAE, RMSE, 최대 차이 및 상대 L²를 동일하게 보존했으며 주 보고서에 유리한 지표만 선택하여 원자료를 삭제하지 않았다.',9.5)

# 17 — Regional component matrix and audit trail.
h('부록 B. 영역별 성분 평가 및 검산 기록',True)
cap('표 B1. 주 시험점의 영역별 상대 L² 평균 (%). 각 셀은 대조군 / 새 모델 순서이며 seed 5회의 평균이다. 표본 표준편차와 절대 지표는 전체 CSV에 수록하였다.')
table(['성분','계면 (%)','외곽 경계 (%)','내부 (%)'],[[FLABEL[f.replace('_derived','')]+(' 유도' if '_derived' in f else '')]+[f"{rfield(f,region)['legacy_matched_relL2_percent_mean']:.2f} / {rfield(f,region)['full_relL2_percent_mean']:.2f}" for region in ['interface','boundary','bulk']] for f in fields], [4.2,4.4,4.4,4.4],9)
h('B.1 최종 산출물 검산',level=2)
p(f'완료된 10개 실행의 평가 행 {AUDIT["metric_rows_checked"]:,}개를 원시 NPZ 배열에서 독립적으로 다시 계산하였다. 검증 500점과 시험 2,000점의 비중복, 좌표·물성·FEM 기준해의 동일성, 최종 가중치와 최우수 가중치의 일치를 확인하였다. CPU로 13개 성분을 다시 추론해 저장된 GPU float32 예측과 허용 오차 내에서 일치함을 확인하였다.')
p('수학·저장 회귀검사는 CP 역복원, 공간미분, hard BC, 3차원 에너지 미분, 한 방향 gradient, Q4 선형 patch, 분할·patience 및 Windows 파일 잠금 교체를 포함한다. 짧은 실제 학습 검사는 조기 종료·복원·시험점 평가·재시작 절차를 확인하며 본 성능 비교의 seed에 포함하지 않는다.')
cap('표 B2. 결과를 추적하는 파일.')
table(['파일','내용'],[['config.json','실행 조건과 최대량'],['results/study_summary.json','그룹·seed·시간 요약'],['results/paired_final/*/model_final.pt','검증으로 선택한 최종 가중치'],['results/paired_final/*/evaluation/','좌표·FEM·예측·13성분 지표'],['results/paired_final/*/manifest.json','학습 당시 소스·기준해 해시'],['figures/provenance.json','그림 출처와 평균·범위 정의'],['validation/publication_checks.json','독립 검산 기록']], [8.7,8.7],8.6)
p('재료 출처: https://github.com/phyml4e/PINNs/blob/main/Elasticity/CP.txt\n공개 실험 저장소: https://github.com/JIN9811/AM_Project_Mixed_PINN',8.5)

path=OUT/'Mixed_PINN_Final_Report_KO.docx'
DOC.save(path)
print(path.name, 'paragraphs=',len(DOC.paragraphs),'tables=',len(DOC.tables),'figures=',FIGURE_NUMBER)
