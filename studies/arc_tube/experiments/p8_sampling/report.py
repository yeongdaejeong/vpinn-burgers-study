from pathlib import Path
import io,base64,json,statistics,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nb
from nbconvert import HTMLExporter
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parent
RULES=['global32','global64','global128','focus64']
def build():
    n=nb.v4.new_notebook()
    def md(s): n.cells.append(nb.v4.new_markdown_cell(s))
    figure_numbers=[]
    def fig(f):
        buf=io.BytesIO();f.savefig(buf,format='png',dpi=130,bbox_inches='tight');plt.close(f)
        src=base64.b64encode(buf.getvalue()).decode()
        figure_numbers.append(len(figure_numbers)+1)
        name=f'p8_figure_{len(figure_numbers)}.png'
        (ROOT/name).write_bytes(buf.getvalue())
        c=nb.v4.new_code_cell(f'from IPython.display import Image,display\ndisplay(Image(filename={name!r}))')
        c.outputs=[nb.v4.new_output('display_data',data={'image/png':src})];n.cells.append(c)
    md('# 추가 실험 · 적분점을 압축층에 모으면 위치와 기울기가 함께 개선되는가?\n\n시간 의존 벡터 Burgers, 점성 0.02, 왼쪽 1·오른쪽 0, no-slip 벽. 시험 차수 8(45개), 시간 Gauss 8점, tanh 32×3, Adam 3000 및 L-BFGS 최대 1500회를 사용한다. 각 조건은 같은 초기화 시드 2026–2030으로 새로 학습한다.')
    md('## 실험 설계 · 압축층을 찾고 그 주변에 점을 놓는 방법\n\n전역 조건은 원호 진행 좌표에 32·64·128개, 폭 방향에 40개의 Gauss–Legendre 점을 놓는다. 집중 조건에서는 각 학습 시각에 P3 시간 상태를 선형 보간하고 중심선 접선 속도가 0.5를 아래로 지나는 위치를 구한다. 그 위치 ±0.30의 띠에 진행 방향 24점, 앞뒤에 각각 20점을 둔다. 띠 폭은 0.60으로 관 길이의 약 9.5%다. 여기에 전체 점의 37.5%를 놓는다. 각 진행 방향 점에 폭 방향 40점을 결합해 총 2560점 중 960점이 띠 안에 놓인다. 각 구간의 Gauss 가중치에 구간 길이와 원호 면적 Jacobian을 적용한다. 경계 각 변 128점, 초기조건은 초기 점프의 좌우 각각 64×40점이다. 즉 집중은 점의 개수로 구현하고, 각 점이 대표하는 면적은 구간별 가중치로 보정했다. P3 위치를 미리 알아야 하는 설계다. 아래 그림에서 주황점은 집중 띠, 파란점은 그 바깥이며 각 행은 하나의 학습 시각이다.')
    bands=np.array(json.loads((ROOT/'bands.json').read_text()))
    f,ax=plt.subplots(figsize=(9,4))
    for t,lo,hi in bands:
        for a,b,m,col in [(0,lo,20,'#335677'),(lo,hi,24,'#bd5225'),(hi,2*np.pi,20,'#335677')]:
            x=a+(b-a)*(np.polynomial.legendre.leggauss(m)[0]+1)/2
            ax.scatter(x,np.full(m,t),s=8,color=col)
    ax.set(xlabel='Arc distance s',ylabel='Gauss time t',title='Focused rule: each dot represents 40 transverse points');fig(f)
    md('## 잔차와 오차 · 전역 점 수를 늘리면 무엇이 줄었나?\n\n**전역 점 수를 1,280 → 2,560 → 5,120으로 늘리자 독립 약형 잔차 제곱의 평균은 0.375 → 0.275 → 0.045로 줄었다.** 같은 순서로 강형 RMS는 9.05 → 22.95 → 9.09였다. 적분한 잔차의 개선이 점별 PDE 위반의 일관된 감소로 이어지지는 않았다.\n\n공통 약형은 차수 30, 공간 160×56 및 시간 256점의 Gram 쌍대노름 제곱이다. 강형 RMS는 독립 공간 규칙과 일곱 시각에서 계산한다. P3 대비 상대 L2와 공간 H1 seminorm은 0.01–1의 사다리꼴 시간 적분, 절대 최대오차는 일곱 시각의 유한 공간 표본에서 구한다. 위치는 중심선의 유일한 하향 0.5 통과로 정의한다. 아래 최종 시각 위치와 오차에는 유효 시드 수를 함께 기록한다. 시간은 병렬 실행에서 측정한 학습 경과시간이다.')
    md('## 추가 실험 결과 · 같은 2,560점에서 위치와 기울기의 판정이 갈렸다\n\n**집중 배치는 최종 위치 오차 평균을 0.117에서 0.057로 줄였다.** 두 배치의 학습시간은 모두 약 237초였다. 반면 상대 공간 기울기 오차는 251%에서 312%로 커졌다. 아래 표는 이 차이가 5개 시드 사이에서 얼마나 흔들리는지 보여준다.')
    rows=[]
    for p in sorted((ROOT/'evaluation').glob('*.json')):
        v=json.loads(p.read_text());m=json.loads((ROOT/'models'/p.name).read_text());a=v['aggregate'];rr=v['time_metrics'];ts=[r['t'] for r in rr]
        rows.append(dict(rule=v['spec']['rule'],seed=v['spec']['seed'],weak=v['common_weak'],strong=a['strong_RMS'],L2=100*a['rel_L2'],H1=100*a['rel_H1_semi'],Linf=a['Linf'],RMS=np.sqrt(np.trapezoid([r['error_L2_sq'] for r in rr],ts)/(.99*2*np.pi)),position=rr[-1]['front']['front_s'],position_error=rr[-1]['front_error'],width_error=rr[-1]['width_error'],boundary=v['boundary_RMS'],initial=v['initial_RMS'],train=m['train_seconds'],weak_train=m['final']['physics']))
    md(f'독립 평가 완료 **{len(rows)}/20**. 아래 평균 ± 표본 SD는 5개 시드가 모두 평가된 조건에 한해 표시한다.')
    groups={r:[x for x in rows if x['rule']==r] for r in RULES}
    complete={r:g for r,g in groups.items() if len(g)==5}
    if complete:
        keys=list(rows[0])[2:];table=['|지표|'+'|'.join(complete)+'|','|---|'+'---|'*len(complete)]
        def values(g,k):return np.array([x[k] for x in g if np.isfinite(x[k])])
        for k in keys:
            cells=[]
            for g in complete.values():
                a=values(g,k);cells.append((f'{a.mean():.4g} ± {a.std(ddof=1):.3g}' if len(a)>1 else 'SD 산출 불가')+f' ({len(a)}/5)')
            table.append('|'+k+'|'+'|'.join(cells)+'|')
        md('\n'.join(table))
        f,axs=plt.subplots(2,4,figsize=(16,8),layout='constrained')
        for ax,k in zip(axs.flat,['L2','H1','Linf','RMS','weak','strong','position_error','train']):
            for i,(r,g) in enumerate(complete.items()):
                a=values(g,k)
                if len(a):ax.scatter(np.linspace(i-.09,i+.09,len(a)),a,s=17);ax.plot(i,a.mean(),'kD')
            ax.set(title=k,xticks=list(range(len(complete))),xticklabels=list(complete));ax.tick_params(axis='x',rotation=24)
        fig(f);md('점은 시드별 값, 검은 마름모는 평균이다. L2와 H1은 %, train은 초다. 위치·폭 오차는 원호 길이 단위다.')
    if len(rows)==20:
        md('### 압축층 경로 · 최종 위치가 개선된 시드는 5개 중 3개')
        f,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for rule in RULES:
            records=[json.loads(p.read_text())['time_metrics'] for p in sorted((ROOT/'evaluation').glob(rule+'_*.json'))]
            ts=np.array([x['t'] for x in records[0]])
            pos=np.array([[x['front']['front_s'] for x in run] for run in records])
            ref=np.array([x['reference_front']['front_s'] for x in records[0]])
            for ax,series in zip(axes,[pos,np.abs(pos-ref)]):
                mean=[];sd=[]
                for column in series.T:
                    valid=column[np.isfinite(column)]
                    mean.append(np.mean(valid) if len(valid)==5 else np.nan)
                    sd.append(np.std(valid,ddof=1) if len(valid)==5 else np.nan)
                line=ax.plot(ts,mean,'o-',label=rule)[0]
                ax.fill_between(ts,np.subtract(mean,sd),np.add(mean,sd),color=line.get_color(),alpha=.10)
        axes[0].plot(ts,ref,'k--',label='P3')
        for ax,y in zip(axes,['Front position s','Absolute position error']):
            ax.set(xlabel='Time',ylabel=y);ax.legend(fontsize=8);ax.grid(alpha=.2)
        fig(f)
        caption=['|배치 / 유효 시드 수|'+'|'.join(f't={t:g}' for t in ts)+'|','|---|'+'---|'*len(ts)]
        for rule in RULES:
            rr=[json.loads(p.read_text())['time_metrics'] for p in (ROOT/'evaluation').glob(rule+'_*.json')]
            caption.append('|'+rule+'|'+'|'.join(str(sum(np.isfinite(run[j]['front_error']) for run in rr))+'/5' for j in range(len(ts)))+'|')
        md('\n'.join(caption))
        md('중심선에서 하향 0.5 통과가 하나인 위치를 P3와 비교한다. 선은 다섯 시드의 평균, 띠는 표본 SD다. 한 시드라도 통과가 모호한 시각은 끊어서 표시한다. 위치 일치 여부와 층 너비 오차를 함께 읽는다.')
    if len(rows)==20:
        md('### 최종 해석 · 위치 추적에는 집중 배치, 전체 해 정확도에는 전역 5,120점')
        md('**같은 2,560점에서 위치와 기울기는 다르게 반응했다.** 집중 배치에서 최종 위치 오차 평균은 0.117→0.057로 줄었고, 상대 L2도 12.73%→11.14%로 낮아졌다. 위치가 개선된 시드는 3/5, L2가 개선된 시드는 2/5였다. 상대 H1 seminorm은 251%→312%로 커졌으며 공통 약형 잔차의 SD도 컸다. 중심선의 통과 위치가 잘 맞아도 폭 방향 구조와 공간 기울기까지 재현된다고 볼 근거는 부족하다.')
        md('**전역 점 수를 늘리면** 평균 L2, H1, 표본 최대오차 및 독립 약형 지표는 세 단계에서 모두 감소했다. 강형 RMS는 9.05→22.95→9.09로 비단조였다. 전역 5,120점이 네 조건에서 가장 낮은 평균 L2와 H1을 기록했지만 H1 오차가 여전히 200%를 넘는다. 집중 2,560점의 학습시간은 약 237초로 전역 5,120점의 약 56%이며, P3 궤적을 구하기 위한 사전 비용은 이 시간에 포함되지 않는다. 전역 5,120점의 최종 위치 오차는 유일한 통과가 확인된 4개 seed로 집계했다. 나머지 세 조건은 모두 5개가 유효하다. 위치가 목표일 때와 전체 기울기가 목표일 때 유리한 선택이 달라진다.')
        for left,right in zip(['global32','global64','global64'],['global64','global128','focus64']):
            a=sorted(groups[left],key=lambda x:x['seed']);b=sorted(groups[right],key=lambda x:x['seed'])
            parts=[]
            for k in ['L2','H1','strong','weak','position_error','train']:
                d=np.array([y[k]-x[k] for x,y in zip(a,b)]);d=d[np.isfinite(d)]
                if len(d):parts.append(f'{k} {d.mean():+.3g} (감소 {sum(d<0)}/{len(d)})')
            md(f'**{left} → {right}** 같은 시드에서 구한 차이의 평균. '+', '.join(parts)+'.')
        md('첫 두 비교는 전역 진행 방향 해상도의 효과이고 마지막 비교는 동일 점 수에서 위치 재배치 효과다. 압축층 위치 오차와 H1이 서로 다른 방향으로 움직이면 위치와 기울기 재현을 각각 판정한다. 다섯 시드의 산포, P3 참고해 오차 및 시간 표본 사이의 최대오차가 해석의 한계다.')
    md('### 재현\n\n같은 폴더에서 아래 셀을 실행하면 누락된 실행을 학습·평가하고 보고서를 다시 생성한다.')
    n.cells.append(nb.v4.new_code_cell("import subprocess,sys\nfrom pathlib import Path\nscript=Path('run.py').resolve()\nsubprocess.run([sys.executable,str(script)],cwd=script.parent,check=True)"))
    # Keep the actual rule construction available when the notebook is opened offline.
    import ast
    run_source=(ROOT/'run.py').read_text(encoding='utf-8-sig')
    parsed=ast.parse(run_source)
    rule_source='\n\n'.join(ast.get_source_segment(run_source,node) for node in parsed.body if getattr(node,'name',None) in ('prepare','TrainingRule'))
    md('<details><summary>집중 배치와 가중치 구현 코드</summary>\n\n```python\n'+rule_source+'\n```\n</details>')
    extras=n.cells[-3:];del n.cells[-3:];idx=next(i for i,c in enumerate(n.cells) if c.source.startswith('### 최종 해석'));n.cells[idx:idx]=extras
    if len(list((ROOT/'replication'/'evaluation').glob('*.json')))==20:
        from replication.sensitivity import append_results
        # Keep the design and node diagram; replace the original five-seed results.
        n.cells=n.cells[:next(i for i,c in enumerate(n.cells) if c.source.startswith('## 잔차와'))]
        n.cells.insert(2,nb.v4.new_markdown_cell(r"""### 좌표 변환과 Gauss 가중치

원호 길이 좌표는 $0\le s\le L=2\pi$, 폭 좌표는 $-1/2\le\eta\le1/2$다. 반지름 $R=4$, 각도 $\theta=3\pi/4-s/R$로 두면 물리점은 $(R+\eta)(\cos\theta,\sin\theta)$이고 면적 요소는 $(1+\eta/R)\,ds\,d\eta$다.

진행 구간 $[a,b]$의 $n$점 Gauss–Legendre 절점 $\xi_i$는 $P_n(\xi_i)=0$의 근이다. 표준 가중치는 $w_i=2/[(1-\xi_i^2)P_n'(\xi_i)^2]$다. 폭 방향에는 40점 규칙 $(\zeta_j,v_j)$를 쓴다. 길이·폭 절점과 물리 면적 가중치는

$$s_i=a+\frac{b-a}{2}(1+\xi_i),\qquad \eta_j=\frac{\zeta_j}{2},\qquad W_{ij}=w_i v_j\frac{b-a}{4}\left(1+\frac{\eta_j}{R}\right).$$

| 배치 | 진행 구간과 구간별 절점 수 | 폭 방향 | 시각당 공간점 |
|---|---|---:|---:|
| 전역 | $[0,L]$에 32 / 64 / 128개 | 40 | 1,280 / 2,560 / 5,120 |
| 집중 | 아래 세 구간에 20 / 24 / 20개 | 40 | 2,560 |

시간은 $t_k=(1+\tau_k)/2$인 8점 Gauss 규칙이다. 각 $t_k$에서 인접 P3 저장 시각의 속도를 시간 선형 보간한다. 중심선 2,001점에서 접선 속도 $q(s)=\boldsymbol U_h(s,0,t_k)\cdot(\sin\theta,-\cos\theta)$를 평가한다. 유일한 하향 통과 $q_i\ge0.5>q_{i+1}$에서

$$c_k=s_i+(s_{i+1}-s_i)\frac{0.5-q_i}{q_{i+1}-q_i}.$$

집중 규칙은 $[0,c_k-0.30]$, $[c_k-0.30,c_k+0.30]$, $[c_k+0.30,L]$에 위 식을 각각 적용한다. 중심 띠는 관 길이의 9.55%에 해당하며 960점(37.5%)을 받는다. 예컨대 첫 시각 $t\approx0.01986$의 띠는 $[2.8513,3.4513]$이다. 각 시각의 $W_{ij}$ 합은 전체 면적 $2\pi$다. 시드는 신경망 초기화를 바꾸며 네 배치 모두 시험 차수 8, 경계 각 변 128점, 초기 점프 좌우 각 $64\times40$점을 사용한다."""))
        n.cells.append(nb.v4.new_markdown_cell('독립 약형 잔차는 공통 시험 차수 30·공간 160×56·시간 256점에서 계산한 쌍대노름 제곱이다. 강형 RMS와 P3 대비 해 오차는 일곱 시각에서 평가한다. H1은 공간 기울기의 상대 seminorm, 최대오차는 유한 표본의 절대 최대다. 위치 오차는 최종 시각의 유일한 중심선 하향 통과를 사용한다.'))
        append_results(n)
    path=ROOT/'p8_sampling.ipynb';nb.write(n,path)
    body,_=HTMLExporter().from_notebook_node(n)
    if len(rows)==20:
        with (ROOT/'results.csv').open('w',newline='',encoding='utf-8-sig') as out:
            w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        main=ROOT.parents[1]/'reports'/'arc_tube_experiment_report.html'
        soup=BeautifulSoup(main.read_text(encoding='utf-8'),'html.parser')
        prev=soup.find(id='p8-sampling-extra')
        sec=soup.new_tag('section',id='p8-sampling-extra');sub=BeautifulSoup(body,'html.parser')
        display_cells=sub.select('.jp-CodeCell .jp-InputArea')
        cells=soup.new_tag('details',id='p8-display-code')
        label=soup.new_tag('summary')
        label.string='그림을 표시한 노트북 셀'
        cells.append(label)
        for el in display_cells:
            code=el.find('pre')
            if code:cells.append(code.extract())
            el.decompose()
        sec.append(sub.main or sub.body)
        if display_cells:sec.append(cells)
        if prev:prev.replace_with(sec)
        else:(soup.main or soup.body).append(sec)
        nav=soup.select_one('#report-nav')
        if nav and not nav.find(href='#p8-sampling-extra'):
            link=soup.new_tag('a',href='#p8-sampling-extra');link.string='추가 실험 · p=8 압축층 집중 배치';nav.append(link)
        findings={
          3:'같은 t=1에서 VPINN p=18의 격자 최대오차는 시드에 따라 0.336~0.757이었다. 한 시드의 오차 지도만으로 층 재현을 판단하기 어렵다.',
          4:'시간 문제에서 점성을 0.02에서 0.005로 낮추자 평균 상대 기울기 오차가 VPINN 143% → 276%, PINN 28% → 78%로 커졌다.',
          5:'p=18에서 두 반복을 모두 두 배로 늘리자 다섯 시드 모두 기울기 오차가 커졌다. 평균은 143%에서 412%로 올랐다.',
          6:'p=26에서 Adam만 늘리면 5개 중 4개 시드에서 L2 오차가 줄었다. 두 반복을 함께 늘리면 5개 시드 모두 기울기 오차가 커졌다.',
          7:'두 반복을 모두 늘린 조건에서 시험 차수를 18 → 26으로 높이면 평균 상대 L2는 9.16% → 10.37%, 기울기 오차는 412% → 467%였다.',
          15:'시간 문제에서는 세 점성 모두 PINN의 평균 L2 오차가 작았다. 정상 문제의 점성 0.01에서는 VPINN 22.72%, PINN 23.27%로 순서가 바뀌었다.',
          16:'시간 문제·점성 0.02에서 VPINN은 평균 954초에 L2 오차 8.97%, PINN은 1,342초에 5.39%였다. 속도와 정확도에서 유리한 방법이 달랐다.',
          18:'시간 문제에서 차수 12·18·22·26의 평균 L2 오차는 각각 9.32%, 8.97%, 11.4%, 9.96%였다. 시험함수를 늘리는 순서와 정확도 순서는 일치하지 않았다.',
          19:'p=26에서 Adam만 늘리면 평균 기울기 오차가 222% → 182%로 낮아졌지만 L-BFGS만 늘리면 541%로 올랐다.',
          20:'p=18에서 L-BFGS만 늘리자 학습 약형 손실은 54% 줄었고 평균 상대 기울기 오차는 143% → 388%로 커졌다.',
          22:'작은 점성의 정상 P3 해에서 외벽을 따라 큰 기울기가 나타났다. 밝은 띠에는 벽 전단이 포함되므로 중심선 압축 곡선과 함께 읽어야 한다.',
          23:'점성 0.02에서 P3 시간 간격 정밀화에 따른 기울기 차이는 검사 시각 중 최대 7.33%였고, t ≥ 0.05에서는 최대 0.154%였다. 참고해의 민감도는 초기 점프 직후에 집중됐다.',
          24:'기본·반복 확장 120회 모두 L-BFGS 반복 상한에 도달했다. 종료 표시는 설정된 계산 예산을 모두 사용했다는 뜻이다.',
          26:'점성 0.005에서 P3 절점 성분 범위는 약 −0.000001~1이었다. 관측한 극값에서는 큰 발산이 보이지 않았지만 초기 기울기는 시간 간격에 민감했다.',
          27:'시간 문제·점성 0.005에서 VPINN 학습은 평균 935초, PINN은 1,435초였다. 같은 실행에서 PINN의 평균 상대 L2가 11.91% 대비 8.10%로 작았다.',
          30:'독립 시간 Gauss 점을 256 → 512로 늘렸을 때 약형 지표가 달라진 정도는 최대 10.1%였다.',
          32:'397개 시각으로 검사를 보강하자 일곱 시각만 검사했을 때보다 발견한 최대오차가 최대 22.2% 커졌다.',
          33:'p=18에서 L-BFGS만 늘리자 학습 약형 손실 평균은 0.00243 → 0.00113, 독립 약형 지표는 0.0295 → 15.51이었다. 두 지표의 방향이 반대였다.'}
        replication_heading=next((h for h in sec.select('h2') if '전체 10개와' in h.get_text()),None)
        if replication_heading:
            replication_heading['id']='p8-replication'
            if nav and not nav.find(href='#p8-replication'):
                link=soup.new_tag('a',href='#p8-replication');link.string='전체 10개와 2034 제외 9개 비교';nav.append(link)
        for i,message in findings.items():
            h=soup.find(id=f'section-{i}')
            if not h:continue
            existing=h.find_next_sibling(class_='result-highlight')
            if existing:existing.decompose()
            block=soup.new_tag('p',attrs={'class':'result-highlight','style':'border-left:4px solid #087f80;padding:10px 14px;background:#edf7f5;color:#163c47'})
            strong=soup.new_tag('strong');strong.string=message;block.append(strong);h.insert_after(block)
        temp=main.with_suffix('.tmp');temp.write_text(str(soup),encoding='utf-8');temp.replace(main)
if __name__=='__main__':build()
