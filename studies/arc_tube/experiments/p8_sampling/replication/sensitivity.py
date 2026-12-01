"""Paired-seed sensitivity of the p=8 experiment. All statistics come from saved evaluations."""
from pathlib import Path
import csv,json,base64,io
import numpy as np
import nbformat as nb
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
RULES=['global32','global64','global128','focus64']
LABELS=['전역 1280','전역 2560','전역 5120','집중 2560']
METRICS={'position_error':'점성 압축층 위치 절대오차 (t=1)','L2':'상대 L2 (%)','H1':'상대 H1 semi (%)','Linf':'벡터해의 표본 L∞ 절대오차','weak':'독립 약형 제곱','strong':'강형 PDE 잔차 RMS','RMS':'벡터해의 절대 RMS 오차','position':'점성 압축층 위치 s (t=1)','width_error':'폭 절대오차','boundary':'경계 RMS','initial':'초기 RMS','train':'학습 초','weak_train':'학습 약형 제곱'}
def collect():
    data={}
    for row in csv.DictReader((HERE.parent/'results.csv').open(encoding='utf-8-sig')):
        data[int(row['seed']),row['rule']]={k:float(row[k]) for k in METRICS}
    for p in (HERE/'evaluation').glob('*.json'):
        v=json.loads(p.read_text());g=v['aggregate'];r=v['time_metrics'];last=r[-1];m=json.loads((HERE/'models'/p.name).read_text())
        data[v['spec']['seed'],v['spec']['rule']]=dict(position_error=last['front_error'],L2=100*g['rel_L2'],H1=100*g['rel_H1_semi'],Linf=g['Linf'],weak=v['common_weak'],strong=g['strong_RMS'],RMS=np.sqrt(np.trapezoid([x['error_L2_sq'] for x in r],[x['t'] for x in r])/(.99*2*np.pi)),position=last['front']['front_s'],width_error=last['width_error'],boundary=v['boundary_RMS'],initial=v['initial_RMS'],train=m['train_seconds'],weak_train=m['final']['physics'])
    assert set(data)=={(s,r) for s in range(2026,2036) for r in RULES}
    return data
def append_results(n):
    data=collect()
    def md(s):n.cells.append(nb.v4.new_markdown_cell(s))
    def vec(seeds,rule,k):return np.array([data[s,rule][k] for s in seeds])
    def diff(seeds,k):return vec(seeds,'focus64',k)-vec(seeds,'global64',k)
    def omit(seeds):
        d=diff(seeds,'position_error');median=np.nanmedian(d)
        return seeds[np.nanargmax(abs(d-median))],median
    def fmt(a):
        z=a[np.isfinite(a)]
        return (f'{z.mean():.4g} ± {z.std(ddof=1):.3g}' if len(z)>1 else '—')+f' ({len(z)}/{len(a)})'
    new=list(range(2031,2036));allseeds=list(range(2026,2036));cohorts={}
    md('## 전체 10개와 시드 2034 제외 9개 비교')
    md(r'''**벡터해의 절대 RMS 오차**에서 해는 두 속도 성분으로 이루어진 $\boldsymbol U=(u,v)$다. VPINN과 P3의 같은 지점·시각에서 두 성분 차이의 제곱합을 구한다.
$$E_{\rm RMS}=\left[\frac{1}{0.99\,|\Omega|}\int_{0.01}^{1}\!\int_\Omega \big((u_\theta-u_h)^2+(v_\theta-v_h)^2\big)\,dx\,dt\right]^{1/2}.$$
공간은 P3 요소 적분, 시간은 일곱 평가 시각의 사다리꼴 적분이다. 값은 속도와 같은 단위다. 반면 **강형 PDE 잔차 RMS**는 예측해를 방정식에 대입해 남는 잔차의 크기를 나타낸다.

**점성 압축층 위치 $s$ ($t=1$)** 는 관 중심선에서 VPINN이 예측한 층의 대표 좌표다. 왼쪽 유입구에서 오른쪽으로 잰 원호 거리 $s$에 대해 접선 속도 $\boldsymbol U_\theta(s,0,1)\cdot\boldsymbol e_s$가 0.5를 하향 통과하는 위치를 선형 보간한다. 통과가 유일할 때만 기록한다. **점성 압축층 위치 절대오차**는 같은 기준으로 구한 P3 위치와의 거리 $|s_\theta-s_h|$다. 위치 자체는 어느 쪽에 층이 있는지를, 위치 오차는 얼마나 맞췄는지를 보여준다.''')
    md(r'''### 벡터해의 표본 $L^\infty$ 절대오차

각 평가 시각에서 VPINN 속도와 P3 속도의 **벡터 차이의 길이**를 계산한 뒤 가장 큰 값을 찾았다. 시각은 $T_Q=\{0.01,0.02,0.05,0.1,0.2,0.5,1\}$, 공간 표본 $Q$는 P3 요소 적분점과 원호 좌표 $161\times49$ 격자의 합집합이다.
$$E_{\infty,Q}=\max_{t\in T_Q}\max_{x\in Q}\sqrt{(u_\theta-u_h)^2+(v_\theta-v_h)^2}.$$
한 시드의 값은 **관측한 최악 지점의 속도 오차**다. 각 시드에서 먼저 최대를 구한 뒤 시드 평균과 표본 SD를 냈다. 연속 시공간의 supremum은 더 클 수 있다.''')
    md('### 학습 약형 손실과 공통 검증 약형 잔차의 차이\n\n추가 실험에서 두 지표는 같은 식 $J=\\sum_k\\omega_k\\sum_{c=1}^2 r_c(t_k)^T G^{-1}r_c(t_k)$을 사용한다. $r_c$는 속도 성분별 시험함수 잔차 벡터이고 $G$는 해당 시험공간의 $H^1$ Gram 행렬이다.\n\n| | 학습 약형 PDE 손실 | 공통 검증 약형 잔차 제곱 |\n|---|---|---|\n| 시험 차수와 차원 | $p=8$, 45개 | $p=30$, 496개 |\n| 공간·시간 적분 | 각 실험 배치, 시간 8점 | 모든 모델에 같은 공간 $160\\times56$, 시간 256점 |\n| 사용 시점 | 가중치 갱신 | 학습 후 가중치를 고정하고 평가 |\n\n전체 학습 손실은 $J_{\\rm train}+100L_{\\rm boundary}+100L_{\\rm initial}$이다. 보고서의 ‘학습 약형 잔차 제곱’은 첫 항이다. ‘독립’은 공통 검증 규칙으로 다시 측정했다는 의미다.')
    removed,median=omit(allseeds)
    assert removed==2034
    cohorts={'전체 10개':allseeds,'2034 제외 9개':[s for s in allseeds if s!=removed]}
    md('**점 수를 늘리면 두 집합 모두에서 평균 해 오차가 줄었다.** 전역 1,280 → 2,560 → 5,120점의 상대 L2는 전체에서 18.16 → 13.25 → 10.31%, 제외 후 17.75 → 12.21 → 10.42%였다. 상대 H1 seminorm과 표본 최대오차도 두 집합 모두 같은 순서로 감소했다. 강형·약형 잔차는 점 수에 따라 단조 감소하지 않았다.')
    md('| 배치 | 전체 10개 · 평균 ± SD | 2034 제외 9개 · 평균 ± SD |\n|---|---:|---:|\n'+'\n'.join('| '+label+' | '+' | '.join(fmt(vec(ss,rule,'Linf')) for ss in cohorts.values())+' |' for label,rule in zip(LABELS,RULES)))
    md('**전역 5,120점에서 관측한 최대 속도 오차 평균이 두 집합 모두 가장 작았다.** 같은 2,560점에서 집중 배치의 평균은 조금 낮아졌지만 시드 간 산포는 커졌다. 아래 시드별 그림의 최대오차 패널에서 확인할 수 있다.')
    md('제외 기준은 각 시드의 점성 압축층 위치 절대오차 (t=1) 차이(집중−전역 2,560점)가 유효 쌍 중앙값에서 떨어진 거리다. 2034의 차이는 −0.3918, 중앙값은 −0.0746, 거리는 0.3172였다. 동일한 시드를 모든 배치에서 제외했다. 두 집합은 9개 시드를 공유한다. 표의 ±는 표본 표준편차이고 괄호는 유효 수다.')
    from replication.overview import overview
    overview(n,data,cohorts)
    md('### 같은 2,560점에서 집중 배치의 효과\n\n시드별 집중−전역 차이의 평균 ± 표본 SD다. 음수는 집중 배치에서 감소를 뜻한다. 괄호는 유효 시드 수다. 상대 오차 차이 단위는 %p다.')
    lines=['|지표|'+'|'.join(cohorts)+'|','|---|'+'---|'*len(cohorts)]
    for k in ['position_error','L2','H1','Linf','weak','strong','train']:
        lines.append('|'+METRICS[k]+'|'+'|'.join(fmt(diff(ss,k)) for ss in cohorts.values())+'|')
    md('\n'.join(lines))
    md('### 네 배치의 집계값 · 평균과 표본 SD')
    out=[]
    for name,ss in cohorts.items():
        lines=['|지표|'+'|'.join(LABELS)+'|','|---|'+'---|'*4]
        for k,label in METRICS.items():
            lines.append('|'+label+'|'+'|'.join(fmt(vec(ss,r,k)) for r in RULES)+'|')
            for r in RULES:out.append([name,r,k,fmt(vec(ss,r,k))])
        md('<details><summary>'+name+' · '+str(len(ss))+'개 시드</summary>\n\n'+'\n'.join(lines)+'\n\n</details>')
    with (HERE/'sensitivity_summary.csv').open('w',encoding='utf-8-sig',newline='') as fh:
        w=csv.writer(fh);w.writerow(['cohort','rule','metric','mean ± sample SD (valid/total)']);w.writerows(out)
    with (HERE/'replication_results.csv').open('w',encoding='utf-8-sig',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=['seed','rule',*METRICS]);w.writeheader()
        for (seed,rule),row in sorted(data.items()):
            if seed in new:w.writerow(dict(seed=seed,rule=rule,**row))
    md('### 결과 해석')
    leave=[np.nanmean(diff([t for t in allseeds if t!=seed],'position_error')) for seed in allseeds]
    md(f'누적 10개에서 어느 시드든 하나씩 제외한 열 가지 경우도 확인했다. 평균 위치 차이 범위는 {min(leave):+.4f} ~ {max(leave):+.4f}였다. '+('모든 제외 선택에서 집중 배치의 평균 위치 오차가 작았다.' if max(leave)<0 else '어느 시드를 제외하느냐에 따라 집중 배치의 위치 개선 여부를 점검해야 한다.'))
    for key in ['position_error','H1','L2']:
        av=[np.nanmean(diff(ss,key)) for ss in cohorts.values()]
        md(f'**{METRICS[key]}**의 집중−전역 평균 차이는 전체 10개에서 {av[0]:+.4g}, 2034 제외 후 {av[1]:+.4g}였다.')
    md('집중 배치의 위치 개선폭은 시드 제외 후 절반가량으로 줄었다. 위치를 판정할 수 있는 짝은 각각 9쌍과 8쌍이다. 같은 2,560점에서 L2 개선 방향도 유지됐지만, 기울기 오차의 평균 차이는 +1.23 → +14.43%p로 커졌다. 두 집합 모두에서 집중 배치는 평균 강형 RMS를 줄이고 독립 약형 잔차 제곱을 키웠다. 약형 지표의 큰 SD도 함께 읽어야 한다.')
    md('전역 5,120점은 두 집합에서 평균 L2·H1·최대오차가 가장 작았다. 집중 2,560점은 약 235초로 전역 5,120점(약 421초)에 가까운 평균 L2를 얻었으나 기울기 오차는 더 컸다. P3로 층 위치를 미리 구하는 비용은 이 학습시간에서 제외했다.')
    md('제외된 시드도 정상적으로 완료된 실행이다. 제외 후 SD는 선택에 영향을 받는다. 위치 오차를 기준으로 선택했으므로 잔차나 기울기에서 편차가 가장 큰 시드는 다를 수 있다.')
