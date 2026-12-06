"""Paired 3 x 2 comparison of fixed test spaces and per-step L-BFGS caps."""
from collections import defaultdict
from pathlib import Path
import csv
import numpy as np
from evaluate_spaces import D,TAGS,SEEDS,checkpoint,torch,save

SPACES={'small':'8×5','medium':'14×10','large':'24×16'}
CASES=['모두 완만','u 단독 층','v 단독 층','두 성분 모두 층']


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def stats(a):
    return float(np.mean(a)),float(np.std(a,ddof=1))


def build():
    out=D.parent/'open_channel/neural/results'
    references=read(out/'p3_layers.csv')
    ref_first={(i,k):next((float(r['t']) for r in references if int(r['case'])==i
               and r['component']==k and int(r['detected']) and round(8*float(r['t']))==8*float(r['t'])),None)
               for i in range(4) for k in 'uv'}
    scores={}
    events=[]
    for i in range(4):
        ns=read(D/f'case{i}_norms.csv');ls=read(D/f'case{i}_layers.csv')
        for r in ns:
            if r['component']=='U':
                scores[r['tag'],int(r['seed']),i,int(r['step'])]=100*float(r['rel_L2'])
        for tag in TAGS:
            for seed in SEEDS:
                for k in 'uv':
                    first=next((float(r['t']) for r in ls if r['tag']==tag and int(r['seed'])==seed
                                and r['component']==k and int(r['detected'])),None)
                    ref=ref_first[i,k]
                    events.append(dict(tag=tag,seed=seed,case=i,component=k,p3_common=ref,first=first,
                        outcome=('absent' if first is None else 'false_alarm') if ref is None else
                                ('miss' if first is None else 'late' if first>ref else 'early' if first<ref else 'on_time')))
    assert len(scores)==len(TAGS)*5*4*12 and all(np.isfinite(list(scores.values())))
    save('formation.csv',events)
    def vec(tag,i=None,j=12):
        return np.array([np.mean([scores[tag,s,c,j] for c in (range(4) if i is None else [i])]) for s in SEEDS])
    # Verify existing original predictions for the rerun, not just the five-seed average.
    old=read(out/'controls_by_case.csv')
    replay=max(abs(scores['small40',int(r['seed']),int(r['case']),12]-100*float(r['error']))
               for r in old if r['tag']=='test')
    assert replay<.001,replay
    trace=[]
    for tag in TAGS:
        for i in [None,0,1,2,3]:
            for j in range(1,13):
                v=vec(tag,i,j); mu,sd=stats(v)
                trace.append(dict(tag=tag,case='four_case_mean' if i is None else i,t=j/8,
                         mean_pct=mu,sd_pct=sd,**{f'seed_{s}':val for s,val in zip(SEEDS,v)}))
    save('time_summary.csv',trace)
    comparisons=[]
    def comparison(kind,start,end,values,i):
        mu,sd=stats(values)
        comparisons.append(dict(comparison=kind,start=start,end=end,case='four_case_mean' if i is None else i,
                           gain_pp=mu,sd_pp=sd,favorable_seeds=int((values>0).sum()),
                           **{f'seed_{s}':v for s,v in zip(SEEDS,values)}))
    for i in [None,0,1,2,3]:
        for sp in SPACES:
            a,b=sp+'40',sp+'400'
            comparison('increase_cap',a,b,vec(a,i)-vec(b,i),i)
        for a,b in [('small','medium'),('medium','large'),('small','large')]:
            gain={}
            for cap in ['40','400']:
                gain[cap]=vec(a+cap,i)-vec(b+cap,i)
                comparison('expand_space',a+cap,b+cap,gain[cap],i)
            comparison('interaction_gain_at_400_minus_40',a,b,gain['400']-gain['40'],i)
    save('paired.csv',comparisons)
    optim=[]
    for tag in TAGS:
        for s in SEEDS:
            ck=torch.load(checkpoint(tag,s),weights_only=True)
            assert ck['seed']==s and len(ck['states'])==len(ck['iterations'])==12
            cap=int(''.join(c for c in tag if c.isdigit()))
            assert all(0<n<=cap for n in ck['iterations']) and np.isfinite(ck['residual']).all()
            for j,(n,ev,r) in enumerate(zip(ck['iterations'],ck['evaluations'],ck['residual']),1):
                optim.append(dict(tag=tag,seed=s,step=j,iterations=n,evaluations=ev,training_rms=r))
    save('optimizer.csv',optim)
    def pair(a):
        mu,sd=stats(a);return f'{mu:.2f} ± {sd:.2f}'
    def table(head,rows):
        return '\n'.join(['| '+' | '.join(head)+' |','|'+'---|'*len(head),*['| '+' | '.join(row)+' |' for row in rows]])
    rows=[]
    for sp,name in SPACES.items():
        a,b=vec(sp+'40'),vec(sp+'400');rows.append([name,pair(a),pair(b),pair(a-b),f'{sum(a>b)}/5'])
    summary=table(['성분당 시험함수','40회 (%)','400회 (%)','대응 감소 (%p)','개선 시드'],rows)
    bycase=table(['400회 최종장',*SPACES.values()],
           [[c,*[pair(vec(sp+'400',i)) for sp in SPACES]] for i,c in enumerate(CASES)])
    dif=table(['비교 (양수이면 확장에 유리)','40회 이득 (%p)','400회 이득 (%p)','이득의 변화 (%p)'],
           [[SPACES[a]+' → '+SPACES[b],pair(vec(a+'40')-vec(b+'40')),pair(vec(a+'400')-vec(b+'400')),
             pair((vec(a+'400')-vec(b+'400'))-(vec(a+'40')-vec(b+'40')))]
            for a,b in [('small','medium'),('medium','large'),('small','large')]])
    event_rows=[]
    for tag in TAGS:
        rr=[r['outcome'] for r in events if r['tag']==tag]
        event_rows.append([tag,*[str(rr.count(k)) for k in ['on_time','early','late','miss','false_alarm']]])
    plot(vec)
    report=['# L-BFGS 예산에 따른 시험공간 확장 효과',
       '40회에서 400회로 늘리면 세 시험공간 모두 다섯 시드에서 최종 속도장 오차가 줄었다. 400회에서 14×10을 24×16으로 확장하면 네 케이스 평균 상대 L²가 2.75%p 줄었고 다섯 시드 중 네 시드가 개선됐다. 가장 작은 8×5의 네 케이스 평균이 여전히 가장 낮았다.',
       '## 네 미학습 외력의 최종 속도장',summary,
       '1.5 시각의 벡터 상대 L²(%)를 시드별로 네 외력에 동일 가중 평균한 뒤 다섯 시드의 평균 ± 표본 표준편차를 구했다. 대응 감소는 동일 시드끼리 계산했다.',
       '![시험공간 및 반복 상한별 속도장 오차](comparison.png)','## 같은 반복 예산에서 시험공간을 늘린 결과',dif,
       '## 외력별 결과',bycase,'## 층 발생 비교',table(['조건','정시','조기','지연','미검출','오검출'],event_rows),
       '정시는 0.125 간격의 공통 출력 시각에서 P3와 첫 검출 시각이 일치한 경우다. u는 y=0에서 −∂ₓu, v는 x=2에서 −∂ᵧv를 측정했다. 최대 압축 기울기 10 이상과 반치전폭 0.15 이하를 동시에 만족하면 검출했다. 실제 형성 성분·시드 20건과 부재 성분·시드 20건이다.',
       '400회에서 8×5는 실제 형성 20건 중 1건만 검출했다. 14×10은 20건, 24×16은 19건을 검출했으나 정시 검출은 각각 2건이었다. 얇은 영역의 기울기는 전체 영역에서 적분하는 속도 L²와 다른 정보를 준다. 검출 횟수만으로 층의 위치와 폭의 정확성을 판단할 수 없다.',
       '400회에서 14×10 대비 24×16의 평균 개선은 주로 u 단독 층에서 나왔다. 반면 8×5와 24×16을 직접 비교하면 v 단독 층은 확장으로 다섯 시드 모두 개선됐고 u 단독 층은 다섯 시드 중 한 시드만 개선됐다. 매 시간 단계에서 실제 반복이 지정한 상한에 도달했다. 400회 이후의 순위와 수렴 상태는 이 자료에서 결정할 수 없다.',
       '## 재현 조건',
       '전역 CN만 사용했다. 구적은 전 조건 30×22, 학습 외력은 기존 9개, 제외 외력은 기존 4개, 시드는 1009·1013·1019·1021·1031이다. 시드별 동일 VAE 인코더, 속도망 초기화, 12개 시간 단계(Δt=0.125), Adam 첫 단계 80회·이후 35회를 사용했다. 40·400은 각 단계의 L-BFGS 반복 상한이다. P3는 평가에만 사용했다. 이 설계는 동일 반복 상한 비교이며 동일 실행시간 비교는 아니다.',
       f'8×5·400회와 24×16·400회를 새로 학습했다. 8×5·40회도 시간 이력 검증용으로 재실행했다. 기존 해당 조건과 네 케이스·다섯 시드의 최종 오차 최대 차이는 {replay:.8f}%p였다. 나머지 세 조합은 budget_study에 저장된 체크포인트를 불러와 같은 절차로 다시 평가했다.',
       '[시간·시드별 오차](time_summary.csv) · [대응 비교](paired.csv) · [첫 검출 시각](formation.csv) · [실제 반복·잔차](optimizer.csv) · [학습 코드](train_spaces.py) · [평가 코드](evaluate_spaces.py)']
    (D/'README.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    print(summary,bycase,dif,sep='\n')


def plot(vec):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True,sharey=True)
    colors=['#175d84','#bf5b2c','#378264']
    for ax,cap in zip(axes,['40','400']):
        t=np.arange(1,13)/8
        for (sp,name),color in zip(SPACES.items(),colors):
            vals=np.array([vec(sp+cap,j=j) for j in range(1,13)]);mu=vals.mean(1);sd=vals.std(1,ddof=1)
            ax.plot(t,mu,'o-',color=color,label=name,ms=3);ax.fill_between(t,mu-sd,mu+sd,color=color,alpha=.12)
        ax.set(title=f'L-BFGS cap {cap} per step',xlabel='Time',xlim=(.10,1.52));ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('Four-case mean relative velocity L2 error (%)')
    fig.savefig(D/'comparison.png',dpi=155);plt.close(fig)


if __name__=='__main__':
    build()
