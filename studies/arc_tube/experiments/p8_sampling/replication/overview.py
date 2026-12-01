"""Reader-facing comparisons of means over seeds valid for every rule in a panel."""
import base64
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import nbformat
ROOT=Path(__file__).resolve().parent
METRICS=[('L2','속도값  L²'),('H1','공간 기울기  H¹ semi'),('Linf','벡터해의 표본 L∞ 절대오차'),('position_error','점성 압축층 위치 절대오차 (t=1)'),('weak','독립 약형 잔차'),('strong','독립 강형 RMS'),('train','학습시간')]
def comparison(data,seeds,rules,key):
    a=np.array([[data[s,r][key] for r in rules] for s in seeds])
    a=a[np.isfinite(a).all(axis=1)]
    means=a.mean(axis=0)
    return 100*(means/means[0]-1),len(a)
def embed(n,fig,name):
    path=ROOT/(name+'.png')
    fig.savefig(path,dpi=160,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    cell=nbformat.v4.new_code_cell(f"from IPython.display import Image,display\ndisplay(Image(filename='replication/{path.name}'))")
    cell.outputs=[nbformat.v4.new_output('display_data',data={'image/png':base64.b64encode(path.read_bytes()).decode()})]
    n.cells.append(cell)
def overview(n,data,cohorts):
    rules=['global32','global64','global128','focus64']
    labels=['전역\n1,280','전역\n2,560','전역\n5,120','집중\n2,560']
    seeds=list(range(2026,2036))
    groups=[
        ('해 오차와 압축층 위치',[('L2','상대 L² (%)'),('H1','상대 H¹ seminorm (%)'),('Linf','벡터해의 표본 L∞ 절대오차'),('position_error','점성 압축층 위치 절대오차 (t=1)')]),
        ('잔차와 계산 비용',[('weak','독립 약형 잔차 제곱'),('strong','독립 강형 RMS'),('train','학습시간 (초)'),('RMS','벡터해의 절대 RMS 오차')]),
        ('초기·경계 조건과 층 형상',[('boundary','경계 RMS'),('initial','초기 RMS'),('position','점성 압축층 위치 s (t=1)'),('width_error','폭 절대오차'),('weak_train','학습 약형 잔차 제곱')])]
    with plt.rc_context({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':10}):
        for idx,(title,metrics) in enumerate(groups):
            n.cells.append(nbformat.v4.new_markdown_cell('### '+title+' · 시드별 결과\n\n가는 선 하나가 같은 시드의 네 배치 결과다. 주황색 점선은 2034다. 각 배치 옆 검정 마름모와 파란 사각형은 각각 전체 10개와 2034 제외 9개의 평균이며, 세로 막대는 표본 표준편차(±1 SD)다. 아래 숫자 지도에서 개별 점의 값을 확인할 수 있다.'))
            from matplotlib.lines import Line2D
            cols=3 if len(metrics)==5 else 2
            fig,axs=plt.subplots(2,cols,figsize=(6*cols,8.6))
            fig.subplots_adjust(top=.80,hspace=.52,wspace=.26,bottom=.08)
            fig.suptitle(title+'  |  같은 시드의 배치별 변화',fontsize=18,fontweight='bold')
            for ax,(k,name) in zip(axs.flat,metrics):
                values=np.array([[data[seed,rule][k] for rule in rules] for seed in seeds])
                for i,seed in enumerate(seeds):
                    accent=seed==2034
                    ax.plot(range(4),values[i],marker='o',ms=3,lw=1.4 if accent else .85,ls='--' if accent else '-',color='#c95a14' if accent else plt.cm.tab10(i),alpha=1 if accent else .62)
                for j,ss in enumerate(cohorts.values()):
                    v=values[[seeds.index(seed) for seed in ss]]
                    ax.errorbar(np.arange(4)+(.075 if j else -.075),np.nanmean(v,axis=0),yerr=np.nanstd(v,axis=0,ddof=1),fmt=['D','s'][j],ms=5,color=['#152630','#007fba'][j],capsize=4,lw=2)
                ax.set(xticks=range(4),xticklabels=labels,title=name);ax.grid(axis='y',alpha=.18)
            for ax in list(axs.flat)[len(metrics):]:ax.set_visible(False)
            handles=[Line2D([],[],color='#c95a14' if seed==2034 else plt.cm.tab10(i),ls='--' if seed==2034 else '-',marker='o',label=str(seed)) for i,seed in enumerate(seeds)]
            handles.extend(Line2D([],[],color=color,marker=m,ls='',label=label) for color,m,label in [('#152630','D','10개 평균 ± SD'),('#007fba','s','9개 평균 ± SD')])
            fig.legend(handles=handles,ncol=6,loc='upper center',bbox_to_anchor=(.5,.946),frameon=False)
            embed(n,fig,'seed_profiles_'+str(idx+1))
            table,axes=plt.subplots(1,len(metrics),figsize=(3.6*len(metrics),7.6),layout='constrained')
            table.suptitle(title+'  |  시드별 수치와 표본 표준편차',fontsize=16,fontweight='bold')
            for ax,(k,name) in zip(axes,metrics):
                v=np.array([[data[s,r][k] for r in rules] for s in seeds])
                nine=v[[s!=2034 for s in seeds]]
                full=np.vstack([v,np.nanmean(v,0),np.nanstd(v,0,ddof=1),np.nanmean(nine,0),np.nanstd(nine,0,ddof=1)])
                ax.imshow(full,cmap='Blues',alpha=.27,aspect='auto',vmin=np.nanmin(v),vmax=np.nanmax(v))
                for i,row in enumerate(full):
                    for j,x in enumerate(row):
                        ax.text(j,i,format(x,'.3g') if np.isfinite(x) else '—',ha='center',va='center',fontsize=8,color='#963b00' if i==8 else '#182d39')
                ax.axhline(9.5,color='#384654');ax.axhline(11.5,color='#788792',lw=.8)
                ax.set(xticks=range(4),xticklabels=labels,yticks=range(14),yticklabels=[str(s) for s in seeds]+['10개 평균','10개 SD','9개 평균','9개 SD'],title=name)
            embed(n,table,'seed_values_'+str(idx+1))
            n.cells.append(nbformat.v4.new_markdown_cell('각 열은 한 배치다. 아래 네 줄은 평균과 표본 SD이며, —는 유일한 하향 통과를 정할 수 없어 해당 지표를 집계에서 제외한 경우다. 색 농도는 각 지표 안에서만 비교한다.'))
