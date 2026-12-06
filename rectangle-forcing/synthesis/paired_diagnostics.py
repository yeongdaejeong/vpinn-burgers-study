"""Paired diagnostics on the original scoring cuts, quadrature grid and seed order."""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MODEL_NAMES = ('Presence', 'Combined + Peak')
MODEL_COLORS = ('#176b91', '#cf640d')
CASE_NAMES = ('Smooth', 'u only', 'v only', 'Both')
T = np.arange(1,13)/8

def collect():
    from paper import N, L, read, vals
    sys.path.insert(0,str(L))
    from evaluate_adjusted import model, nn, torch, ten, sensors, CASES, SEEDS, X, Y, refpath, evaluate, predict
    tags=('presence_all400','compression_all400')
    refrows={(int(r['case']),r['component'],float(r['t'])):r for r in read(N/'p3_layers.csv')}
    checks={(int(r['case']),r['component'],int(r['seed']),float(r['t'])):r for r in read(L/'presence_study/error_decomposition_seeds.csv')}
    net,enc=model(),nn.Linear(130,4)
    norm=np.empty((2,4,12,3,5,4))
    shape=np.empty((2,4,2,12,4,5))
    truth=np.empty((4,2,12,4))
    onsets=np.full((4,2),np.nan)
    maps=np.zeros((2,4,4,*X.shape))
    profiles=np.empty((2,4,2,901,5))
    exact=np.empty((4,2,901))
    cutspec=[(1,0.),(1,.45),(3,0.),(0,0.)]
    cutsx=np.array([np.linspace(.45,3.55,901) if i==0 else np.linspace(1.8,2.8,901) for i,y in cutspec])
    for i in range(4):
        cols=[a for a,(k,y) in enumerate(cutspec) if k==i]
        endpoints=[]
        with np.load(refpath(i)) as ref:
            mesh=(ref['x'],ref['y'])
            states=ref['U'][2::2]
            assert len(states)==12
            p3=np.stack([evaluate(*mesh,X,Y,axis)(states[-1]) for axis in ('value','x','y')])
            for a in cols:
                y=np.full_like(cutsx[a],cutspec[a][1])
                exact[a]=[evaluate(*mesh,cutsx[a],y,ax)(states[-1])[0]*sign for ax,sign in [('value',1),('x',-1)]]
            for j,t in enumerate(T):
                xc=float(refrows[i,'u',t]['pos'])
                xx=np.array([xc-.15,xc+.15,2.,2.]); yy=np.array([0.,0.,-.15,.15])
                pairs=evaluate(*mesh,xx,yy)(states[j])
                endpoints.append((xx,yy))
                for k,c in enumerate('uv'):
                    rr=refrows[i,c,t]
                    truth[i,k,j]=[float(rr[q]) for q in ('pos','width','peak')]+[pairs[k,2*k]-pairs[k,2*k+1]]
                    if int(float(rr['detected'])) and np.isnan(onsets[i,k]):onsets[i,k]=t
        for m,tag in enumerate(tags):
            layer={(int(r['seed']),int(r['step']),r['component']):r for r in read(L/f'{tag}_case{i}_layers.csv')}
            for j,t in enumerate(T):
                for k,c in enumerate('uvU'):
                    norm[m,i,j,k]=100*vals(tag,i,t,c)[:,0,:]
            for s,seed in enumerate(SEEDS):
                ck=torch.load(L/f'{tag}_{seed}.pt',weights_only=True)
                enc.load_state_dict(ck['encoder'])
                with torch.no_grad():z=(enc(ten(sensors(CASES[i:i+1])))[0,:2]-ck['mean'])/ck['std']
                for j,state in enumerate(ck['states']):
                    net.load_state_dict(state)
                    uv=predict(net,*endpoints[j],z)[0]
                    for k,c in enumerate('uv'):
                        row=layer[seed,j+1,c]
                        shape[m,i,k,j,:,s]=[float(row[q]) for q in ('position','width','compression')]+[uv[k,2*k]-uv[k,2*k+1]]
                        if m==0:
                            rr=checks[i,c,seed,T[j]]
                            np.testing.assert_allclose(shape[m,i,k,j,:,s],[float(rr[q]) for q in ('position','width','compression','jump')],equal_nan=True,atol=1e-5)
                pred=predict(net,X.ravel(),Y.ravel(),z).reshape(p3.shape)
                e=(pred-p3)**2
                maps[m,i]+=np.concatenate((e[0],e[1:].sum(0)))/len(SEEDS)
                for k,c in enumerate('uv'):
                    actual=np.sqrt(8*e[0,k].mean())
                    np.testing.assert_allclose(actual,vals(tag,i,1.5,c)[s,1,0],rtol=1e-4)
                for a in cols:
                    f=predict(net,cutsx[a],np.full_like(cutsx[a],cutspec[a][1]),z)
                    profiles[m,a,:,:,s]=np.stack((f[0,0],-f[1,0]))
    return dict(norm=norm,shape=shape,truth=truth,onsets=onsets,maps=np.sqrt(maps).astype('float32'),profiles=profiles,exact=exact,cutsx=cutsx)

def ribbon(ax,x,values,method):
    count=np.isfinite(values).sum(axis=-1)
    mean=np.divide(np.nansum(values,axis=-1),count,out=np.full(count.shape,np.nan),where=count>0)
    var=np.divide(np.nansum((values-mean[...,None])**2,axis=-1),count-1,out=np.full(count.shape,np.nan),where=count>1)
    sd=np.sqrt(var); color=MODEL_COLORS[method]
    ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.17,linewidth=0)
    ax.plot(x,mean,color=color,ls=('-', '-.')[method],lw=1.45,label=MODEL_NAMES[method])

def legend(fig,ref=False,onset=False):
    handles=[Line2D([],[],color=c,ls=ls,label=n,lw=2) for c,ls,n in zip(MODEL_COLORS,('-','-.'),MODEL_NAMES)]
    if ref:handles.append(Line2D([],[],color='black',ls='--',label='P3'))
    if onset:handles.append(Line2D([],[],color='#565656',ls=':',label='P3 first detection'))
    fig.legend(handles=handles,loc='outside upper center',ncol=len(handles),fontsize=9)

def event_norm_plot(events,overall):
    fig=plt.figure(figsize=(8.8,4.05),layout='constrained')
    grid=fig.add_gridspec(2,4,height_ratios=[1.05,1])
    for j,(i,c) in enumerate([(1,'u'),(2,'v'),(3,'u'),(3,'v')]):
        ax=fig.add_subplot(grid[0,j])
        for m,tag in enumerate(('presence_all400','compression_all400')):
            group=sorted((r for r in events if r['method']==tag and int(r['case'])==i and r['component']==c), key=lambda r:int(r['seed']))
            assert len(group)==5
            first=float(group[0]['p3_common'])
            ax.scatter([float(r['model_first']) for r in group],np.arange(5)+(.11 if m else -.11),color=MODEL_COLORS[m],s=15)
        ax.axvline(first,color='black',ls='--',lw=1)
        ax.set(title=f'{CASE_NAMES[i]} / {c}',xlabel='First detection time',yticks=range(5),yticklabels=[r['seed'] for r in group] if j==0 else [],xlim=(.56,1.19),xticks=[.625,.875,1.125])
        ax.invert_yaxis()
    for j,(metric,title) in enumerate(zip(('L2','H1','H1semi','Linf'),('L²','H¹','H¹ seminorm','Sampled L∞'))):
        ax=fig.add_subplot(grid[1,j])
        for k,(tag,color) in enumerate(zip(('base','compression_all400','presence_all400'),('#727272',MODEL_COLORS[1],MODEL_COLORS[0]))):
            r=next(r for r in overall if (r['method'],r['component'],r['norm'])==(tag,'U',metric))
            ax.errorbar(float(r['mean']),k,xerr=float(r['sd']),fmt='o',color=color,capsize=3,ms=4)
        ax.set(title=title,xlabel='Final relative error (%)',yticks=range(3),yticklabels=['Initial','C + Peak','Presence'] if j==0 else [],xlim=(0,115),xticks=[0,50,100],ylim=(2.5,-.5))
        ax.grid(axis='x',alpha=.22)
    legend(fig,ref=True)
    return fig

def time_plot(data):
    fig,axes=plt.subplots(6,4,figsize=(9.4,5.5),sharex=True,layout='constrained')
    for i in range(4):
        for k,c in enumerate('uvU'):
            for j,(n,short) in enumerate([(2,'H¹ semi'),(3,'L∞')]):
                ax=axes[3*j+k,i]
                for m in (0,1):ribbon(ax,T,data['norm'][m,i,:,k,:,n],m)
                if i==0:ax.set_ylabel(f'{c}: {short}',fontsize=8)
                if j==0 and k==0:ax.set_title(CASE_NAMES[i])
                ax.tick_params(labelsize=7);ax.grid(alpha=.15)
    fig.supxlabel('Time',fontsize=9);legend(fig)
    return fig

def shape_plot(data,k):
    fig,axes=plt.subplots(4,4,figsize=(9,5.7),sharex=True,layout='constrained')
    for i in range(4):
        for j,title in enumerate(('Peak coordinate','Half-height width','Peak compression','Velocity drop')):
            ax=axes[i,j]
            for m in (0,1):ribbon(ax,T,data['shape'][m,i,k,:,j,:],m)
            ax.plot(T,data['truth'][i,k,:,j],'k--',lw=1.1)
            if np.isfinite(data['onsets'][i,k]):ax.axvline(data['onsets'][i,k],ls=':',lw=1,color='#565656')
            if i==0:ax.set_title(title,fontsize=10)
            if j==0:ax.set_ylabel(CASE_NAMES[i],fontsize=9)
            ax.tick_params(labelsize=8);ax.grid(alpha=.18)
    fig.supxlabel('Time',fontsize=9);legend(fig,True,True)
    return fig

def profile_plot(data,smooth=False):
    indices=[3] if smooth else [0,1,2]
    fig,axes=plt.subplots(2,len(indices),figsize=(7.7,3.7),squeeze=False,sharex='col',layout='constrained')
    for col,a in enumerate(indices):
        x=data['cutsx'][a]
        for k,ylabel in enumerate(('Horizontal velocity','Compression −∂u/∂x')):
            ax=axes[k,col]
            for m in (0,1):ribbon(ax,x,data['profiles'][m,a,k],m)
            ax.plot(x,data['exact'][a,k],'k--',lw=1.4)
            if col==0:ax.set_ylabel(ylabel,fontsize=9)
            if k==0:ax.set_title(['u only, y = 0','u only, y = 0.45','Both, y = 0','Smooth, y = 0'][a],fontsize=10)
            else:ax.set_xlabel('x')
            ax.tick_params(labelsize=8);ax.grid(alpha=.18)
    legend(fig,True)
    return fig

def maps_plot(data):
    fig,axes=plt.subplots(4,8,figsize=(11.2,5.4),sharex=True,sharey=True,layout='constrained')
    for i in range(4):
        for q,metric in enumerate(('|eᵤ|','|eᵥ|','|∇eᵤ|','|∇eᵥ|')):
            vmax=data['maps'][:,i,2*(q//2):2*(q//2+1)].max()
            for m in (0,1):
                ax=axes[i,q*2+m]
                im=ax.imshow(data['maps'][m,i,q],extent=(0,4,-1,1),origin='lower',aspect='auto',cmap='inferno',vmin=0,vmax=vmax)
                ax.axhline(0,color='white',ls=':',lw=.55);ax.axvline(2,color='white',ls=':',lw=.55)
                if i==0:ax.set_title(metric+'\n'+('Presence','C + Peak')[m],fontsize=8,color=MODEL_COLORS[m])
                if q==0 and m==0:ax.set_ylabel(CASE_NAMES[i]+'\ny',fontsize=9)
                ax.tick_params(labelsize=7)
            if q%2:
                bar=fig.colorbar(im,ax=axes[i,q*2-2:q*2+2].tolist(),shrink=.70,pad=.025)
                bar.ax.tick_params(labelsize=7)
    fig.supxlabel('x',fontsize=9)
    return fig
def render_comparisons():
    from paper import L,read
    from english_figures import save
    data=collect()
    study=L/'presence_study'
    save(event_norm_plot(read(study/'first_events.csv'),read(study/'overall_norms.csv')),'en_event_norms')
    save(time_plot(data),'en_pair_times')
    save(maps_plot(data),'en_pair_maps')
    save(profile_plot(data),'en_profile_cuts')
    save(profile_plot(data,True),'en_pair_smooth')
    for k,c in enumerate('uv'):
        save(shape_plot(data,k),'en_pair_shape_'+c)
