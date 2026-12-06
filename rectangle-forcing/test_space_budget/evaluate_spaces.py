"""Evaluate frozen rollouts, including the original derivative and layer diagnostics."""
from train_spaces import D, CONFIG
EXISTING = {'medium40':'all40', 'medium400':'all400', 'large40':'more_tests'}
TAGS = ['small40','medium40','large40','small400','medium400','large400']

def checkpoint(tag, seed):
    if tag in CONFIG:
        return D/f'{tag}_{seed}.pt'
    return D.parent/'budget_study'/f'{EXISTING[tag]}_{seed}.pt'
from score import predict,model,magnitudes,METRICS
from channel_data import X,Y,CASES,SEEDS,refpath,evaluate,cuts,peak,np
from network import torch,nn,sensors,ten
import csv,sys
def save(name,rows):
    with (D/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def measure(i):
    bx=np.linspace(0,4,193);by=np.linspace(-1,1,97)
    x=np.r_[X.ravel(),bx,bx,by*0,by*0+4]
    y=np.r_[Y.ravel(),bx*0-1,bx*0+1,by,by]
    measure_points=len(x)
    xx=np.r_[x,cuts[0],np.full_like(cuts[1],2.)];yy=np.r_[y,np.zeros_like(cuts[0]),cuts[1]]
    with np.load(refpath(i)) as d:
        spatial=[evaluate(d['x'],d['y'],x,y,axis) for axis in ['value','x','y']]
        reference=[np.stack([f(q) for f in spatial]) for q in d['U'][2::2]]
    net=model();enc=nn.Linear(130,4)
    rows=[];layers=[]
    for tag in TAGS:
        for s in SEEDS:
            ck=torch.load(checkpoint(tag,s),weights_only=True);enc.load_state_dict(ck['encoder'])
            with torch.no_grad():code=(enc(ten(sensors(CASES[i:i+1])))[0,:2]-ck['mean'])/ck['std']
            for j,(state,p3) in enumerate(zip(ck['states'],reference),1):
                net.load_state_dict(state);f=predict(net,xx,yy,code)
                pred=f[:,:,:measure_points]
                den=magnitudes(p3,X.size);err=magnitudes(pred-p3,X.size)
                for k,c in enumerate(['u','v','U']):
                    row=dict(tag=tag,seed=s,case=i,step=j,t=j/8,component=c)
                    for m,a,b in zip(METRICS,err[k],den[k]):row['abs_'+m]=a;row['rel_'+m]=a/b
                    rows.append(row)
                for k,gradient in enumerate([-f[1,0,measure_points:measure_points+len(cuts[0])],-f[2,1,measure_points+len(cuts[0]):]]):
                    pos,width,amp=peak(gradient,k)
                    layers.append(dict(tag=tag,seed=s,case=i,step=j,t=j/8,component='uv'[k],position=pos,width=width,compression=amp,detected=int(amp>=10 and width<=.15)))
    assert len(rows)==len(TAGS)*5*12*3
    save(f'case{i}_norms.csv',rows);save(f'case{i}_layers.csv',layers)
if __name__=='__main__':measure(int(sys.argv[1]))

