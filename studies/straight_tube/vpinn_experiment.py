"""Reproducible time-dependent vector VPINN experiments, CPU friendly.

The reference is NEVER read by train(). It is used only in evaluation.
Separate loss-weight MLP: ascent; solution MLP: descent. No global-optimum claim.
"""
from pathlib import Path
from dataclasses import dataclass, asdict, replace
import json, time, math
import numpy as np
import torch
from torch import nn
from scipy.stats import qmc
from numpy.polynomial.legendre import leggauss
from burgers_reference import ROOT, T, initial

torch.set_num_threads(2)
DTYPE=torch.float32

@dataclass
class Config:
    name: str='base'
    width: int=32
    depth: int=3
    nu: float=.02
    adaptive: bool=True
    method: str='vpinn'
    focus: bool=True
    quadrature: int=4
    boxes: int=32
    steps: int=1800
    pretrain: int=300
    lbfgs: int=180
    lr: float=.002
    case: str='curved'
    vcap: float=.08
    final_boxes: int=32
    final_q: int=4

CONFIGS=[Config(),Config(name='narrow',width=16),Config(name='deep',depth=5),
         Config(name='fixed_weights',adaptive=False),Config(name='low_viscosity',nu=.01,vcap=.1),
         Config(name='uniform',focus=False),Config(name='pinn',method='pinn'),
         Config(name='riemann',case='riemann'),Config(name='longer',steps=5000,lbfgs=300),
         Config(name='riemann_enriched',case='riemann',boxes=64,quadrature=6,steps=2500,pretrain=150,lbfgs=300,final_boxes=256,final_q=6)]
SEEDS=[2026,2027,2028,2029,2030]

def tensor(x,grad=False): return torch.as_tensor(x,dtype=DTYPE).requires_grad_(grad)

class Solution(nn.Module):
    """Smooth bounded trial field. cos(pi*y) and sin(pi*y) enforce slip walls.

    A translating coordinate x-2-0.5*t is a conditioning choice, not a fitted
    shock center. Speed .5 uses the stated left/right states only.
    Both outputs depend on x,y,t; no reference/exact profile is supplied.
    """
    def __init__(self,cfg):
        super().__init__(); layers=[];self.case=cfg.case;self.vcap=cfg.vcap
        for i in range(cfg.depth):
            layers.extend([nn.Linear(3 if i==0 else cfg.width,cfg.width),nn.Tanh()])
        layers.append(nn.Linear(cfg.width,2));self.net=nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m,nn.Linear): nn.init.xavier_normal_(m.weight);nn.init.zeros_(m.bias)
    def forward(self,z):
        x,y,t=z[:,0:1],z[:,1:2],z[:,2:3]
        f=torch.cat(((x-2-.5*t),torch.cos(math.pi*y),2*t/T-1),dim=1)
        out=self.net(f)
        v=self.vcap*torch.sin(math.pi*y)*torch.sigmoid(out[:,1:2])
        if self.case=='riemann':v=0*v
        return torch.cat((torch.sigmoid(out[:,0:1]),v),dim=1)

class WeightNet(nn.Module):
    """lambda_i=.2+2.4*softmax(a)_i, sum lambda=3, .2<lambda<2.6.

    Inputs: loss-component identity (3) and detached log relative loss (1).
    A bounded simplex removes the trivial all-zero weights and unbounded max.
    """
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(4,16),nn.Tanh(),nn.Linear(16,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,L):
        z=torch.cat((torch.eye(3),torch.log((L.detach()+1e-10)/(L.detach().mean()+1e-10))[:,None]),dim=1)
        return .2+2.4*torch.softmax(self.net(z).ravel(),dim=0)

def make_boxes(seed,n=32,q=4,focus=True,eval_mode=False):
    """Randomly shifted overlapping compact space-time tests; deterministic seed.

    75% box centers in the a-priori compression corridor, 25% whole domain.
    Test half widths (.12,.24,.12) -> full supports (.24,.48,.24).
    Gaussian quadrature, NOT random collocation, integrates each test moment.
    Four modes: bubble times {1,xi,eta,tau}, so odd moments are also tested.
    """
    s=qmc.Sobol(3,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    h=np.array([.12,.24,.12])
    centers=h+s*(np.array([8.,1.,T])-2*h)
    if focus:
        k=3*n//4
        centers[:k,0]=1.35+2.25*s[:k,0]
    z,w=leggauss(q)
    Z=np.stack(np.meshgrid(z,z,z,indexing='ij'),-1).reshape(-1,3)
    W=np.prod(np.stack(np.meshgrid(w,w,w,indexing='ij'),-1),axis=-1).ravel()/8
    B=np.prod(1-Z**2,axis=1)
    dB=np.stack([-2*Z[:,i]*np.prod(1-np.delete(Z,i,axis=1)**2,axis=1) for i in range(3)],axis=1)
    phi=[B];der=[dB]
    for i in range(3):
        d=dB*Z[:,i:i+1];d[:,i]+=B
        phi.append(B*Z[:,i]);der.append(d)
    phi=np.stack(phi,axis=1);der=np.stack(der,axis=1)/h[None,None,:]
    norm=np.sqrt((W[:,None]*phi**2).sum(0))
    phi/=norm;der/=norm[None,:,None]
    points=(centers[:,None,:]+h*Z[None,:,:]).reshape(-1,3)
    return dict(z=tensor(points,True),w=tensor(W),phi=tensor(phi),dphi=tensor(der),n=n,q=q,centers=centers)

def derivatives(model,z,second=False):
    out=model(z)
    g=[torch.autograd.grad(out[:,j].sum(),z,create_graph=True,retain_graph=True)[0] for j in range(2)]
    if not second:return out,g
    lap=[]
    for j in range(2):
        lap.append(sum(torch.autograd.grad(g[j][:,i].sum(),z,create_graph=True,retain_graph=True)[0][:,i] for i in [0,1]))
    return out,g,lap

def weak_residual(model,boxes,nu):
    """R_jk=< -U_j phi_t + (u U_j,x+v U_j,y)phi
                      +nu*(U_j,x phi_x+U_j,y phi_y) >.
    Time boundary vanishes because each compact test vanishes on its box.
    Volume-average and RMS-test normalization prevent arbitrary box scaling.
    """
    z=boxes['z'];out,g=derivatives(model,z)
    n,Q=boxes['n'],boxes['q']**3
    a=out.reshape(n,Q,2);g=torch.stack(g,dim=1).reshape(n,Q,2,3)
    adv=a[:,:,0,None]*g[:,:,:,0]+a[:,:,1,None]*g[:,:,:,1]
    phi,dp=boxes['phi'],boxes['dphi']
    integrand=(-a[:,:,:,None]*dp[None,:,None,:,2]+adv[:,:,:,None]*phi[None,:,None,:]
               +nu*(g[:,:,:,0,None]*dp[None,:,None,:,0]+g[:,:,:,1,None]*dp[None,:,None,:,1]))
    return (integrand*boxes['w'][None,:,None,None]).sum(dim=1)

def strong_residual(model,z,nu):
    out,g,lap=derivatives(model,z,True)
    return torch.stack([g[j][:,2]+out[:,0]*g[j][:,0]+out[:,1]*g[j][:,1]-nu*lap[j] for j in range(2)],dim=1)

def point_samples(seed,n,focus=True,time_zero=False):
    a=qmc.Sobol(3,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    z=a*np.array([8,1,T])
    if focus:z[:3*n//4,0]=1.35+2.25*a[:3*n//4,0]
    if time_zero:z[:,2]=0
    return z

def training_data(seed,cfg,batch=0):
    sd=seed+1009*batch
    box=make_boxes(sd,cfg.boxes,cfg.quadrature,cfg.focus)
    zi=point_samples(sd+2,256,cfg.focus,True)
    target=initial(zi[:,0],zi[:,1],cfg.case).T
    zb=point_samples(sd+3,128,False);zb[:64,0]=0;zb[64:,0]=8
    bt=np.zeros((128,2));bt[:64,0]=1
    zp=point_samples(sd+4,cfg.boxes*cfg.quadrature**3,cfg.focus)
    return box,tensor(zi),tensor(target),tensor(zb),tensor(bt),tensor(zp,True)

def losses(model,data,cfg):
    boxes,zi,it,zb,bt,zp=data
    scale=tensor([1.,12.5])
    if cfg.method=='vpinn':
        r=weak_residual(model,boxes,cfg.nu)
        physics=(r*scale[None,:,None]).square().mean()
    else:
        physics=(strong_residual(model,zp,cfg.nu)*scale).square().mean()
    ic=((model(zi)-it)*scale).square().mean()
    bc=((model(zb)-bt)*scale).square().mean()
    # Fixed dimensional/base scaling is reported separately from neural weights.
    return torch.stack((physics,20*ic,5*bc))

def train(cfg,seed,force=False):
    name=f'{cfg.name}_s{seed}';folder=ROOT/'runs'/name;folder.mkdir(exist_ok=True)
    if (folder/'model.pt').exists() and not force:return folder
    torch.manual_seed(seed);np.random.seed(seed);torch.use_deterministic_algorithms(True)
    model=Solution(cfg);weightnet=WeightNet();opt=torch.optim.Adam(model.parameters(),lr=cfg.lr)
    aw=torch.optim.Adam(weightnet.parameters(),lr=.001)
    t0=time.perf_counter();history=[];data=training_data(seed,cfg)
    # IC-only warm start has no solution labels for t>0.
    for k in range(cfg.pretrain):
        opt.zero_grad();ic=((model(data[1])-data[2])*tensor([1.,12.5])).square().mean();ic.backward();opt.step()
    for k in range(cfg.steps):
        if k%25==0:data=training_data(seed,cfg,k//25)
        opt.zero_grad();L=losses(model,data,cfg)
        if cfg.adaptive:
            aw.zero_grad();lam=weightnet(L)
            # Entropy penalty encourages noncollapsed weights. L is detached here.
            maximize=(lam*L.detach()).sum()-.05*L.detach().mean()*(lam*lam.log()).sum()
            (-maximize).backward();aw.step();lam=weightnet(L).detach()
        else:lam=torch.ones(3)
        obj=(lam*L).sum();obj.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),100.)
        opt.step()
        if k%100==0 or k==cfg.steps-1:
            history.append(dict(step=k,loss=float(obj.detach()),components=L.detach().tolist(),weights=lam.tolist(),grad_norm=float(gn),seconds=time.perf_counter()-t0))
        if k in [cfg.steps//2,cfg.steps-1]:print(name,k,float(obj.detach()),round(time.perf_counter()-t0,1),flush=True)
    # Freeze learned weights for a deterministic final L-BFGS solve on an
    # independent quadrature set; no reference-based early stopping/selection.
    data=training_data(seed+800001,replace(cfg,boxes=cfg.final_boxes,quadrature=cfg.final_q))
    final_lam=lam.detach().clone();calls=[0]
    if cfg.lbfgs:
        lb=torch.optim.LBFGS(model.parameters(),lr=.7,max_iter=cfg.lbfgs,history_size=30,line_search_fn='strong_wolfe',tolerance_grad=1e-8,tolerance_change=1e-10)
        def closure():
            lb.zero_grad();L=losses(model,data,cfg);loss=(L*final_lam).sum();loss.backward();calls[0]+=1;return loss
        lb.step(closure)
    finalL=losses(model,data,cfg)
    grads=torch.autograd.grad((finalL*final_lam).sum(),tuple(model.parameters()))
    gnorm=float(torch.sqrt(sum((g*g).sum() for g in grads)))
    meta=dict(config=asdict(cfg),seed=seed,seconds=time.perf_counter()-t0,parameters=sum(p.numel() for p in model.parameters()),weight_parameters=sum(p.numel() for p in weightnet.parameters()),
              final_weights=final_lam.tolist(),final_components=finalL.detach().tolist(),final_gradient_norm=gnorm,lbfgs_calls=calls[0],torch=torch.__version__,device='cpu',threads=torch.get_num_threads(),history=history)
    torch.save({'model':model.state_dict(),'weightnet':weightnet.state_dict()},folder/'model.pt')
    (folder/'training.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('DONE',name,round(meta['seconds'],1),meta['final_components'],flush=True)
    return folder

def load_model(folder):
    meta=json.loads((folder/'training.json').read_text());cfg=Config(**meta['config'])
    model=Solution(cfg);model.load_state_dict(torch.load(folder/'model.pt',weights_only=True)['model']);model.eval()
    return model,meta

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--config');a=p.parse_args()
    if a.pilot:train(Config(name='pilot',steps=600,pretrain=200,lbfgs=100),2026)
    else:
        for cfg in CONFIGS:
            if a.config and cfg.name!=a.config:continue
            for seed in SEEDS:train(cfg,seed)
