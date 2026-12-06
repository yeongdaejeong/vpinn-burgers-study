"""Free rollouts. Only the original forcing encoder is reused."""
from pathlib import Path
import sys,time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'open_channel'/'neural'))
from network import torch,nn,np,OUT,ten,sensors,leggauss,phi,TRAIN,CASES,force
CONFIG = {'small40': (8,5,40), 'small400': (8,5,400), 'large400': (24,16,400)}

def train(seed,tag):
    n,m,limit=CONFIG[tag]
    ck=torch.load(OUT/f'checkpoint_base_{seed}.pt',weights_only=True)
    E=nn.Linear(130,4);E.load_state_dict(ck['encoder'])
    p=TRAIN
    assert not (p[:,None,:]==CASES).all(2).any()
    with torch.no_grad():z=(E(ten(sensors(p)))[:,:2]-ck['mean'])/ck['std']
    torch.manual_seed(seed+81)
    net=nn.Sequential(nn.Linear(z.shape[1]+2,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,2))
    def field(x,y,code):
        x=x.expand(len(code),-1);y=y.expand_as(x)
        a=torch.stack([torch.cos(np.pi*x/4),y,*code.T[:,:,None].expand(-1,-1,x.shape[1])],-1)
        raw=net(a);wall=1-y.square()
        return torch.stack((wall*(.6+torch.sin(np.pi*x/8)*raw[:,:,0]),wall*raw[:,:,1]),dim=1)
    nt=12
    nq,mq=30,22
    gx,wx=leggauss(nq);gy,wy=leggauss(mq)
    x,y=[a.ravel() for a in np.meshgrid(2+2*gx,gy)]
    w=(2*wy[:,None]*wx).reshape(-1,1)
    P,Px,Py=[ten(np.stack([w*v for v in pair])) for pair in zip(phi(x,y,n,m,0),phi(x,y,n,m,1))]
    def project(f,B):return torch.einsum("bcq,cqr->bcr",f,B)
    scale=ten(np.stack([(1+(((np.arange(n)[:,None]+offset)*np.pi/4)**2+(np.arange(1,m+1)*np.pi/2)**2).ravel())**-.5 for offset in (.5,0)]))
    F=project(ten(np.stack([force(par,x,y) for par in p])),P)
    tx=ten(x).repeat(len(z),1).requires_grad_();ty=ten(y).repeat(len(z),1).requires_grad_()
    def weak():
        u=field(tx,ty,z)
        g=[torch.autograd.grad(s.sum(),(tx,ty),create_graph=True) for s in u.unbind(1)]
        dx,dy=[torch.stack(v,1) for v in zip(*g)]
        return project(u,P),project(u[:,0:1]*dx+u[:,1:2]*dy,P)+.035*(project(dx,Px)+project(dy,Py))
    u0=torch.stack((.6*(1-ty.square()),torch.zeros_like(ty)),1).detach()
    dy0=torch.stack((-1.2*ty,torch.zeros_like(ty)),1).detach()
    old=project(u0,P);op=.035*project(dy0,Py)
    states=[];logs=[];duration=0.;iterations=[];evaluations=[]
    for step in range(1,nt+1):
        start=time.perf_counter()
        def closure():
            opt.zero_grad()
            u,L=weak()
            loss=((((u-old)*(nt/1.5)+.5*(L+op)-F)*scale)**2).mean()
            loss.backward();return loss
        opt=torch.optim.Adam(net.parameters(),lr=.002)
        for _ in range(80 if step==1 else 35):opt.step(closure)
        opt=torch.optim.LBFGS(net.parameters(),lr=.85,max_iter=limit,history_size=20,line_search_fn='strong_wolfe')
        opt.step(closure)
        info=opt.state[next(net.parameters())]
        iterations.append(int(info['n_iter']))
        evaluations.append(int(info['func_evals']))
        u,L=weak();logs.append(float((((u-old)*(nt/1.5)+.5*(L+op)-F)*scale).detach().square().mean().sqrt()))
        old,op=u.detach(),L.detach();duration+=time.perf_counter()-start
        states.append({k:v.detach().clone() for k,v in net.state_dict().items()})
    dest=D/f'{tag}_{seed}.pt'
    torch.save(dict(states=states,encoder=ck['encoder'],mean=ck['mean'],std=ck['std'],iterations=iterations,
                    evaluations=evaluations,seconds=duration,residual=logs,tag=tag,seed=seed,test_shape=(n,m),cap=limit),dest.with_suffix('.tmp'))
    dest.with_suffix('.tmp').replace(dest)
    print(seed,tag,round(duration,1),iterations,flush=True)
if __name__=='__main__':
    for tag in sys.argv[2:]:train(int(sys.argv[1]),tag)

