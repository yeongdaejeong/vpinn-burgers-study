from kernel import *

PROTOCOL_VERSION='arc-gauss-time-v1'

# All nodes are deterministic. Seeds affect only network initialization.
def boundary_gauss(n=128):
    a,w=leggauss(n);s=(a+1)*L/2;e=a*H/2
    z=np.concatenate([np.c_[s,s*0-H/2],np.c_[s,s*0+H/2],np.c_[e*0,e],np.c_[e*0+L,e]])
    lengths=np.array([L*(R-H/2)/R,L*(R+H/2)/R,H,H])
    weights=np.concatenate([w*l/2 for l in lengths]);weights/=weights.sum()
    return z,weights,boundary_value(z)

def initial(z):
    return ((z[:,0]<L/2)*(1-4*z[:,1]**2/H**2))[:,None]*frame(z)[0]

def initial_rule(ns=64,ne=40):
    # Split at the discontinuity; no quadrature interval crosses the jump.
    z,w=gauss_rule(ns,ne);left=z.copy();left[:,0]/=2
    right=left.copy();right[:,0]+=L/2
    return np.concatenate([left,right]),np.concatenate([w/2,w/2])

def save_json(path,obj):
    path=Path(path);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(obj,indent=2,allow_nan=True),encoding='utf-8');temporary.replace(path)

class SpaceTimeNet(nn.Module):
    def __init__(self,seed,transient):
        super().__init__();self.transient=transient
        gen=torch.Generator().manual_seed(seed);layers=[]
        for i in range(4):
            layer=nn.Linear((3 if transient else 2) if i==0 else 32,2 if i==3 else 32)
            nn.init.xavier_normal_(layer.weight,generator=gen);nn.init.zeros_(layer.bias)
            layers.append(layer)
            if i<3:layers.append(nn.Tanh())
        self.net=nn.Sequential(*layers)
    def forward(self,x):
        rad=torch.sqrt((x[:,:2]**2).sum(1));s=R*(TH0-torch.atan2(x[:,1],x[:,0]))
        args=[2*s/L-1,2*(rad-R)/H]
        if self.transient:args.append(2*x[:,2]-1)
        return self.net(torch.stack(args,1))

def autograd_jet(model,x,second=False):
    u=model(x)
    g=torch.stack([torch.autograd.grad(u[:,c].sum(),x,create_graph=True,retain_graph=True)[0] for c in range(2)],1)
    if not second:return u,g
    lap=torch.stack([sum(torch.autograd.grad(g[:,c,j].sum(),x,create_graph=True,retain_graph=True)[0][:,j] for j in range(2)) for c in range(2)],1)
    return u,g,lap

def jet(model,x,second=False):
    # Exact forward propagation of coordinate derivatives through the tanh MLP.
    # All operations remain differentiable with respect to network weights.
    # This is the chain rule, not finite differences or a modified PDE.
    radius=torch.sqrt((x[:,:2]**2).sum(1));theta=torch.atan2(x[:,1],x[:,0])
    q=[2*R*(TH0-theta)/L-1,2*(radius-R)/H]
    if model.transient:q.append(2*x[:,2]-1)
    value=torch.stack(q,1);dim=value.shape[1]
    D=torch.eye(dim).expand(len(x),dim,dim)
    DD=torch.zeros_like(D) if second else None
    for layer in model.net:
        if isinstance(layer,nn.Linear):
            value=layer(value);D=D@layer.weight.T
            if second:DD=DD@layer.weight.T
        else:
            value=torch.tanh(value);a=1-value.square()
            if second:DD=a[:,None,:]*DD-2*(value*a)[:,None,:]*D.square()
            D=a[:,None,:]*D
    es=torch.stack((torch.sin(theta),-torch.cos(theta)),1)
    er=torch.stack((torch.cos(theta),torch.sin(theta)),1)
    ds=D[:,0,:]*(2/L);de=D[:,1,:]*(2/H)
    spatial=ds[:,:,None]*(R/radius)[:,None,None]*es[:,None,:]+de[:,:,None]*er[:,None,:]
    g=torch.cat([spatial,(2*D[:,2,:])[:,:,None]],2) if model.transient else spatial
    if not second:return value,g
    lap=DD[:,0,:]*(2/L)**2*(R/radius[:,None])**2+DD[:,1,:]*(2/H)**2+de/radius[:,None]
    return value,g,lap

def tx(z,t,transient):
    xy=physical(z)
    return torch.tensor(np.c_[xy,np.full(len(xy),t)] if transient else xy)

MAP_CACHE={}
def maps(p,ns=128,ne=40):
    key=(p,ns,ne)
    if key not in MAP_CACHE:
        zg,wg=gauss_rule(160,56);ph,dg,_=test_arrays(zg,p)
        G=ph.T@(wg[:,None]*ph)+sum(dg[:,:,j].T@(wg[:,None]*dg[:,:,j]) for j in range(2))
        C=np.linalg.cholesky(G);z,w=gauss_rule(ns,ne);ph,dg,_=test_arrays(z,p)
        mats=[torch.tensor(solve_triangular(C,a.T*w[None,:],lower=True)) for a in [ph,dg[:,:,0],dg[:,:,1]]]
        MAP_CACHE[key]=(z,w,mats,float(np.linalg.cond(G)))
    return MAP_CACHE[key]

class Objective:
    def __init__(self,spec,nt=8,ns=128,ne=40,p=None):
        self.spec=spec;self.transient=spec['system']=='transient';self.nu=spec['nu']
        self.z,self.w,self.A,self.cond=maps(p or spec['p'],ns,ne)
        if self.transient:
            a,w=leggauss(nt);self.times=(a+1)/2;self.tw=w/2
        else:self.times=np.array([0.]);self.tw=np.array([1.])
        self.X=[tx(self.z,t,self.transient) for t in self.times]
        bz,bw,bu=boundary_gauss(128 if ns==128 else 256);self.B=[tx(bz,t,self.transient) for t in self.times]
        self.bw=torch.tensor(bw);self.bu=torch.tensor(bu);self.wt=torch.tensor(self.w/AREA)
        iz,iw=initial_rule(ns//2,ne);self.IX=tx(iz,0,self.transient);self.IU=torch.tensor(initial(iz));self.iw=torch.tensor(iw/AREA)
    def parts(self,model,k,method=None):
        x=self.X[k].detach().requires_grad_(True);method=method or self.spec['method']
        if method=='pinn':
            u,g,lap=jet(model,x,True)
            r=(g[:,:,:2]*u[:,None,:]).sum(2)-self.nu*lap
            if self.transient:r=r+g[:,:,2]
            physics=(self.wt*r.square().sum(1)).sum()
        else:
            u,g=jet(model,x);A,Ax,Ay=self.A
            adv=(g[:,:,:2]*u[:,None,:]).sum(2)
            if self.transient:adv=adv+g[:,:,2]
            r=self.nu*(Ax@g[:,:,0]+Ay@g[:,:,1])+A@adv
            physics=r.square().sum()
        boundary=((model(self.B[k])-self.bu).square().sum(1)*self.bw).sum()
        return physics,boundary
    def initial_loss(self,model):
        return ((model(self.IX)-self.IU).square().sum(1)*self.iw).sum() if self.transient else torch.tensor(0.)
    def full_backward(self,model):
        # Accumulate exact full tensor-product objective gradients time-slice by
        # time-slice. This bounds memory without stochastic/minibatch L-BFGS.
        total=0.
        for k,w in enumerate(self.tw):
            a,b=self.parts(model,k);v=w*(a+100*b);v.backward();total+=float(v.detach())
        ic=100*self.initial_loss(model)
        if self.transient:ic.backward();total+=float(ic.detach())
        return torch.tensor(total)
    def value(self,model):
        p=b=0.
        for k,w in enumerate(self.tw):
            aa,bb=self.parts(model,k);p+=w*float(aa.detach());b+=w*float(bb.detach())
        ic=float(self.initial_loss(model).detach())
        return dict(physics=p,boundary=b,initial=ic,total=p+100*b+100*ic)

def key(spec):
    return f"{spec['system']}_{spec['method']}_nu{spec['nu']:g}_p{spec['p']}_s{spec['seed']}_a{spec['adam']}_b{spec['lbfgs']}"

def make_specs():
    out=[]
    for system in ['stationary','transient']:
        for nu in [.02,.01,.005]:
            methods=[('vpinn',p) for p in ([12,18,22,26] if nu==.02 else [18])]+[('pinn',18)]
            for method,p in methods:
                for seed in SEEDS:out.append(dict(system=system,nu=nu,method=method,p=p,seed=seed,adam=3000,lbfgs=1500))
    # Factorial budget study on the time-dependent problem: p and optimizer
    # budgets vary independently. Shared Adam prefixes are reused exactly.
    for p in [18,26]:
        for a,b in [(6000,1500),(3000,3000),(6000,3000)]:
            for seed in SEEDS:out.append(dict(system='transient',nu=.02,method='vpinn',p=p,seed=seed,adam=a,lbfgs=b))
    return out

def _train(spec,pilot=False):
    name=key(spec);dest=ROOT/'models';dest.mkdir(exist_ok=True)
    path=dest/(name+'.pt');meta_path=dest/(name+'.json')
    if path.exists() and meta_path.exists():
        saved=json.loads(meta_path.read_text())
        assert saved.get('protocol')==PROTOCOL_VERSION and saved['spec']==spec
        return saved
    tick=time.perf_counter();model=SpaceTimeNet(spec['seed'],spec['system']=='transient');obj=Objective(spec)
    preparation=time.perf_counter()-tick;history=[]
    # Exact shared Adam trajectory, including optimizer state and schedule phase.
    prefix=dict(spec,lbfgs=0);ap=dest/(key(prefix)+'.adam.pt')
    opt=torch.optim.Adam(model.parameters(),lr=.001);offset=0;adam_seconds=0.
    candidate=dest/(key(dict(spec,adam=3000,lbfgs=0))+'.adam.pt')
    if ap.exists():
        d=torch.load(ap,weights_only=False);model.load_state_dict(d['state']);opt.load_state_dict(d['optimizer']);offset=spec['adam'];history=d['history'];adam_seconds=d['seconds']
    elif spec['adam']==6000 and candidate.exists():
        d=torch.load(candidate,weights_only=False);model.load_state_dict(d['state']);opt.load_state_dict(d['optimizer']);offset=3000;history=d['history'];adam_seconds=d['seconds']
    at=time.perf_counter()
    for i in range(offset,spec['adam']):
        opt.zero_grad(set_to_none=True)
        # Adam cycles deterministically over Gauss time slices; multiplying by
        # nt*weight makes each complete cycle's mean the time quadrature loss.
        k=i%len(obj.times);a,b=obj.parts(model,k)
        loss=len(obj.times)*obj.tw[k]*(a+100*b)+100*obj.initial_loss(model)
        loss.backward();opt.step()
        if (i+1)%250==0 or i==0:
            history.append(dict(phase='Adam',iteration=i+1,seconds=adam_seconds+time.perf_counter()-at,**obj.value(model)))
            if (i+1)%1000==0:print('PROGRESS',name,'Adam',i+1,'loss',history[-1]['total'],flush=True)
    adam_seconds+=time.perf_counter()-at
    if not ap.exists():torch.save(dict(state=model.state_dict(),optimizer=opt.state_dict(),history=history,seconds=adam_seconds),ap)
    opt=torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=spec['lbfgs'],max_eval=spec['lbfgs']*2,
                         history_size=100,tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe')
    prior_lbfgs_seconds=0.;prior_calls=0;continued=False
    bp=dest/(key(dict(spec,lbfgs=1500))+'.pt')
    bm=dest/(key(dict(spec,lbfgs=1500))+'.json')
    if spec['lbfgs']==3000 and bp.exists() and bm.exists():
        saved=torch.load(bp,weights_only=False);previous=json.loads(bm.read_text())
        if 'lbfgs_optimizer' in saved:
            model.load_state_dict(saved['state']);opt.load_state_dict(saved['lbfgs_optimizer'])
            opt.param_groups[0]['max_iter']=3000-previous['actual_lbfgs']
            opt.param_groups[0]['max_eval']=2*opt.param_groups[0]['max_iter']
            history=previous['history'];prior_lbfgs_seconds=previous['lbfgs_seconds'];prior_calls=previous['closure_calls'];continued=True
    calls=0;bt=time.perf_counter()
    def closure():
        nonlocal calls
        opt.zero_grad(set_to_none=True);v=obj.full_backward(model);calls+=1
        if calls%100==0:history.append(dict(phase='LBFGS',closure=prior_calls+calls,seconds=adam_seconds+prior_lbfgs_seconds+time.perf_counter()-bt,total=float(v)))
        if calls%500==0:print('PROGRESS',name,'LBFGS closure',prior_calls+calls,'loss',float(v),flush=True)
        return v
    opt.step(closure);lbfgs_seconds=prior_lbfgs_seconds+time.perf_counter()-bt
    opt.zero_grad(set_to_none=True);obj.full_backward(model)
    gradmax=max(float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None)
    state=opt.state[next(iter(model.parameters()))]
    meta=dict(protocol=PROTOCOL_VERSION,spec=spec,key=name,preparation_seconds=preparation,adam_seconds=adam_seconds,lbfgs_seconds=lbfgs_seconds,
              train_seconds=adam_seconds+lbfgs_seconds,actual_adam=spec['adam'],actual_lbfgs=state.get('n_iter',0),
              closure_calls=prior_calls+calls,lbfgs_continued_from_1500=continued,final_gradient_max=gradmax,history=history,final=obj.value(model),
              gram_condition=obj.cond,parameters=sum(p.numel() for p in model.parameters()),
              adam_time_rule='deterministic cyclic Gauss slices',lbfgs_time_rule='all Gauss slices',time_nodes=len(obj.times))
    if not np.isfinite(meta['final']['total']) or not np.isfinite(gradmax) or not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise RuntimeError('Nonfinite trained state: '+name)
    torch.save(dict(state=model.state_dict(),spec=spec,lbfgs_optimizer=opt.state_dict()),path);save_json(meta_path,meta)
    print('TRAIN COMPLETE',name,round(meta['train_seconds'],1),flush=True)
    return meta

def train(spec,pilot=False):
    # Cross-process exclusion permits additional workers without duplicate runs.
    dest=ROOT/'models';dest.mkdir(exist_ok=True);lock=dest/(key(spec)+'.lock')
    meta=dest/(key(spec)+'.json')
    while True:
        if meta.exists() and not lock.exists():return _train(spec,pilot)
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            os.write(fd,str(os.getpid()).encode());os.close(fd);break
        except FileExistsError:time.sleep(1)
    try:return _train(spec,pilot)
    finally:lock.unlink(missing_ok=True)

def reference(nu,nx,ny,dt=.01,transient=True):
    refdir=Path(__file__).resolve().parents[2]/'references';refdir.mkdir(exist_ok=True)
    name=f"{'time' if transient else 'steady'}_nu{nu:g}_{nx}_{ny}_dt{dt:g}"
    path=refdir/(name+'.npz');f=P3FEM(nx,ny)
    if path.exists():
        d=np.load(path);return f,d['times'],d['states'],json.loads(str(d['meta']))
    start=time.perf_counter();history=[]
    if not transient:
        U=np.zeros((f.n,2))
        for a in [.2,.4,.6,.8,1.]:U,m=f.solve(U,0,.02,np.zeros_like(U),bc=a*f.bc);history.append(m)
        for v in [.015,.01,.0075,.005]:
            if v>=nu and v<.02:U,m=f.solve(U,0,v,np.zeros_like(U));history.append(m)
        states=np.array([U]);times=np.array([0.])
    else:
        # Element-aware split integration avoids integrating across the initial jump.
        load=f.load(lambda xy:initial(parameter(xy).reshape(-1,2)).reshape(xy.shape))
        U=f.bc.copy();bd=np.flatnonzero(f.mesh['boundary'])
        U[f.free]=spsolve(f.M[f.free][:,f.free],load[f.free]-f.M[f.free][:,bd]@U[bd])
        states=[U.copy()];times=[0.];older=None
        for k in range(1,int(round(1/dt))+1):
            mass=1/dt if k<=2 else 1.5/dt
            rhs=f.M@U/dt if k<=2 else f.M@(2*U-.5*older)/dt
            V,m=f.solve(U,mass,nu,rhs);older,U=U,V
            history.append(dict(t=k*dt,energy=f.energy(U),minimum=float(U.min()),maximum=float(U.max()),**m))
            states.append(U.copy());times.append(k*dt)
        states=np.asarray(states);times=np.asarray(times)
    meta=dict(nu=nu,nx=nx,ny=ny,dt=dt,transient=transient,seconds=time.perf_counter()-start,history=history)
    np.savez_compressed(path,states=states,times=times,meta=json.dumps(meta))
    print('REFERENCE COMPLETE',name,round(meta['seconds'],1),flush=True)
    return f,times,states,meta

def predict(model,z,t,second=False,batch=2048):
    U=[];G=[];RR=[]
    for j in range(0,len(z),batch):
        x=tx(z[j:j+batch],t,model.transient).requires_grad_(True)
        if second:
            u,g,lap=jet(model,x,True);RR.append(lap.detach().numpy())
        else:u,g=jet(model,x)
        U.append(u.detach().numpy());G.append(g.detach().numpy())
    return np.concatenate(U),np.concatenate(G),np.concatenate(RR) if second else None

def metrics(u,g,v,gv,w):
    a=np.sum(w[:,None]*(u-v)**2);b=np.sum(w[:,None]*v*v)
    aa=np.sum(w[:,None,None]*(g-gv)**2);bb=np.sum(w[:,None,None]*gv*gv)
    return dict(rel_L2=float(np.sqrt(a/b)),rel_H1_semi=float(np.sqrt(aa/bb)),Linf=float(np.linalg.norm(u-v,axis=1).max()),
                RMS=float(np.sqrt(a/w.sum())),error_L2_sq=float(a),ref_L2_sq=float(b),error_H1_sq=float(aa),ref_H1_sq=float(bb))

def _evaluate(spec):
    name=key(spec);path=ROOT/'models'/(name+'.pt');out=ROOT/'evaluation';out.mkdir(exist_ok=True)
    dest=out/(name+'.json')
    if dest.exists():
        saved=json.loads(dest.read_text())
        if saved.get('validation_version')==5:return saved
    start=time.perf_counter();d=torch.load(path,weights_only=True);model=SpaceTimeNet(spec['seed'],spec['system']=='transient');model.load_state_dict(d['state'])
    transient=model.transient
    f,ts,us,meta=reference(spec['nu'],128 if transient else 64,32 if transient else 16,.0025 if transient else .005,transient)
    z,w=element_rule(f,5);center=np.c_[np.linspace(0,L,2001),np.zeros(2001)]
    grid=np.stack(np.meshgrid(np.linspace(0,L,161),np.linspace(-H/2,H/2,49),indexing='ij'),-1).reshape(-1,2)
    samples=np.array([.01,.02,.05,.1,.2,.5,1.]) if transient else np.array([0.])
    records=[];fields=[];centers=[];corner_max=0.
    corners=np.array([[0,-H/2],[0,H/2],[L,-H/2],[L,H/2]])
    for t in samples:
        idx=np.argmin(abs(ts-t));assert abs(ts[idx]-t)<1e-9
        corner_max=max(corner_max,float(torch.linalg.vector_norm(model(tx(corners,t,transient)),dim=1).max().detach()))
        v,gv=f.evaluate(us[idx],z,True);u,g,_=predict(model,z,t);m=metrics(u,g[:,:,:2],v,gv,w)
        pg,gg,glap=predict(model,grid,t,True);vg,gvg=f.evaluate(us[idx],grid,True);m['Linf']=max(m['Linf'],float(np.linalg.norm(pg-vg,axis=1).max()))
        grid_residual=np.einsum('ncd,nd->nc',gg[:,:,:2],pg)-spec['nu']*glap
        if transient:grid_residual+=gg[:,:,2]
        pc,_,_=predict(model,center,t);vc=f.evaluate(us[idx],center);fr=front_stats(center,pc);rf=front_stats(center,vc)
        m.update(t=float(t),front_error=abs(fr['front_s']-rf['front_s']),width_error=abs(fr['width_80']-rf['width_80']),front=fr,reference_front=rf)
        # Independent deterministic strong evaluation: higher quadrature than training.
        zz,ww=gauss_rule(160,56);uu,g2,lap=predict(model,zz,t,True)
        rr=np.einsum('ncd,nd->nc',g2[:,:,:2],uu)-spec['nu']*lap
        if transient:rr+=g2[:,:,2]
        m['strong_RMS']=float(np.sqrt(np.sum(ww[:,None]*rr*rr)/AREA))
        records.append(m);fields.append(np.c_[pg,vg,gg[:,:,:2].reshape(-1,4),grid_residual,gvg.reshape(-1,4)]);centers.append(np.c_[pc,vc])
    # Fixed common p=30 space and 256-time Gauss rule for ALL transient models.
    # Early checks revealed severe aliasing with 16/32 time nodes. Keep that
    # evidence, but report the denser common rule and its 128->256 sensitivity.
    ev=Objective(spec,nt=1,ns=160,ne=56,p=30);time_checks={};boundary_checks={}
    bz,_,_=boundary_gauss(256)
    for nt in ([16,32,128,256] if transient else [1]):
        if transient:
            ta,tw=leggauss(nt);ev.times=(ta+1)/2;ev.tw=tw/2
            ev.X=[tx(ev.z,t,True) for t in ev.times];ev.B=[tx(bz,t,True) for t in ev.times]
        weak=0.;bc=0.
        # jet computes derivatives explicitly; no parameter graph is needed
        # for this independent diagnostic (training still uses backprop).
        with torch.no_grad():
            for k,wt in enumerate(ev.tw):
                a,b=ev.parts(model,k,'vpinn');weak+=wt*float(a);bc+=wt*float(b)
        time_checks[nt]=weak;boundary_checks[nt]=bc
    weak=time_checks[256 if transient else 1];bc=boundary_checks[256 if transient else 1]
    sensitivity=abs(weak-time_checks[128])/max(abs(weak),1e-30) if transient else 0.
    coarse_sensitivity=abs(time_checks[32]-time_checks[16])/max(abs(time_checks[32]),1e-30) if transient else 0.
    result=dict(validation_version=5,spec=spec,key=name,time_metrics=records,common_weak=weak,dense_time_common_weak=weak,
                weak_time_quadrature=time_checks,common_weak_time_nodes=256 if transient else 1,
                coarse_time_quadrature_relative_change=coarse_sensitivity,
                time_quadrature_relative_change=sensitivity,boundary_RMS=math.sqrt(bc),corner_max=corner_max,
                initial_RMS=math.sqrt(float(ev.initial_loss(model).detach())),evaluation_seconds=time.perf_counter()-start)
    if transient:
        # Integrals on [0.01,1]; t=0 is excluded because the discontinuous IC has
        # no finite spatial H1 seminorm. Sampled-in-time Linf is not a supremum.
        integrate=lambda k:float(np.trapezoid([r[k] for r in records],samples))
        result['aggregate']=dict(rel_L2=math.sqrt(integrate('error_L2_sq')/integrate('ref_L2_sq')),
            rel_H1_semi=math.sqrt(integrate('error_H1_sq')/integrate('ref_H1_sq')),
            Linf=max(r['Linf'] for r in records),strong_RMS=math.sqrt(float(np.trapezoid([r['strong_RMS']**2 for r in records],samples))/(samples[-1]-samples[0])))
    else:result['aggregate']={k:records[0][k] for k in ['rel_L2','rel_H1_semi','Linf','strong_RMS']}
    if not all(np.isfinite(v) for v in result['aggregate'].values()) or not np.isfinite(weak):raise RuntimeError('Nonfinite evaluation: '+name)
    np.savez_compressed(out/(name+'.npz'),grid=grid,times=samples,fields=np.array(fields),center=center,centers=np.array(centers))
    save_json(dest,result);print('EVALUATION COMPLETE',name,flush=True);return result

def evaluate(spec):
    out=ROOT/'evaluation';out.mkdir(exist_ok=True);lock=out/(key(spec)+'.lock');dest=out/(key(spec)+'.json')
    while True:
        if dest.exists() and not lock.exists():
            d=json.loads(dest.read_text())
            if d.get('validation_version')==5:return d
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);break
        except FileExistsError:time.sleep(1)
    try:return _evaluate(spec)
    finally:lock.unlink(missing_ok=True)

def audit_weak_time(spec,evaluation):
    """Check the reported fixed 256-node norm with 512 independent time nodes."""
    if spec['system']!='transient':return dict(relative_change=0.)
    folder=ROOT/'weak_time_audit';folder.mkdir(exist_ok=True)
    path=folder/(key(spec)+'.json');lock=folder/(key(spec)+'.lock')
    while True:
        if path.exists():return json.loads(path.read_text())
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);break
        except FileExistsError:time.sleep(1)
    try:
        d=torch.load(ROOT/'models'/(key(spec)+'.pt'),weights_only=True)
        model=SpaceTimeNet(spec['seed'],True);model.load_state_dict(d['state'])
        obj=Objective(spec,nt=512,ns=160,ne=56,p=30);value=0.
        with torch.no_grad():
            for k,wt in enumerate(obj.tw):
                ph,_=obj.parts(model,k,'vpinn');value+=wt*float(ph)
        coarse=evaluation['common_weak']
        result=dict(value256=coarse,value512=value,relative_change=abs(value-coarse)/max(abs(value),1e-30))
        save_json(path,result);print('TIME AUDIT COMPLETE',key(spec),result['relative_change'],flush=True)
        return result
    finally:lock.unlink(missing_ok=True)

def audit_maximum_time(spec,evaluation):
    """Supplement seven fine spatial snapshots with every saved P3 time step."""
    old=evaluation['aggregate']['Linf']
    if spec['system']!='transient':return dict(reported_Linf=old,old_Linf=old,enlargement_ratio=1.)
    folder=ROOT/'maximum_time_audit';folder.mkdir(exist_ok=True)
    path=folder/(key(spec)+'.json');lock=folder/(key(spec)+'.lock')
    while True:
        if path.exists():return json.loads(path.read_text())
        try:
            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);break
        except FileExistsError:time.sleep(1)
    try:
        tick=time.perf_counter()
        d=torch.load(ROOT/'models'/(key(spec)+'.pt'),weights_only=True)
        model=SpaceTimeNet(spec['seed'],True);model.load_state_dict(d['state'])
        fem,times,states,_=reference(spec['nu'],128,32,.0025,True)
        grid=np.stack(np.meshgrid(np.linspace(0,L,161),np.linspace(-H/2,H/2,49),indexing='ij'),-1).reshape(-1,2)
        maximum=0.;when=None;where=None;count=0
        with torch.no_grad():
            for t,u in zip(times,states):
                if t<.01-1e-10:continue
                pred=model(tx(grid,t,True)).numpy();ref=fem.evaluate(u,grid)
                err=np.linalg.norm(pred-ref,axis=1);i=int(err.argmax());count+=1
                if err[i]>maximum:maximum=float(err[i]);when=float(t);where=grid[i].tolist()
        reported=max(old,maximum)
        result=dict(old_Linf=old,dense_time_Linf=maximum,reported_Linf=reported,enlargement_ratio=reported/max(old,1e-30),
                    dense_max_time=when,dense_max_parameter=where,time_nodes=count,space_nodes=len(grid),seconds=time.perf_counter()-tick)
        save_json(path,result);print('MAXIMUM AUDIT COMPLETE',key(spec),result['enlargement_ratio'],flush=True)
        return result
    finally:lock.unlink(missing_ok=True)

def audit_reference(nu,transient):
    fs=[reference(nu,32,8,.01,transient),reference(nu,64,16,.01,transient)]
    if transient:fs.append(reference(nu,64,16,.005,True))
    z,w=element_rule(fs[-1][0],5);times=[.01,.02,.1,.5,1.] if transient else [0.]
    rows=[]
    for t in times:
        vals=[]
        for f,ts,us,m in fs:
            i=np.argmin(abs(ts-t));vals.append(f.evaluate(us[i],z,True))
        for j in range(len(vals)-1):rows.append(dict(t=t,comparison='space' if j==0 else 'time',**metrics(*vals[j],*vals[j+1],w)))
    out=dict(nu=nu,system='transient' if transient else 'stationary',refinement=rows)
    save_json(Path(__file__).resolve().parents[2]/'references'/f'audit_{out["system"]}_{nu:g}.json',out);return out

def pilot():
    results=[]
    z,_=gauss_rule(9,5);model=SpaceTimeNet(2026,True)
    x=tx(z,.37,True).requires_grad_(True)
    exact=jet(model,x,True);automatic=autograd_jet(model,x,True)
    errors=[float((a-b).abs().max().detach()) for a,b in zip(exact,automatic)]
    assert max(errors)<1e-11,errors
    # Compare parameter gradients as well as spatial derivatives.
    v=sum(a.square().sum() for a in exact);g1=torch.autograd.grad(v,tuple(model.parameters()))
    v=sum(a.square().sum() for a in automatic);g2=torch.autograd.grad(v,tuple(model.parameters()))
    parameter_error=max(float((a-b).abs().max()) for a,b in zip(g1,g2))
    assert parameter_error<1e-9,parameter_error
    save_json(ROOT/'derivative_validation.json',dict(value_gradient_laplacian_max_errors=errors,parameter_gradient_max_error=parameter_error))
    for method in ['vpinn','pinn']:
        spec=dict(system='transient',method=method,nu=.02,p=18,seed=2026,adam=3000,lbfgs=1500)
        model=SpaceTimeNet(2026,True);o=Objective(spec);start=time.perf_counter()
        for _ in range(3):
            model.zero_grad(set_to_none=True);o.full_backward(model)
        seconds=(time.perf_counter()-start)/3
        results.append(dict(method=method,full_objective_backward_seconds=seconds))
    save_json(ROOT/'pilot_timing.json',results);print(results,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='pilot':pilot()
    elif sys.argv[1]=='train':train(json.loads(sys.argv[2]))
    elif sys.argv[1]=='evaluate':evaluate(json.loads(sys.argv[2]))
    elif sys.argv[1]=='reference':audit_reference(float(sys.argv[2]),sys.argv[3]=='transient')
