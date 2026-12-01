from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[key]='1'
import sys,json,time,hashlib,math,copy,platform,traceback
import numpy as np
from numpy.polynomial.legendre import leggauss,legvander,legval,legder
from scipy.sparse import coo_matrix,bmat
from scipy.sparse.linalg import spsolve
from scipy.linalg import solve_triangular
import torch
from torch import nn
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
ROOT=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()/'gauss_time_study'
ROOT.mkdir(exist_ok=True)
CFG=dict(left=1.,right=0.,quadrature=6,newton_atol=2e-11,newton_rtol=1e-10)
R,H,L=4.,1.,2*np.pi
TH0,DTH=3*np.pi/4,-1.
AREA=L*H
SEEDS=list(range(2026,2031))


# 좌표·요소 기저: 정확한 원호 사상으로 물리 위치와 기울기를 만든다. P3는 기준 삼각형의 10개 절점 기저다.
# 사상 F: 관 길이와 폭 좌표를 실제 평면 좌표로 바꾼다.
def physical(z):
    z=np.asarray(z);theta=TH0+DTH*z[...,0]/R;r=R+z[...,1]
    return np.stack((r*np.cos(theta),r*np.sin(theta)),axis=-1)
def parameter(xy):
    xy=np.asarray(xy)
    return np.stack((DTH*R*(np.arctan2(xy[...,1],xy[...,0])-TH0),np.linalg.norm(xy,axis=-1)-R),axis=-1)
def frame(z):
    t=TH0+DTH*np.asarray(z)[...,0]/R
    return DTH*np.stack((-np.sin(t),np.cos(t)),axis=-1),np.stack((np.cos(t),np.sin(t)),axis=-1)
# 연쇄법칙에 쓸 역 Jacobian: 미분과 오차를 물리 좌표에서 계산하기 위해 필요하다.
def inverse_map(z):
    et,er=frame(z);return np.stack((R/(R+z[...,1])[...,None]*et,er),axis=-2)
# 경계 데이터의 내부 연장(lift). 경계에서만 처방하며 내부 정확해를 뜻하지 않는다.
def boundary_value(z):
    z=np.asarray(z);et,_=frame(z);amp=CFG['left']+(CFG['right']-CFG['left'])*z[...,0]/L
    return ((1-4*z[...,1]**2/H**2)*amp)[...,None]*et
EXP=[(0,0),(1,0),(0,1),(2,0),(1,1),(0,2),(3,0),(2,1),(1,2),(0,3)]
P3_NODES=np.array([[i/3,j/3] for j in range(4) for i in range(4-j)])
def monomial(z):
    z=np.asarray(z);x,y=z[...,0],z[...,1]
    return np.stack([x**a*y**b for a,b in EXP],axis=-1)
P3_COEFF=np.linalg.inv(monomial(P3_NODES))
# 기준 삼각형의 P3 절점값과 미분. 물리 영역에서는 원호 사상으로 끌어온 기저다.
def basis(z):
    z=np.asarray(z);x,y=z[...,0],z[...,1];p=monomial(z)@P3_COEFF
    dx=np.stack([a*x**(a-1)*y**b if a else np.zeros_like(x) for a,b in EXP],axis=-1)@P3_COEFF
    dy=np.stack([b*x**a*y**(b-1) if b else np.zeros_like(x) for a,b in EXP],axis=-1)@P3_COEFF
    return p,np.stack((dx,dy),axis=-1)
def triangle_quadrature(q):
    z,w=leggauss(q);z=(z+1)/2;w=w/2;a,b=np.meshgrid(z,z,indexing='ij');wa,wb=np.meshgrid(w,w,indexing='ij')
    return np.c_[a.ravel(),((1-a)*b).ravel()],(wa*wb*(1-a)).ravel()
# 길이 중앙과 벽 부근을 조밀하게 만든다. 실제 압축층을 자동 추적하는 적응 메시는 아니다.
def mesh_p3(nx,ny):
    # Preserve the previous grading at s=L/2 and both walls. It does not follow a moving layer.
    se=L/2+L/2*np.sinh(3*np.linspace(-1,1,nx+1))/np.sinh(3)
    ee=-H/2*np.cos(np.linspace(0,np.pi,ny+1))
    def thirds(a):return np.r_[np.concatenate([np.linspace(x,y,4)[:-1] for x,y in zip(a[:-1],a[1:])]),a[-1]]
    sx,ey=thirds(se),thirds(ee);xx,yy=np.meshgrid(sx,ey,indexing='xy');nodes=np.c_[xx.ravel(),yy.ravel()]
    conn=[];orig=[];mat=[]
    for j in range(ny):
        for i in range(nx):
            hx,hy=se[i+1]-se[i],ee[j+1]-ee[j];z0=np.array([se[i],ee[j]])
            for B in [np.array([[hx,hx],[0,hy]]),np.array([[hx,0],[hy,hy]])]:
                z=z0+P3_NODES@B.T
                ix=3*i+np.rint((z[:,0]-se[i])/hx*3).astype(int)
                iy=3*j+np.rint((z[:,1]-ee[j])/hy*3).astype(int)
                conn.append(iy*(3*nx+1)+ix);orig.append(z0);mat.append(B)
    bd=(np.isclose(nodes[:,0],0)|np.isclose(nodes[:,0],L)|np.isclose(abs(nodes[:,1]),H/2))
    return dict(nx=nx,ny=ny,nodes=nodes,conn=np.array(conn),B=np.array(mat),origin=np.array(orig),
                free=np.flatnonzero(~bd),boundary=bd,se=se,ee=ee)


# 참고해 구현: 질량·확산·비선형 대류를 조립하고 두 속도 성분을 결합 Newton으로 푼다.
class P3FEM:
    """C0 triangular P3 on a parameter mesh, pulled back by the exact arc map.
    Both velocity components are Cartesian. Geometry is not a polygon approximation.
    Fully coupled Newton retains both transport and advected-field variations.
    """
    def __init__(self,nx,ny,q=None):
        tick=time.perf_counter();self.mesh=mesh_p3(nx,ny);self.nx,self.ny=nx,ny
        self.mesh_seconds=time.perf_counter()-tick;assembly_tick=time.perf_counter()
        self.q=CFG['quadrature'] if q is None else q
        self.z,self.w0=triangle_quadrature(self.q);self.phi,self.dphi=basis(self.z)
        self.conn=self.mesh['conn'];self.n=len(self.mesh['nodes']);self.ne=len(self.conn)
        self.free=self.mesh['free'];self.vfree=np.r_[self.free,self.n+self.free]
        B=self.mesh['B'];self.zq=self.mesh['origin'][:,None,:]+np.einsum('eij,qj->eqi',B,self.z)
        self.xy=physical(self.zq)
        self.w=np.abs(np.linalg.det(B))[:,None]*self.w0*(R+self.zq[...,1])/R
        dp=np.einsum('qik,ekj->eqij',self.dphi,np.linalg.inv(B))
        self.grad=np.einsum('eqik,eqkj->eqij',dp,inverse_map(self.zq))
        self.row=np.broadcast_to(self.conn[:,:,None],(self.ne,10,10)).ravel()
        self.col=np.broadcast_to(self.conn[:,None,:],(self.ne,10,10)).ravel()
        self.M=self.matrix(np.einsum('eq,qi,qj->eij',self.w,self.phi,self.phi,optimize=True))
        self.K=self.matrix(np.einsum('eq,eqid,eqjd->eij',self.w,self.grad,self.grad,optimize=True))
        self.bc=boundary_value(self.mesh['nodes']);self.assembly_seconds=time.perf_counter()-assembly_tick;self.preparation_seconds=time.perf_counter()-tick
    def matrix(self,a):return coo_matrix((a.ravel(),(self.row,self.col)),shape=(self.n,self.n)).tocsr()
    def scatter(self,a):
        return np.column_stack([np.bincount(self.conn.ravel(),weights=a[...,c].ravel(),minlength=self.n) for c in range(2)])
    def qvalues(self,U):return np.einsum('qi,eic->eqc',self.phi,U[self.conn],optimize=True)
    def qgradient(self,U):return np.einsum('eqid,eic->eqcd',self.grad,U[self.conn],optimize=True)
    def load(self,f):
        val=f(self.xy) if callable(f) else np.asarray(f)
        return self.scatter(np.einsum('eq,qi,eqc->eic',self.w,self.phi,val,optimize=True))
    # 대류 (U·grad)U와 네 블록의 결합 Jacobian을 조립한다. 두 독립 스칼라 문제로 분리하지 않는다.
    def nonlinear(self,U,jacobian=False):
        uq=self.qvalues(U);g=self.qgradient(U);adv=np.einsum('eqd,eqcd->eqc',uq,g,optimize=True)
        N=self.scatter(np.einsum('eq,qi,eqc->eic',self.w,self.phi,adv,optimize=True))
        if not jacobian:return N
        adv_basis=np.einsum('eqd,eqjd->eqj',uq,self.grad,optimize=True)
        C=self.matrix(np.einsum('eq,qi,eqj->eij',self.w,self.phi,adv_basis,optimize=True))
        J=[[None,None],[None,None]]
        for a in range(2):
            for b in range(2):
                z=self.matrix(np.einsum('eq,qi,qj->eij',self.w*g[...,a,b],self.phi,self.phi,optimize=True))
                J[a][b]=z+C if a==b else z
        return N,J
    # 경계 자유도는 고정하고 내부 자유도에 감쇠 Newton을 적용한다.
    def solve(self,U,mass,nu,rhs,bc=None,maxit=30):
        bc=self.bc if bc is None else bc;U=U.copy();U[self.mesh['boundary']]=bc[self.mesh['boundary']]
        A=mass*self.M+nu*self.K
        def residual(V):return A@V+self.nonlinear(V)-rhs
        history=[];base=max(np.linalg.norm(rhs.T.ravel()[self.vfree]),1.)
        for it in range(maxit):
            N,J=self.nonlinear(U,True);rr=A@U+N-rhs;r=rr.T.ravel()[self.vfree];nr=np.linalg.norm(r);history.append(float(nr))
            if nr<=CFG['newton_atol']+CFG['newton_rtol']*base:
                return U,dict(iterations=it,residual=float(nr),scaled_residual=float(nr/base),history=history)
            J[0][0]=J[0][0]+A;J[1][1]=J[1][1]+A
            JJ=bmat(J,format='csr')[self.vfree][:,self.vfree]
            d=np.zeros(2*self.n);d[self.vfree]=spsolve(JJ,-r);d=d.reshape(2,self.n).T
            alpha=1.
            for back in range(14):
                trial=U+alpha*d;rt=residual(trial).T.ravel()[self.vfree]
                if np.linalg.norm(rt)<=(1-1e-4*alpha)*nr:break
                alpha*=.5
            else:raise RuntimeError(f'Newton line search failed {self.nx,self.ny}: {nr}')
            U=trial
        raise RuntimeError(f'Newton did not converge: {history}')
    def evaluate(self,U,z,gradient=False):
        z=np.asarray(z);se,ee=self.mesh['se'],self.mesh['ee']
        if np.any(z[:,0]<-1e-9) or np.any(z[:,0]>L+1e-9) or np.any(abs(z[:,1])>H/2+1e-9):raise ValueError('Outside domain')
        i=np.clip(np.searchsorted(se,z[:,0],side='right')-1,0,self.nx-1)
        j=np.clip(np.searchsorted(ee,z[:,1],side='right')-1,0,self.ny-1)
        a=(z[:,0]-se[i])/(se[i+1]-se[i]);b=(z[:,1]-ee[j])/(ee[j+1]-ee[j]);upper=b>a
        e=2*(j*self.nx+i)+upper;loc=np.where(upper[:,None],np.c_[a,b-a],np.c_[a-b,b])
        p,dp=basis(loc);out=np.einsum('ni,nic->nc',p,U[self.conn[e]])
        if not gradient:return out
        dp=np.einsum('nik,nkj->nij',dp,np.linalg.inv(self.mesh['B'][e]));dp=np.einsum('nik,nkj->nij',dp,inverse_map(z))
        return out,np.einsum('nid,nic->ncd',dp,U[self.conn[e]])
    def energy(self,U):return float(.5*np.sum(U*(self.M@U)))


def gauss_rule(ns=160,ne=56):
    a,wa=leggauss(ns);b,wb=leggauss(ne);s,e=np.meshgrid((a+1)*L/2,b*H/2,indexing='ij')
    z=np.c_[s.ravel(),e.ravel()];w=(wa[:,None]*wb[None,:]*L*H/4*(R+e)/R).ravel()
    return z,w

def element_rule(fem,q=7):
    # Independent, higher-order rule on every fine element; unlike a global
    # uniform grid this retains the mesh resolution inside the initial thin layer.
    z,w=triangle_quadrature(q);B=fem.mesh['B']
    points=fem.mesh['origin'][:,None,:]+np.einsum('eij,qj->eqi',B,z)
    weights=np.abs(np.linalg.det(B))[:,None]*w*(R+points[...,1])/R
    return points.reshape(-1,2),weights.ravel()


def front_stats(z,U):
    s=z[:,0];et,_=frame(z);w=np.sum(U*et,axis=1);dw=np.gradient(w,s)
    def crossing(level):
        ix=np.flatnonzero((w[:-1]>=level)&(w[1:]<level))
        return [float(s[i]+(level-w[i])/(w[i+1]-w[i])*(s[i+1]-s[i])) for i in ix]
    # Normalize the same 80% jump-width convention to the new states 1 and 0.
    jump=CFG['left']-CFG['right'];mid=(CFG['left']+CFG['right'])/2
    c=crossing(mid);a=crossing(mid+.4*jump);b=crossing(mid-.4*jump)
    return dict(front_s=c[0] if len(c)==1 else float('nan'),crossings=len(c),
                width_80=b[0]-a[0] if len(a)==len(b)==1 else float('nan'),max_compression=float(-dw.min()),
                front_level=mid,upper_level=mid+.4*jump,lower_level=mid-.4*jump,
                steepest_s=float(s[np.argmin(dw)]),front_theta_degrees=float(np.degrees(TH0+DTH*c[0]/R)) if len(c)==1 else float('nan'))


def test_arrays(z,p=18):
    xi=2*z[:,0]/L-1;eta=2*z[:,1]/H
    vx,vy=legvander(xi,p),legvander(eta,p)
    dx=np.column_stack([legval(xi,legder(np.eye(p+1)[i])) for i in range(p+1)])
    dy=np.column_stack([legval(eta,legder(np.eye(p+1)[i])) for i in range(p+1)])
    ix=np.array([(m,n) for m in range(p+1) for n in range(p+1-m)])
    m,n=ix.T;bx=(1-xi**2)[:,None];by=(1-eta**2)[:,None]
    phi=bx*by*vx[:,m]*vy[:,n]
    ds=2/L*by*vy[:,n]*(-2*xi[:,None]*vx[:,m]+bx*dx[:,m])
    de=2/H*bx*vx[:,m]*(-2*eta[:,None]*vy[:,n]+by*dy[:,n])
    grad=np.einsum('nik,nkj->nij',np.stack((ds,de),axis=-1),inverse_map(z))
    return phi,grad,ix
