"""Coupled viscous Burgers reference: second-order finite differences + SSPRK3.

한국어 해설은 실행 노트북에 포함됩니다. 이 모듈은 독립 실행/재사용용입니다.
Storage order: [time, component(u,v), y, x]. All calculations use float64.
"""
from pathlib import Path
import json, time
import numpy as np

ROOT = Path(__file__).resolve().parent
T = 1.5
TIMES = np.linspace(0, T, 31)

def initial(x, y, case='curved', delta=.25):
    """Smooth compression, or a literal planar discontinuous Riemann datum.

    curved: u jump 1 -> 0, front 2+0.15 cos(pi*y), v amplitude .08.
    Far-end correction enforces Dirichlet data exactly, including at t=0.
    """
    x, y = np.broadcast_arrays(x, y)
    if case == 'riemann':
        # Symmetric nodal projection: the continuum value at the single jump
        # is immaterial, but 1/2 here avoids an O(h) discrete mass/phase bias.
        return np.stack((np.where(x==2.,.5,(x < 2.).astype(float)), np.zeros_like(x)))
    front = 2 + (.15*np.cos(np.pi*y) if case == 'curved' else 0.)
    raw = .5*(1-np.tanh((x-front)/delta))
    left = .5*(1-np.tanh(-front/delta))
    right = .5*(1-np.tanh((8-front)/delta))
    u = raw + (1-x/8)*(1-left) - (x/8)*right
    v = .08*np.sin(np.pi*y)*np.exp(-((x-front)/.8)**2) if case == 'curved' else np.zeros_like(x)
    # Exact homogeneous v data at both ends; envelope is ~1 near the front.
    v = v*(1-np.exp(-x/.15))*(1-np.exp(-(8-x)/.15))
    return np.stack((u,v))

def impose(q):
    q[0,:,0], q[0,:,-1] = 1., 0.
    q[1,:,0], q[1,:,-1] = 0., 0.
    q[1,0,:], q[1,-1,:] = 0., 0.
    return q

def rhs(q, hx, hy, nu, scheme='centered'):
    """u*u_x and v*v_y use centered conservative flux differences.

    Cross-advection remains advective: div(U tensor U) is NOT (U.grad)U.
    Neumann u wall uses reflected ghost points, not a first-order copy.
    'upwind' is a deliberately dissipative, independent cross-check only.
    """
    u, v = q
    p = np.pad(q, ((0,0),(1,1),(1,1)), mode='edge')
    p[0,0,1:-1], p[0,-1,1:-1] = u[1], u[-2]
    xm,xp,ym,yp = p[:,1:-1,:-2],p[:,1:-1,2:],p[:,:-2,1:-1],p[:,2:,1:-1]
    lap = (xp-2*q+xm)/hx**2 + (yp-2*q+ym)/hy**2
    if scheme == 'centered':
        uxflux = (xp[0]**2-xm[0]**2)/(4*hx)
        vyflux = (yp[1]**2-ym[1]**2)/(4*hy)
        out = nu*lap
        out[0] -= uxflux + v*(yp[0]-ym[0])/(2*hy)
        out[1] -= u*(xp[1]-xm[1])/(2*hx) + vyflux
    else:
        dx = np.maximum(u,0)*(q-xm)/hx + np.minimum(u,0)*(xp-q)/hx
        dy = np.maximum(v,0)*(q-ym)/hy + np.minimum(v,0)*(yp-q)/hy
        out = nu*lap-dx-dy
    out[:,:,0]=0; out[:,:,-1]=0
    out[1,0,:]=0; out[1,-1,:]=0
    return out

def solve(nx=512, ny=64, nu=.02, cfl=.7, case='curved', scheme='centered', perturb=0., save=True):
    """SSPRK3; dt clipped to each requested output time, no time interpolation."""
    name=f'ref_{case}_nu{nu:g}_{nx}x{ny}_{scheme}_cfl{cfl:g}_p{perturb:g}'
    path=ROOT/'data'/f'{name}.npz'
    if save and path.exists():
        return path
    start=time.perf_counter()
    x,y=np.linspace(0,8,nx+1),np.linspace(0,1,ny+1)
    hx,hy=8/nx,1/ny
    q=initial(x[None,:],y[:,None],case)
    if perturb:
        bump=perturb*np.sin(np.pi*x[None,:]/8)**2*np.cos(2*np.pi*y[:,None])
        q[0]+=bump
    impose(q)
    states=[q.copy()]; diagnostics=[]; t=0.; steps=0
    for tout in TIMES[1:]:
        while t < tout-1e-13:
            umax,vmax=np.abs(q[0]).max(),np.abs(q[1]).max()
            # Conservative sufficient forward-Euler coefficient bound for
            # centered self-flux + cross advection, then inherited by SSPRK3.
            dt=min(cfl/(umax/hx+vmax/hy+2*nu*(hx**-2+hy**-2)),tout-t)
            q1=impose(q+dt*rhs(q,hx,hy,nu,scheme))
            q2=impose(.75*q+.25*(q1+dt*rhs(q1,hx,hy,nu,scheme)))
            q=impose(q/3+2*(q2+dt*rhs(q2,hx,hy,nu,scheme))/3)
            t+=dt; steps+=1
            if not np.isfinite(q).all(): raise FloatingPointError(name)
        states.append(q.copy())
        diagnostics.append([t,float(q[0].min()),float(q[0].max()),float(q[1].min()),float(q[1].max()),float(np.abs(np.diff(q[0],axis=1)).sum(axis=1).max())])
    elapsed=time.perf_counter()-start
    metadata=dict(nx=nx,ny=ny,nu=nu,cfl=cfl,case=case,scheme=scheme,perturb=perturb,
                  steps=steps,seconds=elapsed,Pe_x=hx/(2*nu),Pe_y=.08*hy/(2*nu),
                  dx=hx,dy=hy,precision='float64',timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
    np.savez_compressed(path,x=x,y=y,t=TIMES,q=np.array(states),diagnostics=diagnostics,metadata=json.dumps(metadata))
    print(name,json.dumps(metadata),flush=True)
    return path

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');a=p.parse_args()
    for nu in [.02,.01]:
        grids=[(256,32),(512,64),(1024,128)] if nu==.02 else [(512,32),(1024,64),(2048,128)]
        for nx,ny in grids: solve(nx,ny,nu)
        nx,ny=grids[1]
        solve(nx,ny,nu,cfl=.35)
        solve(nx,ny,nu,perturb=1e-5)
    for case in ['planar','riemann']:
        for nx in [256,512,1024]: solve(nx,8,.02,case=case)
