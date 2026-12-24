"""Own fixed-step gradient descent and conjugate gradients; common gradient norm tolerance."""
import time
import numpy as np

def gd(problem, x0, alpha, tol=1e-6,max_iter=30000, trace=False):
    x=x0.copy(); t=time.perf_counter(); log=[]; g=problem.grad(x)
    for k in range(max_iter+1):
        ng=float(np.linalg.norm(g))
        if trace: log.append((k,time.perf_counter()-t,problem.f(x),ng))
        if ng<=tol or k==max_iter or not np.isfinite(ng) or ng>1e12: break
        x-=alpha*g; g=problem.grad(x)
    return x,k,time.perf_counter()-t,ng<=tol,np.asarray(log)

def cg(problem,x0,tol=1e-6,max_iter=30000,trace=False):
    x=x0.copy();r=-problem.grad(x);p=r.copy();rr=float(r@r);t=time.perf_counter();log=[]
    for k in range(max_iter+1):
        ng=float(np.linalg.norm(problem.grad(x)))
        if trace: log.append((k,time.perf_counter()-t,problem.f(x),ng))
        if ng<=tol or k==max_iter: break
        Hp=problem.H@p; alpha=rr/float(p@Hp)
        x+=alpha*p; r-=alpha*Hp;rnew=float(r@r)
        p=r+(rnew/rr)*p;rr=rnew
    return x,k,time.perf_counter()-t,ng<=tol,np.asarray(log)
