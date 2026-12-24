"""Hierarchical quadratic estimation of subjective color distances."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from itertools import combinations
PAIRS=list(combinations(range(1,10),2))
P=len(PAIRS); K=4
PAIR_ID={p:i for i,p in enumerate(PAIRS)}
LEVEL=np.array([min(j-i,9-j+i)-1 for i,j in PAIRS])
class Problem:
    def __init__(self,df,lam=2.,gamma=2.,eta=1.,subjects=None):
        self.subjects=np.array(sorted(df.subject.unique()) if subjects is None else subjects)
        self.S=S=len(self.subjects); self.n=S*P+P+S*K
        self.lam,self.gamma,self.eta=lam,gamma,eta
        assert min(lam,gamma,eta)>0
        self.ds=np.arange(S*P).reshape(S,P); self.gs=np.arange(S*P,S*P+P)
        self.as_=np.arange(S*P+P,self.n).reshape(S,K)
        lookup={s:i for i,s in enumerate(self.subjects)}
        self.s=np.array([lookup[s] for s in df.subject])
        self.p=np.array([PAIR_ID[i,j] for i,j in zip(df.i,df.j)])
        self.y=df.y.to_numpy(float); self.ids=self.ds[self.s,self.p]
        self.count=np.bincount(self.ids,minlength=self.n)
        self.b=np.array([self.y[LEVEL[self.p]==k].mean() if (LEVEL[self.p]==k).any() else 3.5 for k in range(K)])
        # Sparse residual matrix: A x - target, with sqrt(weight) on each row.
        nr=len(df); a=self.as_[:,LEVEL].ravel(); d=self.ds.ravel(); g=np.tile(self.gs,S)
        row=np.arange(nr+2*S*P+S*K)
        left=np.concatenate([self.ids,d,d,self.as_.ravel()])
        w=np.concatenate([np.ones(nr),np.full(S*P,np.sqrt(lam)),np.full(S*P,np.sqrt(gamma)),np.full(S*K,np.sqrt(eta))])
        rr=np.concatenate([row,row[nr:nr+2*S*P]])
        cc=np.concatenate([left,g,a])
        vv=np.concatenate([w,-w[nr:nr+2*S*P]])
        self.A=sparse.csr_matrix((vv,(rr,cc)),shape=(len(row),self.n))
        self.target=np.r_[self.y,np.zeros(2*S*P),np.sqrt(eta)*np.tile(self.b,S)]
        self.H=(self.A.T@self.A).tocsr(); self.h=np.asarray(self.A.T@self.target).ravel()
        self.start=np.r_[np.tile(self.b[LEVEL],S),self.b[LEVEL],np.tile(self.b,S)]
    def f(self,x):
        r=self.A@x-self.target;return .5*float(r@r)
    def grad(self,x): return self.H@x-self.h
    def spectral(self):
        v0=np.random.default_rng(20261222).normal(size=self.n)
        L=float(eigsh(self.H,k=1,which='LA',return_eigenvectors=False,tol=1e-10,v0=v0)[0])
        mu=float(eigsh(self.H,k=1,which='SA',return_eigenvectors=False,tol=1e-10,v0=v0)[0])
        return mu,L
    def bounds(self):
        # ||x||² <= C * weighted graph energy, discarding observed loss
        # d = (d-a)+a; g = mean_s[(g-d)+(d-a)+a]
        C=max(3/(self.S*self.lam),(2+3/self.S)/self.gamma,(18+27/self.S+1)/self.eta)
        L=float(np.max(np.asarray(abs(self.H).sum(axis=1)).ravel()))
        return 1/C,L
    def predict(self,x,df):
        lookup={s:i for i,s in enumerate(self.subjects)}
        return np.array([x[self.ds[lookup[s],PAIR_ID[i,j]]] for s,i,j in zip(df.subject,df.i,df.j)])
    def profile(self,x):
        d=x[self.ds]; a=x[self.as_]
        # paired deviations relative to fitted angular baseline, avg 8 pairs
        res=d-a[:,LEVEL]; v=np.stack([res[:,[k for k,p in enumerate(PAIRS) if c in p]].mean(axis=1) for c in range(1,10)],axis=1)
        return v
