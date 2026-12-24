from pathlib import Path
import sys,time,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_prepare import prepare, ROOT
from problem import Problem,PAIRS,LEVEL,P
from method import gd,cg
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
SEED=20261222; TOL=1e-6
rng=np.random.default_rng(SEED)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':135})
def save(fig,name): fig.tight_layout();fig.savefig(OUT/(name+'.png'),bbox_inches='tight');plt.close(fig)
def rmse(a,b): return float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))
def ref(p): return spsolve(p.H,p.h)
def solve_model(p):
    x,_,_,ok,_=cg(p,p.start,tol=1e-8)
    assert ok
    return x
def baselines(train,test):
    group=train.groupby('k').y.mean(); sp=train.groupby(['subject','i','j']).y.mean(); sk=train.groupby(['subject','k']).y.mean(); gp=train.groupby(['i','j']).y.mean()
    b={k:[] for k in ['HSV','subject_angle','group_pair','individual_pair']}
    for row in test.itertuples():
        a=group[row.k]; q=sk.get((row.subject,row.k),a); g=gp.get((row.i,row.j),a)
        b['HSV'].append(a);b['subject_angle'].append(q);b['group_pair'].append(g);b['individual_pair'].append(sp.get((row.subject,row.i,row.j),q))
    return b
GRID=[(.25,.25),(.25,1),(.25,4),(1,.25),(1,1),(1,4),(4,.25),(4,1),(4,4),(16,.25),(16,1),(16,4)]
def select(df):
    scores=[]
    for l,g in GRID:
        sq=[]
        for r in sorted(df.run.unique()):
            tr,te=df[df.run!=r],df[df.run==r];p=Problem(tr,l,g)
            sq.extend((p.predict(solve_model(p),te)-te.y)**2)
        scores.append((float(np.sqrt(np.mean(sq))),l,g))
    return sorted(scores)
def main():
    df,counts=prepare();df.to_csv(ROOT/'data/ratings.csv',index=False)
    report={'counts':counts,'seed':SEED,'tol':TOL}
    report['missing_full']=int(35*36-df.groupby(['subject','i','j']).ngroups)
    fullgrid=select(df); pd.DataFrame(fullgrid,columns=['rmse','lambda','gamma']).to_csv(OUT/'grid.csv',index=False)
    _,lam,gamma=fullgrid[0]; report['selected']=[lam,gamma]
    # Nested leave-one-run-out; all hyperparameter tuning only in outer train.
    cv=[]; preds=[]
    for r in range(1,5):
        tr,te=df[df.run!=r],df[df.run==r];_,l,g=select(tr)[0];p=Problem(tr,l,g)
        mu,L=p.spectral();x,_,_,ok,_=gd(p,p.start,1/L);assert ok
        models=baselines(tr,te);models['optimized']=p.predict(x,te)
        for name,yp in models.items():
            cv.append([r,name,rmse(te.y,yp),len(te),l,g])
            preds.extend(zip([r]*len(te),[name]*len(te),te.y,yp))
    pd.DataFrame(cv,columns=['run','model','rmse','n','lambda','gamma']).to_csv(OUT/'cv.csv',index=False)
    pp=pd.DataFrame(preds,columns=['run','model','y','prediction'])
    report['cv_rmse']={name:rmse(v.y,v.prediction) for name,v in pp.groupby('model')}
    fig,ax=plt.subplots(figsize=(7,3.8)); s=pd.Series(report['cv_rmse']).sort_values();ax.barh(s.index,s.values,color=['#195D75' if k=='optimized' else '#acc0ce' for k in s.index]);ax.set_xlabel('Held-out RMSE (rating points)');ax.set_xlim(0,max(s)*1.23)
    for i,val in enumerate(s):ax.text(val+.015,i,f'{val:.3f}',va='center')
    save(fig,'cv')
    p=Problem(df,lam,gamma);mu,L=p.spectral(); xstar=ref(p); xmain,_,_,ok,_=gd(p,p.start,1/L);assert ok; fstar=p.f(xstar); report.update(n=p.n,N=len(df),mu=mu,L=L,kappa=L/mu,bounds=p.bounds(),fstar=fstar,f0=p.f(p.start),range=[float(xstar.min()),float(xstar.max())],anchor=p.b.tolist(),nnz=int(p.H.nnz))
    # Series 1: sweep fixed steps, both metrics in iteration and time.
    rows=[];fig,axs=plt.subplots(2,2,figsize=(10,6.6))
    for c in [.25,1.,1.8,2.1]:
        x,k,t,ok,h=gd(p,p.start,c/L,tol=TOL,max_iter=30000,trace=True)
        gap=np.maximum(h[:,2]-fstar,1e-13)
        mask=(gap>1e-9)&(gap<max(1e-8,gap[0]*.05))
        q=float(np.exp(np.polyfit(h[mask,0],np.log(gap[mask]),1)[0])) if ok and mask.sum()>3 else None
        rows.append([c,c/L,k,t,ok,float(np.linalg.norm(p.grad(x))),float(p.f(x)-fstar),q])
        for j,axisx in enumerate([h[:,0],h[:,1]]):
            axs[0,j].semilogy(axisx,gap,label=f'{c}/L');axs[1,j].semilogy(axisx,np.maximum(h[:,3],1e-14),label=f'{c}/L')
    for j in range(2):
        axs[0,j].set_ylabel('Objective gap (points²)');axs[1,j].set_ylabel('Gradient norm (points)');axs[1,j].set_xlabel(['Iterations','Elapsed seconds'][j]);axs[0,j].legend(fontsize=8);axs[0,j].set_ylim(1e-12,1e9);axs[1,j].set_ylim(1e-7,1e9)
    save(fig,'convergence');pd.DataFrame(rows,columns=['factor','alpha','iterations','seconds','ok','gradnorm','gap','q_fit']).to_csv(OUT/'steps.csv',index=False)
    # Compare same start and exact same stopping test; median of 5 timings without traces
    comparison=[]
    for name,solve in [('GD',lambda:gd(p,p.start,1/L)),('CG',lambda:cg(p,p.start))]:
        runs=[solve() for _ in range(5)];x,k,_,ok,_=runs[0];comparison.append([name,k,float(np.median([r[2] for r in runs])),ok,p.f(x),float(np.linalg.norm(x-xstar)),float(np.linalg.norm(p.grad(x)))])
    report['comparison']=comparison
    # Series 2: vary lambda holding gamma/eta and step prescription fixed.
    models=[]
    for l in [.01,.1,.25,1,4,16,64,256]:
        z=Problem(df,l,gamma);m,ll=z.spectral();x,k,t,ok,_=gd(z,z.start,1/ll);xs=solve_model(z)
        ds=xs[z.ds];gs=xs[z.gs];models.append([l,m,ll,ll/m,k,t,ok,float(np.linalg.norm(ds-gs)),float(np.linalg.norm(xs[z.ds]-xstar[p.ds])),rmse(z.y,xs[z.ids]),float(z.profile(xs)[:,4].mean())])
    md=pd.DataFrame(models,columns=['lambda','mu','L','kappa','iterations','seconds','ok','disagreement','distance_from_main','train_rmse','color5_deviation']);md.to_csv(OUT/'model.csv',index=False)
    fig,axs=plt.subplots(1,3,figsize=(11,3.4))
    for ax,col,lab in zip(axs,['kappa','iterations','disagreement'],['Condition number','Iterations','||d-g|| (points)']):
        ax.semilogx(md['lambda'],md[col],marker='o',color='#195D75');ax.set_xlabel('lambda');ax.set_ylabel(lab)
    save(fig,'model')
    # Repeatability + finite differences at random point/direction; analytic known solution.
    x=p.start+rng.normal(0,.3,p.n);v=rng.normal(size=p.n);v/=np.linalg.norm(v);h=1e-4
    idx=np.arange(p.n);fd=[]
    for i in idx:
        e=np.zeros(p.n);e[i]=1;fd.append((p.f(x+h*e)-p.f(x-h*e))/(2*h))
    report['gradient_fd_rel']=float(np.linalg.norm(np.array(fd)-p.grad(x)[idx])/max(1,np.linalg.norm(p.grad(x)[idx])))
    report['hessian_fd_rel']=float(np.linalg.norm((p.grad(x+h*v)-p.grad(x-h*v))/(2*h)-p.H@v)/np.linalg.norm(p.H@v))
    test=df.assign(y=3.0);z=Problem(test,lam,gamma);_,ll=z.spectral();xx,_,_,ok,_=gd(z,np.zeros(z.n),1/ll);report['constant_case']=[ok,float(np.max(abs(xx-3)))]
    report['optimality_ref']=float(np.linalg.norm(p.grad(xstar)))
    x1=gd(p,p.start,1/L)[0];x2=gd(p,p.start,1/L)[0];report['reproducible']=bool(np.array_equal(x1,x2))
    report['bound_iterations']=int(np.ceil(np.log((TOL**2/(2*L))/(p.f(p.start)-fstar))/np.log((1-mu/L)**2)))
    report['grad_stop_bound']=TOL**2/(2*mu)
    ml,lu=p.bounds(); rho=max(abs(1-ml/L),abs(1-lu/L));report['rigorous_rho_bound']=rho;report['rigorous_stop_bound']=int(np.ceil(np.log((TOL**2/(2*lu))/(p.f(p.start)-fstar))/np.log(rho**2)))
    report['start_comparison']=[]
    for name,x0 in [('HSV',p.start),('zero',np.zeros(p.n)),('random',rng.uniform(0,7,p.n))]:
        xx,k,t,ok,_=gd(p,x0,1/L);report['start_comparison'].append([name,k,ok,float(np.linalg.norm(xx-xstar))])
    # Noise stability and gamma comparative statics.
    noise=[]
    for sigma in [.1,.25,.5,1.0]:
        sols=[]
        for _ in range(15):
            zz=Problem(df.assign(y=np.clip(df.y+rng.normal(0,sigma,len(df)),0,7)),lam,gamma);xx=solve_model(zz);sols.append(rmse(xx[zz.ds],xstar[p.ds]))
        noise.append([sigma,float(np.mean(sols)),float(np.std(sols,ddof=1))])
    report['noise']=noise
    gam=[]
    for g in [.01,.1,1,4,16,64,256]:
        z=Problem(df,lam,g);xx=solve_model(z);gam.append([g,float(np.linalg.norm(xx[z.ds]-xx[z.as_][:,LEVEL]))])
    report['gamma_sweep']=gam
    # Scaling by simulating independent participant blocks preserving empirical run structure; median kernel / actual solve.
    scale=[]
    for S in [10,35,70,140,280,560]:
        chunks=[]
        for s in range(S):
            chunk=df[df.subject==int(df.subject.unique()[s%35])].copy();chunk['subject']=s+1;chunks.append(chunk)
        big=pd.concat(chunks,ignore_index=True);z=Problem(big,lam,gamma)
        _,ll=z.spectral()
        ts=[]
        for _ in range(7):
            t=time.perf_counter()
            for __ in range(200):z.grad(z.start)
            ts.append((time.perf_counter()-t)/200)
        rs=[gd(z,z.start,1/ll,tol=TOL,max_iter=30000) for _ in range(3)]
        scale.append([S,z.n,len(big),z.H.nnz,float(np.median(ts)),rs[0][1],float(np.median([v[2] for v in rs])),rs[0][3]])
    sc=pd.DataFrame(scale,columns=['subjects','n','N','nnz','iteration_seconds','iterations','solve_seconds','ok']);sc.to_csv(OUT/'scale.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(8,3.4))
    for ax,col,lab in zip(axs,['iteration_seconds','solve_seconds'],['Gradient evaluation (s)','Solve (s)']):
        ax.loglog(sc.n,sc[col],marker='o',label='measured');ax.loglog(sc.n,sc[col].iloc[0]*sc.n/sc.n.iloc[0],'--',label='linear reference');ax.set_xlabel('Variables n');ax.set_ylabel(lab);ax.legend(fontsize=8)
    save(fig,'scale')
    fig,ax=plt.subplots(figsize=(6,3.5));a=np.array(noise);ax.errorbar(a[:,0],a[:,1],yerr=a[:,2],fmt='o-',capsize=3,color='#195D75');ax.set(xlabel='Noise SD (points)',ylabel='Change in d (RMSE, points)');save(fig,'noise')
    v=p.profile(xmain);pd.DataFrame(v,index=p.subjects,columns=[f'color_{i}' for i in range(1,10)]).to_csv(OUT/'color_profiles.csv',index_label='subject')
    pd.DataFrame(xmain[p.ds],index=p.subjects,columns=[f'{i}-{j}' for i,j in PAIRS]).to_csv(OUT/'estimated_distances.csv',index_label='subject')
    pd.DataFrame(xmain[p.gs],index=[f'{i}-{j}' for i,j in PAIRS],columns=['group_distance']).to_csv(OUT/'group_distances.csv',index_label='pair')
    report['profile_mean']=v.mean(axis=0).tolist();report['profile_sd']=v.std(axis=0,ddof=1).tolist()
    fig,axs=plt.subplots(1,2,figsize=(9,3.8));mat=np.zeros((9,9))
    for a,(i,j) in zip(xmain[p.gs],PAIRS):mat[i-1,j-1]=mat[j-1,i-1]=a
    im=axs[0].imshow(mat,vmin=0,vmax=7,cmap='viridis');axs[0].set(xticks=range(9),yticks=range(9),xticklabels=range(1,10),yticklabels=range(1,10),xlabel='Color',ylabel='Color',title='Group distances');fig.colorbar(im,ax=axs[0],label='Rating points')
    axs[1].bar(np.arange(1,10),v.mean(axis=0),color=['#b74b4b' if z<0 else '#195D75' for z in v.mean(axis=0)]);axs[1].axhline(0,color='black',lw=.8);axs[1].set(xticks=range(1,10),xlabel='Color',ylabel='Mean fitted deviation (points)',title='Relative compression / expansion');save(fig,'profiles')
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
