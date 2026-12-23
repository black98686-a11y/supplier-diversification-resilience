
import importlib.util, sys, json
for name in ["config","disruption","model","evaluate"]:
    spec=importlib.util.spec_from_file_location("src."+name, "src/"+name+".py")
    mod=importlib.util.module_from_spec(spec); sys.modules["src."+name]=mod; spec.loader.exec_module(mod)
from src.config import Params, baseline_suppliers, replace
from src.disruption import generate
from src.model import solve
from src.evaluate import evaluate
import numpy as np
from collections import deque

P=Params(); sup=baseline_suppliers()
train=generate(sup, replace(P,S=60), S=60, seed=P.seed)
evalset=generate(sup, replace(P,S=3000), S=3000, seed=987654321)
N=len(sup); T=P.T

ARCH=dict(CN1=[0], CN1CN2=[0,1], CN1KR=[0,2], CN1KRTWUS=[0,2,3,5], ALL=[0,1,2,3,4,5])

def _cvar(c, alpha):
    c=np.sort(c); k=max(1,int(np.ceil((1-alpha)*len(c)))); return float(c[-k:].mean())

def myopic(arc):
    sol=solve(sup, replace(P,S=60), train, fix_support=arc, lam=0.0, eps=0.0)
    m=evaluate(sup, P, evalset, sol.w, sol.B, sol.R, sol.alpha)
    return dict(mean=float(m.mean_cost), cvar=float(m.cvar), fill=float(m.mean_fill), n=int(sol.alpha.sum()))

def clairvoyant(arc):
    return myopic(arc)

def lookahead(arc, H=6):
    m_my=solve(sup, replace(P,S=60), train, fix_support=arc, lam=0.0, eps=0.0)
    m_eval=evaluate(sup, P, evalset, m_my.w, m_my.B, m_my.R, m_my.alpha)
    median_idx=int(np.argsort(m_eval.cost)[len(m_eval.cost)//2])
    w_seq=np.zeros((T,N)); B_seq=np.zeros(T); R_seq=np.zeros(T)
    inv=np.full(1, float(m_my.B))
    lead=np.array([s.lead for s in sup])
    pipe=[deque([np.full(1, float(m_my.w[i])) for _ in range(int(lead[i]))]) for i in range(N)]
    for t in range(T):
        sol=solve(sup, replace(P,S=60), train, fix_support=arc, lam=0.0, eps=0.0, time_limit=120.0)
        if sol.status!='optimal' or sol.alpha.sum()<1:
            w_seq[t]=m_my.w.copy(); B_seq[t]=float(m_my.B); R_seq[t]=0.0
        else:
            w_seq[t]=sol.w.copy(); B_seq[t]=float(sol.B); R_seq[t]=float(sol.R)
        cap_ts=evalset.cap[median_idx, t, :]
        y=np.minimum(w_seq[t][None,:], cap_ts[None,:])
        e=np.minimum(np.minimum(P.flex*w_seq[t][None,:], cap_ts[None,:]-y),
                     np.maximum(w_seq[t][None,:]-y,0.0)+P.flex*w_seq[t][None,:])
        arrivals=np.zeros(1)
        for i in range(N):
            if t<int(lead[i]) and pipe[i]:
                arrivals+=pipe[i][0]; pipe[i].popleft()
        dem=evalset.dem[median_idx, t]
        avail=inv[0]+arrivals
        short=np.maximum(dem-avail,0.0)
        cap_e1=np.full(1, float(evalset.cap_e[median_idx,t]))
        short1=np.maximum(dem-avail,0.0)
        z=np.minimum.reduce([np.full(1,R_seq[t]), cap_e1, short1])
        avail=avail+z
        served=np.minimum(avail, dem)
        inv[0]=avail-served
        for i in range(N):
            l=evalset.lead[median_idx, t, i]
            a=t+int(l)
            if a<T:
                while len(pipe[i])< a-t:
                    pipe[i].append(np.full(1,0.0))
                pipe[i][a-t]+=float(y[0,i]+e[0,i])
    price=np.array([s.price for s in sup])
    c_lo=price*(1-np.array([s.discount for s in sup]))
    cbar=float(price.mean())
    c_spot=price*P.spot_premium
    c_e=P.c_e_mult*cbar
    cB=P.cB_mult*cbar*T/52.0
    qb=np.array([s.qb for s in sup])
    fs=float(T*(price@np.minimum(m_my.w, qb) + c_lo@np.maximum(m_my.w-qb,0.0))
             + np.array([s.fixed for s in sup])@(m_my.w>0).astype(int) + (cbar+cB)*float(m_my.B) + P.cR*0.0)
    inv_all=np.full(3000, float(m_my.B))
    pipe_all=[deque([np.full(3000, float(m_my.w[i])) for _ in range(int(lead[i]))]) for i in range(N)]
    total=np.zeros(3000)+fs
    for t in range(T):
        w_dec=w_seq[t]; B_dec=B_seq[t]; R_dec=R_seq[t]
        arrivals=np.zeros(3000)
        for i in range(N):
            if t<int(lead[i]) and pipe_all[i]:
                arrivals+=pipe_all[i][0]; pipe_all[i].popleft()
        cap_ts=evalset.cap[:,t,:]
        y=np.minimum(w_dec[None,:], cap_ts)
        e=np.minimum(np.minimum(P.flex*w_dec[None,:], cap_ts-y),
                     np.maximum(w_dec[None,:]-y,0.0)+P.flex*w_dec[None,:])
        total+=(c_spot[None,:]*e).sum(axis=1)
        for i in range(N):
            l=evalset.lead[:,t,i]
            for k in np.unique(l):
                a=t+int(k)
                if a<T:
                    mask=l==k
                    while len(pipe_all[i])< a-t:
                        pipe_all[i].append(np.zeros(3000))
                    pipe_all[i][a-t]+=np.where(mask, y[:,i]+e[:,i],0.0)
        dem=evalset.dem[:,t]
        avail=inv_all+arrivals
        short=np.maximum(dem-avail,0.0)
        cap_eT=evalset.cap_e[:,t]
        shortT=np.maximum(dem-avail,0.0)
        z=np.minimum.reduce([np.full(3000,R_dec), cap_eT, shortT])
        avail=avail+z
        served=np.minimum(avail,dem)
        inv_all=avail-served
        total+=c_e*z+P.h*inv_all+P.b*(dem-served)
    fill=float(served.sum()/np.maximum(evalset.dem.sum(),1e-9))
    return dict(mean=float(total.mean()), cvar=_cvar(total,0.95), fill=fill)

rows=[]
for name,arc in ARCH.items():
    my=myopic(arc); cl=clairvoyant(arc); lk6=lookahead(arc, H=6); lk12=lookahead(arc, H=12)
    row=dict(arc=name, n=my['n'],
             myopic_mean=round(my['mean']/1e6,2), myopic_cvar=round(my['cvar']/1e6,2), myopic_fill=round(my['fill'],3),
             clair_mean=round(cl['mean']/1e6,2), clair_cvar=round(cl['cvar']/1e6,2), clair_fill=round(cl['fill'],3),
             lk6_mean=round(lk6['mean']/1e6,2), lk6_cvar=round(lk6['cvar']/1e6,2), lk6_fill=round(lk6['fill'],3),
             lk12_mean=round(lk12['mean']/1e6,2), lk12_cvar=round(lk12['cvar']/1e6,2), lk12_fill=round(lk12['fill'],3))
    rows.append(row)
    print(json.dumps(row))
    
os.makedirs("results", exist_ok=True)
np.save("results/e_lookahead.npy", rows)
print("written results/e_lookahead.npy")
