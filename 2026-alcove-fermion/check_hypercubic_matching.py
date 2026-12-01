"""Control for the one-loop matching constant: the same C_h formula on the hypercubic Wilson fermion (r=1),
C_h = int_{[-pi,pi]^4} d^4k/(2pi)^4 [H(S) - chi H_c] + (log R^2 - 11/6)/(12 pi^2) - 7/(144 pi^2),
H(S) = Re tr[-1/2 S B S A S B S A] (E = D_12 = 0 for the cube). Target 2*l0f(Adams) = 0.01339199866."""
import numpy as np, sys
from scipy.integrate import quad
g=[np.array(x) for x in []]
s0=np.eye(2);sx=np.array([[0,1],[1,0]]);sy=np.array([[0,-1j],[1j,0]]);sz=np.diag([1,-1])
G=[np.kron(sx,sx),np.kron(sx,sy),np.kron(sx,sz),np.kron(sy,s0)]
G=np.array(G,complex)
R=np.pi/2
def Hpts(k):  # k: (n,4)
    c=np.cos(k); s=np.sin(k)
    M=(1-c).sum(1)
    D=M[:,None,None]*np.eye(4)+1j*np.einsum('nj,jab->nab',s,G)
    S=np.linalg.inv(D)
    B=s[:,0,None,None]*np.eye(4)+1j*c[:,0,None,None]*G[0]
    A=s[:,1,None,None]*np.eye(4)+1j*c[:,1,None,None]*G[1]
    X=S@B@S@A
    return -0.5*np.real(np.einsum('nab,nba->n',X,X))
def Hc(k):
    r2=(k**2).sum(1); d=r2
    out=np.where(r2<R**2,(1-r2/R**2)**3*(2/d**2-16*k[:,0]**2*k[:,1]**2/d**4),0.0)
    return out
def grid(N):
    h=np.pi/N; x=(np.arange(N)+0.5)*h   # positive orthant, integrand even in each k_i
    tot=0.0
    for a in x:
        kk=np.stack(np.meshgrid([a],x,x,x,indexing='ij'),-1).reshape(-1,4)
        tot+=np.sum(Hpts(kk)-Hc(kk))
    return tot*h**4*16/(2*np.pi)**4
const=(np.log(R**2)-11/6)/(12*np.pi**2)-7/(144*np.pi**2)
# check the radial constant numerically
for mu in [1e-3,1e-4]:
    f=lambda s:(1-s/R**2)**3*(2*s/(s+mu**2)**2-2*s**3/(3*(s+mu**2)**4))
    val=quad(f,0,R**2,points=[mu**2,10*mu**2,100*mu**2],limit=400)[0]/(16*np.pi**2)
    print("radial check mu",mu, val-np.log(1/mu**2)/(12*np.pi**2), "vs const",const)
res={}
for N in [int(a) for a in sys.argv[1].split(',')]:
    res[N]=grid(N)+const; print(N,res[N],flush=True)
Ns=sorted(res)
if len(Ns)>=2:
    a,b=Ns[-2],Ns[-1]
    print("linear extrapolation in 1/N:",(b*res[b]-a*res[a])/(b-a))
    if len(Ns)>=3:
        n1,n2,n3=Ns[-3:]; import numpy.linalg as la
        Am=np.array([[1,1/n,1/n**2] for n in (n1,n2,n3)]); print("quadratic extrap:",la.solve(Am,[res[n] for n in (n1,n2,n3)])[0])
print("target 2*l0f =",2*0.00669599933173308)
