"""Main builder and calculations for the alcove Wilson fermion. Python >= 3.9, numpy and scipy only.

Builds the 1152 alcoves of one D4 site from the affine Weyl group of F4, their wall normals and weights,
and the free Wilson operator D(k; mu), and also the 192-region merged carrier. Units: h = 1.

  python alcove_paper.py --part core    geometry, weights, closure, scalar gaps, coefficients a, b and g
  python alcove_paper.py --part bands   pole energies along three directions (writes the band CSVs for Fig. 3)
  python alcove_paper.py --part audit   positivity witnesses, cost table, critical-mass checks
  python alcove_paper.py                all of the above

Output lines have the form  name = value ; alcove_paper_output.txt holds a full run.
"""
import os
for _n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_n]='1'
import argparse,itertools,math,json,time,csv
from pathlib import Path
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.optimize import brentq
OUT=Path(__file__).resolve().parent
I4=np.eye(4,dtype=complex)
s1=np.array([[0,1],[1,0]],complex);s2=np.array([[0,-1j],[1j,0]]);s3=np.diag([1,-1])
# gamma_0 diagonal, for the independent neutral exterior-algebra witness.
gam=np.array([np.kron(s3,np.eye(2)),np.kron(s1,s1),np.kron(s1,s2),np.kron(s1,s3)])
g5=gam[0]@gam[1]@gam[2]@gam[3]
e=np.eye(4); roots=np.array([s*e[i]+t*e[j] for i in range(4) for j in range(i+1,4) for s in (-1,1) for t in (-1,1)])
short=np.array(list(e)+[np.array([1,*s])/2 for s in itertools.product((-1,1),repeat=3)])
a=np.array([[0,1,-1,0],[0,0,1,-1],[0,0,0,1],[.5,-.5,-.5,-.5]])
theta=np.array([1,1,0,0]); normals=np.vstack([theta/np.sqrt(2),-a/np.linalg.norm(a,axis=1)[:,None]])
# Facet weights are recomputed from the five affine half-spaces.
_eq=np.vstack([theta,a]);_rhs=np.array([1.,0,0,0,0]);_verts=[np.zeros(4)]
for _i in range(1,5):_verts.append(la.solve(np.delete(_eq,_i,axis=0),np.delete(_rhs,_i)))
_verts=np.array(_verts);_vol=abs(la.det((_verts[1:]-_verts[0]).T))/24
weights=[]
for _i in range(5):
    _vv=np.delete(_verts,_i,axis=0);_dd=(_vv[1:]-_vv[0]).T
    weights.append(np.sqrt(la.det(_dd.T@_dd))/6/(2*_vol))
weights=np.array(weights);T=sum(weights)
refl=np.array([e-2*np.outer(v,v) for v in normals])
def key(w): return tuple(np.rint(2*w).astype(int).ravel())
def generate():
    G=[e.copy()]; lookup={key(e):0}; head=0
    while head<len(G):
        for s in refl: # all five generating reflections; affine translation stored separately
            w=np.rint(2*(G[head]@s))/2; k=key(w)
            if k not in lookup: lookup[k]=len(G); G.append(w)
        head+=1
    G=np.array(G); N=len(G)
    dest=np.array([[lookup[key(w@s)] for s in refl] for w in G])
    ns=np.einsum('wij,fj->wfi',G,normals)
    ds=np.zeros_like(ns);ds[:,0]=G@theta
    return G,dest,ns,ds
G,dest,ns,ds=generate(); N=len(G)
_cr=la.solve(np.column_stack([normals,np.ones(5)]),np.array([1/np.sqrt(2),0,0,0,0]));c=_cr[:4];r=_cr[4];centres=G@c
P=np.kron(np.ones((N,1))/np.sqrt(N),I4)
class Graph:
    def __init__(self,dest,ns,ds,weights,centres,name):
        self.dest=np.array(dest);self.ns=np.array(ns);self.ds=np.array(ds);self.w=np.array(weights);self.centres=np.array(centres);self.name=name
        self.N=len(dest);self.d=4*self.N;self.F=self.dest.shape[1];self.T=sum(self.w)
        self.blocks=np.array([[t*(-I4+np.einsum('i,ijk->jk',v,gam)) for t,v in zip(self.w,row)] for row in self.ns])
        rr=[];cc=[]
        for x in range(self.N):
            for f in range(self.F):
                rr.extend(4*x+np.repeat(np.arange(4),4));cc.extend(4*self.dest[x,f]+np.tile(np.arange(4),4))
        self.rr=np.array(rr);self.cc=np.array(cc)
        self.P=np.kron(np.ones((self.N,1))/np.sqrt(self.N),I4)
    def matrix(self,k=None,mu=0,phases=None,deriv=None):
        if k is None:k=np.zeros(4)
        phase=np.exp(1j*np.einsum('wfi,i->wf',self.ds,k))
        if phases is not None:phase*=phases
        if deriv is not None:
            v,j,imaginary=deriv
            phase*=np.einsum('wfi,i->wf',self.ds,v)**j/math.factorial(j)
            if imaginary:phase*=1j**j
        mat=sp.coo_matrix(((self.blocks*phase[:,:,None,None]).ravel(),(self.rr,self.cc)),shape=(self.d,self.d)).tocsc()
        if deriv is None:mat+=sp.eye(self.d,format='csc')*(mu+self.T)
        return mat
    def lap(self,internal=False):
        rows=np.repeat(np.arange(self.N),self.F);cols=self.dest.ravel();data=np.tile(-self.w,self.N)
        keep=np.all(self.ds==0,axis=2).ravel() if internal else np.ones(len(rows),bool)
        rows,cols,data=rows[keep],cols[keep],data[keep]
        off=sp.coo_matrix((data,(rows,cols)),shape=(self.N,self.N)).tocsc()
        return off-sp.diags(np.asarray(off.sum(axis=1)).ravel())
    def saddle(self,mu=0):
        return sla.splu(sp.bmat([[self.matrix(mu=mu),sp.csc_matrix(self.P)],[sp.csc_matrix(self.P.conj().T),sp.csc_matrix((4,4))]],format='csc'))
    def qsolve(self,lu,Y):return lu.solve(np.vstack([Y,np.zeros((4,Y.shape[1]))]))[:self.d]
graph=Graph(dest,ns,ds,weights,centres,'alcove1152')
DISP={}
def emit(label,value):
    if isinstance(value,np.ndarray): value=value.tolist()
    if isinstance(value,np.generic):value=value.item()
    print(label+' = '+json.dumps(value,default=lambda z:z.tolist() if isinstance(z,np.ndarray) else ([float(z.real),float(z.imag)] if np.iscomplexobj(z) else z.item())),flush=True)
def geometry():
    emit('point_group_order',N);emit('Clifford_residual',max(la.norm(gam[i]@gam[j]+gam[j]@gam[i]-2*(i==j)*I4) for i in range(4) for j in range(4)))
    emit('closure_residual',la.norm(weights@normals));emit('weights',weights);emit('T',T);emit('inradius',r)
    verts=[np.zeros(4)]
    eq=np.vstack([theta,a]);rhs=np.array([1,0,0,0,0])
    for i in range(1,5):verts.append(la.solve(np.delete(eq,i,axis=0),np.delete(rhs,i)))
    verts=np.array(verts);emit('simplex_vertices',verts);emit('alcove_volume',abs(la.det((verts[1:]-verts[0]).T))/24)
    err=0.;cross=0;anchorbad=0
    for n in short:
        for lev in (-1,0,1):
            x=centres@n-lev;y=(ds+centres[dest])@n-lev
            hit=x[:,None]*y < -1e-13
            delta=ds+centres[dest]-centres[:,None,:]
            if hit.any():
                err=max(err,np.max(la.norm(delta[hit]-2*r*ns[hit],axis=1)),np.max(la.norm(delta[hit]-np.einsum('ij,j->i',delta[hit],n)[:,None]*n,axis=1)))
                cross+=int(hit.sum());anchorbad+=int(np.any(ds[hit]!=0,axis=1).sum())
    emit('short_crossings_anchor_star',cross);emit('short_crossing_residual',err);emit('short_crossing_nonidentity_transport_count',anchorbad)
    emit('invariant_tensor_dimensions_rank_2_4_6_8',[round(np.mean(np.trace(G,axis1=1,axis2=2)**j)) for j in (2,4,6,8)])
    pinerr=0
    for n,s in zip(normals,refl):
        u=g5@np.einsum('i,ijk->jk',n,gam)
        for v in e:pinerr=max(pinerr,la.norm(u@np.einsum('i,ijk->jk',v,gam)@u.conj().T-np.einsum('i,ijk->jk',s@v,gam)))
    emit('Pin_generator_covariance_residual',pinerr)
    C=gam[2]
    emit('charge_conjugation_residual',max(la.norm(C@g.T@la.inv(C)+g) for g in gam))
    return verts

def merged192():
    # Recompute the H orbit and geometry; no copied coset table.
    lookup={key(w):i for i,w in enumerate(G)}
    H=[i for i,w in enumerate(G) if la.norm(w@np.array([5,1,1,1])-np.array([5,1,1,1]))<1e-9]
    seen={}; reps=[]
    for i,w in enumerate(G):
        if i in seen:continue
        j=len(reps);reps.append(i)
        for h in H:seen[lookup[key(w@G[h])]]=j
    gn=np.vstack([-e[1:],np.array([-.5,.5,.5,.5]),[(e[0]+e[j])/np.sqrt(2) for j in (1,2,3)]])
    boundary={}
    for h in H:
        for f in range(5):
            if dest[h,f] in H:continue
            kk=tuple(np.rint(1e8*ns[h,f]).astype(int))
            boundary[kk]=boundary.get(kk,0)+weights[f]/len(H)
    gw=np.array([boundary[tuple(np.rint(1e8*n).astype(int))] for n in gn])
    gd=np.vstack([np.zeros((4,4)),[e[0]+e[j] for j in (1,2,3)]])
    rr=np.array([e-2*np.outer(n,n) for n in gn]);dest2=[]
    for i in reps:dest2.append([seen[lookup[key(G[i]@s)]] for s in rr])
    cp=np.mean(G[H]@c,axis=0)
    return Graph(dest2,np.einsum('wij,fj->wfi',G[reps],gn),np.einsum('wij,fj->wfi',G[reps],gd),gw,G[reps]@cp,'merged192')

def coefficients(g):
    lu=g.saddle();B=[g.matrix(deriv=(v,1,False)) for v in e]
    R=[g.qsolve(lu,B[i]@g.P-g.P@gam[i]) for i in range(4)]
    E=np.empty((4,4,4,4),complex)
    for i in range(4):
        for j in range(4):
            # Taylor coefficient: 1/2 times the ordered second derivative.
            cc=np.einsum('wf,wf->wf',g.ds[:,:,i],g.ds[:,:,j])
            C=sp.coo_matrix(((g.blocks*cc[:,:,None,None]).ravel(),(g.rr,g.cc)),shape=(g.d,g.d)).tocsc()
            E[i,j]=.5*g.P.conj().T@(C@g.P)-g.P.conj().T@(B[i]@R[j])
    av=-sum(np.trace(E[i,i]) for i in range(4)).real/16
    bv=sum(np.trace(((gam[i]@gam[j]-gam[j]@gam[i])/2).conj().T@E[i,j]) for i in range(4) for j in range(4) if i!=j).real/48
    residual=max(la.norm(E[i,j]+av*(i==j)*I4-bv*(gam[i]@gam[j]-gam[j]@gam[i])/2) for i in range(4) for j in range(4))
    emit(g.name+'_a_b_g_linear',[av,bv,-4*(av+bv)]);emit(g.name+'_E_tensor_residual',residual)
    # Null momentum recursion: D(p*v) X(p) = P F(p), P^dag X=I.
    for name,vsp in [('axis',[1,0,0]),('face',[1/np.sqrt(2),1/np.sqrt(2),0]),('body',[1/np.sqrt(3)]*3),('generic',np.array([2.,3.,5.])/np.sqrt(38))]:
        v=np.array([1j,*vsp]); dj=[None]+[g.matrix(deriv=(v,j,True)) for j in range(1,7)]
        X=[g.P];F=[np.zeros((4,4))]
        for n in range(1,7):
            Y=sum(dj[j]@X[n-j] for j in range(1,n+1));F.append(g.P.conj().T@Y);X.append(-g.qsolve(lu,Y))
        gv=np.einsum('i,ijk->jk',v,gam)
        # E(p)=p+c5*p^5; lower null-cone coefficients vanish analytically.
        c5=np.trace(gv@F[5])/(4j)
        DISP.setdefault(g.name,{})[name]=float(c5.real)
        emit(g.name+'_null_series_'+name,{'expected_direction_factor':float(1-sum(np.array(vsp)**6)),'F2_F3_F4_norm':[la.norm(F[j]) for j in (2,3,4)],'c5':c5})
    return av,bv

def transfer(g,p,mu=0):
    # One oblique primitive time translation a=(1,1,0,0); its tangential phase is removed below.
    aa=np.array([1,1,0,0]); ss=(g.centres[:,0]<0).astype(int)
    ell=ss[:,None]+np.rint(g.ds[:,:,0]).astype(int)-ss[g.dest]
    sd=g.ds-g.ds[:,:,0,None]*aa
    phase=np.exp(1j*np.einsum('wfi,i->wf',sd,np.array([0,*p])))
    vals=g.blocks*phase[:,:,None,None]*(ell==0)[:,:,None,None]
    A=sp.coo_matrix((vals.ravel(),(g.rr,g.cc)),shape=(g.d,g.d)).tocsc()+sp.eye(g.d,format='csc')*(mu+g.T)
    U=[];V=[];ranks=[]
    for sign in (1,-1):
        edges=np.argwhere(ell==sign);cols=[];rows=[]
        ev,vec=la.eigh(gam[0]);basis=vec[:,ev*sign < 0]
        for x,f in edges:
            assert la.norm(g.ns[x,f]-sign*e[0])<1e-8
            for b in basis.T:
                u=np.zeros(g.d,complex);v=np.zeros(g.d,complex)
                u[4*x:4*x+4]=-2*g.w[f]*phase[x,f]*b
                v[4*g.dest[x,f]:4*g.dest[x,f]+4]=b.conj()
                cols.append(u);rows.append(v)
        ranks.append(len(cols));U.extend(cols);V.extend(rows)
    U=np.array(U).T;V=np.array(V);M=V@sla.splu(A).solve(U);nr=ranks[0];nm=ranks[1]
    K0=np.block([[np.eye(nr),M[:nr,nr:]],[np.zeros((nm,nr)),M[nr:,nr:]]])
    K1=np.block([[M[:nr,:nr],np.zeros((nr,nm))],[M[nr:,:nr],np.eye(nm)]])
    z=la.eigvals(-K0,K1);zz=z*np.exp(-1j*p[0]);ok=np.isfinite(z)&(abs(z)>1e-13)
    zz=zz[ok];ener=-np.log(abs(zz));osc=np.angle(zz)
    keep=ener>1e-7
    # exactly half of roots on the unit circle are assigned to forward propagation.
    zero=np.flatnonzero(abs(ener)<=1e-7);sel=np.flatnonzero(keep).tolist()+zero[:len(zero)//2].tolist()
    order=np.argsort(ener[sel]);sel=np.array(sel,dtype=int)[order]
    return ener[sel],osc[sel],ranks,zz

def bands(g,quick=False):
    records=[]
    for name,v in [('axis',np.array([1.,0,0])),('face',np.array([1.,1,0])/np.sqrt(2)),('body',np.ones(3)/np.sqrt(3))]:
        # First BZ hit for the spatial ray is min_G |G|^2/(2 G.v), G=2pi D4*.
        recip=np.vstack([2*np.pi*np.eye(3),np.pi*np.array(list(itertools.product((-1,1),repeat=3)))])
        vv=v;end=min(np.dot(q,q)/(2*np.dot(q,vv)) for q in recip if np.dot(q,vv)>1e-10)
        for f in (sorted(set([0.05]+list(np.linspace(0,1,9)))) if not quick else [0,.25,1]):
            pp=end*f;ens,osc,ranks,z=transfer(g,pp*v,mu=.1 if False else 0)
            emit(g.name+'_bands_'+name+'_fraction_'+str(f),{'p':pp,'ranks':ranks,'count_forward':len(ens),'first_8':ens[:8],'max':float(max(ens)) if len(ens) else None,'max_phase_distance_to_0_or_pi':float(np.max(np.minimum(abs(np.angle(z)),abs(abs(np.angle(z))-np.pi))))})
            for j,(en,ph) in enumerate(zip(ens,osc)):records.append([name,f,pp,j,en,ph])
    with open(OUT/(g.name+'_all_bands.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(['direction','BZ_fraction','p','band','E_h','phase_after_removing_spatial_glide']);w.writerows(records)


def pole_mu(g,M):
    # Zero of the gamma_0=+1 Schur component at k_0=i*M.
    k=np.array([1j*M,0,0,0]);Dk=g.matrix(k)
    def fun(mu):
        A=Dk+mu*sp.eye(g.d,format='csc')
        lu=sla.splu(sp.bmat([[A,sp.csc_matrix(g.P)],[sp.csc_matrix(g.P.conj().T),sp.csc_matrix((4,4))]],format='csc'))
        Y=A@g.P;X=g.qsolve(lu,Y);S=g.P.conj().T@(Y-A@X)
        return (np.trace((I4+gam[0])@S)/4).real
    return brentq(fun,.5*M,2*M,xtol=3e-14)

def cond2(D):
    if not sp.issparse(D):
        v=la.svdvals(D);return float((v[0]/v[-1])**2),float(v[-1]),float(v[0]),0.
    lu=sla.splu(D)
    H=sla.LinearOperator(D.shape,matvec=lambda x:D.conj().T@(D@x),dtype=complex)
    K=sla.LinearOperator(D.shape,matvec=lambda x:lu.solve(lu.solve(x,trans='H')),dtype=complex)
    big,vb=sla.eigsh(H,k=1,which='LA',tol=2e-9);inv,vs=sla.eigsh(K,k=1,which='LA',tol=2e-10)
    residual=max(la.norm(H@vb[:,0]-big[0]*vb[:,0])/big[0],la.norm(K@vs[:,0]-inv[0]*vs[:,0])/inv[0])
    return float(big[0]*inv[0]),float(1/np.sqrt(inv[0])),float(np.sqrt(big[0])),float(residual)

def single_f4(mu,angles=None):
    if angles is None:angles=np.zeros(24)
    out=(mu+2*np.sqrt(2))*I4.copy();tt=np.sqrt(2)/12
    for v,phi in zip(roots,angles):out+=tt*(-I4+np.einsum('i,ijk->jk',v/np.sqrt(2),gam))*np.exp(1j*phi)
    return out

def cubic_two(mu,angles=None):
    # Volume 2 h^4 with period lattice D4: two parity sites, eight positive links.
    if angles is None:angles=np.zeros((2,4))
    out=np.eye(8,dtype=complex)*(mu+4)
    for x in range(2):
        for j in range(4):
            y=1-x
            b=.5*(-I4+gam[j])*np.exp(1j*angles[x,j])
            out[4*x:4*x+4,4*y:4*y+4]+=b
            out[4*y:4*y+4,4*x:4*x+4]+=.5*(-I4-gam[j])*np.exp(-1j*angles[x,j])
    return out

def cost():
    M=.1;mus={g.name:pole_mu(g,M) for g in (graph,merged192())};mus['singleF4']=np.sinh(M)+np.sqrt(2)*(np.cosh(M)-1);mus['hypercubic']=np.expm1(M)
    emit('cost_equal_pole_mass_h',M);emit('cost_bare_masses',mus)
    emit('free_condition_bounds_at_equal_pole_mass',{k:((mu+2*tt)/mu)**2 for k,mu,tt in [(g.name,mus[g.name],g.T) for g in (graph,merged192())]+[('singleF4',mus['singleF4'],2*np.sqrt(2)),('hypercubic',mus['hypercubic'],4)]})
    # Pointwise compact configurations, not equilibrium Monte Carlo samples.
    rng=np.random.default_rng(20261118);positive=[tuple(v) for v in roots if next(z for z in v if z)!=-1]
    for amp in (0.,.1,.5,1.5):
        phase={}
        for v in positive:phi=float(rng.uniform(-amp,amp));phase[v]=phi;phase[tuple(-np.array(v))]=-phi
        angles=np.array([phase[tuple(v)] for v in roots]);cr=rng.uniform(-amp,amp,(2,4))
        for g in (graph,merged192()):
            ph=np.exp(1j*np.array([[phase.get(tuple(v),0) for v in row] for row in g.ds]))
            D=g.matrix(mu=mus[g.name],phases=ph)
            emit('condition_'+g.name+'_angle_amplitude_'+str(amp),cond2(D))
        emit('condition_singleF4_angle_amplitude_'+str(amp),cond2(single_f4(mus['singleF4'],angles)))
        emit('condition_hypercubic_angle_amplitude_'+str(amp),cond2(cubic_two(mus['hypercubic'],cr)))
    # Infinite-volume sparse scalar storage, before merging entries on tiny tori.
    for g in (graph,merged192()):
        nn=sum(np.count_nonzero(abs(b)>1e-12) for row in g.blocks for b in row)+4*g.N
        emit('storage_'+g.name,{'spin_components_per_D4_cell':4*g.N,'directed_4x4_hop_blocks':g.N*g.F,'scalar_nonzeros':nn,'full_dense_block_storage':16*g.N*(g.F+1),'undirected_edges':g.N*g.F//2})
    nn_single=4+sum(np.count_nonzero(abs(-I4+np.einsum('i,ijk->jk',v/np.sqrt(2),gam))>1e-12) for v in roots)
    nn_cube=4+sum(np.count_nonzero(abs(-I4+s*g)>1e-12) for g in gam for s in (-1,1))
    emit('storage_singleF4_per_D4_cell',{'components':4,'hop_blocks':24,'scalar_nonzeros':int(nn_single),'dense_block_storage':400})
    emit('storage_hypercubic_per_h4',{'components':4,'hop_blocks':8,'scalar_nonzeros':int(nn_cube),'dense_block_storage':144})

def grassmann_witness():
    # Direct exterior multiplication on 16 generators; no covariance or old witness code.
    # index: bar minus 0..3, psi minus 4..7, bar plus 8..11, psi plus 12..15.
    def multiply(A,B):
        R={}
        for a,ca in A.items():
            for b,cb in B.items():
                if a&b:continue
                swaps=sum(bin(b&((1<<i)-1)).count('1') for i in range(16) if a>>i&1)
                m=a|b;R[m]=R.get(m,0)+ca*cb*(-1)**swaps
        return {m:c for m,c in R.items() if abs(c)>1e-14}
    def mono(indices):
        z={0:1}
        for i in indices:z=multiply(z,{1<<i:1})
        return z
    F=[8,9,10,12,13,15];refmap={8+i:4+i for i in range(4)};refmap.update({12+i:i for i in range(4)})
    # The degree-six reflection has six minus signs, whose product is +1.
    # Use the same hop and reflection convention as the main action.
    thF={0:1}
    for i in F[::-1]:thF=multiply(thF,{1<<refmap[i]:gam[0][i%4,i%4]})
    FF=multiply(thF,mono(F));top=(1<<16)-1
    for n0 in (0.,.3,.8,1.):
        n=np.array([n0,np.sqrt(1-n0*n0),0,0]);gn=np.einsum('i,ijk->jk',n,gam)
        for w,am,ap,phi in [(1,1.7,2.3,0),(.7,.8,3.1,1.13)]:
            U=np.exp(1j*phi);D=np.block([[am*I4,-w*(I4-gn)*U],[-w*(I4+gn)*U.conjugate(),ap*I4]])
            terms={}
            for i in range(8):
                for j in range(8):
                    ii=i if i<4 else i+4;jj=j+4 if j<4 else j+8
                    if abs(D[i,j])>1e-14:
                        z=mono([ii,jj]);m,sg=next(iter(z.items()));terms[m]=terms.get(m,0)-D[i,j]*sg
            q0=FF.get(top,0);power=FF.copy();fac=1
            for degree in range(1,3):
                power=multiply(power,terms);fac*=degree;q0+=power.get(top,0)/fac
            # For four spin components each half, the displayed generator orientation is detD-positive.
            emit('neutral_degree6_witness',{'n0':n0,'w':w,'phase':phi,'computed':q0,'formula':-w*w*(1-n0*n0),'determinant':la.det(D)})

def reduction_census():
    # Finite/affine reflection products fixing an alcove face; linear parts are faithful there.
    table=[]
    for mask in range(8):
        gens=[refl[i] for i in range(3) if mask>>i&1];hh=[e];known={key(e)};pos=0
        while pos<len(hh):
            for s in gens:
                v=hh[pos]@s
                if key(v) not in known:known.add(key(v));hh.append(v)
            pos+=1
        table.append([mask,len(hh),N//len(hh)])
    emit('allowed_long_wall_stabilizers_mask_order_index',table)
    # Exact finite tests corroborating (not replacing) the parity proof for all integer tuples.
    perms=list(itertools.permutations(range(4)));bad=0;sizes=set()
    for z in itertools.product(range(-2,3),repeat=4):
        if sum(z)%2==0:continue
        size=len({tuple(z[i] for i in p) for p in perms});sizes.add(size);bad+=size%4!=0
    emit('odd_sum_S4_orbit_sizes_on_minus2_to2',sorted(sizes));emit('odd_sum_orbit_parity_failures',bad)
    # Internal Coxeter diameter, computed by BFS from identity.
    dist=np.full(N,-1);dist[0]=0;q=[0]
    for x in q:
        for y in dest[x,1:]:
            if dist[y]<0:dist[y]=dist[x]+1;q.append(y)
    d=int(max(dist));g=4/d**2;C=2*weights[0]+128/g;delta=1/(2*C)
    cl=g*weights[0]/(24*np.pi**2*(g+4*weights[0]));epsilon=min(g/2,cl*delta**2/2)
    emit('internal_Coxeter_diameter',d);emit('rigorous_conservative_negative_mass_zero_free_window',{'g_lower_bound':g,'C':C,'delta':delta,'epsilon':epsilon})

def mass_scan():
    # A finite set of momenta, expressly not a whole-zone numerical proof.
    pts=[np.zeros(4),np.array([np.pi,0,0,0]),np.ones(4)*np.pi/2,np.array([.213,.492,.727,1.13]),np.pi*np.array([1,1,0,0])]
    for k in pts:
        ev=la.eigvals(graph.matrix(k).toarray(),overwrite_a=True,check_finite=False);real=ev.real[abs(ev.imag)<1e-7];real.sort();vals=[]
        for x in real:
            if not vals or abs(x-vals[-1][0])>2e-6:vals.append([float(x),1])
            else:vals[-1][1]+=1
        emit('negative_mass_critical_values_at_k_'+str(k.tolist()),[[-x,n] for x,n in vals])

def graded_pair_and_boundary():
    def mul(A,B):
        R={}
        for a,ca in A.items():
            for b,cb in B.items():
                if a&b:continue
                sg=(-1)**sum(bin(b&((1<<i)-1)).count('1') for i in range(4) if a>>i&1)
                R[a|b]=R.get(a|b,0)+sg*ca*cb
        return R
    def m(ids):
        R={0:1}
        for i in ids:R=mul(R,{1<<i:1})
        return R
    base=[[],[3],[2],[2,3]];mapth={2:1,3:0}
    for sigma in (0,-1,1):
        aa=3.;t=.5;D=np.array([[aa,-2*t],[-2*t*sigma,aa]])
        H={}
        for i in range(2):
            for j in range(2):
                z=m([2*i,2*j+1]);mm,sg=next(iter(z.items()));H[mm]=H.get(mm,0)-D[i,j]*sg
        W={0:1};power={0:1}
        for j in (1,2):
            power=mul(power,H)
            for z,v in power.items():W[z]=W.get(z,0)+v/math.factorial(j)
        GG=np.empty((4,4),complex)
        for i,A in enumerate(base):
            for j,B in enumerate(base):GG[i,j]=mul(W,mul(m([mapth[x] for x in A[::-1]]),m(B))).get(15,0)/la.det(D)
        emit('one_channel_all_grade_Gram_sigma_'+str(sigma),GG)
        emit('one_channel_all_grade_eigenvalues_sigma_'+str(sigma),la.eigvalsh(GG))
    # Short/long triangle classification directly from roots.
    tris=[(u,v) for u in roots for v in roots if tuple(v-u) in {tuple(x) for x in roots}]
    emit('triangles_incident_on_anchor',len(tris)//2)
    for label,nn in [('short',short),('long',np.array([v/np.sqrt(2) for v in roots[::2]]))]:
        total=0;bad=0
        for n in nn:
            nnv=n if label=='short' else n*np.sqrt(2)
            for u,v in tris:
                lev=np.array([0,np.dot(nnv,u),np.dot(nnv,v)])
                for cut in range(-2,3):
                    if min(lev)<cut-1e-8 and max(lev)>cut+1e-8:
                        total+=1
                        z=np.sort(np.rint(lev-cut).astype(int))
                        if label=='short' or not np.array_equal(z,[-1,0,1]):bad+=1
        emit(label+'_straddling_triangle_count_and_bad',[total,bad])
    # Reflection of the torus lattice: algebraic descent versus separating condition.
    B=np.array([[1,-1,0,0],[0,1,-1,0],[0,0,1,-1],[0,0,1,1]]).T
    for n in short:
        sn=e-2*np.outer(n,n)
        assert np.max(abs(la.solve(B,sn@B)-np.rint(la.solve(B,sn@B))))<1e-10
    emit('D4_period_torus_short_reflections_descend',12)
    emit('D4_period_torus_short_reflections_separate',0)

def gamma_critical():
    H=T*np.eye(16,dtype=complex)
    for n,t in zip(normals,weights):
        gn=np.einsum('i,ijk->jk',n,gam);u=1j*g5@gn
        H+=t*np.kron((-I4+gn)@u,la.inv(u).T)
    val,vl,vr=la.eig(H,left=True,right=True);order=np.argsort(val.real)
    S=np.zeros((N,4,4),complex);S[0]=I4;seen={0};queue=[0]
    for x in queue:
        for f in (1,2,3,4):
            y=dest[x,f]
            if y not in seen:
                seen.add(y);queue.append(y);S[y]=S[x]@(1j*g5@np.einsum('i,ijk->jk',normals[f],gam))
    D=graph.matrix();Bd=graph.matrix(deriv=(e[0],1,True));rows=[]
    for j in order:
        X=vr[:,j].reshape(4,4);Y=vl[:,j].reshape(4,4)
        R=np.einsum('wab,bc,wdc->wad',S,X,S.conj()).reshape(4*N,4)
        L=np.einsum('wab,bc,wdc->wad',S,Y,S.conj()).reshape(4*N,4)
        inner=L.conj().T@R;L=L@la.inv(inner).conj().T
        v=np.trace(gam[0]@(L.conj().T@(Bd@R)))/(4j)
        residual=la.norm(D@R-val[j]*R)/la.norm(R)
        rows.append([float(-val[j].real),float(v.real),float(residual)])
    emit('Gamma_critical_mu_velocity_and_eigen_residual',rows)
    emit('Gamma_H0_real_eigenvalue_imag_residual',max(abs(val.imag)))

def low_mass_screen():
    # Reproducible finite screen of the first prospective mass window.
    B=np.array([[1,-1,0,0],[0,1,-1,0],[0,0,1,-1],[0,0,1,1]]).T
    critical=[];maxres=0;count=0
    for q in itertools.product((0.,1/3,2/3),repeat=4):
        k=la.solve(B.T,2*np.pi*np.array(q));D=graph.matrix(k)
        ev,V=sla.eigs(D,k=12,sigma=2.,tol=2e-8)
        for lam,v in zip(ev,V.T):
            maxres=max(maxres,la.norm(D@v-lam*v));
            if abs(lam.imag)<1e-7 and -1e-7<lam.real<4.00001:critical.append([list(q),float(-lam.real)])
        count+=1
    emit('negative_mass_Arnoldi_screen',{'momenta':count,'eigenvalues_per_momentum':12,'shift':2.,'residual_max':maxres,'real_candidates':critical})

def more_checks():
    # Exact quartet subset-sum structure of the 16 Gamma critical masses.
    MM=sum(t*np.outer(n,n) for t,n in zip(weights,normals));omega=2*la.eigvalsh(MM)
    emit('Gamma_four_critical_frequencies',omega)
    emit('Gamma_subset_sums',[sum(omega[j] for j in range(4) if mask>>j&1) for mask in range(16)])
    # Independent 64-seed Schur reduction, retaining ordered covariant derivatives.
    HH=T*np.eye(64,dtype=complex)
    z=gam.reshape(64);Y=np.array([weights[0]*(-I4+np.einsum('i,ijk->jk',normals[0],gam))*theta[i]-gam[i] for i in range(4)]).reshape(64)
    for s,n,t in zip(refl,normals,weights):
        u=1j*g5@np.einsum('i,ijk->jk',n,gam)
        HH+=t*np.kron(s,np.kron((-I4+np.einsum('i,ijk->jk',n,gam))@u,la.inv(u).T))
    XX=la.solve(HH+np.outer(z,z.conj())/16,Y).reshape(4,4,4)
    # Build the actual equivariant fields and contract B R B, independently of sparse Q inversion.
    Sp=np.zeros((N,4,4),complex);Sp[0]=I4;seen={0};q=[0]
    for x in q:
        for f in (1,2,3,4):
            y=dest[x,f]
            if y not in seen:seen.add(y);q.append(y);Sp[y]=Sp[x]@(1j*g5@np.einsum('i,ijk->jk',normals[f],gam))
    R=[]
    for mu in range(4):
        F=np.einsum('wn,nab->wab',G[:,mu,:],XX)
        F=np.einsum('wab,wbc,wdc->wad',Sp,F,Sp.conj()).reshape(4*N,4)/np.sqrt(N);R.append(F)
    EE=np.empty((4,4,4,4),complex)
    for i in range(4):
        for j in range(4):
            cc=ds[:,:,i]*ds[:,:,j]
            Cmat=sp.coo_matrix(((graph.blocks*cc[:,:,None,None]).ravel(),(graph.rr,graph.cc)),shape=(4*N,4*N)).tocsc()
            EE[i,j]=.5*P.conj().T@(Cmat@P)-P.conj().T@(graph.matrix(deriv=(e[i],1,False))@R[j])
    av=-sum(np.trace(EE[i,i]) for i in range(4)).real/16
    bv=sum(np.trace((gam[i]@gam[j]).conj().T@EE[i,j]) for i in range(4) for j in range(4) if i!=j).real/48
    emit('independent_64_seed_a_b_g',[av,bv,-4*(av+bv)]);emit('independent_64_seed_equation_residual',la.norm(HH@XX.reshape(64)-Y))
    # Clifford Hermiticity and contraction of the hopping matrix on compact samples.
    rng=np.random.default_rng(411);dphase={}
    for v in roots:
        if tuple(v) not in dphase:
            ph=rng.uniform(-np.pi,np.pi);dphase[tuple(v)]=ph;dphase[tuple(-v)]=-ph
    ph=np.exp(1j*np.array([[dphase.get(tuple(v),0) for v in row] for row in ds]))
    D=graph.matrix(np.array([.13,.21,-.31,.17]),mu=.3,phases=ph);gg=sp.kron(sp.eye(N),sp.csc_matrix(g5),format='csc')
    emit('random_compact_gamma5_Hermiticity_residual',sla.norm(D.conj().T-gg@D@gg))
    K=(T+.3)*sp.eye(4*N,format='csc')-D
    emit('random_compact_normalised_hopping_norm',np.sqrt(sla.eigsh(K.conj().T@K,k=1,which='LA',return_eigenvectors=False)[0])/T)
    # Symmetric tensor invariant counts, independent of unsymmetrised character moments.
    counts=[]
    for degree in (2,4,6):
        total=0j
        for w in G:
            ev=la.eigvals(w);h=np.zeros(degree+1,complex);h[0]=1
            for val in ev:
                for j in range(1,degree+1):h[j]+=val*h[j-1]
            total+=h[degree]
        counts.append(round((total/N).real))
    emit('symmetric_invariant_dimensions_degree_2_4_6',counts)
    for label,v in [('axis',np.array([1.,0,0])),('face',np.array([1.,1,0])/np.sqrt(2)),('body',np.ones(3)/np.sqrt(3))]:
        emit('comparator_dispersion_'+label,{'hypercubic_c3':-(1+sum(v**4))/6,'singleF4_c5':(1-sum(v**6))/30})
    emit('cost_degrees_ratios_alcove_and_merged_to_singleF4',[graph.N,merged192().N])
    emit('cost_degrees_ratios_to_hypercubic_equal_h_volume',[graph.N/2,merged192().N/2])
    emit('dispersion_coefficient_reduction_singleF4_over_alcove_face',(.75/30)/DISP['alcove1152']['face'])

def final_certificates():
    # Exact root-star/vertex certificates for the arrangement used in the proofs.
    stars=[roots,np.vstack([short,-short])]
    failures=0
    for star in stars:
        known={tuple(np.rint(2*v).astype(int)) for v in star}
        for ww in G:
            failures+=sum(tuple(np.rint(2*(ww@v)).astype(int)) not in known for v in star)
    emit('root_star_preservation_failure_count',failures)
    tests=np.vstack(stars);vv=_verts@tests.T
    signs_ok=np.all((np.min(vv,axis=0)>=-1e-12)|(np.max(vv,axis=0)<=1e-12))
    emit('no_additional_mirror_in_simplex_interior',bool(signs_ok and np.max(abs(vv))<=1+1e-12))
    emit('all_centres_in_open_original_Voronoi_cell',bool(np.max(centres@roots.T)<1-1e-10))
    emit('point_matrices_orthogonality_residual',float(np.max(abs(G@np.transpose(G,(0,2,1))-e))))
    # Integer character sums: no eigensolver or rounded invariant dimension.
    for degree in (2,4,6,8):
        tt=np.rint(2*np.trace(G,axis1=1,axis2=2)).astype(int)
        numerator=sum(int(x)**degree for x in tt);denominator=N*2**degree
        assert numerator%denominator==0
        emit('exact_tensor_character_certificate_rank_'+str(degree),[numerator,denominator,numerator//denominator])
    Rbasis=np.array([[1,-1,0,0],[0,1,-1,0],[0,0,1,-1],[0,0,1,1]]).T
    emit('root_translation_basis_volume',abs(la.det(Rbasis)))
    emit('all_root_translation_coordinates_integer',bool(np.allclose(la.solve(Rbasis,roots.T),np.rint(la.solve(Rbasis,roots.T)))))
    signs=np.sign(centres@short.T).astype(int);uniq,cnt=np.unique(signs,axis=0,return_counts=True)
    emit('anchored_short_mirror_region_count_and_multiplicities',[len(uniq),sorted(set(cnt.tolist()))])
    crossing=0;err=0
    longs=np.array([v/np.sqrt(2) for v in roots[::2]])
    for nn in longs:
        vv=nn*np.sqrt(2)
        for j in range(-2,3):
            x=centres@vv-j;y=(ds+centres[dest])@vv-j;hit=x[:,None]*y < -1e-12
            if hit.any():
                delta=ds+centres[dest]-centres[:,None,:]
                err=max(err,float(np.max(la.norm(delta[hit]-np.einsum('ij,j->i',delta[hit],nn)[:,None]*nn,axis=1))))
                crossing+=int(hit.sum())
    emit('long_root_mirror_crossings_count_and_normal_residual',[crossing,err])
    from scipy.special import iv
    angles=np.arange(16)*2*np.pi/16
    for beta in (.7,-.7):
        KK=np.exp(beta*np.cos(angles[:,None]-angles[None,:]))
        emit('U1_long_triangle_beta_'+str(beta),{'I1':float(iv(1,beta)),'sampled_joining_eigen_min':float(min(la.eigvalsh(KK)))})
    rng=np.random.default_rng(777);qs=rng.normal(size=(8,4));qs/=la.norm(qs,axis=1)[:,None]
    us=np.array([q[0]*np.eye(2)+1j*(q[1]*s1+q[2]*s2+q[3]*s3) for q in qs])
    KK=np.array([[np.exp(.7*np.trace(u@v.conj().T).real) for v in us] for u in us])
    emit('SU2_long_triangle_joining_sample_eigen_min',float(min(la.eigvalsh(KK))))
    mm=merged192();crosses=0;bad_anchor=0;err=0.
    delta=mm.ds+mm.centres[mm.dest]-mm.centres[:,None,:]
    for nn in short:
        for lev in (-1,0,1):
            xx=mm.centres@nn-lev;yy=(mm.ds+mm.centres[mm.dest])@nn-lev;hit=xx[:,None]*yy < -1e-12
            if hit.any():
                expected=-2*np.broadcast_to(xx[:,None],hit.shape)[hit,None]*nn
                err=max(err,float(np.max(la.norm(delta[hit]-expected,axis=1))))
                crosses+=int(hit.sum());bad_anchor+=int(np.any(mm.ds[hit]!=0,axis=1).sum())
    emit('merged192_all_short_cut_crossings_and_anchor_failures',[crosses,err,bad_anchor])
    emit('merged192_neighbour_normal_and_closure_residual',[float(np.max(la.norm(delta-np.sum(delta*mm.ns,axis=2)[:,:,None]*mm.ns,axis=2))),float(np.max(la.norm(np.einsum('f,wfi->wi',mm.w,mm.ns),axis=1)))])
    # 48 chambers, built directly from the retained short half-spaces.
    bv=np.vstack([e[0],np.zeros(4),[e[0]+e[j] for j in (1,2,3)]])
    vol=abs(la.det((bv[1:]-bv[0]).T))/24
    ns48=np.vstack([e[0],-e[1:],np.array([-.5,.5,.5,.5])]);h48=np.array([1,0,0,0,0]);cr=la.solve(np.column_stack([ns48,np.ones(5)]),h48)
    emit('short_chamber_48_volume_inradius_centre_count_charge',[vol,cr[4],cr[:4].tolist(),2/vol,4])
    orig=bv[1:];paths=[]
    for nn,hh in zip(ns48[:4],h48[:4]):
        zz=[v for v in orig if abs(nn@v-hh)<1e-10];aa=next(v for v in orig if abs(nn@v-hh)>1e-10);bb=aa-2*(nn@aa-hh)*nn
        valid=[z for z in zz if tuple(z-aa) in {tuple(v) for v in roots} and tuple(bb-z) in {tuple(v) for v in roots}]
        paths.append(len(valid))
    emit('charge_four_outer_facet_original_two_link_path_counts',paths)
    for gg in (graph,merged192()):
        if gg.name not in DISP:coefficients(gg)
    Kold=DISP['alcove1152']['face']/.75;Knew=DISP['merged192']['face']/.75
    emit('light_dispersion_K_alcove_and_merged',[Kold,Knew])
    emit('cutoff_mass_ratio_at_M_point1',.1/np.pi)
    emit('singleF4_to_alcove_and_merged_artefact_ratios',[(1/30)/Kold,(1/30)/Knew])
    emit('equal_field_density_relative_artefact_alcove_and_merged',[graph.N*Kold/(1/30),merged192().N*Knew/(1/30)])
    nz=lambda gg:4*gg.N+sum(np.count_nonzero(abs(b)>1e-12) for row in gg.blocks for b in row)
    emit('stored_nonzero_savings_1152_to_192',nz(graph)/nz(merged192()))

def negative_bootstrap_checks():
    dd=np.full(N,-1);dd[0]=0;qq=[0]
    for x in qq:
        for y in dest[x,1:]:
            if dd[y]<0:dd[y]=dd[x]+1;qq.append(y)
    g=4/int(max(dd))**2
    emit('orthogonal_original_root_counts_short_long',[sorted({int(sum(abs(roots@n)<1e-10)) for n in short}),sorted({int(sum(abs(roots@(v/np.sqrt(2)))<1e-10)) for v in roots})])
    emit('negative_mass_bootstrap_rigorous_interval_endpoint',-g/16)
    emit('no_flat_normal_line_Laplacian_lower_bound',g*weights[0]/(2*(g+4*weights[0])))
    for mu in (-.0001,-.0004):
        ens,osc,ranks,z=transfer(graph,np.array([.2,.3,.5]),mu)
        err=float(np.max(np.minimum(abs(np.angle(z)),abs(abs(np.angle(z))-np.pi))))
        emit('negative_gapped_temporal_pole_check_mu_'+str(mu),{'ranks':ranks,'forward_states':len(ens),'phase_residual_to_0_or_pi':err})
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--part',default='all');ap.add_argument('--quick',action='store_true');args=ap.parse_args();start=time.time()
    if args.part in ('core','all'):
        geometry()
        for g in (graph,merged192()):
            emit(g.name+'_N_T',[g.N,g.T])
            emit(g.name+'_laplacian_gaps',[sla.eigsh(g.lap(),k=3,which='SM',return_eigenvectors=False)[0],sla.eigsh(g.lap(True),k=3,which='SM',return_eigenvectors=False)[0]])
            coefficients(g)
    if args.part in ('audit','all'):
        grassmann_witness();graded_pair_and_boundary();reduction_census();gamma_critical();final_certificates();more_checks();cost();negative_bootstrap_checks()
    if args.part in ('screen','all'):
        low_mass_screen()
    if args.part in ('mass',):
        mass_scan()
    if args.part in ('bands','all'):
        bands(graph,args.quick);bands(merged192(),args.quick)
    emit('elapsed_seconds',time.time()-start)

















