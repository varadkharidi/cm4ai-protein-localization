"""Score BLAST vs ESM-2 neighbours with macro-F1 over HPA location classes (constant guesses score low on this),
stratified by the best remaining BLAST bitscore. Run after build_vocab.py, embed.py and evalnn.py."""
import json, numpy as np, collections, sys
tag='esm2_t12_35M_UR50D'
gene_of=json.load(open('gene_of.json')); loc=json.load(open('loc.json'))
d=json.load(open('blast_nn.json')); Q,best=d['Q'],d['best']
E=np.load(f'emb_{tag}.npy'); accs=open(f'acc_{tag}.txt').read().split('\n')
E=E-E.mean(0); E/=np.linalg.norm(E,axis=1,keepdims=True); ix={a:i for i,a in enumerate(accs)}
keys=np.array([gene_of[a] for a in accs]); has=np.array([k in loc for k in keys])
def esm(q,k=1):
    s=E@E[ix[q]]; s[keys==gene_of[q]]=-9; s[~has]=-9; t=np.argsort(-s)[:k]; return list(keys[t]), s[t]
classes=sorted({c for v in loc.values() for c in v})
def macro(pairs):
    f=[]
    for c in classes:
        tp=sum(c in loc[a] and c in loc.get(b,[]) for a,b in pairs); p=sum(c in loc.get(b,[]) for a,b in pairs); r=sum(c in loc[a] for a,b in pairs)
        if r>=5: f.append(2*tp/(p+r) if p+r else 0)
    return np.mean(f)
rng=np.random.default_rng(0); allk=keys[has]
for lo,hi in [(0,40),(40,60),(60,100),(100,1e9),(0,1e9)]:
    S=[q for q in Q if lo<=best.get(q,[None,0])[1]<hi]
    pb=[(gene_of[q],best[q][0]) for q in S if q in best]
    E1=[(gene_of[q],esm(q)[0][0]) for q in S]
    rnd=[(gene_of[q],rng.choice(allk)) for q in S]
    const=[(gene_of[q],None) for q in S]; loc[None]=['Cytosol','Nucleoplasm']
    print(f'{lo}-{hi} n={len(S)}  macroF1  BLAST {macro(pb):.3f}  ESM {macro(E1):.3f}  random {macro(rnd):.3f}  constant {macro(const):.3f}')
