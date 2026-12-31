"""Summary from released measurements. Python 3.10+ and NumPy. No model or network access."""
import csv
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
def rows(file):
    with (D/file).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))

def fmt(x):
    return ' '.join(f'{v:8.3f}' for v in x)

# One bootstrap unit contains four physical blocks times four initializations.
# All paired contrasts use identical group multiplicities.
w = np.random.default_rng(301230991).multinomial(22, [1/22]*22, 20000)/22
def group(x):
    return x.reshape(22,16,-1).mean(1)

def interval(delta):
    g = group(delta)
    return np.column_stack([g.mean(0), np.quantile(w@g, [.025,.975],axis=0).T])

def comparison(name,a,b):
    print(name, ' | '.join(fmt(row) for row in interval(a-b)))

data = rows('push.csv')
assert len(data)==3520
by = {}
for x in data:
    b, r = int(x['block']), int(x['repeat'])
    assert b//4 == int(x['group'])
    assert sum(int(x['fail'+str(j)]) for j in range(1,5)) == int(x['totalFail'])
    key = (b,r)
    bucket = by.setdefault(x['arm'], {})
    assert key not in bucket
    bucket[key] = x
keys = [(b,r) for b in range(88) for r in range(4)]
assert len(by)==10 and all(sorted(v)==keys for v in by.values())
def matrix(arm, fields):
    return np.array([[float(by[arm][k][f]) for f in fields.split()] for k in keys])

fields = 'combo single fail4 totalFail'
v = {n:matrix(n,fields) for n in by}
history = matrix('none', 'fail1 fail2 fail3')
print('Arm, combo %, single %, R4 failures, 4-round failures, low-coverage success %')
for n in sorted(by):
    np.testing.assert_array_equal(history,matrix(n,'fail1 fail2 fail3'))
    counts = matrix(n,'few4_success few4_eligible few4_first few4_second')
    assert np.all(counts[:,1]==counts[:,0]+counts[:,2]+counts[:,3])
    q = counts.sum(0)
    print(n, fmt(v[n].mean(0)), round(100*q[0]/q[1],3))
print('Paired contrasts. Each triplet = mean, lower 95%, upper 95%. Columns:',fields)
for x,y in [('roll20','none'),('roll20','live20'),('roll20','self20'),('roll20','marginal20'),
            ('roll20','rollWide20'),('rollWide20','wide20'),('live20','early20'),
            ('live20','uniform20'),('self20','live20'),('peer20','live20')]:
    comparison(x+' minus '+y,v[x],v[y])

# Retrospective assignment of whole R4 histories. Never splice individual steps.
f1,f2,f3 = history.T
on = (f3>32).astype(float)
assert int(on.sum())==190
def assign(p, arm='self20'):
    return v['none'] + p[:,None]*(v[arm]-v['none'])
p_random = np.repeat(on.reshape(88,4).mean(1),4)
p_peer = np.roll(on.reshape(88,4), -1,axis=1).ravel()
for n in ['self20','roll20','rollWide20','marginal20']:
    chosen = assign(on,n)
    print('gate >32:',n,fmt(chosen.mean(0)))
    comparison('gate minus all',chosen,v[n])
    comparison('gate minus block lottery expectation',chosen,assign(p_random,n))
    comparison('gate minus shifted allocation',chosen,assign(p_peer,n))
    print('failure reductions %', fmt(100*(1-chosen.mean(0)[2:]/v[n].mean(0)[2:])))

def top2(x):
    # Fixed two of each four. Use fractional allocation for exact tie expectations.
    x=x.reshape(88,4)
    threshold=np.sort(x,axis=1)[:,[-2]]
    winners=x>threshold
    ties=x==threshold
    p=winners+ties*(2-winners.sum(1,keepdims=True))/ties.sum(1,keepdims=True)
    np.testing.assert_allclose(p.sum(1),2)
    return p.ravel()
print('Exploratory fixed two of four, self20 or none. A change score is only a proxy.')
for label,signal in [('lottery',0*f1),('R1',f1),('R2',f2),('R3',f3),('all history',f1+f2+f3),
                     ('recent progress',f2-f3),('absolute change',abs(f2-f3))]:
    comparator=assign(top2(signal))
    print(label,fmt(comparator.mean(0)))
    comparison('R3 minus '+label,assign(top2(f3)),comparator)

slide={tuple(x[k] for k in ('variant','feedback','memory')):
       np.array([float(x[f'condition_{i:02d}']) for i in range(12)]) for x in rows('slide.csv')}
print('Slide sums over 12 physical combinations, all 480 trials including unsolvable trials')
for k, arr in sorted(slide.items()):
    print(' '.join(k), round(arr.sum(),3))
# Composition sensitivity only. The conditions share a training sequence and layouts.
s=np.random.default_rng(31123104).integers(12,size=(20000,12))
for feedback in ('pose','binary'):
    delta=slide['D',feedback,'clear']-slide['D',feedback,'keep']
    print('Clear minus keep, D',feedback,fmt([delta.sum(),*np.quantile(delta[s].sum(1),[.025,.975])]))


# Immediate effect conditioned on the history that was actually reached.
u = {}
direct = rows('direct.csv')
assert len(direct)==3520
for x in direct:
    a = x['arm']
    b,r = int(x['block']),int(x['repeat'])
    assert int(x['group'])==b//4
    k = (b,r)
    d = {c:int(s) for c,s in x.items() if c!='arm'}
    assert d['fail']==d['proposalFail']-d['net']
    assert d['net']==d['rescue']-d['harm']
    assert d['used']==sum(d[c] for c in ['bothWin','bothFail','rescue','harm'])
    assert d['eligible']+d['firstSuccess']==160
    if a in by:
        assert d['fail']==int(by[a][k]['fail4']) and d['used']==int(by[a][k]['used'])
    assert k not in u.setdefault(a,{})
    u[a][k]=[d[c] for c in ['used','rescue','harm','net','proposalFail','fail']]
assert len(u)==10 and all(sorted(vv)==keys for vv in u.values())
m={a:np.array([t[k] for k in keys]) for a,t in u.items()}
print('R4 switches, rescues, harms, net, proposal failures, realized failures')
for a,t in sorted(m.items()):
    print(a,fmt(t.mean(0)))
w=np.random.default_rng(311231818).multinomial(22,[1/22]*22,20000)/22
print('R4 failures saved / difference in net rescues / reduction in proposal failures')
for name in ['none','live20','rollWide20','marginal20']:
    z=(m['roll20']-m[name])[:,[5,3,4]]*[-1,1,-1]
    assert (z[:,0]==z[:,1:].sum(1)).all()
    comparison('roll20 vs '+name,z,0)

# Slide experiments. Aggregate within each test fold, then average the three folds.
gpu=rows('gpu.csv')
assert len(gpu)==5376
tr={}
for x in gpu:
    k=(float(x['width']),x['rule'])
    sid=(int(x['seed']),int(x['fold']))
    assert sid not in tr.setdefault(k,{})
    tr[k][sid]=[float(x[q]) for q in 'solvable_pct all_pct zero_pct failures sw2 sw3 sw4'.split()]
assert len(tr)==14
ids=[(j,f) for j in range(128) for f in range(3)]
assert all(sorted(vv)==ids for vv in tr.values())
arr={k:np.array([vv[s] for s in ids]) for k,vv in tr.items()}
conds = {k:np.full((3,12,2),np.nan) for k in tr}
for x in rows('gpu_conditions.csv'):
    i=(int(x['fold']),int(x['condition']))
    c=conds[float(x['width']),x['rule']]
    assert np.isnan(c[i]).all()
    c[i]=[int(x['solvable']),int(x['hits128'])]
print('Slide, solvable %, all %, zero %, failures, switches / 640 trials')
for k,t in sorted(arr.items()):
    c=conds[k]
    assert c[:,:,0].sum()==220 and np.isfinite(c).all()
    avg=c.sum(1)
    np.testing.assert_allclose(100*avg[:,1]/128/avg[:,0],t[:,0].reshape(128,3).mean(0))
    print(k,fmt([*t[:,:4].mean(0),t[:,4:].sum(1).mean()]))
np.testing.assert_array_equal(arr[.35,'low05'],arr[.35,'none'])
wc=np.random.default_rng(3112202612).multinomial(12,[1/12]*12,20000)
print('Slide delta solvable pp, paired 95% condition interval, failures delta')
for width in [.35,1.]:
    for a,b in [('low05','q20'),('prev12','q20'),('prev12','rand12'),('risk','randrisk')]:
        x,y=(width,a),(width,b)
        if b.startswith('rand'):
            np.testing.assert_array_equal(arr[x][:,4:],arr[y][:,4:])
        gap=(arr[x]-arr[y]).mean(0)
        boot=np.zeros(len(wc))
        for p,q in zip(conds[x],conds[y]):
            np.testing.assert_array_equal(p[:,0],q[:,0])
            boot+=(wc@(p[:,1]-q[:,1]))/(wc@p[:,0])*100/128/3
        print(width,a,'minus',b,fmt([gap[0],*np.quantile(boot,[.025,.975]),gap[3]]))
