from collections import Counter,defaultdict
from common import ROOT, ARMS, SUITES, MOKA, read, save
import statistics


def fraction(n,d):
    return n/d if d else None


def finish_suite(suite):
    by_category=defaultdict(Counter)
    flips=defaultdict(Counter)
    moka_rows=[]; historical=Counter(); images_equal=0
    for i in range(SUITES[suite]):
        rows={arm:read(ROOT/f'episodes/{suite}/{i:05d}/{arm}.json') for arm in ARMS}
        base=rows['base']
        assert len({r['initial_state'] for r in rows.values()})==1
        images_equal+=len({tuple(r['initial_images']) for r in rows.values()})==1
        cat=by_category[base['category']]
        cat['n']+=1
        for arm,r in rows.items():
            assert (r['suite'],r['id'],r['arm'],r['prompt'])==(suite,i,arm,base['prompt'])
            assert r['success'] or r['steps']==(600 if suite=='libero_goal' else 700)
            assert len(r['calls'])==(r['steps']+4)//5
            cat[arm]+=int(r['success']);historical[arm]+=int(r['historical_jax_initial_match'])
            for ref in ARMS:
                n=min(len(r['calls']),len(rows[ref]['calls']))
                assert n and all(a['noise']==b['noise'] for a,b in zip(r['calls'][:n],rows[ref]['calls'][:n]))
                if r['success']!=rows[ref]['success']:
                    flips[f'{arm}_vs_{ref}']['gain' if r['success'] else 'loss']+=1
        if suite=='libero_10' and base['name'].startswith(MOKA):
            m={'id':i,'name':base['name'],'category':base['category']}
            for arm,r in rows.items():
                flags=r['stove_pot_by_step']
                assert len(flags)==r['steps']+1 and all(flags[-1])==r['success']
                first=[next((t for t,f in enumerate(flags) if f[k]),None) for k in (0,1)]
                phase=defaultdict(list); reached=defaultdict(list)
                for c in r['calls']:
                    a=c['alpha'];secondary=sum(map(abs,a))-max(map(abs,a))
                    for t in range(c['start'],c['end']):
                        key=''.join(str(int(k)) for k in flags[t])
                        phase[key].append(secondary)
                        for k in (0,1):
                            if not flags[t][k] and flags[t+1][k]:
                                reached[str(k)].append({'step':t+1,'call_start':c['start'],'alpha':a})
                m[arm]=dict(success=r['success'],stove_first=first[0],pot_first=first[1],
                    pot_first_after_stove=next((t for t,f in enumerate(flags) if all(f)),None),
                    transitions=reached,secondary_mass_by_pre_action_state={k:statistics.mean(v) for k,v in phase.items()})
            moka_rows.append(m)
    totals=sum(by_category.values(),Counter())
    if suite=='libero_10':
        assert len(moka_rows)==281
        save(ROOT/'reports/moka_stage_alignment.json',moka_rows)
        stage={}
        for arm in ARMS:
            stage[arm]={}
            for key in ('stove_first','pot_first','pot_first_after_stove'):
                stage[arm][key]=sum(r[arm][key] is not None for r in moka_rows)
        # Relative to main-only: where did event achievement change, paired by variant?
        changes={}
        for key in ('stove_first','pot_first','pot_first_after_stove'):
            pairs=[(r['mix'][key] is not None,r['main'][key] is not None) for r in moka_rows]
            changes[key]=dict(mix_only=pairs.count((True,False)), main_only=pairs.count((False,True)))
        save(ROOT/'reports/moka_event_counts.json',dict(n=len(moka_rows),reached=stage,paired=changes))
    save(ROOT/f'reports/{suite}.json',dict(variants=totals['n'],successes={a:totals[a] for a in ARMS},
        category=by_category,paired=flips,identical_start_images=images_equal,historical_start_matches=historical))
