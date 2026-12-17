from pathlib import Path
import json
import numpy as np

def build(rec,traces,select,report,dest,budget):
    arrays,meta={},{}
    for method,groups in traces.items():
        for name,items in groups.items():
            assert items and all(x[0]<y[0] and x[1]<=y[1] for x,y in zip(items,items[1:]))
            for i,(t,v,s) in enumerate(items):
                assert np.isfinite(s).all() and s.min()>=0 and np.isclose(s.sum(),budget,rtol=1e-5)
                k=f"{method}_{name}_{i}"
                arrays[k]=s
                meta[k]=[t,v]
    np.savez_compressed(dest/'snapshots.npz',**arrays)
    (dest/'metadata.json').write_text(json.dumps(meta))
    points=[]
    for m in ('heur','global'):
        if m not in rec: continue
        r=rec[m];sel=r['selection'];w=sel['winner']
        points.append(dict(method=m,seconds=r['total_seconds'],auc=sel['auc999'][w],winner=w))
    if 'tlr' in rec:
        for t,v,s in traces['tlr']['brent']:
            points.append(dict(method='tlr',seconds=t+rec['tlr']['setup_seconds'],auc=report(s),training=v))
        assert abs(points[-1]['auc']-rec['tlr']['auc999'])<1e-7
        points.append(dict(points[-1],seconds=rec['tlr']['total_seconds'],final=True))
    for m,kind in [('rule','bands'),('instance','anchors')]:
        if m not in rec: continue
        r=rec[m];g=traces[m];times={a:r[kind][a]['train_seconds'] for a in g}
        cache={}
        for allowance in [0,.5,1,2,5,10,20,40,80,160,320,640,1280,2560,float('inf')]:
            final=allowance==float('inf')
            if not final and allowance/2>=max(times.values()):continue
            idx=tuple(max((i for i,x in enumerate(items) if x[0]<=allowance/2),default=-1) for items in g.values())
            if min(idx)<0:continue
            if idx not in cache:
                cache[idx]=select({a:g[a][i][2] for a,i in zip(g,idx)})
            sel=cache[idx]
            if final:
                for a in g:
                    assert abs(sel['auc999'][a]-r['selection']['auc999'][a])<1e-7,(a,m,sel,r)
                assert sel['winner']==r['selection']['winner']
                sel=r['selection']
            w=sel['winner']
            cost=sum(min(t,allowance/2) for t in times.values())
            points.append(dict(method=m,seconds=r['setup_seconds']+cost+sel['selection_seconds'],
                        auc=sel['auc999'][w],winner=w,indices=idx,optimization=cost,final=final,
                        selection_seconds=sel['selection_seconds'],selection_auc={x['name']:x['auc'] for x in sel['candidates']}))
        print(m,'distinct pairs',len(cache),'last AUC',points[-1]['auc'])
    for m in ('tlr','rule','instance'):
        rows=[p for p in points if p['method']==m]
        assert all(y['seconds']>x['seconds'] for x,y in zip(rows,rows[1:])),m
    (dest/'points.json').write_text(json.dumps(points,indent=2,allow_nan=False))
    print('verified',rec['network'],len(points),'points')
