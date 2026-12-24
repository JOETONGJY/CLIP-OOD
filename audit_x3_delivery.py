"""Recompute the X3 evidence from per-domain and per-view GLM deliveries."""
from pathlib import Path
import json
from statistics import mean, stdev

def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def summarize(values):
    return [round(mean(values),5),round(stdev(values),5)]

def main():
    records=read('experiment_results/reference_controls.json')
    datasets=['CUB','AWA2','LADA','LADV','PACS','OfficeHome']
    domains={'PACS':['cartoon','sketch'],'OfficeHome':['Clipart','Product']}
    scores={(r['ds'],r['seed']):r['scores'] for r in records}
    assert len(scores)==len(records)==30
    methods=['paired_angle','paired_disc','paired_free','paired_alone','free','pooled_free','paired_same']
    tables={}
    for ds in datasets:
        keys=['original',*domains.get(ds,[])]
        tables[ds]={m:[mean(scores[ds,s][k][m] for k in keys) for s in range(1,6)] for m in methods}
    output={'six':{},'branches':{},'source':{},'domainnet':{}}
    for m in methods:
        vals=[mean(tables[d][m][s] for d in datasets) for s in range(5)]
        output['six'][m]=summarize(vals)
    for ds,t in tables.items():
        a,b,f=[mean(t[m]) for m in methods[:3]]
        output['branches'][ds]=[a,b,f,f-max(a,b)]
    for m in methods:
        output.setdefault('wins',{})[m]=sum(x>y for t in tables.values() for x,y in zip(t['paired_free'],t[m]))
    output['macro_over_best_per_dataset']=mean(t[3] for t in output['branches'].values())
    output['no_pacs_delta']=mean(mean(t['paired_free'])-mean(t['free']) for d,t in tables.items() if d!='PACS')
    for ds,data in read('experiment_results/glm_x3_branch.json')['datasets'].items():
        views=data['per_seed']
        assert len(views)==5 and len(data['agg'])==8
        gaps=[]
        indiv=[]
        random_gaps=[]
        for key in data['agg']:
            rows=[seed['views'][key] for seed in views.values()]
            a,b,f=[mean(r[k] for r in rows) for k in ('ang_acc','disc_acc','fuse_acc')]
            gaps.append(f-max(a,b))
            random_gaps.append(f-(a+b)/2)
            indiv.extend(r['fuse_acc']-max(r['ang_acc'],r['disc_acc']) for r in rows)
            for k in ('ang_acc','disc_acc','fuse_acc'):
                assert abs(data['agg'][key][k]['mean']-mean(r[k] for r in rows))<1e-6
        output['source'][ds]=dict(positive=sum(x>1e-8 for x in gaps),tie=sum(abs(x)<1e-8 for x in gaps),
            seedwise_lower=sum(x< -1e-8 for x in indiv),avg_gap=mean(gaps),vs_uniform_choice=mean(random_gaps))
    raw=read('experiment_results/glm_x3_domainnet.json')
    assert [r['seed'] for r in raw]==[1,2,3]
    meta=read('cache/DomainNet_train_aug_meta.json')
    for s in (1,2,3):
        for arm in ('I0','I7ddo'):
            r=read(f'logs/results/DomainNet_{arm}_r2_seed{s}.json')
            assert r['seed']==s and r['completed_epochs']==100 and r['model_selection']=='final'
            assert r['train_subset']['split_cache_sha256']==meta['cache_sha256']
            assert abs(r['source_val']['clean']['acc']-raw[s-1]['scores']['source_clean']['base' if arm=='I0' else 'free'])<1e-5
    for k in raw[0]['scores']['painting']:
        output['domainnet'][k]=summarize([r['scores']['painting'][k] for r in raw])
    replay=read("experiment_results/codex_x3_domainnet_branches.json")
    assert len(replay)==len(raw)
    for original,repeat in zip(raw,replay):
        assert original["seed"]==repeat["seed"]
        for split,methods in original["scores"].items():
            assert all(repeat["scores"][split][m]==v for m,v in methods.items())
    output["domainnet"]["angle"]=summarize([r["scores"]["painting"]["angle"] for r in replay])
    report=json.dumps(output,indent=2)
    print(report)
    Path('experiment_results/codex_x3_review.json').write_text(report,encoding='utf8')

if __name__=='__main__':
    main()
