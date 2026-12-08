"""Compare seed-averaged reconciliation errors with paired chronological resampling."""

import argparse
import json

import numpy as np

from probe_xlinear_traffic_reconcile import METHODS, WORK, evidence_path, seeds_for


def paired_interval(series, block):
    rng = np.random.default_rng(3531)
    n = len(series)
    starts = rng.integers(n, size=(3000, (n+block-1)//block))
    idx = ((starts[..., None]+np.arange(block)) % n).reshape(3000,-1)[:, :n]
    return np.quantile(series[idx].mean(1),(.025,.975)).tolist()


def compare(domain,horizon):
    seeds=seeds_for(domain,horizon)
    val=[]
    test=[]
    for seed in seeds:
        run=json.loads(evidence_path(domain,horizon,seed,'validation').read_text())
        assert not run['test_labels_used'] and run['horizon']==horizon and run['seed']==seed
        val.append(run)
        p=evidence_path(domain,horizon,seed,'test')
        if p.is_file():
            final=json.loads(p.read_text())
            assert final['test_labels_used'] and final['checkpoint_sha256']==run['checkpoint_sha256']
            test.append(final)
    out=dict(domain=domain,horizon=horizon,seeds=seeds,passing_validation_seeds=[d['seed'] for d in val if d['passed']])
    by_block={}
    for k in ('later_1','later_2'):
        by_block[k]={}
        for run in val:
            res=run['blocks'][k]
            by_block[k][run['seed']]=dict(windows=res['windows'],scores={m:{q:r[q] for q in ('mse','mae')}
                                                                   for m,r in res['scores'].items()})
    out['validation']=by_block
    out['confirmed']=False
    if not test:
        return out
    assert len(test)==len(seeds)
    sample=[d['blocks']['test'] for d in test]
    windows={r['windows'] for r in sample}
    assert len(windows)==1
    outcome={m:{metric:np.mean([r['scores'][m][metric] for r in sample],axis=0).tolist()
                for metric in ('mse','mae','mse_by_day','mae_by_day','mse_by_channel','mae_by_channel')}
             for m in METHODS}
    winner=outcome[METHODS[-1]]
    effects={}
    for method in METHODS[:-1]:
        old=outcome[method]
        diffs=np.mean([r['paired_mse_difference_by_origin'][method] for r in sample],axis=0)
        assert abs(diffs.mean()-(winner['mse']-old['mse']))<1e-10
        effects[method]=dict(mse_reduction_pct=100*(1-winner['mse']/old['mse']),
                             mae_reduction_pct=100*(1-winner['mae']/old['mae']),
                             paired_mse_difference_ci95_336=paired_interval(diffs,336),
                             paired_mse_difference_ci95_672=paired_interval(diffs,672),
                             channels_mse_improved=int(np.sum(np.asarray(winner['mse_by_channel'])<old['mse_by_channel'])),
                             channels_mae_improved=int(np.sum(np.asarray(winner['mae_by_channel'])<old['mae_by_channel'])))
    out.update(test_windows=windows.pop(),effect=effects,
               aggregate={m:{k:v for k,v in r.items() if not k.endswith('_channel')} for m,r in outcome.items()},
               aggregate_by_seed={s:{m:{k:v[k] for k in ('mse','mae')} for m,v in r['scores'].items()}
                                  for s,r in zip(seeds,sample)},
               confirmed=all(d['mse_reduction_pct']>=.5 and d['mae_reduction_pct']>=0 and
                             d['paired_mse_difference_ci95_336'][1]<0 for d in effects.values()))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--domain',choices=('traffic','electricity'),default='traffic')
    p.add_argument('--horizon',type=int,choices=(96,336),default=96)
    args=p.parse_args()
    result=compare(args.domain,args.horizon)
    print('confirmation',args.domain,args.horizon,result['passing_validation_seeds'],result['confirmed'],
          result.get('effect',{}),flush=True)
    path=WORK.parent/'outputs'/f'xlinear-{args.domain}-reconcile-{args.horizon}-confirmation.json'
    path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
