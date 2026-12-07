import csv,sys,collections,statistics
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else 'results_v6')/'results.tsv'
if not p.exists():sys.exit('Waiting for first completed configuration')
g=collections.defaultdict(list)
for r in csv.DictReader(p.open(),delimiter='\t'):g[r['dataset'],r['normalize'],r['method']].append(r)
print('Dataset        Norm Method          Runs  Folds  Metric mean ± SD')
for k,rs in sorted(g.items()):
 v=[float(r['test_accuracy'] or r['test_mse']) for r in rs] if 'test_accuracy' in rs[0] and 'test_mse' in rs[0] else [float(r['test_accuracy'] if r['task']=='classification' else r['test_mse']) for r in rs];print(f'{k[0]:14} {k[1]:4} {k[2]:15} {len(rs):4} {len(set(r["fold"] for r in rs)):5} {statistics.mean(v):.5f} ± {statistics.stdev(v) if len(v)>1 else 0:.5f}')
