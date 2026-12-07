import csv,sys,collections,statistics
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else 'results_v6');g=collections.defaultdict(list)
for r in csv.DictReader((p/'results.tsv').open(),delimiter='\t'):
 for metric in ['test_accuracy','macro_f1','macro_precision','macro_recall','balanced_accuracy','test_mse','mae','rmse','saturation_F5','saturation_F10','fevals','seconds']:
  if r.get(metric):g[r['dataset'],r['normalize'],r['method'],metric,r['fold']].append(float(r[metric]))
h=collections.defaultdict(list)
for k,v in g.items():h[k[:-1]].append(statistics.mean(v))
with (p/'summary.tsv').open('w') as f:
 w=csv.writer(f,delimiter='\t');w.writerow(['dataset','normalize','method','metric','folds','mean','sd_between_folds']);
 for k,v in sorted(h.items()):w.writerow([*k,len(v),statistics.mean(v),statistics.stdev(v) if len(v)>1 else 0])
# Optional exploratory across-dataset paired Wilcoxon, Holm within task/normalization/metric.
try:
 from scipy.stats import wilcoxon
except ImportError:
 print('Summary written; install scipy for optional paired tests.');sys.exit(0)
import itertools
with (p/'paired_tests.tsv').open('w') as f:
 w=csv.writer(f,delimiter='\t');w.writerow(['normalize','metric','method_a','method_b','datasets','p','holm_p'])
 for norm,metric in sorted(set((k[1],k[3]) for k in h if k[3] in ('macro_f1','test_accuracy','test_mse'))):
  methods=sorted(set(k[2] for k in h if k[1]==norm and k[3]==metric));tests=[]
  for x,y in itertools.combinations(methods,2):
   ds=sorted(set(k[0] for k in h if k[1]==norm and k[3]==metric and len(h.get((k[0],norm,x,metric),[]))==10 and len(h.get((k[0],norm,y,metric),[]))==10));
   if len(ds)<2:continue
   d=[statistics.mean(h[z,norm,x,metric])-statistics.mean(h[z,norm,y,metric]) for z in ds];pv=wilcoxon(d).pvalue if any(d) else 1.;tests.append((pv,x,y,len(ds)))
  adj=0
  for i,(pv,x,y,n) in enumerate(sorted(tests)):
   adj=max(adj,min(1,pv*(len(tests)-i)));w.writerow([norm,metric,x,y,n,pv,adj])
