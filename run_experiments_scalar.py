#!/usr/bin/env python3
import sys,argparse,csv,hashlib,itertools,json,os,random,subprocess,statistics,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--data',default=os.environ.get('DATA',str(Path.home()/'Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding')));p.add_argument('--out',default='scalar_results');p.add_argument('--exe',default='./saturation_scalar');p.add_argument('--datasets',nargs='+',default=['dermatology','ionosphere','wine','texture','housing']);p.add_argument('--regression',nargs='*',default=['housing']);p.add_argument('--folds',nargs='+',type=int,default=list(range(1,11)));p.add_argument('--norms',nargs='+',choices=['yes','no'],default=['no','yes']);p.add_argument('--methods',nargs='+',choices=['standard','l2','l2_hidden','additive','selective','dsp_l2'],default=['standard','l2','l2_hidden','additive','selective','dsp_l2']);p.add_argument('--runs',type=int,default=10);p.add_argument('--tune-runs',type=int,default=3);p.add_argument('--hidden',type=int,default=10);p.add_argument('--budget',type=int,default=3000);p.add_argument('--fraction',type=float,default=.2);p.add_argument('--lambdas',nargs='+',type=float,default=[.001,.01,.1]);p.add_argument('--thresholds',nargs='+',type=float,default=[5,20,50]);p.add_argument('--alphas',nargs='+',type=float,default=[1e-6,1e-5,1e-4,.001,.01,.1]);p.add_argument('--ratios',nargs='+',type=float,default=[.2,.5,.8]);p.add_argument('--split-seed',type=int,default=2026);p.add_argument('--classification-metric',choices=['macro_f1','test_accuracy'],default='macro_f1');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);exe=Path(a.exe).resolve();data=Path(a.data);assert 0<a.fraction<1 and min(a.runs,a.tune_runs,a.hidden,a.budget)>0

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def atomic(path,text):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(text);tmp.replace(path)
def read(path):
 t=path.read_text().split();d,n=map(int,t[:2]);assert len(t)==2+n*(d+1),path;return d,[t[2+i*(d+1):2+(i+1)*(d+1)] for i in range(n)]
def write(path,d,rows):atomic(path,f'{d}\n{len(rows)}\n'+'\n'.join(' '.join(r) for r in rows)+'\n')
def split(path,folder,cls,seed):
 d,rows=read(path)
 if len(rows)<2:raise ValueError(f'{path}: at least two training examples required')
 n=min(len(rows)-1,max(1,round(len(rows)*a.fraction)))
 original=rows[:]
 for attempt in range(1000):
  rows=original[:]
  # Keep the original seed and exact ordering on the first attempt.
  rng=random.Random(seed if attempt==0 else seed+1000000*attempt)
  rng.shuffle(rows)
  va=rows[:n];tr=rows[n:]
  if not cls:break
  missing_train={float(r[-1]) for r in va}-{float(r[-1]) for r in tr}
  if not missing_train:break
 else:
  raise ValueError(f'{path}: no class-covered random split after 1000 attempts; check class counts and training size')
 if attempt:print(f'WARNING {path}: random split repaired after {attempt} retries; seed={seed+1000000*attempt}',file=sys.stderr,flush=True)
 if cls:
  missing_val={float(r[-1]) for r in tr}-{float(r[-1]) for r in va}
  if missing_val:print(f'WARNING {path}: classes absent from validation={sorted(missing_val)}',file=sys.stderr,flush=True)
 folder.mkdir(parents=True,exist_ok=True);x=folder/'train.data';y=folder/'validation.data';write(x,d,tr);write(y,d,va);return x,y

def configs(m):
 if m=='standard':return [(0,5,0,1)]
 if m in ('l2','l2_hidden'):return [(0,5,v,1) for v in a.alphas]
 if m=='additive':return [(l,f,0,1) for l,f in itertools.product(a.lambdas,a.thresholds)]
 if m=='selective':return [(l,f,0,r) for l,f,r in itertools.product(a.lambdas,a.thresholds,a.ratios)]
 return [(l,f,v,1) for l,f,v in itertools.product(a.lambdas,a.thresholds,a.alphas)]

def run(folder,train,test,task,m,norm,cfg,runs,seed):
 l,f,alpha,r=cfg;folder.mkdir(parents=True,exist_ok=True);cmd=[str(exe),str(train),str(test),task,str(runs),str(a.hidden),str(a.budget),str(l),str(f),'--normalize',norm,'--penalty',m,'--l2-alpha',str(alpha),'--ratio',str(r),'--seed-start',str(seed),'--gradient-check','no','--output-mode','scalar'];key=hashlib.sha256(json.dumps([cmd,digest(exe),digest(train),digest(test)]).encode()).hexdigest();file=folder/(key+'.json')
 if file.exists():return json.loads(file.read_text())
 with (folder/(key+'.log')).open('w') as err:res=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=err,text=True)
 if res.returncode:raise RuntimeError(f'Executable failed: {folder/(key+chr(46)+"log")}')
 rows=list(csv.DictReader(res.stdout.splitlines(),delimiter='\t'));assert len(rows)==runs and [int(r['seed']) for r in rows]==list(range(seed,seed+runs));assert all(math.isfinite(float(v)) for r in rows for k,v in r.items() if k!='method');atomic(file,json.dumps(rows));return rows

def table(path,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r));tmp=path.with_suffix('.tmp');
 with tmp.open('w') as f:w=csv.DictWriter(f,keys,delimiter='\t');w.writeheader();w.writerows(rows)
 tmp.replace(path)
results=[];tuning=[];selected=[]
for ds,fold in itertools.product(a.datasets,a.folds):
 task='regression' if ds in a.regression else 'classification';
 if task!='classification':raise ValueError('Scalar experiment requires classification')
 cls=task=='classification';metric=a.classification_metric if cls else 'test_mse';train=data/f'{ds}_{fold}.train';test=data/f'{ds}_{fold}.test';vt,vv=split(train,out/'splits'/ds/str(fold),cls,a.split_seed+fold)
 for norm,m in itertools.product(a.norms,a.methods):
  print(f'Dataset: {ds} fold={fold} norm={norm} method={m}',flush=True);folder=out/'logs'/ds/str(fold)/norm/m; scores=[]
  for cfg in configs(m):
   if m=='standard':scores.append((0,cfg));continue
   rows=run(folder/'tune',vt,vv,task,m,norm,cfg,a.tune_runs,1);score=statistics.mean(float(r[metric]) for r in rows);scores.append((score,cfg));tuning.append(dict(dataset=ds,fold=fold,normalize=norm,method=m,lambda_=cfg[0],F=cfg[1],alpha=cfg[2],ratio=cfg[3],metric=metric,validation_mean=score))
  score,cfg=min(scores,key=lambda x:(-x[0] if cls else x[0],x[1]));meta=dict(dataset=ds,fold=fold,normalize=norm,task=task,lambda_=cfg[0],F=cfg[1],alpha=cfg[2],ratio=cfg[3]);selected.append(dict(meta,method=m,validation_mean='' if m=='standard' else score));table(out/'tuning.tsv',tuning);table(out/'selected_parameters.tsv',selected)
  rows=run(folder/'final',train,test,task,m,norm,cfg,a.runs,1001);results.extend(dict(meta,**r) for r in rows);table(out/'results.tsv',results);print(f'COMPLETE {ds} {fold} {norm} {m} final_runs={len(results)}',flush=True)
print('ALL EXPERIMENTS COMPLETED',flush=True)
