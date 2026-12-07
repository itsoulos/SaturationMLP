#!/usr/bin/env python3
import argparse,csv,math,statistics as st,sys,os,time
from pathlib import Path
from datetime import datetime
p=argparse.ArgumentParser(description='SaturationMLP v6 live monitor')
p.add_argument('dirs',nargs='*');p.add_argument('--folds',type=int,default=10);p.add_argument('--runs',type=int,default=10);p.add_argument('--tune-configs',type=int,default=102,help='Tuning configurations per fold and normalization');p.add_argument('--no-color',action='store_true');p.add_argument("--interval",type=float,default=5);p.add_argument("--once",action="store_true");a=p.parse_args()
if not math.isfinite(a.interval) or a.interval <= 0: p.error("--interval must be positive")
color=not a.no_color and 'NO_COLOR' not in os.environ
def c(s,k):return f'\033[{k}m{s}\033[0m' if color else str(s)
def read(path):
 try:
  with path.open() as f:return [r for r in csv.DictReader(f,delimiter='\t') if None not in r and all(v is not None for v in r.values())]
 except (FileNotFoundError, OSError):return []
def values(rows,key):
 out=[]
 for r in rows:
  try:
   v=float(r.get(key,''))
   if math.isfinite(v):out.append(v)
  except (ValueError,TypeError):pass
 return out
def mean(rows,key):
 v=values(rows,key);return st.mean(v) if v else None
def fmt(v,n=3):return f'{v:.{n}f}' if v is not None else '-'
methods=['standard','l2','l2_hidden','additive','selective','dsp_l2']
paths=[Path(x) if Path(x).is_dir() or Path(x).name.startswith("results_") or Path(x).parent != Path(".") else Path("results_"+x) for x in a.dirs] or [Path('results_'+d) for d in ['dermatology','ionosphere','wine','texture','housing']]
def render():
 print(c('SaturationMLP v6 | '+datetime.now().strftime('%Y-%m-%d %H:%M:%S'),'1;36'))
 for path in paths:
  rows=read(path/'results.tsv');tuning=read(path/'tuning.tsv');selected=read(path/'selected_parameters.tsv')
  datasets=sorted({r['dataset'] for r in rows+tuning+selected}) or [path.name.removeprefix('results_')]
  for ds in datasets:
   rr=[r for r in rows if r['dataset']==ds];tt=[r for r in tuning if r['dataset']==ds];total=a.folds*a.runs*12;done=len({(r['fold'],r['normalize'],r['method'],r['seed']) for r in rr});frac=min(1,done/total);bar=int(frac*25)
   print('\n'+c(f'{ds.upper()}  [{path}]','1;36')+' '+c('COMPLETE' if done==total else 'PARTIAL' if done else 'WAITING','32' if done==total else '33'))
   print(c('█'*bar,'32')+'░'*(25-bar)+f' {done}/{total} ({100*frac:.1f}%) | tuning recorded: {len(tt)}/{a.folds*2*a.tune_configs}')
   for norm in ['no','yes']:
    groups={m:[r for r in rr if r['normalize']==norm and r['method']==m] for m in methods};reg=any(r['task']=='regression' for r in rr) or ds=='housing';metric='test_mse' if reg else 'macro_f1';scores={m:mean(g,metric) for m,g in groups.items() if g};scores={m:v for m,v in scores.items() if v is not None};best=(min(scores.values()) if reg else max(scores.values())) if scores else None
    print(c('  RAW' if norm=='no' else '  Z-SCORE','1;35'))
    print(f'  {"Method":<13} {"Runs":>8} {"Folds":>5} {"MSE" if reg else "Acc%":>12} {"MAE" if reg else "MacroF1":>9} {"SatF5%":>8} {"SatF10%":>8} {"Fevals":>8} {"Sec":>8}')
    for m,g in groups.items():
     n=len(g);folds=len({r['fold'] for r in g});v=mean(g,'test_mse' if reg else 'test_accuracy');w=mean(g,'mae' if reg else 'macro_f1');line=f'  {m:<13} {n:>3}/{a.folds*a.runs:<4} {folds:>5} {fmt(v):>12} {fmt(w,4):>9} {fmt(mean(g,"saturation_F5"),2):>8} {fmt(mean(g,"saturation_F10"),2):>8} {fmt(mean(g,"fevals"),0):>8} {fmt(mean(g,"seconds")):>8}'
     print(c(line,'1;32' if n and best is not None and scores.get(m)==best else '33' if n<a.folds*a.runs else '0'))
 print('\n'+c('Green: best available mean (Macro F1 / MSE). Yellow: incomplete. Partial results may use different folds.','2'))

try:
 while True:
  if not a.once and sys.stdout.isatty():
   print("\033[2J\033[H", end="")
  render()
  if a.once: break
  print(f"Refresh: {a.interval:g}s | Ctrl+C to exit", flush=True)
  time.sleep(a.interval)
except KeyboardInterrupt:
 print("\nMonitor stopped.")
