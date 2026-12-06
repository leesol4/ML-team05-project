"""Reproducible RF/k-NN WF preliminary experiment (B3, exact S0/S1 manifests).

Never learns from the held-out test data. The whole candidate grid, task list and
selection rules are fixed below. All validation choices are written to a frozen
file *before* any test prediction. For exploratory/proposal use only: the original
team's test scores have already been viewed during project planning.

Python 3.12+; numpy, pandas, scikit-learn, threadpoolctl.
Usage: python run_rf_knn.py --evaluate-test
Defaults: --data-dir main_project/data, --out main_project/results/model_candidates/rf_knn
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, time, warnings
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
    average_precision_score, roc_auc_score, confusion_matrix)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261022
TASKS = ('closed95', 'binary', 'open96')
# Fixed *a priori* short search; same range for both split protocols and all tasks.
GRIDS = {
 'RF': [
  {'n_estimators':120, 'max_features':'sqrt', 'min_samples_leaf':1, 'max_depth':None},
  {'n_estimators':120, 'max_features':'sqrt', 'min_samples_leaf':3, 'max_depth':None},
  {'n_estimators':120, 'max_features':'sqrt', 'min_samples_leaf':1, 'max_depth':20},
 ],
 'kNN': [
  {'n_neighbors':3, 'weights':'distance', 'p':2},
  {'n_neighbors':7, 'weights':'distance', 'p':2},
  {'n_neighbors':15, 'weights':'distance', 'p':2},
  {'n_neighbors':7, 'weights':'uniform', 'p':2},
 ]
}

def make_model(name, params):
 if name == 'RF':
  return RandomForestClassifier(random_state=SEED, n_jobs=3, **params)
 if name == 'kNN':
  # Like the baseline SVM/LR, fit StandardScaler on *training* data only.
  return make_pipeline(StandardScaler(), KNeighborsClassifier(algorithm='brute', n_jobs=3, **params))
 raise ValueError(name)

def score_stats(y, pred, model, xx, task):
 result = {'accuracy':float(accuracy_score(y,pred)),
           'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0))}
 if task == 'binary':
  cls = model.classes_ if hasattr(model,'classes_') else model[-1].classes_
  prob = model.predict_proba(xx)[:, list(cls).index(1)]
  result.update({'precision':float(precision_score(y,pred,zero_division=0)),
   'recall':float(recall_score(y,pred,zero_division=0)),
   'f1':float(f1_score(y,pred,zero_division=0)),
   'fpr':float(np.mean(pred[y==0]==1)),
   'fp':int(np.sum((y==0)&(pred==1))), 'negatives':int(np.sum(y==0)),
   'ap':float(average_precision_score(y,prob)),
   'roc_auc':float(roc_auc_score(y,prob))})
 elif task == 'open96':
  mon = y!=95; predmon = pred!=95
  result.update({'detection_tpr':float(np.mean(predmon[mon])),
   'site_identification':float(np.mean(pred[mon]==y[mon])),
   'fpr':float(np.mean(predmon[~mon])),
   'fp':int(np.sum(predmon[~mon])),
   'unmonitored_recall':float(np.mean(pred[~mon]==95))})
 return result

def load_and_validate(data_dir):
 p=Path(data_dir); f=np.load(p/'feature_matrix.npz', allow_pickle=False)
 X=f['X']; df=pd.read_csv(p/'trace_metadata.csv'); s=pd.read_csv(p/'split_manifest.csv')
 assert X.shape==(29000,20), X.shape
 assert df.shape[0]==29000 and df.trace_id.is_unique
 assert np.isfinite(X).all() and np.array_equal(f['trace_id'],df.trace_id.astype(str))
 assert len(f['names'])==20 and f['names'][0]=='N' and f['names'][14]=='duration'
 assert np.allclose(X[:,0],X[:,1]+X[:,2])
 assert set(df.label96)==set(range(96))
 assert df.source.value_counts().to_dict()=={'mon':19000,'unmon':10000}
 assert (df.loc[df.source=='mon','label96']==df.loc[df.source=='mon','url_id']//10).all()
 assert len(s)==58000 and set(s.protocol)=={'S0','S1'}
 splits={}
 for protocol in ('S0','S1'):
  t=s[s.protocol==protocol]
  assert t.trace_id.is_unique and set(t.trace_id)==set(df.trace_id)
  labels=t.set_index('trace_id').loc[df.trace_id, 'split'].to_numpy()
  assert set(labels)=={'train','validation','test'}
  assert t.loc[t.source=='mon'].groupby('split').label96.nunique().eq(95).all()
  if protocol=='S1':
   assert t.loc[t.source=='mon'].groupby('url_id').split.nunique().max()==1
  splits[protocol]=labels
 return X, df, splits

def main():
 ap=argparse.ArgumentParser()
 root=Path(__file__).resolve().parent.parent   # main_project/
 ap.add_argument('--data-dir',default=str(root/'data'))
 ap.add_argument('--out',default=str(root/'results'/'model_candidates'/'rf_knn'))
 ap.add_argument('--tasks',nargs='+',choices=TASKS,default=list(TASKS))
 ap.add_argument('--evaluate-test',action='store_true')
 args=ap.parse_args()
 p=Path(args.data_dir); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
 print('START',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
 X,meta,splits=load_and_validate(p)
 task_order=[v for v in TASKS if v in args.tasks]
 search=[]; selected=[]
 for protocol in ('S0','S1'):
  split=splits[protocol]
  for task in task_order:
   is_mon=(meta.label96.to_numpy()<95) if task=='closed95' else np.ones(len(meta),dtype=bool)
   ids={phase:np.flatnonzero(is_mon & (split==phase)) for phase in ('train','validation','test')}
   y=(meta.label_binary if task=='binary' else meta.label96).to_numpy()
   for name, grid in GRIDS.items():
    best=None
    for j,params in enumerate(grid):
     model=make_model(name,params)
     t0=time.perf_counter()
     with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter('always')
      model.fit(X[ids['train']],y[ids['train']])
     fit_seconds=time.perf_counter()-t0
     t0=time.perf_counter()
     pred=model.predict(X[ids['validation']])
     metrics=score_stats(y[ids['validation']],pred,model,X[ids['validation']],task)
     predict_seconds=time.perf_counter()-t0
     selection_key='f1' if task=='binary' else 'macro_f1'
     metric=metrics[selection_key]
     record={'protocol':protocol,'task':task,'feature':'B3','model':name,'candidate':j,
       'params':json.dumps(params,sort_keys=True), 'selection_key':selection_key,
       'selection_score':metric,'train_n':len(ids['train']),
       'validation_n':len(ids['validation']),'test_n':len(ids['test']),
       'fit_seconds':fit_seconds,'validation_predict_seconds':predict_seconds,
       'warnings':' | '.join(str(v.message) for v in w),
       **{'validation_'+k:v for k,v in metrics.items()}}
     search.append(record)
     if best is None or metric>best['selection_score']:
      best=record.copy()
     print('VAL',protocol,task,name,j,round(metric,5),'fit',round(fit_seconds,2),'pred',round(predict_seconds,2),flush=True)
     del model
    selected.append(best)
 pd.DataFrame(search).to_csv(out/'candidate_search.csv',index=False)
 pd.DataFrame(selected).to_csv(out/'validation_results.csv',index=False)
 frozen={'status':'frozen_before_test', 'tasks':task_order,'models':list(GRIDS),
  'feature':'B3','feature_names':['B3 / original 20 dimensions'],
  'split_protocols':['S0','S1'],'seed':SEED,'candidate_grid':GRIDS,
  'selection':{'closed95':'validation_macro_f1','binary':'validation_f1','open96':'validation_macro_f1'},
  'no_refit_train_plus_validation':True,
  'choices':[{k:r[k] for k in ['protocol','task','model','params','candidate','selection_score']} for r in selected],
  'notes':'Original team test results already known; test comparison is exploratory, not a fresh independent confirmatory estimate.'}
 (out/'frozen_selection.json').write_text(json.dumps(frozen,indent=2,ensure_ascii=False),encoding='utf-8')
 print('FROZEN ALL VALIDATION SELECTIONS',len(selected),flush=True)
 if args.evaluate_test:
  test_rows=[]
  for choice in selected:
   protocol=choice['protocol']; task=choice['task']; name=choice['model']; param=json.loads(choice['params'])
   split=splits[protocol]; mon=(meta.label96.to_numpy()<95) if task=='closed95' else np.ones(len(meta),dtype=bool)
   tr=np.flatnonzero(mon & (split=='train')); te=np.flatnonzero(mon & (split=='test'))
   y=(meta.label_binary if task=='binary' else meta.label96).to_numpy()
   model=make_model(name,param)
   t0=time.perf_counter();model.fit(X[tr],y[tr]); fit=time.perf_counter()-t0
   t0=time.perf_counter();pred=model.predict(X[te]); m=score_stats(y[te],pred,model,X[te],task); seconds=time.perf_counter()-t0
   eid=f'{protocol}_{task}_B3_{name}'
   pd.DataFrame({'trace_id':meta.trace_id.iloc[te].to_numpy(),
      'url_id':meta.url_id.iloc[te].to_numpy(),'y_true':y[te],'y_pred':pred}).to_csv(out/(eid+'_predictions.csv'),index=False)
   np.save(out/(eid+'_confusion.npy'),confusion_matrix(y[te],pred))
   rec={**choice,'test_fit_seconds':fit,'test_predict_seconds':seconds,**{'test_'+k:v for k,v in m.items()}}
   test_rows.append(rec)
   print('TEST',eid,'accuracy',round(m['accuracy'],5), 'macro_f1',round(m['macro_f1'],5),'fpr',round(m.get('fpr',-1),5),flush=True)
   del model
  pd.DataFrame(test_rows).to_csv(out/'test_results.csv',index=False)
  baseline=pd.read_csv(p/'experiment_results.csv')
  baseline=baseline[(baseline.feature=='B3')&(baseline.model.isin(['LR','Tree','SVM']))].copy()
  novel=pd.DataFrame(test_rows).copy()
  baseline['source']='Feature Team'; novel['source']='Model Team'
  keys=['source','protocol','task','model','feature','params','validation_accuracy','validation_macro_f1','validation_f1','validation_fpr','test_accuracy','test_macro_f1','test_f1','test_precision','test_recall','test_fpr','test_ap','test_roc_auc','test_detection_tpr','test_site_identification']
  combined=pd.concat([baseline,novel],ignore_index=True,sort=False).reindex(columns=keys)
  combined.to_csv(out/'baseline_and_new_test_comparison.csv',index=False)
  print('\nCLOSED-WORLD B3 BASELINE VS NEW (EXPLORATORY TEST):',flush=True)
  print(combined[combined.task=='closed95'][['protocol','model','source','test_accuracy','test_macro_f1']].sort_values(['protocol','test_accuracy'],ascending=[True,False]).to_string(index=False),flush=True)
  print('\nBINARY B3 COMPARISON:',flush=True)
  print(combined[combined.task=='binary'][['protocol','model','source','test_recall','test_fpr','test_precision','test_ap','test_roc_auc']].sort_values(['protocol','model']).to_string(index=False),flush=True)
  print('\nOPEN96 B3 COMPARISON:',flush=True)
  print(combined[combined.task=='open96'][['protocol','model','source','test_accuracy','test_macro_f1','test_detection_tpr','test_site_identification','test_fpr']].sort_values(['protocol','model']).to_string(index=False),flush=True)
  (out/'completion.json').write_text(json.dumps({'status':'completed','models':['RF','kNN'],'tasks':task_order,'num_selected':len(selected),'num_test_evaluated':len(test_rows)},indent=2))
 else:
  print('VALIDATION-ONLY. To evaluate frozen test configurations rerun with --evaluate-test.',flush=True)
 env={'python':platform.python_version(),'scikit_learn':sklearn.__version__,
 'numpy':np.__version__,'pandas':pd.__version__,'seed':SEED,
 'dataset_file_sha256':{fn:hashlib.sha256((p/fn).read_bytes()).hexdigest() for fn in ('feature_matrix.npz','trace_metadata.csv','split_manifest.csv','experiment_results.csv')}}
 (out/'environment_and_hashes.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
 print('DONE',out.resolve(),flush=True)

if __name__=='__main__':
 with threadpool_limits(limits=3): main()
