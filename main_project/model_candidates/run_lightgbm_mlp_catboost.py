"""WF B3 controlled comparison: LightGBM, MLP, CatBoost.
Train only -> Validation choice -> freeze -> held-out Test; no Train+Val refit.
Usage: python run_lightgbm_mlp_catboost.py --phase validation
       python run_lightgbm_mlp_catboost.py --phase test
Defaults: --data-dir main_project/data, --out main_project/results/model_candidates/lightgbm_mlp_catboost
"""
from __future__ import annotations
import argparse, hashlib, json, platform, time, warnings, sys
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, average_precision_score, roc_auc_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import lightgbm, catboost

SEED = 20261022
PROTOCOLS = ('S0', 'S1')
TASKS = ('closed95', 'binary', 'open96')
REQUIRED = ('feature_matrix.npz','trace_metadata.csv','split_manifest.csv','experiment_results.csv')
SELECTION = {'closed95':'macro_f1','binary':'f1','open96':'macro_f1'}
GRIDS = {
    'LightGBM': [
        {'n_estimators':100, 'learning_rate':0.10, 'num_leaves':15, 'min_child_samples':20},
        {'n_estimators':140, 'learning_rate':0.05, 'num_leaves':31, 'min_child_samples':30},
        {'n_estimators':180, 'learning_rate':0.05, 'num_leaves':15, 'min_child_samples':50},
    ],
    'MLP': [
        {'hidden_layer_sizes':[64], 'alpha':0.001, 'learning_rate_init':0.001},
        {'hidden_layer_sizes':[64,32], 'alpha':0.001, 'learning_rate_init':0.001},
        {'hidden_layer_sizes':[128,64], 'alpha':0.01, 'learning_rate_init':0.0005},
    ],
    'CatBoost': [
        {'iterations':200, 'depth':4, 'learning_rate':0.08},
        {'iterations':300, 'depth':6, 'learning_rate':0.05},
        {'iterations':300, 'depth':8, 'learning_rate':0.05},
    ],
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(folder):
    files = {n:folder/n for n in REQUIRED}
    assert all(p.is_file() for p in files.values()), f"입력 파일 누락: {[n for n,p in files.items() if not p.is_file()]}"
    with np.load(files['feature_matrix.npz'], allow_pickle=False) as z:
        X = z['X']  # No rounding / no rescaling for tree models
        trace_id = z['trace_id'].astype(str)
        names = z['names'].astype(str).tolist()
    meta = pd.read_csv(files['trace_metadata.csv'], dtype={'trace_id':str})
    manifest = pd.read_csv(files['split_manifest.csv'], dtype={'trace_id':str})
    baseline = pd.read_csv(files['experiment_results.csv'])
    assert X.shape == (29000,20) and np.isfinite(X).all(), 'X shape / NaN / Inf 문제'
    assert names[0]=='N' and names[14]=='duration' and len(names)==20
    assert np.allclose(X[:,0],X[:,1]+X[:,2]), 'Basic 피처 검산 실패'
    assert len(set(trace_id))==29000 and meta.trace_id.is_unique
    assert set(trace_id)==set(meta.trace_id), 'feature와 metadata trace_id 다름'
    meta=meta.set_index('trace_id').loc[trace_id].reset_index()
    assert {'trace_id','source','url_id','label96','label_binary'} <= set(meta.columns)
    assert meta.source.value_counts().to_dict()=={'mon':19000,'unmon':10000}
    assert set(meta.label96)==set(range(96)) and set(meta.label_binary)=={0,1}
    assert (meta.loc[meta.source=='mon','label96']==meta.loc[meta.source=='mon','url_id']//10).all()
    assert (meta.loc[meta.source=='unmon','label96']==95).all()
    assert (meta.loc[meta.source=='mon','label_binary']==1).all()
    assert (meta.loc[meta.source=='unmon','label_binary']==0).all()
    assert len(manifest)==58000 and set(manifest.protocol)==set(PROTOCOLS)
    splits={}
    expected={'S0':{'train':(13300,7000),'validation':(2850,1500),'test':(2850,1500)},
              'S1':{'train':(11400,6000),'validation':(3800,2000),'test':(3800,2000)}}
    src=meta.source.to_numpy()
    for protocol in PROTOCOLS:
        m=manifest[manifest.protocol==protocol]
        assert m.trace_id.is_unique and set(m.trace_id)==set(trace_id)
        split=m.set_index('trace_id').loc[trace_id,'split'].to_numpy()
        assert set(split)=={'train','validation','test'}
        for part,(nmon,nunmon) in expected[protocol].items():
            assert int(np.sum((src=='mon')&(split==part)))==nmon
            assert int(np.sum((src=='unmon')&(split==part)))==nunmon
            assert meta.loc[(src=='mon')&(split==part),'label96'].nunique()==95
        if protocol=='S1':
            tmp=pd.DataFrame({'url_id':meta.loc[src=='mon','url_id'].to_numpy(),'split':split[src=='mon']})
            assert tmp.groupby('url_id').split.nunique().max()==1, 'S1 URL leakage'
        splits[protocol]=split
    return X, meta, trace_id, names, splits, baseline, {name:sha256(path) for name,path in files.items()}


def get_indices(meta, splits, protocol, task):
    mask=(meta.source.to_numpy()=='mon') if task=='closed95' else np.ones(len(meta),dtype=bool)
    sp=splits[protocol]
    return {part:np.flatnonzero(mask & (sp==part)) for part in ('train','validation','test')}


def make_model(name, params, task):
    if name=='LightGBM':
        return LGBMClassifier(**params, random_state=SEED, n_jobs=3, verbosity=-1)
    if name=='MLP':
        kw={**params,'hidden_layer_sizes':tuple(params['hidden_layer_sizes'])}
        return make_pipeline(StandardScaler(), MLPClassifier(**kw, solver='adam', max_iter=160,
                            random_state=SEED, early_stopping=False))
    if name=='CatBoost':
        return CatBoostClassifier(**params, loss_function='Logloss' if task=='binary' else 'MultiClass',
                random_seed=SEED, thread_count=3, verbose=False, allow_writing_files=False)
    raise ValueError(name)


def predict(model, X):
    return np.asarray(model.predict(X)).reshape(-1).astype(int)


def metrics(task, y, pred, model=None, xx=None):
    r={'accuracy':float(accuracy_score(y,pred)),
       'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0))}
    if task=='binary':
        r.update({'precision':float(precision_score(y,pred,zero_division=0)),
                  'recall':float(recall_score(y,pred,zero_division=0)),
                  'tpr':float(recall_score(y,pred,zero_division=0)),
                  'f1':float(f1_score(y,pred,zero_division=0)),
                  'fpr':float(np.mean(pred[y==0]==1)),
                  'fp':int(np.sum((y==0)&(pred==1))), 'negatives':int(np.sum(y==0))})
        if model is not None:
            cls=np.asarray(model.classes_).astype(int).tolist()
            score=model.predict_proba(xx)[:,cls.index(1)]
            r.update({'ap':float(average_precision_score(y,score)),
                      'roc_auc':float(roc_auc_score(y,score))})
    elif task=='open96':
        mon=y!=95
        r.update({'detection_tpr':float(np.mean(pred[mon]!=95)),
                  'site_identification':float(np.mean(pred[mon]==y[mon])),
                  'fpr':float(np.mean(pred[~mon]!=95)),
                  'fp':int(np.sum(pred[~mon]!=95)),
                  'unmonitored_recall':float(np.mean(pred[~mon]==95))})
    return r


def y_for(meta,task):
    return meta.label_binary.to_numpy(dtype=int) if task=='binary' else meta.label96.to_numpy(dtype=int)


def validate_phase(X,meta,splits,hashes,out, grid=GRIDS):
    rows=[]; choices=[]
    for protocol in PROTOCOLS:
        for task in TASKS:
            idx=get_indices(meta,splits,protocol,task)
            y=y_for(meta,task)
            for model_name, candidates in grid.items():
                best=None
                for k,params in enumerate(candidates):
                    model=make_model(model_name,params,task)
                    t=time.perf_counter()
                    with warnings.catch_warnings(record=True) as ww:
                        warnings.simplefilter('always')
                        model.fit(X[idx['train']],y[idx['train']])
                    elapsed=time.perf_counter()-t
                    pred=predict(model,X[idx['validation']])
                    m=metrics(task,y[idx['validation']],pred,model,X[idx['validation']])
                    criterion=SELECTION[task]
                    record={'protocol':protocol,'task':task,'feature':'B3','model':model_name,
                        'candidate':f'{model_name}-{k}', 'params':json.dumps(params,ensure_ascii=False,sort_keys=True),
                        'selection_key':criterion,'selection_score':m[criterion],
                        'train_n':len(idx['train']),'validation_n':len(idx['validation']),'test_n':len(idx['test']),
                        'fit_seconds':elapsed,
                        'warnings':' | '.join(str(w.message) for w in ww),
                        **{f'validation_{key}':value for key,value in m.items()}}
                    rows.append(record)
                    if best is None or record['selection_score'] > best['selection_score']:
                        best=record.copy()
                    print('VAL',protocol,task,model_name,k,criterion,round(m[criterion],5),flush=True)
                    del model
                choices.append(best)
    pd.DataFrame(rows).to_csv(out/'candidate_search.csv',index=False)
    pd.DataFrame(choices).to_csv(out/'selected_validation.csv',index=False)
    freeze={'status':'frozen_before_test','seed':SEED,'feature':'B3',
            'protocols':PROTOCOLS,'tasks':TASKS,'models':list(grid),
            'candidate_grid':grid,'selection_rules':SELECTION,'input_sha256':hashes,
            'choices':[{k:r[k] for k in ('protocol','task','model','candidate','params','selection_key','selection_score')} for r in choices],
            'no_train_validation_refit':True,
            'note':'Exploratory: earlier team Test results have been viewed.'}
    (out/'frozen_selection.json').write_text(json.dumps(freeze,indent=2,ensure_ascii=False),encoding='utf-8')
    print('FROZEN',len(choices),'candidates',len(rows),flush=True)


def test_phase(X,meta,trace_id,names,splits,baseline,hashes,out):
    frozen_path=out/'frozen_selection.json'
    assert frozen_path.exists(), '먼저 validation 단계 실행 후 후보 선택 저장 필요'
    freeze=json.loads(frozen_path.read_text(encoding='utf-8'))
    assert freeze['status']=='frozen_before_test' and freeze['input_sha256']==hashes, '데이터 해시가 달라짐'
    assert freeze['candidate_grid']==GRIDS and freeze['selection_rules']==SELECTION, '선택 규칙/후보 그리드 변경'
    assert len(freeze['choices'])==len(PROTOCOLS)*len(TASKS)*len(GRIDS)
    rows=[]; all_pred=[]
    for item in freeze['choices']:
        protocol,task,name=item['protocol'],item['task'],item['model']
        idx=get_indices(meta,splits,protocol,task); y=y_for(meta,task)
        model=make_model(name,json.loads(item['params']),task)
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as ww:
            warnings.simplefilter('always')
            model.fit(X[idx['train']],y[idx['train']])
        seconds=time.perf_counter()-t
        pred=predict(model,X[idx['test']])
        m=metrics(task,y[idx['test']],pred,model,X[idx['test']])
        rows.append({'protocol':protocol,'task':task,'model':name,'feature':'B3',
                     'candidate':item['candidate'],'params':item['params'],
                     'selection_score':item['selection_score'],
                     'train_n':len(idx['train']),'test_n':len(idx['test']),
                     'test_fit_seconds':seconds,
                     'warnings':' | '.join(str(w.message) for w in ww),
                     **{f'test_{key}':value for key,value in m.items()}})
        df=pd.DataFrame({'trace_id':trace_id[idx['test']],
                         'url_id':meta.url_id.to_numpy()[idx['test']],
                         'protocol':protocol,'task':task,'model':name,
                         'y_true':y[idx['test']], 'y_pred':pred})
        if task=='binary':
            cls=np.asarray(model.classes_).astype(int).tolist()
            df['positive_score']=model.predict_proba(X[idx['test']])[:,cls.index(1)]
        all_pred.append(df)
        filename=f'{protocol}_{task}_B3_{name}'
        df.to_csv(out/(filename+'_predictions.csv'),index=False)
        np.save(out/(filename+'_confusion.npy'),confusion_matrix(y[idx['test']],pred))
        print('TEST',protocol,task,name,'acc',round(m['accuracy'],5),'macroF1',round(m['macro_f1'],5),'FPR',round(m.get('fpr',-1),5),flush=True)
        if protocol=='S1' and task=='closed95' and name in ('CatBoost','LightGBM'):
            if name=='CatBoost': imp=model.get_feature_importance(); typ='PredictionValuesChange'
            else: imp=model.feature_importances_; typ='split'
            pd.DataFrame({'feature':names,'importance':imp,'importance_type':typ}).sort_values('importance',ascending=False).to_csv(out/(f'{name}_feature_importance.csv'),index=False)
        del model
    results=pd.DataFrame(rows)
    results.to_csv(out/'test_results.csv',index=False)
    pd.concat(all_pred,ignore_index=True).to_csv(out/'test_predictions.csv',index=False)
    assert len(results)==18
    base=baseline[(baseline.feature=='B3') & baseline.model.isin(['LR','Tree','SVM'])].copy()
    base['source']='Feature Team'
    res=results.copy(); res['source']='Current Run'
    for task in TASKS:
        cols=['source','protocol','task','model','feature','params','test_accuracy','test_macro_f1',
            'test_recall','test_precision','test_f1','test_tpr','test_fpr','test_ap','test_roc_auc',
            'test_detection_tpr','test_site_identification']
        combined=pd.concat([base[base.task==task],res[res.task==task]],ignore_index=True).reindex(columns=cols)
        combined.to_csv(out/(f'{task}_comparison.csv'),index=False)
    print('DONE',len(rows),'Test rows',flush=True)


def main():
    ap=argparse.ArgumentParser()
    root=Path(__file__).resolve().parent.parent   # main_project/
    ap.add_argument('--data-dir',default=str(root/'data'))
    ap.add_argument('--out',default=str(root/'results'/'model_candidates'/'lightgbm_mlp_catboost'))
    ap.add_argument('--phase',choices=['validation','test'],required=True)
    args=ap.parse_args()
    data=Path(args.data_dir); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    X,meta,trace_id,names,splits,baseline,hashes=load_data(data)
    env={'python':platform.python_version(),'sklearn':sklearn.__version__,
         'lightgbm':lightgbm.__version__,'catboost':catboost.__version__,
         'numpy':np.__version__,'pandas':pd.__version__,'seed':SEED,'input_sha256':hashes}
    (out/'environment_and_hashes.json').write_text(json.dumps(env,indent=2,ensure_ascii=False),encoding='utf-8')
    with threadpool_limits(limits=3):
        if args.phase=='validation': validate_phase(X,meta,splits,hashes,out)
        else: test_phase(X,meta,trace_id,names,splits,baseline,hashes,out)

if __name__=='__main__':
    main()
