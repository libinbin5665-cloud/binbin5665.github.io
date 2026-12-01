"""Reproduce the course analysis. Run: python analysis.py (Python >=3.12)."""
from pathlib import Path
import hashlib, json, platform, importlib.metadata
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
    recall_score, precision_score, f1_score, brier_score_loss, confusion_matrix,
    roc_curve, precision_recall_curve)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

ROOT=Path(__file__).resolve().parent
for sub in ['data','results','figures']: (ROOT/sub).mkdir(exist_ok=True)
SEED=42
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'figure.dpi':140,'savefig.bbox':'tight','axes.titleweight':'bold'})
COLORS=['#087f8c','#df7145']
def save(name):
    plt.savefig(ROOT/'figures'/f'{name}.png',dpi=180)
    plt.savefig(ROOT/'figures'/f'{name}.pdf')
    plt.close()
def dump(name,obj):
    (ROOT/'results'/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def metrics(y,p):
    pred=np.asarray(p)>=.5
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),
      accuracy=accuracy_score(y,pred),sensitivity=recall_score(y,pred),specificity=tn/(tn+fp),
      precision=precision_score(y,pred,zero_division=0),f1=f1_score(y,pred),
      brier=brier_score_loss(y,p),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

# The package copy is exported once; all following operations explicitly read the CSV.
csv=ROOT/'data'/'wdbc.csv'
if not csv.exists():
    ds=load_breast_cancer(as_frame=True)
    raw=ds.data.copy()
    raw.insert(0,'row_id',np.arange(1,len(raw)+1))
    raw['malignant']=(ds.target==0).astype(int) # sklearn: 0=malignant, 1=benign
    raw.to_csv(csv,index=False,float_format='%.12g')
df=pd.read_csv(csv)
features=[c for c in df if c not in ['row_id','malignant']]
X=df[features]; y=df.malignant
assert df.shape==(569,32) and set(y)=={0,1}
assert not df.row_id.duplicated().any()
assert np.isfinite(X.to_numpy()).all()
tr,te=train_test_split(np.arange(len(df)),test_size=.2,stratify=y,random_state=SEED)
Xtr,Xte=X.iloc[tr],X.iloc[te]; ytr,yte=y.iloc[tr],y.iloc[te]
pd.DataFrame({'row_id':df.row_id,'split':np.where(np.isin(np.arange(len(df)),tr),'train','test')}).to_csv(ROOT/'results'/'split.csv',index=False)
audit=dict(n=len(df),p=len(features),malignant=int(y.sum()),benign=int((1-y).sum()),
 missing=int(X.isna().sum().sum()),duplicate_features=int(X.duplicated().sum()),
 train_n=len(tr),test_n=len(te),train_m=int(ytr.sum()),test_m=int(yte.sum()),
 train_b=int((1-ytr).sum()),test_b=int((1-yte).sum()),seed=SEED,
 sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
 train_outlier_rows=int(((Xtr<Xtr.quantile(.25)-1.5*(Xtr.quantile(.75)-Xtr.quantile(.25)))|
 (Xtr>Xtr.quantile(.75)+1.5*(Xtr.quantile(.75)-Xtr.quantile(.25)))).any(axis=1).sum()))
dump('audit.json',audit)

# Prespecified descriptive inference on the training partition only.
rows=[]
for f in features:
    a=Xtr.loc[ytr==0,f]; b=Xtr.loc[ytr==1,f]
    u,p=stats.mannwhitneyu(b,a,alternative='two-sided',method='asymptotic')
    def desc(s):return f'{s.median():.3g} [{s.quantile(.25):.3g}, {s.quantile(.75):.3g}]'
    rows.append(dict(feature=f,benign=desc(a),malignant=desc(b),p=float(p),
       rank_biserial=float(2*u/(len(a)*len(b))-1)))
tab=pd.DataFrame(rows);tab['q']=multipletests(tab.p,method='fdr_bh')[1]
tab.to_csv(ROOT/'results'/'statistics.csv',index=False)
infer_features=['mean radius','mean texture','mean smoothness']
z=(Xtr[infer_features]-Xtr[infer_features].mean())/Xtr[infer_features].std(ddof=0)
fit=sm.Logit(ytr,sm.add_constant(z)).fit(disp=False)
ci=fit.conf_int(); odds=[]
for f in infer_features:
    odds.append(dict(feature=f,OR=float(np.exp(fit.params[f])),low=float(np.exp(ci.loc[f,0])),
       high=float(np.exp(ci.loc[f,1])),p=float(fit.pvalues[f])))
pd.DataFrame(odds).to_csv(ROOT/'results'/'odds_ratios.csv',index=False)

cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
models={
 'Logistic regression':(make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
    LogisticRegression(max_iter=5000,random_state=SEED)),{'logisticregression__C':[.01,.1,1,10]}),
 'Random forest':(make_pipeline(SimpleImputer(strategy='median'),
    RandomForestClassifier(n_estimators=400,random_state=SEED,n_jobs=1)),
    {'randomforestclassifier__max_depth':[None,5], 'randomforestclassifier__min_samples_leaf':[1,3]})}
results={}; searches={}; scores={}
for name,(model,grid) in models.items():
    search=GridSearchCV(model,grid,cv=cv,scoring='roc_auc',n_jobs=2,refit=True)
    search.fit(Xtr,ytr); searches[name]=search
    res=pd.DataFrame(search.cv_results_)
    res.to_csv(ROOT/'results'/('cv_logistic.csv' if name.startswith('Logistic') else 'cv_forest.csv'),index=False)
    scores[name]=search.predict_proba(Xte)[:,1]
    results[name]={'cv_auc':float(search.best_score_),
       'cv_sd':float(res.iloc[search.best_index_].std_test_score),
       'best_params':search.best_params_,'metrics':metrics(yte,scores[name])}
chosen=max(results,key=lambda n:results[n]['cv_auc'])
# Fixed-prediction stratified bootstrap: conditions on this trained model, no refitting.
rng=np.random.default_rng(2026); yi=yte.to_numpy(); idx0=np.flatnonzero(yi==0);idx1=np.flatnonzero(yi==1)
boot={n:{k:[] for k in ['auc','ap','accuracy','sensitivity','specificity','brier']} for n in models}
auc_diff=[]
for _ in range(2000):
    ix=np.r_[rng.choice(idx0,len(idx0),replace=True),rng.choice(idx1,len(idx1),replace=True)]
    for n in models:
        m=metrics(yi[ix],scores[n][ix])
        for k in boot[n]:boot[n][k].append(m[k])
    auc_diff.append(boot['Logistic regression']['auc'][-1]-boot['Random forest']['auc'][-1])
for n in models:
    results[n]['ci']={k:np.quantile(v,[.025,.975]).tolist() for k,v in boot[n].items()}
    m=results[n]['metrics']
    results[n]['wilson']={
      'sensitivity':list(proportion_confint(m['tp'],m['tp']+m['fn'],method='wilson')),
      'specificity':list(proportion_confint(m['tn'],m['tn']+m['fp'],method='wilson'))}
baseline=metrics(yte,np.repeat(ytr.mean(),len(yte)))
curves={}
for n in models:
    fpr,tpr,_=roc_curve(yte,scores[n]);prec,rec,_=precision_recall_curve(yte,scores[n])
    obs,mean=calibration_curve(yte,scores[n],n_bins=5,strategy='quantile')
    curves[n]={'fpr':fpr.tolist(),'tpr':tpr.tolist(),'precision':prec.tolist(),
     'recall':rec.tolist(),'observed':obs.tolist(),'predicted':mean.tolist()}
report=dict(audit=audit,models=results,selected=chosen,baseline=baseline,
 auc_difference_ci=np.quantile(auc_diff,[.025,.975]).tolist(),odds=odds,
 q_significant=int((tab.q<.05).sum()),curves=curves,
 test_rows=[dict(row_id=int(df.row_id.iloc[j]),actual=int(y.iloc[j]),
    logistic=float(scores['Logistic regression'][k]),forest=float(scores['Random forest'][k])) for k,j in enumerate(te)])
dump('summary.json',report)
pd.DataFrame(report['test_rows']).to_csv(ROOT/'results'/'test_predictions.csv',index=False)

fig,axs=plt.subplots(1,3,figsize=(11,3.3))
for ax,f in zip(axs,infer_features):
    ax.boxplot([Xtr.loc[ytr==0,f],Xtr.loc[ytr==1,f]],tick_labels=['Benign','Malignant'],
      patch_artist=True,boxprops={'facecolor':'#d8e9e8'},medianprops={'color':COLORS[1]})
    ax.set_title(f.title());ax.set_ylabel('Feature value')
fig.suptitle('Training data: prespecified morphology features',y=1.04);fig.tight_layout();save('distributions')
corr=Xtr.iloc[:,:10].corr(method='spearman')
fig,ax=plt.subplots(figsize=(8.5,7));im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r')
labels=[f.replace('mean ','') for f in corr]
ax.set_xticks(range(10),labels,rotation=45,ha='right');ax.set_yticks(range(10),labels)
fig.colorbar(im,ax=ax,label='Spearman correlation');ax.set_title('Training data: 10 mean features')
fig.tight_layout();save('correlation')
fig,axs=plt.subplots(1,2,figsize=(10,4))
for n,c in zip(models,COLORS):
    d=curves[n];m=results[n]['metrics']
    axs[0].plot(d['fpr'],d['tpr'],color=c,label=f'{n}: AUC {m["auc"]:.3f}')
    axs[1].step(d['recall'],d['precision'],where='post',color=c,label=f'{n}: AP {m["ap"]:.3f}')
axs[0].plot([0,1],[0,1],'--',c='#aaa');axs[1].axhline(yte.mean(),ls='--',c='#aaa')
for ax,xlab,ylab,title in zip(axs,['False positive rate','Recall'],['True positive rate','Precision'],['ROC on held-out test set','Precision-recall on held-out test set']):
    ax.set(xlabel=xlab,ylabel=ylab,title=title,xlim=(0,1),ylim=(0,1.03));ax.legend(fontsize=8,loc='lower left')
fig.tight_layout();save('roc_pr')
fig,axs=plt.subplots(1,2,figsize=(9,3.7))
for ax,n in zip(axs,models):
    cm=confusion_matrix(yte,scores[n]>=.5,labels=[0,1]);ax.imshow(cm,cmap='Blues',vmin=0,vmax=72)
    for i in range(2):
      for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=20,color='white' if cm[i,j]>36 else '#183849')
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Benign','Malignant'],yticklabels=['Benign','Malignant'],xlabel='Predicted label',ylabel='Actual label',title=n+' (threshold 0.50)')
fig.tight_layout();save('confusion')
fig,ax=plt.subplots(figsize=(7,4))
ax.plot([0,1],[0,1],'--',c='#aaa',label='Ideal calibration')
for n,c in zip(models,COLORS):
    d=curves[n];ax.plot(d['predicted'],d['observed'],'o-',c=c,label=f'{n}: Brier {results[n]["metrics"]["brier"]:.3f}')
ax.set(xlabel='Mean predicted probability',ylabel='Observed malignant fraction',title='Test-set calibration (5 quantile bins)',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8);fig.tight_layout();save('calibration')
perm=permutation_importance(searches[chosen].best_estimator_,Xte,yte,scoring='roc_auc',n_repeats=30,random_state=SEED,n_jobs=2)
imp=pd.DataFrame({'feature':features,'importance':perm.importances_mean,'sd':perm.importances_std}).sort_values('importance',ascending=False)
imp.to_csv(ROOT/'results'/'importance.csv',index=False)
top=imp.head(10).iloc[::-1];fig,ax=plt.subplots(figsize=(8,4.7))
ax.barh(top.feature,top.importance,xerr=top.sd,color=COLORS[0],alpha=.85,capsize=2)
ax.axvline(0,c='#aaa',lw=1);ax.set(xlabel='Decrease in ROC-AUC after permutation',title='Selected model: test-set permutation importance')
fig.tight_layout();save('importance')
fig,ax=plt.subplots(figsize=(7,3.5));o=pd.DataFrame(odds)
ax.errorbar(o.OR,range(3),xerr=[o.OR-o.low,o.high-o.OR],fmt='o',color=COLORS[0],capsize=4)
ax.axvline(1,ls='--',c='#aaa');ax.set(xscale='log',yticks=range(3),yticklabels=o.feature,xlabel='Adjusted odds ratio per training SD (95% CI)',title='Prespecified 3-feature logistic association model')
fig.tight_layout();save('odds')
packages=['numpy','pandas','scipy','scikit-learn','statsmodels','matplotlib']
versions={n:importlib.metadata.version(n) for n in packages}
(ROOT/'requirements.txt').write_text('\n'.join(f'{n}=={v}' for n,v in versions.items())+'\n',encoding='utf-8')
dump('environment.json',{'python':platform.python_version(),'packages':versions})
print(json.dumps({k:v for k,v in report.items() if k not in ['test_rows','curves']},ensure_ascii=False,indent=2))
