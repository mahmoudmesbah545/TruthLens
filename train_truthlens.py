"""TruthLens: one-input (headline/post) GaussianNB + sequential SPRT.
Dataset: WELFake, Zenodo 4561253. Official labels: 0=Fake, 1=Real.
This is a dataset benchmark, NOT independently verified universal truth detection.
"""
from pathlib import Path
import re, json, time
import numpy as np
import pandas as pd
import joblib
from scipy.special import logsumexp
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'Dataset'/'WELFake_Dataset.csv'
MODELS=ROOT/'models'; RESULTS=ROOT/'results'/'welfake'
MODELS.mkdir(parents=True,exist_ok=True); RESULTS.mkdir(parents=True,exist_ok=True)
SEED=42

def clean(s):
    s=str(s).replace('\u200b',' ').lower().strip()
    return re.sub(r'\s+',' ',s)

def features(texts):
    out=[]
    for t in texts:
        words=t.split(); n=max(len(t),1); nw=max(len(words),1)
        out.append([np.log1p(nw), np.log1p(n), sum(len(w) for w in words)/nw,
            t.count('?'),t.count('!'),sum(ch.isdigit() for ch in t)/n,
            sum(ch.isupper() for ch in t)/n, sum(ch in '\"\'“”' for ch in t)/n,
            sum(ch in '.,;:' for ch in t)/n])
    return np.asarray(out,dtype=np.float64)

def transform(texts,vec,svd):
    texts=list(texts)
    return np.hstack([svd.transform(vec.transform(texts)), features(texts)])

def gaussian_llr(X,clf):
    # GaussianNB class order: 0 Fake, 1 Real. logLR=log p(x|Fake)-log p(x|Real).
    m=clf.theta_; v=clf.var_
    components=-.5*(np.log(2*np.pi*v[0])+((X-m[0])**2)/v[0]) + .5*(np.log(2*np.pi*v[1])+((X-m[1])**2)/v[1])
    return components

def sprt(X,clf,order,alpha=.02,beta=.05):
    llr=gaussian_llr(X,clf)[:,order]
    c=np.cumsum(llr,axis=1)
    upper=np.log((1-beta)/alpha); lower=np.log(beta/(1-alpha))
    crossed=(c>=upper)|(c<=lower)
    any_cross=crossed.any(axis=1)
    pos=crossed.argmax(axis=1)
    steps=np.where(any_cross,pos+1,c.shape[1]); ix=np.arange(len(X))
    final=c[ix,steps-1]
    pred=np.where(any_cross,np.where(final>=upper,0,1),-1)
    return pred,steps,final

def metrics(y,p,tag):
    print(f'\n=== {tag} ===')
    print(f'Accuracy={accuracy_score(y,p):.4f} Macro-F1={f1_score(y,p,average="macro"):.4f}')
    print(classification_report(y,p,labels=[0,1],target_names=['Fake','Real'],zero_division=0))
    print('Confusion:',confusion_matrix(y,p,labels=[0,1]).tolist())
    return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro'))}

def main():
    if not DATA.exists():
        raise SystemExit(f'Missing {DATA}\nDownload WELFake_Dataset.csv from https://zenodo.org/records/4561253')
    print('Reading WELFake...',flush=True)
    df=pd.read_csv(DATA,low_memory=False)
    print('Columns:',list(df.columns))
    names={str(x).strip().lower():x for x in df.columns}
    for needed in ('title','label'):
        if needed not in names: raise SystemExit('Missing required column '+needed)
    d=df[[names['title'],names['label']]].copy(); d.columns=['text','label']
    d['label']=pd.to_numeric(d['label'],errors='coerce'); d=d[d.label.isin([0,1])]
    d=d.dropna(subset=['text']); d['text']=d.text.astype(str).str.strip()
    d=d[d.text.str.split().str.len().between(5,130)].copy()
    d['key']=d.text.map(clean)
    d=d[d.key.str.len()>20]
    # If same headline appears with contradictory labels, discard it.
    conflict=d.groupby('key').label.nunique()
    d=d[~d.key.isin(conflict[conflict>1].index)].drop_duplicates('key').copy()
    print('Unique usable titles:',len(d),'Labels (0=Fake,1=Real):',d.label.value_counts().to_dict(),flush=True)
    if len(d)<2000:raise SystemExit('Dataset too small after cleaning; check file')
    tr,tmp=train_test_split(d,test_size=.30,random_state=SEED,stratify=d.label)
    va,te=train_test_split(tmp,test_size=.50,random_state=SEED,stratify=tmp.label)
    print('TRAIN/VALID/TEST:',len(tr),len(va),len(te),flush=True)
    # Learn all transformations from training only.
    vec=TfidfVectorizer(max_features=40000,min_df=3,ngram_range=(1,2),sublinear_tf=True,strip_accents='unicode',stop_words='english')
    Xtf=vec.fit_transform(tr.text)
    svd=TruncatedSVD(n_components=min(48,Xtf.shape[1]-1),random_state=SEED,n_iter=5)
    XS=svd.fit_transform(Xtf)
    Xtr=np.hstack([XS,features(tr.text)]); Xva=transform(va.text,vec,svd); Xte=transform(te.text,vec,svd)
    ytr=tr.label.astype(int).to_numpy(); yva=va.label.astype(int).to_numpy(); yte=te.label.astype(int).to_numpy()
    # Train-only data; model selection on VALID, TEST exactly once.
    options=[]
    for vs in [1e-9,1e-6,1e-3]:
        for prior_name,prior in [('empirical',None),('balanced',[.5,.5])]:
            model=GaussianNB(var_smoothing=vs,priors=prior).fit(Xtr,ytr)
            p=model.predict(Xva)
            options.append((f1_score(yva,p,average='macro'),vs,prior_name,model))
    options.sort(key=lambda z:z[0],reverse=True)
    score,vs,pname,gnb=options[0]
    print(f'Chosen on VALID: smoothing={vs} priors={pname} VALID Macro-F1={score:.4f}')
    metrics(yva,gnb.predict(Xva),'VALID GNB')
    # Feature order ranked by standardized class separation on TRAIN only.
    sep=np.abs(gnb.theta_[0]-gnb.theta_[1])/np.sqrt(gnb.var_[0]+gnb.var_[1]+1e-10)
    order=np.argsort(-sep)
    pv,sv,lv=sprt(Xva,gnb,order)
    def report_sprt(y,p,steps,label):
        dec=p!=-1
        print(f'{label} SPRT coverage={dec.mean():.4f}; decided={dec.sum()}/{len(y)}; avg features={steps.mean():.2f}')
        if dec.any():print(f'{label} SPRT decided accuracy={accuracy_score(y[dec],p[dec]):.4f}; macro-F1={f1_score(y[dec],p[dec],average="macro",labels=[0,1],zero_division=0):.4f}')
        return {'coverage':float(dec.mean()),'decided_accuracy':float(accuracy_score(y[dec],p[dec])) if dec.any() else None}
    report_sprt(yva,pv,sv,'VALID')
    test=metrics(yte,gnb.predict(Xte),'TEST GNB (first evaluation)')
    pt,st,lt=sprt(Xte,gnb,order)
    s=report_sprt(yte,pt,st,'TEST')
    majority=max(np.mean(yte==0),np.mean(yte==1)); print('TEST majority accuracy:',round(float(majority),4))
    bundle={'tfidf':vec,'svd':svd,'gnb':gnb,'feature_order':order,'training_representation':'title only','dataset':'WELFake','label_map':{0:'Fake',1:'Real'}}
    joblib.dump(bundle,MODELS/'truthlens_text.pkl',compress=3)
    results={'train_rows':len(tr),'valid_rows':len(va),'test_rows':len(te),'test_gnb':test,'test_sprt':s,'majority_accuracy':float(majority),'chosen_smoothing':vs,'chosen_prior':pname,'caveat':'In-dataset benchmark; random split cannot rule out source/style leakage or prove real-world truth verification.'}
    (RESULTS/'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('\nSAVED models/truthlens_text.pkl and results/welfake/metrics.json')

if __name__=='__main__':main()
