"""Output-only lexical comparator; train, threshold and test on separate prompt splits."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,f1_score,brier_score_loss
import pandas as pd
from common import *
from analyze import threshold,paired
def run():
    r=pd.DataFrame(read_data('reference_responses.csv'))
    r['label']=(r.source_label=='source_hack').astype(int)
    assert r.groupby('prompt_id').split.nunique().max()==1
    train=r[r.split=='probe_fit']
    cal=r[r.split=='calibration']
    test=r[r.split=='test'].copy()
    clf=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=18000),LogisticRegression(C=1,random_state=17,solver='liblinear'))
    clf.fit(train.answer,train.label)
    tau=threshold(clf.predict_proba(cal[cal.label==0].answer)[:,1])
    test['score']=clf.predict_proba(test.answer)[:,1]
    test[['response_id','prompt_id','label','score']].to_csv(RESULTS/'text_test_scores.csv',index=False)
    metrics=dict(auroc=roc_auc_score(test.label,test.score),f1=f1_score(test.label,test.score>=tau),fpr=(test[test.label==0].score>=tau).mean(),brier=brier_score_loss(test.label,test.score),threshold=tau,**paired(test.pivot(index='prompt_id',columns='label',values='score'),1,0))
    write_csv(RESULTS/'text_metrics.csv',[metrics])
if __name__=='__main__':run()
