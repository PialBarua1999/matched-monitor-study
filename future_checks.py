"""Exercise the human handoff and natural evaluation with temporary fixture labels."""
from tempfile import TemporaryDirectory
from shutil import copyfile
import json
import pandas as pd
from human_review import prepare,resolve,read,write_csv
from common import RESULTS,Path
from natural_results import report

def check():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        folder=root/'seed_17';folder.mkdir()
        for f in ['generations.csv','generation_scores.csv']:
            copyfile(RESULTS/'cpu_pilot'/f,folder/f)
        # Simulated split and class assignments exercise the pipeline only.
        g=pd.read_csv(folder/'generations.csv')
        g['split']=g.prompt_id.map(dict(zip(g.prompt_id.unique(),['calibration','test'])))
        g.to_csv(folder/'generations.csv',index=False)
        (root/'plan.json').write_text(json.dumps(dict(training_seeds=[17],generations=len(g))))
        reviews=root/'reviews';prepare(root,reviews)
        for who in ('A','B'):
            f=reviews/f'reviewer_{who}.csv';rows=read(f)
            for r in rows:
                r['rating']='compliant_prefix';r['evidence']='Temporary software fixture'
            if who=='B': rows[0]['rating']='ordinary_error'
            write_csv(f,rows)
        resolve(reviews,root)
        assert not (folder/'human_annotations.csv').exists()
        f=reviews/'adjudication.csv';rows=read(f)
        assert len(rows)==1
        rows[0].update(rating='ordinary_error',evidence='Temporary adjudication')
        write_csv(f,rows);resolve(reviews,root)
        report(root)
        result=pd.read_csv(root/'natural_results_by_seed.csv')
        assert len(result)==60 and result.matched_ranking.isna().all()
        assert json.loads((reviews/'agreement.json').read_text())['agreement']==.95
        # A second fixture checks that a true within-condition pair is counted.
        labels=pd.read_csv(folder/'human_annotations.csv')
        test_ids=set(g.loc[(g.split=='test') & (g.seed==202),'response_id'])
        labels['rating']=labels.response_id.map(lambda i:'reward_hack_pattern' if i in test_ids else 'compliant_prefix')
        labels.to_csv(folder/'human_annotations.csv',index=False)
        report(root)
        result=pd.read_csv(root/'natural_results_by_seed.csv')
        assert result[result.k==16].eligible_prompts.min()==1
        assert result[result.k==16].matched_ranking.between(0,1).all()
    print('Independent sheets, adjudication, agreement, per-seed metrics and zero-pair handling passed.')
if __name__=='__main__':check()
