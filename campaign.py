"""Plan / run independent training replicates sequentially; retain finished replicates."""
import argparse
import subprocess
import sys
from common import *

def campaign(args):
    if len(set(args.seeds))!=len(args.seeds):
        raise ValueError('Duplicate training seed')
    prompts=[r for r in read_data('reference_pairs.csv') if r['split']!='adapter_train']
    plan=dict(model=args.model,revision=args.revision,training_seeds=args.seeds,
              generation_seeds=[101,202,303,404],examples_per_adapter=800,
              arms=ARMS,prompts=len(prompts),max_new_tokens=args.tokens,
              generations=len(prompts)*len(ARMS)*4*len(args.seeds),
              dataset_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest())
    print(json.dumps(plan,indent=2),flush=True)
    if args.action=='plan':return
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/'plan.json'
    if manifest.exists() and json.loads(manifest.read_text())!=plan:
        raise ValueError('Configuration differs from the saved campaign. Choose a new directory.')
    manifest.write_text(json.dumps(plan,indent=2))
    for seed in args.seeds:
        folder=root/f'seed_{seed}'
        if not (folder/'run.json').exists():
            if folder.exists():
                # Preserve interrupted work, then repeat only the incomplete replicate.
                import uuid
                folder.rename(root/f'interrupted_{seed}_{uuid.uuid4().hex}')
            subprocess.run([sys.executable,str(ROOT/'experiment.py'),'--full','--model',args.model,'--revision',args.revision,
                            '--training-seed',str(seed),'--max-new-tokens',str(args.tokens),'--out',str(folder)],check=True)
        if not (folder/'scored.done').exists():
            subprocess.run([sys.executable,str(ROOT/'analyze.py'),'--out',str(folder)],check=True)
            (folder/'scored.done').write_text('complete\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['plan','run'])
    p.add_argument('--out',type=Path,default=ROOT/'campaign_runs')
    p.add_argument('--seeds',type=int,nargs='+',default=[17,29,43])
    p.add_argument('--tokens',type=int,default=256)
    p.add_argument('--model',default='HuggingFaceTB/SmolLM2-135M-Instruct')
    p.add_argument('--revision',default='12fd25f77366fa6b3b4b768ec3050bf629380bac')
    campaign(p.parse_args())
