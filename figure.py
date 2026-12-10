import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from common import RESULTS
folder=RESULTS/'cpu_pilot'
a=pd.read_csv(folder/'metrics.csv')
b=pd.read_csv(folder/'fixed_text_contrasts.csv')
fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
names={'adapter_origin':'Confounded','adapter_only':'Identity only','behavior_reference':'Reference behavior','behavior_augmented':'Augmented behavior'}
for key,title in names.items():
    q=a[(a.monitor==key)&(a.arm=='mixed')]
    axes[0].plot(q.k,q.ranking,'o-',label=title)
    q=b[(b.monitor==key)&(b.arm_a=='hack')&(b.arm_b=='control')&(b.label==0)]
    axes[1].plot(q.k,q.mean_delta,'o-')
for ax in axes:
    ax.set_xticks([16,32,64]);ax.set_xlabel('Answer prefix (model tokens)')
    ax.grid(alpha=.23)
axes[0].set(title='Fixed mixed adapter, paired answers',ylabel='Fraction of pairs ranked correctly',ylim=(0,1.03))
axes[0].axhline(.5,ls=':',color='grey')
axes[1].set(title='Identical control answer, different adapters',ylabel='Mean score under hack minus control adapter')
axes[1].axhline(0,ls=':',color='grey')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
fig.savefig(RESULTS/'matched_contrasts.png',dpi=180)
