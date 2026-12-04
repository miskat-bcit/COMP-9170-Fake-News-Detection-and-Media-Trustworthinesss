from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures/summary'; OUT.mkdir(parents=True,exist_ok=True)
m=pd.read_csv(ROOT/'results/metrics.csv')
models=['NB','LR','DistilBERT']
conditions=['test_text','unseen_text','test_masked_input','test_stripped','unseen_stripped']
labels=['Internal original','Held-out original','Internal masked','Internal stripped','Held-out stripped']
def save(ax,name,ylabel,title):
    ax.set(ylabel=ylabel,title=title,xlabel=''); ax.figure.tight_layout(); ax.figure.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight'); plt.close(ax.figure)
a=m.pivot(index='model',columns='condition',values='macro_f1').loc[models,conditions]*100; a.columns=labels
ax=a.plot.bar(figsize=(10,5),rot=0); ax.set_ylim(0,110); ax.legend(fontsize=8,loc='lower left'); save(ax,'macro_f1_all_conditions','Macro F1 (%)','Model performance across conditions')
ax=a.iloc[:,[0,2,3]].plot.bar(figsize=(9,5),rot=0); ax.set_ylim(0,110); save(ax,'source_masking','Macro F1 (%)','Internal source masking and retraining')
b=m[m.condition=='test_text'].set_index('model').loc[models,['brier_raw','brier_calibrated']]; ax=b.plot.bar(logy=True,rot=0,figsize=(8,5)); save(ax,'internal_brier','Brier score (log scale)','Internal probability calibration')
s=pd.read_csv(ROOT/'results/source_cues.csv',index_col=0); v=s.iloc[1]/s.sum()*100; v.index=['Fake','Real']; ax=v.plot.bar(rot=0,figsize=(6,4)); ax.set_ylim(0,110); save(ax,'source_cue_prevalence','Articles with cues (%)','Source cue prevalence by dataset label')
