import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from src.features import ROOT

def main():
    d=pd.read_csv(ROOT/'results/test_metrics.csv')
    dest=ROOT/'results/figures';dest.mkdir(exist_ok=True)
    plt.style.use('dark_background')
    fig,ax=plt.subplots(figsize=(10,6))
    d=d.sort_values('BalancedAccuracy')
    ax.barh(d.Model,d.BalancedAccuracy,color=['#48d7b5' if 'MoE' in x else '#729fff' for x in d.Model])
    ax.axvline(.5,color='#aaa',linestyle='--',label='Majority baseline')
    ax.set_xlim(0,1);ax.set_xlabel('Balanced accuracy');ax.set_title('Held-out test • all model comparisons')
    for i,v in enumerate(d.BalancedAccuracy):ax.text(v+.012,i,f'{v:.3f}',va='center')
    ax.legend(loc='lower right');fig.tight_layout();fig.savefig(dest/'balanced_accuracy.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    d=d.sort_values('ROC_AUC')
    ax.barh(d.Model,d.ROC_AUC,color=['#48d7b5' if 'MoE' in x else '#729fff' for x in d.Model])
    ax.axvline(.5,color='#aaa',linestyle='--');ax.set_xlim(0,1);ax.set_title('Held-out ROC-AUC')
    for i,v in enumerate(d.ROC_AUC):ax.text(v+.012,i,f'{v:.3f}',va='center')
    fig.tight_layout();fig.savefig(dest/'roc_auc.png',dpi=160);plt.close(fig)
    p=pd.read_csv(ROOT/'results/test_predictions.csv.gz')
    counts=pd.DataFrame({m:[int((p[f'{m} Gate SVM']<.5).sum()),int((p[f'{m} Gate SVM']>=.5).sum())] for m in ['Random','Specialized']},index=['LR','SVM']).T
    ax=counts.plot.bar(stacked=True,color=['#729fff','#48d7b5'],figsize=(7,5),rot=0)
    ax.set_ylabel('Test customers');ax.set_title('Hard router expert allocation')
    for container in ax.containers:ax.bar_label(container,label_type='center',color='#071521')
    plt.tight_layout();plt.savefig(dest/'gate_allocation.png',dpi=160);plt.close()

if __name__=='__main__':main()
