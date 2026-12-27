"""Generate publication-ready charts and a reproducible campaign scenario."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from src.features import ROOT
from src.intelligence import simulate_campaign
def main():
    results=ROOT/'results';dest=results/'figures';dest.mkdir(exist_ok=True)
    plt.style.use('dark_background')
    c=pd.read_csv(results/'segmentation_comparison.csv')
    fig,ax=plt.subplots(figsize=(9,5))
    for name,g in c.groupby('Algorithm'):
        ax.plot(g.K,g.ValidationSilhouette,marker='o',linewidth=2,label=name)
    ax.set(xlabel='Number of clusters',ylabel='Silhouette',title='Customer segmentation • validation');ax.set_xticks(range(2,7));ax.legend()
    fig.tight_layout();fig.savefig(dest/'segmentation_validation.png',dpi=160);plt.close(fig)
    p=pd.read_csv(results/'segment_profiles.csv');p=p[p.Algorithm=='K-means']
    fig,ax=plt.subplots(figsize=(9,5));ax.bar(p.Segment.astype(str),p.TestHistoricalInactiveRate*100,color='#48d7b5')
    ax.set(xlabel='K-means segment ID',ylabel='Historical inactivity (%)',title='Retrospective holdout inactivity by segment',ylim=(0,100))
    for i,v in enumerate(p.TestHistoricalInactiveRate*100):ax.text(i,v+1,f'{v:.1f}%',ha='center')
    fig.tight_layout();fig.savefig(dest/'segment_inactivity.png',dpi=160);plt.close(fig)
    d=pd.read_csv(results/'permutation_importance.csv').sort_values('AUCDecrease')
    fig,ax=plt.subplots(figsize=(9,6));ax.barh(d.Feature,d.AUCDecrease,color=['#48d7b5' if v>=0 else '#f59e69' for v in d.AUCDecrease]);ax.axvline(0,color='#999');ax.set(xlabel='ROC-AUC decrease after permutation',title='Validation feature importance • selected router')
    fig.tight_layout();fig.savefig(dest/'feature_importance.png',dpi=160);plt.close(fig)
    candidates=pd.read_csv(results/'campaign_candidates.csv.gz',dtype={'CustomerID':'string'})
    rows=[]
    for s in [i/20 for i in range(21)]:
        r=simulate_campaign(candidates,30000,25,s,250)
        rows.append(dict(SuccessRate=s,Targeted=r['targeted'],ExpectedSaved=r['expected_saved'],NetBenefit=r['net_benefit'],ROI=r['roi_percent']))
    d=pd.DataFrame(rows);d.to_csv(results/'campaign_sensitivity.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,5));ax.plot(d.SuccessRate*100,d.NetBenefit,color='#48d7b5',lw=2);ax.axhline(0,color='#ddd',ls='--');ax.set(xlabel='Assumed retention success (%)',ylabel='Estimated net benefit (hypothetical units)',title='Campaign sensitivity • assumptions, not observed impact')
    fig.tight_layout();fig.savefig(dest/'campaign_sensitivity.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
