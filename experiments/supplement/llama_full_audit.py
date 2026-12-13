"""Independent ROC metrics for the common-article analysis."""
import math
import numpy as np
from scipy.stats import rankdata

PAUC="mean_roc_tpr_fpr_0_to_5pct"


def independent_metric(positive,negative):
    p,n=np.asarray(positive,dtype=float),np.asarray(negative,dtype=float)
    assert len(p)==len(n)>0 and np.isfinite(p).all() and np.isfinite(n).all()
    merged=np.r_[p,n]
    points=np.r_[math.inf,np.unique(merged)[::-1]]
    f=np.array([np.mean(n>=cutoff) for cutoff in points])
    t=np.array([np.mean(p>=cutoff) for cutoff in points])
    limit=.05
    middle=[]
    for i in range(1,len(f)):
        a,b=f[i-1:i+1]
        if a>=limit:
            break
        if b>a:
            weight=(min(b,limit)-a)/(b-a)
            right_t=t[i-1]+(t[i]-t[i-1])*weight
            middle.append((min(b,limit)-a)*(t[i-1]+right_t)/2)
    ranks=rankdata(merged)
    area=(ranks[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n))
    result={"auc":area,PAUC:sum(middle)/limit}
    for target in (.01,.05):
        cutoff=sorted(negative,reverse=True)[math.ceil(target*len(n))-1]
        tie=(target*len(n)-np.count_nonzero(n>cutoff))/np.count_nonzero(n==cutoff)
        result[f"tpr@{target}"]=(np.count_nonzero(p>cutoff)+tie*np.count_nonzero(p==cutoff))/len(p)
    return result
