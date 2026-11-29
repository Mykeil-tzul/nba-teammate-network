"""Check sensitivity without claiming that cross-fitted gaps are causal chemistry."""
import argparse,json,hashlib
from pathlib import Path
import pandas as pd
from analyze import prepare,cross_fit,teammate_edges
KEY=['team','player_a_id','player_b_id']
def compare(left,right):
    a=left.set_index(KEY)['shrunk_above_expected_per_100'];b=right.set_index(KEY)['shrunk_above_expected_per_100']
    paired=pd.concat([a.rename('first'),b.rename('second')],axis=1).dropna()
    return {'shared_pairs':len(paired),'spearman':float(paired['first'].corr(paired['second'],method='spearman')) if len(paired)>2 else None,'same_sign_fraction':float(((paired['first']>0)==(paired['second']>0)).mean()) if len(paired) else None,'top_20_overlap':len(set(a.nlargest(20).index)&set(b.nlargest(20).index))}
def run(path,output):
    raw=pd.read_parquet(path);stints,names,_,_=prepare(raw)
    dates=pd.read_csv(Path(__file__).resolve().parent/'data/game_dates.csv',dtype={'game_id':str})
    if dates.game_id.duplicated().any():raise ValueError('Duplicate game dates')
    stints=stints.merge(dates,on='game_id',validate='many_to_one')
    if len(stints)!=len(prepare(raw)[0]):raise ValueError('Missing game dates')
    days=sorted(stints.date.unique());cutoff=days[len(days)//2]
    subsets={'early_calendar':stints[stints.date<cutoff].copy(),'late_calendar':stints[stints.date>=cutoff].copy(),'full':stints.copy()}
    edges={}
    for name,frame in subsets.items():
        frame['expected_per_100'],_=cross_fit(frame,450)
        edges[name]=teammate_edges(frame,names,350,15,500)
    full=subsets['full'];strict=teammate_edges(full,names,800,20,500)
    report={'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'date_index_sha256':hashlib.sha256((Path(__file__).resolve().parent/'data/game_dates.csv').read_bytes()).hexdigest(),'scope':'Retrospective sensitivity diagnostic. Calendar-date halves use a bundled game-date index. Each subset is independently game-group cross-fitted.','calendar_split':str(cutoff),'half_comparison':compare(edges['early_calendar'],edges['late_calendar']),'threshold_comparison':compare(edges['full'],strict),'pairs':{k:len(v) for k,v in edges.items()},'strict_pairs':len(strict),'limitations':['Pair estimates share stints and teammates. Correlation is descriptive, not independent evidence of causal chemistry.','Halves can contain roster changes; only common qualifying pairs enter correlations.','Threshold and ranking checks are development analysis, not a held-out forecasting score.']}
    output.mkdir(parents=True,exist_ok=True);(output/'stability.json').write_text(json.dumps(report,indent=2)+'\n')
    for name,frame in edges.items():frame.to_csv(output/f'{name}-pairs.csv',index=False)
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'reports/stability');a=p.parse_args();run(a.input,a.output)
