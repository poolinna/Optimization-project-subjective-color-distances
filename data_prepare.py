"""Parse canonical nested event files from the original archive, no downloads."""
import csv, io, re, zipfile
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent
SCORE = {4:0,3:1,2:2,1:3,-1:4,-2:5,-3:6,-4:7}
def read_rows(raw):
    lines = [line.strip().strip('"') for line in raw.decode('utf-8-sig').splitlines() if line.strip()]
    return list(csv.DictReader(lines, delimiter='\t'))
def prepare(path=ROOT/'data/Behavioral_events.zip'):
    rows, counts = [], dict(files=0,stim=0,report=0,first_report=0,invalid=0,same=0,valid=0,flat_duplicate_diff=0)
    with zipfile.ZipFile(path) as z:
        names=sorted(n for n in z.namelist() if re.search(r'/sub-\d+/ses-\d+/func/[^/]+_events.tsv$', n))
        for name in names:
            s,r=map(int,re.search(r'/sub-(\d+)/ses-(\d+)/',name).groups())
            raw=read_rows(z.read(name))
            flat=name.split('/ses-')[0]+'/'+name.split('/')[-1]
            if flat in z.namelist() and read_rows(z.read(flat))!=raw: counts['flat_duplicate_diff']+=1
            counts['files']+=1
            prev=None
            for row in sorted((rr for rr in raw if rr['timing_type']=='Stim'),key=lambda rr:float(rr['onset'])):
                c=int(row['color_type']); assert 1<=c<=9
                counts['stim']+=1
                if row['report_type']=='Report':
                    counts['report']+=1
                    try: score=int(float(row['score_eval']))
                    except (ValueError,TypeError): score=None
                    if prev is None: counts['first_report']+=1
                    elif score not in SCORE: counts['invalid']+=1
                    elif prev==c: counts['same']+=1
                    else:
                        i,j=sorted((prev,c)); k=min(j-i,9-j+i)
                        rows.append((s,r,i,j,k,SCORE[score])); counts['valid']+=1
                prev=c
    df=pd.DataFrame(rows,columns=['subject','run','i','j','k','y'])
    assert df.subject.nunique()==35 and df.run.nunique()==4 and counts['files']==140
    assert counts['report']==sum(counts[key] for key in ('first_report','invalid','same','valid'))
    return df,counts
if __name__=='__main__':
    df,counts=prepare();df.to_csv(ROOT/'data/ratings.csv',index=False);print(counts);print(df.groupby('run').size());print(df.groupby('k').y.agg(['mean','count']))
