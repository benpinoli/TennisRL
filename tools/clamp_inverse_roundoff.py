"""Correct only microsecond search-grid rounding; re-run dense check afterwards."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=json.load(open(a.input));assert d['complete'];count=0
for r in d['rows']:
    for s in r['solutions']:
        excess=s['duration']-r['state']['window']
        if 0<excess<=5.01e-6:
            s['original_duration']=s['duration'];s['duration']=r['state']['window'];count+=1
d['roundoff_clamped']=count;d['scope']+=' Deterministic sub-5.01 microsecond duration clamp only; no new pose/rate/target optimization.';a.out.write_text(json.dumps(d,indent=2)+'\n');print('clamped',count,flush=True)
