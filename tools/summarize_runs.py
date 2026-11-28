"""Compact, reproducible summaries of locally generated training metrics."""
import argparse
import json
from pathlib import Path
import numpy as np


def summarize(directory,block=25):
    directory=Path(directory)
    rows=[json.loads(line) for line in (directory/"metrics.jsonl").read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("no metrics to summarize")
    config=json.loads((directory/"config.json").read_text())
    windows=[]
    for i in range(0,len(rows),block):
        r=rows[i:i+block]
        n=sum(x["points"] for x in r)
        windows.append(dict(first_update=r[0]["update"],last_update=r[-1]["update"],
                            cumulative_shots=r[-1]["cumulative_shots"],points=n,
                            training_win_rate=float(np.mean([x["win_rate"] for x in r])),
                            mean_entropy=float(np.mean([x["entropy_per_head"] for x in r])),
                            attempts_per_second=float(sum(x["attempts"] for x in r)/sum(x["seconds"] for x in r)),
                            mean_rally=float(np.mean([x["mean_rally"] for x in r]))))
    last=rows[-1]
    terminal={str(i):sum(x["terminal_reasons"].get(str(i),0) for x in rows) for i in range(8)}
    recent=rows[-min(25,len(rows)):]
    choices=[
        np.sum([x["learner_choice_counts"][i] for x in recent],axis=0).tolist()
        for i in range(len(last["learner_choice_counts"]))]
    return dict(run=directory.name,config=config,completed_updates=last["update"],
                cumulative_points=last["cumulative_points"],cumulative_shots=last["cumulative_shots"],
                total_update_seconds=sum(x["seconds"] for x in rows),
                unresolved=sum(terminal[str(i)] for i in (5,6,7)),terminal_reasons=terminal,
                recent_learner_choice_counts=choices,windows=windows,
                scope="Synthetic training statistics, opponent distributions vary over training.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--block",type=int,default=25)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.block<1:p.error("positive block size required")
    payload=[summarize(x,args.block) for x in args.runs]
    text=json.dumps(payload,indent=2)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(text)
    print(text)


if __name__=="__main__":
    main()
