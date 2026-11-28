"""Solve a restricted PSRO-style policy mixture from a complete tournament."""
import argparse
import json
from pathlib import Path
from tennisrl.evaluation.metagame import solve_tournament


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tournament",type=Path)
    p.add_argument("--max-unresolved",type=float,default=.05)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    result=solve_tournament(json.loads(args.tournament.read_text()),args.max_unresolved)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
