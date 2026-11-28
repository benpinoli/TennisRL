"""Export a small non-pickle inference-only policy artifact."""
import argparse
from pathlib import Path
from tennisrl.training.checkpoint import export_policy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    print(export_policy(args.source,args.destination))


if __name__=="__main__":
    main()
