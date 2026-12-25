"""Command line: python -m dash_oer <command> [options]   (JSON / CSV on stdout)

  info                               data overview
  train     --task --subset --rounds --profile --members --out    fit a committee
  propose   --model --objective --anneal --n --profile            GA proposals for one arm
  stability --hours --round                                       half-cell eta(t) projection
  space                                                           size of the candidate composition space
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    p = argparse.ArgumentParser(prog="dash_oer", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")

    t = sub.add_parser("train")
    t.add_argument("--task", default="activity", choices=["activity", "stability"])
    t.add_argument("--subset", default="full", choices=["full", "hq"])
    t.add_argument("--rounds", type=int, default=0, help="include AL rounds 1..N")
    t.add_argument("--profile", default="quick", choices=["quick", "paper"])
    t.add_argument("--members", nargs="*", help="default: config.AL_COMMITTEE")
    t.add_argument("--out", default="committee.pkl")

    g = sub.add_parser("propose")
    g.add_argument("--model", default="committee.pkl")
    g.add_argument("--objective", default="exploit", choices=["exploit", "explore"])
    g.add_argument("--anneal", type=int, default=400, choices=[400, 500])
    g.add_argument("--n", type=int, default=8)
    g.add_argument("--profile", default="quick", choices=["quick", "paper"])

    s = sub.add_parser("stability")
    s.add_argument("--hours", type=float, default=1000)
    s.add_argument("--round", type=int, default=5)

    sub.add_parser("space")
    a = p.parse_args(argv)

    if a.cmd == "info":
        from .data import summary
        print(json.dumps(summary(), indent=1, default=str))
    elif a.cmd == "train":
        from .committee import fit_committee
        from .data import training_table
        X, y = training_table(a.task, a.subset, a.rounds)
        com = fit_committee(X, y, members=a.members, profile=a.profile, verbose=False)
        com.save(a.out)
        print(json.dumps({"saved": a.out, "rows": len(X), "skipped": com.skipped, "cv_mae": com.cv_mae,
                          "weights": com.weights.round(4).to_dict()}, indent=1))
    elif a.cmd == "propose":
        from .committee import Committee
        from .search import propose
        df = propose(Committee.load(a.model), a.objective, a.anneal, a.n, a.profile)
        df.to_csv(sys.stdout, index=False)
    elif a.cmd == "stability":
        from .stability import project
        project(a.hours, a.round).to_csv(sys.stdout, index=False)
    elif a.cmd == "space":
        from .mining import design_space_size
        print(json.dumps(design_space_size(), indent=1))


if __name__ == "__main__":
    main()
