#!/usr/bin/env python3
"""Summarize arbitrary, test, and challenge benchmark results."""

import argparse
import json
from pathlib import Path


def family_scores(path):
    data=json.loads(Path(path).read_text())
    totals={}; passed={}
    for row in data['results']:
        family=row.get('family',row.get('category','general'))
        totals[family]=totals.get(family,0)+1
        passed[family]=passed.get(family,0)+int(row['passed'])
    return data['passed'],data['records'],{k:(passed[k],totals[k]) for k in sorted(totals)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',nargs='*',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report={"benchmarks":[]}
    for path in args.base:
        passed,records,families=family_scores(path)
        report['benchmarks'].append({"path":str(path),"passed":passed,"records":records,"families":families})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
