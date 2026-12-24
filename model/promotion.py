#!/usr/bin/env python3
"""Apply the promotion gate to execution benchmark reports."""

import argparse
import json
from pathlib import Path


def family_scores(report):
    data=json.loads(Path(report).read_text())
    scores={}
    totals={}
    for row in data['results']:
        family=row['family']
        totals[family]=totals.get(family,0)+1
        scores[family]=scores.get(family,0)+int(row['passed'])
    return scores,totals,data['passed'],data['records']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',required=True)
    parser.add_argument('--baseline',required=True)
    parser.add_argument('--candidate-name',default='candidate')
    parser.add_argument('--baseline-name',default='baseline')
    parser.add_argument('--minimum-total-improvement',type=int,default=1)
    args=parser.parse_args()
    cs,ct,cp,cn=family_scores(args.candidate)
    bs,bt,bp,bn=family_scores(args.baseline)
    if cn!=bn:
        raise ValueError('Benchmark sizes differ')
    improvement=cp-bp
    regressions=[]
    gains=[]
    for family in sorted(set(cs)|set(bs)):
        a=bs.get(family,0)/bt.get(family,1)
        b=cs.get(family,0)/ct.get(family,1)
        if b<a:
            regressions.append((family,round(a,3),round(b,3)))
        elif b>a:
            gains.append((family,round(a,3),round(b,3)))
    promoted=improvement>=args.minimum_total_improvement and not regressions
    result={
        'candidate':args.candidate_name,'baseline':args.baseline_name,
        'candidate_passed':cp,'baseline_passed':bp,'improvement':improvement,
        'family_gains':gains,'family_regressions':regressions,
        'promoted':promoted,
    }
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
