"""Seeds 2031..2035. Exclusion criterion fixed before training:
largest absolute distance from the median paired final position-error difference
(focused minus global64) among seeds with both positions defined. Ties: smaller seed.
Report both independent new cohort and combined cohort, retaining full-set primary results.
"""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import run
run.HERE=ROOT
if __name__=='__main__':
    jobs=[(r,s) for s in range(2031,2036) for r in ('global32','global64','global128','focus64')]
    with ProcessPoolExecutor(4) as pool:
        for name in pool.map(run.worker,jobs):print(name,flush=True)
