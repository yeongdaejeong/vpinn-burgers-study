"""Execute the notebook experiment definitions in isolated CPU workers."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import json,sys,time,subprocess,concurrent.futures,traceback
from pathlib import Path
from engine import make_specs,key
ROOT=Path(__file__).resolve().parent
START=time.time()
def save_status(stage,done,total,failures):
    data=dict(stage=stage,completed=done,total=total,elapsed_seconds=time.time()-START,failures=failures)
    (ROOT/os.environ.get('STUDY_STATUS_NAME','execution_status.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
def task(args,label):
    log=ROOT/'logs';log.mkdir(exist_ok=True)
    with (log/(label+'.log')).open('w',encoding='utf-8') as f:
        result=subprocess.run([sys.executable,str(ROOT/'engine.py'),*args],stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'{label}: exit={result.returncode}; {(log/(label+".log")).read_text(encoding="utf-8")[-1500:]}')
    return label
def stage(name,jobs,workers=4):
    errors=[];done=0;save_status(name,0,len(jobs),errors)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(task,args,label):label for args,label in jobs}
        for f in concurrent.futures.as_completed(futures):
            try:print('DONE',name,f.result(),flush=True)
            except Exception as e:errors.append(str(e));print('FAILED',str(e),flush=True)
            done+=1;save_status(name,done,len(jobs),errors)
    if errors:raise RuntimeError('\n'.join(errors))
if __name__=='__main__':
    specs=make_specs();(ROOT/'experiment_matrix.json').write_text(json.dumps(specs,indent=2),encoding='utf-8')
    try:
        stage('references',[(['reference',str(nu),system],f'reference_{system}_{nu}') for nu in [.02,.01,.005] for system in ['stationary','transient']],3)
        stage('base_training',[(['train',json.dumps(s)],key(s)) for s in specs[:90]])
        stage('extended_training',[(['train',json.dumps(s)],key(s)) for s in specs[90:]])
        stage('independent_evaluation',[(['evaluate',json.dumps(s)],'evaluate_'+key(s)) for s in specs])
        save_status('numerical_runs_complete',120,120,[])
    except Exception:
        (ROOT/'FAILED.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
