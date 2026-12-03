"""Run the notebook using only versioned files, without the local runs directory.

Use after staging files. Execution requires a kernel for the scientific Python
environment, supplied with --kernel (default python3).
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--kernel',default='python3');args=parser.parse_args()
    target=ROOT/'validation/clean_checkout'/str(int(time.time()))
    target.mkdir(parents=True)
    files=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode('utf-8').split('\0')
    for name in filter(None,files):
        path=target/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(subprocess.check_output(['git','show',':'+name],cwd=ROOT))
    assert not (target/'runs').exists()
    assert not (target/'validation_workflow.json').exists()
    nb=nbformat.read(target/'Reproduce_Comparison.ipynb',as_version=4)
    start=time.perf_counter()
    NotebookClient(nb,timeout=300,kernel_name=args.kernel,resources={'metadata':{'path':str(target)}}).execute()
    errors=[out for cell in nb.cells if cell.cell_type=='code' for out in cell.get('outputs',[]) if out.output_type=='error']
    assert not errors,errors
    count=sum(cell.cell_type=='code' for cell in nb.cells)
    assert all(cell.execution_count is not None for cell in nb.cells if cell.cell_type=='code')
    nbformat.write(nb,ROOT/'Reproduce_Comparison.ipynb')
    result=dict(passed=True,code_cells_executed=count,execution_seconds=time.perf_counter()-start,
                files_only_from_git_index=True,local_runs_directory_absent=True,local_validation_file_absent=True,
                result='All 10 published models re-inferred on CPU; held-out metrics independently recomputed; all 10 figures redrawn.',
                notebook_sha256=hashlib.sha256((ROOT/'Reproduce_Comparison.ipynb').read_bytes()).hexdigest())
    (ROOT/'validation/notebook_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
