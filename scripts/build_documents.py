"""Build the separate course report and scientific paper with Tectonic.
Requires a Tectonic executable on PATH, or --engine /path/to/tectonic.
"""
from __future__ import annotations
import argparse,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--engine',default=shutil.which('tectonic'));a=p.parse_args()
 if not a.engine:p.error('Tectonic was not found; provide --engine with its executable path.')
 for script,args in [('export_reference_snapshot.py',[]),('build_course_report_data.py',[]),('make_figures.py',['--output-dir','paper/figures'])]:
  subprocess.run([sys.executable,str(ROOT/'scripts'/script),*args],cwd=ROOT,check=True)
 targets=[(ROOT/'paper/course_report',ROOT/'paper/course_report')]
 if (ROOT/'paper'/'AA_M1_SobhanBahrami.tex').exists():targets.insert(0,(ROOT/'paper',ROOT/'paper/scientific'))
 for cwd,out in targets:
  out.mkdir(parents=True,exist_ok=True)
  subprocess.run([a.engine,'--keep-logs','--outdir',str(out),'AA_M1_SobhanBahrami.tex'],cwd=cwd,check=True)
  log=(out/'AA_M1_SobhanBahrami.log').read_text(encoding='utf8',errors='replace')
  if 'Overfull' in log:raise RuntimeError('Layout overflow remains in '+str(out))
  final=out/'AA_M1_SobhanBahrami.pdf'
  if cwd==ROOT/'paper':
   renamed=out/'Metric_Graph_Optimization_SobhanBahrami.pdf'
   final.replace(renamed);final=renamed
  print('Built and checked:',final)
if __name__=='__main__':main()
