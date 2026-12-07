"""Embed the reference artifacts for an offline defense without stale fallback values."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
FILES={'summary':'benchmark_summary.json','graphs':'benchmark_graphs.json','classical':'benchmark_classical.json','metrics':'benchmark_metrics.json','corpus':'benchmark_corpus_compression.json','pruning':'benchmark_token_pruning.json','scene':'scene_data.json','ordering':'corpus_ordering_controls.json','lesson':'viz_lesson_data.json','alignment':'implementation_alignment.json'}
def main():
 data={k:json.loads((ROOT/'results'/v).read_text(encoding='utf8')) for k,v in FILES.items()}
 bs=ROOT/'results/benchmark_bertscore.json'
 if bs.exists():
  data['bertscore']=json.loads(bs.read_text(encoding='utf8'))
 out=ROOT/'viz/reference-data.js'
 out.write_text('// Generated from results/*.json by scripts/export_reference_snapshot.py\nvar TSP_REFERENCE_SNAPSHOT = '+json.dumps(data,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf8')
 print('Wrote offline reference snapshot:',out)
if __name__=='__main__':main()
