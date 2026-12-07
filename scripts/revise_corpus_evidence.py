"""Recompute the source-audited corpus study and ordering controls; preserve the prior artifacts."""
from pathlib import Path
from datetime import datetime,timezone
import json,shutil,hashlib
import numpy as np
from scripts.run_benchmarks import _write_json
from tsp_mst.corpus_compression import MSTCorpusCompressor,load_sample_corpus
from tsp_mst.token_pruning import compare_bpe_fertility_before_after
from tsp_mst.metrics import compare_embedding_metrics,pairwise_chordal_distance,l2_normalize
ROOT=Path(__file__).resolve().parents[1]
def main():
 out=ROOT/'results';archive=out/'archive'/'before-corpus-fact-audit'
 archive.mkdir(parents=True,exist_ok=True)
 for f in out.glob('*.json'):
  if not (archive/f.name).exists():shutil.copy2(f,archive/f.name)
 segments,query=load_sample_corpus();fixture=json.loads((ROOT/'data/controlled_corpus.json').read_text())
 assert segments==[t for g in fixture['groups'] for t in g['texts']]
 c=MSTCorpusCompressor();new=c.sweep_epsilon(segments,[0,.55,.7,.85,.95,1.05,1.15],query,.25)
 e=new.pop('embeddings_for_metric_audit');q=c.embed_segments([query])[0];d=pairwise_chordal_distance(e);anchors=c.select_anchors(e,q,.25)
 op=new['recommended_operating_point'];comp=' '.join(segments[i] for i in op['kept_indices'])
 new['bpe_fertility_comparison']=compare_bpe_fertility_before_after(' '.join(segments),comp)
 new['dataset']={k:v for k,v in fixture.items() if k!='groups'}
 new['dataset']['timestamp_utc']=datetime.now(timezone.utc).isoformat()
 new['dataset']['source_sha256']=hashlib.sha256((ROOT/'data/controlled_corpus.json').read_bytes()).hexdigest()
 def assess(kept):
  kept=sorted(kept);v=l2_normalize(np.mean(e[kept],axis=0));orig=l2_normalize(np.mean(e,axis=0));near=d[:,kept].min(axis=1)
  return {'kept_indices':kept,'segments':len(kept),'tokens':c.count_tokens(' '.join(segments[i] for i in kept)),'centroid_cosine':float(orig@v),'query_cosine':float(q@v),'max_cover_radius':float(near.max()),'fact_families_represented':len({i//3 for i in kept})}
 controls=[]
 for r in new['sweep']:
  eps=r['epsilon'];r['fact_families_represented']=len({i//3 for i in r['kept_indices']})
  for name,order in [('document_order',list(range(len(e)))),('query_order',list(map(int,np.argsort(-(e@q)))) )]:
   kept=list(anchors)
   for i in order:
    if i not in kept and min(d[i,k] for k in kept)>eps:kept.append(i)
   controls.append({'epsilon':eps,'method':name,**assess(kept)})
  ranked=list(anchors)
  for i in np.argsort(-(e@q)):
   if len(ranked)>=len(r['kept_indices']):break
   if int(i) not in ranked:ranked.append(int(i))
  controls.append({'epsilon':eps,'method':'query_top_k_matched_segments',**assess(ranked)})
  controls.append({'epsilon':eps,'method':'mst_dfs',**assess(r['kept_indices'])})
 _write_json(out/'corpus_ordering_controls.json',{'dataset_revision':fixture['revision'],'fact_family_definition':'a configured topic family represented by at least one retained segment','records':controls})
 _write_json(out/'benchmark_corpus_compression.json',new)
 metric=json.loads((out/'benchmark_metrics.json').read_text());metric['real_corpus_embeddings']=compare_embedding_metrics(embeddings=e,max_triples=200000,seed=42);_write_json(out/'benchmark_metrics.json',metric)
 summary=json.loads((out/'benchmark_summary.json').read_text());summary['corpus_headline']=op;summary['corpus_dataset_revision']=new['dataset'];summary['timing_scope']='Classical and token scoring retain the archived reference run. Corpus and its metric audit were recomputed independently after the fixture audit; total_elapsed_seconds describes only the original full run.'
 summary['metrics_headline']['real_cosine_violation_rate']=metric['real_corpus_embeddings']['audits']['cosine']['violation_rate'];summary['metrics_headline']['real_chordal_violations']=metric['real_corpus_embeddings']['audits']['chordal']['violations'];_write_json(out/'benchmark_summary.json',summary)
 scene=json.loads((out/'scene_data.json').read_text());scene['corpus_compression']={k:new[k] for k in ['sweep','recommended_operating_point','bpe_fertility_comparison','viz_payload']};scene['metric_audits']['real']=metric['real_corpus_embeddings']['audits'];_write_json(out/'scene_data.json',scene)
 print(json.dumps({'operating':op,'embed_ms':new['embed_runtime_ms'],'fertility':new['bpe_fertility_comparison'],'controls_at_operating':[r for r in controls if r['epsilon']==op['epsilon']]},indent=2))
if __name__=='__main__':main()
