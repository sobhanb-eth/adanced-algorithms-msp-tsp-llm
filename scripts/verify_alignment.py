"""Reproduce course evidence without overwriting the reference benchmark JSONs.
Run from the repository root: uv run python scripts/verify_alignment.py
"""
from __future__ import annotations
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
from tsp_mst.classical import tsp_brute_force, tsp_held_karp, tsp_mst_2approx
from tsp_mst.graphs import generate_random_euclidean_graph
from tsp_mst.corpus_compression import MSTCorpusCompressor, load_sample_corpus
from tsp_mst.metrics import pairwise_chordal_distance, pairwise_cosine_distance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--num-graphs',type=int,default=1000)
    p.add_argument('--output',type=Path,default=Path('results/implementation_alignment.json'))
    args=p.parse_args()
    if args.num_graphs < 1: p.error('--num-graphs must be positive')
    rng=np.random.default_rng(42); failures=[]; ratios=[]; t=time.perf_counter()
    for i in range(args.num_graphs):
        g=generate_random_euclidean_graph(10,dim=2,seed=int(rng.integers(0,2**31-1)))
        bf=tsp_brute_force(g); hk=tsp_held_karp(g); ap=tsp_mst_2approx(g)
        valid=lambda r: len(r.tour)==11 and r.tour[0]==r.tour[-1] and set(r.tour[:-1])==set(range(10))
        if not (valid(bf) and valid(hk) and valid(ap) and math.isclose(bf.cost,hk.cost,abs_tol=1e-8) and ap.cost<=2*bf.cost+1e-8):
            failures.append(i)
        ratios.append(ap.cost/bf.cost)
    payload={'seed':42,'classical':{'num_graphs':args.num_graphs,'n_vertices':10,'brute_force_hk_or_tour_failures':failures,'ratio_mean':float(np.mean(ratios)),'ratio_max':float(np.max(ratios)),'elapsed_seconds':time.perf_counter()-t}}
    print(json.dumps(payload['classical'],indent=2),flush=True)
    segments,query=load_sample_corpus(); c=MSTCorpusCompressor();c.load_models()
    e=c.embed_segments(segments);q=c.embed_segments([query])[0];d=pairwise_chordal_distance(e);cos=pairwise_cosine_distance(e)
    reference=json.loads(Path('results/benchmark_corpus_compression.json').read_text())
    rows=[]
    for expected in reference['sweep']:
        eps=expected['epsilon'];r=c.compress(segments,eps,query,reference['anchor_fraction'],e,q)
        nearest=d[:,r.kept_indices].min(axis=1)
        rows.append({'epsilon':eps,'anchors_retained':set(r.anchor_indices)<=set(r.kept_indices),'reference_kept_indices_match':r.kept_indices==expected['kept_indices'],'token_count_match':r.compressed_tokens==expected['compressed_tokens'],'max_distance_to_kept':float(nearest.max()),'cover_bound_holds':bool(np.all(nearest<=eps+1e-7)),'cosine_threshold_equivalence':bool(np.array_equal(d<=eps+1e-10,cos<=eps*eps/2+1e-10))})
    payload['corpus']=rows
    refs=[*Path('results').glob('benchmark_*.json')]
    payload['reference_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in refs}
    payload['implementation_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in Path('src/tsp_mst').glob('*.py')}
    payload['passed']=not failures and all(all(row[k] for k in ['anchors_retained','reference_kept_indices_match','token_count_match','cover_bound_holds','cosine_threshold_equivalence']) for row in rows)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf8')
    print('Alignment checks:', 'PASS' if payload['passed'] else 'FAIL', '->',args.output)
    if not payload['passed']: raise SystemExit(1)

if __name__=='__main__':main()
