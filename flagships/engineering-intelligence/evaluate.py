"""Evaluate fixed, authored development queries. No claim of generalisation."""
import argparse, json, statistics, time
from pathlib import Path
from retrieval import load_index

def evaluate(index, cases, mode, k=3):
    recall=[]; rr=[]; abstain=[]; timings=[]
    for case in cases:
        start=time.perf_counter()
        hits=[p["id"] for p in index.search(case["query"],mode,k)]
        timings.append((time.perf_counter()-start)*1000)
        gold=set(case["relevant"])
        if gold:
            recall.append(len(set(hits)&gold)/len(gold))
            rr.append(next((1/i for i,h in enumerate(hits,1) if h in gold),0))
        else: abstain.append(not hits)
    return {"mode":mode,"k":k,"answerable":len(recall),"unanswerable":len(abstain),
            "recall_at_k":round(statistics.mean(recall),4),"mrr_at_k":round(statistics.mean(rr),4),
            "no_hit_rate_unanswerable":round(statistics.mean(abstain),4),
            "median_retrieval_ms":round(statistics.median(timings),4)}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model-path")
    args=parser.parse_args()
    index=load_index(args.model_path)
    cases=json.loads(Path(__file__).with_name("questions.json").read_text())
    modes=["bm25","tfidf","hybrid"]+(["dense"] if args.model_path else [])
    try:
        print(json.dumps({"dataset":"authored development fixture, not held-out","results":[evaluate(index,cases,m) for m in modes]},indent=2))
    finally: index.close()

if __name__=="__main__": main()
