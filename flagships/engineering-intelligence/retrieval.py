"""Small, auditable retrieval engine. No network or model required for lexical mode."""
from __future__ import annotations
import json, math, re, sqlite3, threading
from collections import Counter
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent
STOP = set("a an the is are was were in on of at to for from with and or what which how many much does do can did be by it its this that".split())

def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

def cosine(a, b):
    if len(a) != len(b) or not a or not all(math.isfinite(x) for x in (*a,*b)):
        raise ValueError("Invalid embedding")
    den = math.sqrt(sum(x*x for x in a)*sum(x*x for x in b))
    return sum(x*y for x,y in zip(a,b))/den if den else 0.0

class Index:
    def __init__(self, records, embed: Callable | None = None):
        if not records or len(records)>10000:
            raise ValueError("Expected 1–10000 passages")
        self.records = {}
        self.embed = embed
        self.lock = threading.RLock()
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.execute("CREATE VIRTUAL TABLE passages USING fts5(id UNINDEXED,title,body)")
        for record in records:
            ident, title, body = (record[k] for k in ("id","title","text"))
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",ident) or ident in self.records:
                raise ValueError("Invalid or duplicate passage ID")
            if not isinstance(title,str) or not isinstance(body,str) or not title.strip() or not body.strip() or len(body)>20000:
                raise ValueError("Invalid passage")
            self.records[ident] = {"id":ident,"title":title,"text":body}
            self.db.execute("INSERT INTO passages VALUES (?,?,?)",(ident,title,body))
        self.db.commit()
        self.terms = {i:Counter(tokens(r["title"]+" "+r["text"])) for i,r in self.records.items()}
        self.idf = {t:math.log((1+len(self.terms))/(1+sum(t in d for d in self.terms.values())))+1 for t in set().union(*(set(d) for d in self.terms.values()))}
        self.dense = {}
        if embed:
            vectors = embed([r["title"]+"\n"+r["text"] for r in self.records.values()])
            if len(vectors)!=len(self.records): raise ValueError("Embedding count mismatch")
            self.dense = dict(zip(self.records,[list(map(float,v)) for v in vectors]))
            for v in self.dense.values(): cosine(v,v)
    def close(self):
        with self.lock: self.db.close()
    def lexical(self, query):
        ts = list(dict.fromkeys(tokens(query)))[:64]
        if not ts: return []
        expression = " OR ".join('"'+t+'"' for t in ts)
        with self.lock:
            rows = self.db.execute("SELECT id,bm25(passages) FROM passages WHERE passages MATCH ? ORDER BY bm25(passages),id LIMIT 100",(expression,)).fetchall()
        return [i for i,_ in rows]
    def vector(self, query):
        q = Counter(tokens(query))
        vocab = sorted(set(q).intersection(self.idf))
        if not vocab: return []
        # Sparse TF-IDF cosine including the full document norm.
        qv = {t:q[t]*self.idf[t] for t in vocab}
        qnorm = math.sqrt(sum(x*x for x in qv.values()))
        scores = []
        for i,d in self.terms.items():
            norm=math.sqrt(sum((n*self.idf[t])**2 for t,n in d.items()))
            s=sum(qv[t]*d.get(t,0)*self.idf[t] for t in vocab)/(norm*qnorm) if norm else 0
            if s>0: scores.append((i,s))
        return [i for i,_ in sorted(scores,key=lambda p:(-p[1],p[0]))]
    def semantic(self, query):
        if self.embed is None: raise ValueError("Local embedding model not configured")
        with self.lock: q = list(map(float,self.embed([query])[0]))
        scored=[(i,cosine(q,v)) for i,v in self.dense.items()]
        return [i for i,s in sorted(scored,key=lambda p:(-p[1],p[0])) if s>=0.35]
    def search(self, query, mode="hybrid", k=3):
        if not isinstance(query,str) or not query.strip() or len(query)>500: raise ValueError("Query must contain 1–500 characters")
        if type(k) is not int or not 1<=k<=10: raise ValueError("k must be 1–10")
        if mode=="bm25": ranked=self.lexical(query)
        elif mode=="tfidf": ranked=self.vector(query)
        elif mode=="dense": ranked=self.semantic(query)
        elif mode=="hybrid":
            rankings=[self.lexical(query),self.semantic(query) if self.embed else self.vector(query)]
            scores=Counter()
            for ranking in rankings:
                for n,i in enumerate(ranking,1): scores[i]+=1/(60+n)
            ranked=sorted(scores,key=lambda i:(-scores[i],i))
        else: raise ValueError("Unknown retrieval mode")
        return [self.records[i].copy() for i in ranked[:k]]

def load_index(model_path=None):
    embed=None
    if model_path:
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer(model_path, local_files_only=True, trust_remote_code=False)
        embed=lambda items:model.encode(items, normalize_embeddings=True, show_progress_bar=False)
    return Index(json.loads((ROOT/"corpus.json").read_text()),embed)
