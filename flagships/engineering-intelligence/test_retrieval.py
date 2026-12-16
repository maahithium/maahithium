import unittest
from retrieval import Index,load_index
from generation import answer,validate_selection
from evaluate import evaluate
from pathlib import Path
import json

class TestRetrieval(unittest.TestCase):
    def setUp(self): self.i=load_index()
    def tearDown(self): self.i.close()
    def test_exact_query(self):
        for mode in ("bm25","tfidf","hybrid"):
            self.assertEqual(self.i.search("temperature sensor measurement uncertainty",mode)[0]["id"],"T01")
    def test_no_terms(self):
        self.assertEqual(answer(self.i,"lunar eclipse date")["status"],"no_evidence")
    def test_fts_syntax_is_data(self):
        self.i.search('" OR * ( - ) temperature')
        self.assertEqual(len(self.i.search("pump",k=1)),1)
    def test_invalid_inputs(self):
        for q in (""," "*5,"x"*501):
            with self.assertRaises(ValueError): self.i.search(q)
        with self.assertRaises(ValueError): self.i.search("pump","dense")
        with self.assertRaises(ValueError): self.i.search("pump",k=0)
    def test_evaluation(self):
        cases=json.loads(Path(__file__).with_name("questions.json").read_text())
        result=evaluate(self.i,cases,"hybrid")
        self.assertGreaterEqual(result["recall_at_k"],.7)
        self.assertEqual(result["answerable"],14)
        self.assertEqual(result["unanswerable"],2)
        # Known lexical false positive: a shared term is not proof of relevance.
        self.assertEqual(result["no_hit_rate_unanswerable"],.5)
        self.assertEqual(answer(self.i,"submarine sonar frequency")["status"],"retrieval_only")
    def test_selection_boundary(self):
        p=self.i.search("temperature sensor measurement uncertainty",k=1)
        quote="plus or minus 0.4 degrees Celsius"
        good={"id":"T01","quote":quote}
        self.assertEqual(validate_selection(json.dumps({"quotes":[good]}),p),[good])
        for bad in ({"id":"T01","quote":"plus or minus 99 degrees Celsius"},{"id":"FAKE","quote":quote}):
            self.assertEqual(validate_selection(json.dumps({"quotes":[bad]}),p),[])
        self.assertEqual(answer(self.i,"temperature sensor measurement uncertainty",k=1,selector=lambda q,p:[good])["status"],"selected_quotes")
        self.assertEqual(answer(self.i,"temperature sensor measurement uncertainty",selector=lambda q,p:[{"id":"FAKE","quote":quote}])["status"],"unverified_model_output")
    def test_no_provider(self):
        self.assertEqual(answer(self.i,"pump")["status"],"retrieval_only")
    def test_dense_adapter(self):
        def fake(xs): return [[1.,0.] if "alpha" in s else [0.,1.] for s in xs]
        i=Index([{"id":"a","title":"alpha","text":"alpha"},{"id":"b","title":"beta","text":"beta"}],fake)
        try: self.assertEqual(i.search("alpha","dense")[0]["id"],"a")
        finally: i.close()
    def test_duplicate_passage(self):
        with self.assertRaises(ValueError): Index([{"id":"a","title":"x","text":"y"}]*2)
if __name__=="__main__": unittest.main()
