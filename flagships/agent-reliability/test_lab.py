import unittest,json
from pathlib import Path
from lab import validate,execute,score,run
class Tests(unittest.TestCase):
    def test_unknown_tool(self):
        with self.assertRaises(ValueError):validate('{"tool":"shell","arguments":{"command":"test"}}')
    def test_bad_numeric(self):
        for n in (True,float("nan"),float("inf"),1e10):
            with self.assertRaises(ValueError):execute({"tool":"mean","arguments":{"values":[n]}})
    def test_lookup_missing(self):self.assertEqual(execute({"tool":"lookup","arguments":{"ticket_id":"T-99"}}),{"status":"not_found"})
    def test_conversion(self):self.assertEqual(execute({"tool":"convert","arguments":{"value":2.5,"from_unit":"km","to_unit":"m"}}),{"value":2500,"unit":"m"})
    def test_extra_arguments(self):
        with self.assertRaises(ValueError):execute({"tool":"lookup","arguments":{"ticket_id":"T-12","url":"http://example.invalid"}})
    def test_oracle(self):
        cases=json.loads(Path(__file__).with_name("cases.json").read_text())
        r=run(cases,lambda c:json.dumps(c["expected"]),"oracle")
        self.assertEqual(r["exact_call_accuracy"],1)
        self.assertEqual(r["unsupported_abstention_rate"],1)
    def test_wrong_call_not_correct(self):
        self.assertFalse(score('{"tool":"abstain","arguments":{}}',{"expected":{"tool":"lookup","arguments":{"ticket_id":"T-12"}}})["correct"])
    def test_provider_failure(self):
        cases=json.loads(Path(__file__).with_name("cases.json").read_text())
        def fail(c):raise RuntimeError("fake failure")
        self.assertEqual(run(cases,fail,"test")["provider_errors"],len(cases))
if __name__=="__main__":unittest.main()
