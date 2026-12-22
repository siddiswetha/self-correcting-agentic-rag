import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from rag import SelfCorrectingRAG, evaluate, check_support, Claim, CORPUS, rewrite_query

class TestRAG(unittest.TestCase):
    def setUp(self): self.rag = SelfCorrectingRAG()
    def test_answerable_question_cited(self):
        r = self.rag.ask("How many days of paid time off do employees receive?")
        self.assertFalse(r.abstained); self.assertIn("pto", r.citations); self.assertIn("[pto]", r.answer)
    def test_self_correction_via_rewrite(self):
        r = self.rag.ask("I forgot my login, what do I do?")
        self.assertFalse(r.abstained); self.assertGreaterEqual(r.iterations, 1)
        self.assertTrue(any("rewrote" in t or "PASS" in t for t in r.trace))
    def test_abstains_on_unanswerable(self):
        r = self.rag.ask("What is the recipe for chocolate cake?")
        self.assertTrue(r.abstained); self.assertIsNone(r.answer)
    def test_checker_rejects_fabricated_claim(self):
        ok, _ = check_support("paid time off days",
                              [Claim("Employees receive 99 days.", "pto")],
                              {d.id: d for d in CORPUS})
        self.assertFalse(ok)
    def test_checker_rejects_wrong_citation(self):
        ok, _ = check_support("paid time off days",
                              [Claim(CORPUS[0].sentences[0], "vpn")],
                              {d.id: d for d in CORPUS})
        self.assertFalse(ok)
    def test_rewrite_expands_synonyms(self):
        self.assertIn("password", rewrite_query("I forgot my login"))
    def test_max_iterations_respected(self):
        r = SelfCorrectingRAG(max_iterations=2).ask("quantum entanglement policy?")
        self.assertLessEqual(r.iterations, 2)
    def test_eval_thresholds(self):
        m = evaluate(self.rag)
        self.assertGreaterEqual(m["questions"], 15)
        self.assertEqual(m["abstention_correctness"], 1.0)
        self.assertGreaterEqual(m["correct_citation_rate"], 0.8)

if __name__ == "__main__": unittest.main()
