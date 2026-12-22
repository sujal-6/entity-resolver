import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from entity_resolver import evaluate, match


class TestNames(unittest.TestCase):
    def test_periods_and_connectors(self):
        self.assertEqual(match.name_tokens("Acme G.M.B.H."), ["acme", "gmbh"])
        self.assertEqual(match.name_tokens("Foo & Sons Pte. Ltd."), ["foo", "and", "sons", "pte", "ltd"])
        self.assertEqual(match.name_tokens("Nimbus O/S Fasteners")[1], "overseas")

    def test_suffix_split_and_family(self):
        fix = match.make_suffix_fix({})
        core, suf = match.split_suffix(match.name_tokens("Mahorn Alloys Pet. Ltd."), fix)
        self.assertEqual(core, ["mahorn", "alloys"])
        self.assertEqual(match.family(suf), "PTE")
        core, suf = match.split_suffix(match.name_tokens("Mahorn Steel P Ltd"), fix)
        self.assertEqual(match.family(suf), "PVT")
        self.assertEqual(match.family(match.split_suffix(["x", "kk"], fix)[1]), "KK")
        self.assertEqual(match.family(match.split_suffix(["x", "kabushiki", "kaisha"], fix)[1]), "KK")


class TestDates(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(match.parse_date("1984"), (1984, None))
        self.assertEqual(match.parse_date("1984-03-21"), (1984, frozenset({(3, 21)})))
        self.assertEqual(match.parse_date("21 Mar 1984"), (1984, frozenset({(3, 21)})))
        self.assertEqual(match.parse_date("21/03/1984"), (1984, frozenset({(3, 21)})))
        self.assertEqual(match.parse_date("03/21/1984"), (1984, frozenset({(3, 21)})))
        self.assertEqual(match.parse_date("05/01/1963"), (1963, frozenset({(5, 1), (1, 5)})))
        self.assertIsNone(match.parse_date("N/A"))
        self.assertIsNone(match.parse_date(""))

    def test_day_month_swap_is_compatible(self):
        a, b = match.parse_date("08/06/1986"), match.parse_date("06/08/1986")
        self.assertTrue(a[1] & b[1])


class TestEvaluate(unittest.TestCase):
    def test_metric_selftest(self):
        evaluate.selftest()


@unittest.skipUnless(os.environ.get("RUN_SLOW"), "set RUN_SLOW=1 to run the end-to-end test (~1 min)")
class TestEndToEnd(unittest.TestCase):
    def test_demo_f1(self):
        import subprocess, tempfile
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable, os.path.join(root, "scripts", "make_demo_data.py"), "20000", d], check=True)
            out = os.path.join(d, "m.csv")
            subprocess.run([sys.executable, "-m", "entity_resolver.match", f"{d}/register_a.csv",
                            f"{d}/register_b.csv", out, "--quiet"], check=True, cwd=root)
            truth = evaluate.read_key(f"{d}/sample_key.csv")
            pred = evaluate.read_pred(out)
            p, r, f = evaluate.prf(*evaluate.score(truth, pred, set(truth)))
            self.assertGreater(f, 0.90, (p, r, f))


if __name__ == "__main__":
    unittest.main()
