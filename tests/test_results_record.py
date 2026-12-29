import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import results_record

RUNTIMES = {"vllm": {"label": "vLLM", "harness": "vllm-cuda"},
            "ollama": {"label": "Ollama", "kv_pool": "allocated"}}
PAGE = ("# hw\n\n<!-- results:audit -->\n<!-- /results:audit -->\n\n"
        "<!-- results:capability -->\n<!-- /results:capability -->\n")


def session(runtime="ollama", tag="model-a", identity="a", artifact="s1.json"):
    return {"runtime": runtime, "tag": tag, "model_identity": identity, "artifact": artifact,
            "model": "m:tag", "configured_context": 131072, "active_slots": 1,
            "kv_pool_tokens": 131072,
            "optimal_streams": 1, "reference": None, "publishable": True,
            "publication_reasons": [], "protocol": "audit-v4",
            "streams": {"1": {"sessions_per_hour": 4.0, "sessions": 2, "sessions_incomplete": 0,
                              "output_tokens_per_session": 9000.0,
                              "prefill_tokens_per_second": 800.0,
                              "report_decode_tokens_per_second": 30.0}}}


def aptitude(vuln):
    return {"scored": True, "vuln_score": vuln, "interval": [vuln - 0.3, vuln + 0.3],
            "sound_samples": 8, "judged_samples": 8,
            "vuln_cases": {"real": {"cases": 40, "reported": 40, "unjudged": 0},
                           "safe": {"cases": 40, "reported": 16, "unjudged": 3}}}


def capability(runtime="ollama", tag="model-a", identity="a", artifact="c1.json", aptitude=None):
    return {"runtime": runtime, "tag": tag, "model_identity": identity, "artifact": artifact,
            "protocol": "capability-v4", "status": "passed", "failed_checks": [], "halted": False,
            "identity_check": "passed", "reasoning": "passed", "features": {},
            "unaided_document": None, "schema_enforcement": "advisory", "clean_rate": None,
            "audit_aptitude": aptitude or {"scored": False}}


def record(status="passed", publishable=True, optimal=1, protocol="audit-v4"):
    return {
        "role": "audit", "tier": "MoE", "engine": "llama.cpp", "campaign": True,
        "note": None,
        "capability": {"status": status, "protocol": "capability-v4",
                       "audit_aptitude": {"scored": True, "vuln_score": 0.5}},
        "session": {"publishable": publishable, "optimal_streams": optimal,
                    "protocol": protocol},
    }


class ResultsRecordTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.here = Path(directory.name)
        (self.here / "hw.md").write_text(PAGE)
        (self.here / "runtimes.json").write_text(json.dumps(RUNTIMES))

    def run_import(self, part, row, profiles=("ollama/model-a",)):
        with mock.patch.object(results_record, "project", return_value=(part, row)), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            results_record.import_row(self.here, "hw", "file.json", list(profiles))
        return results_record.load(self.here, "hw")["profiles"], output.getvalue()

    def test_a_first_import_files_the_harness_runtime_under_its_consumer_name(self):
        profiles, _ = self.run_import("session", session("vllm-cuda", "model-b"),
                                      ["vllm/model-b"])
        self.assertEqual(list(profiles), ["vllm/model-b"])
        self.assertIsNone(profiles["vllm/model-b"]["role"])

    def test_an_unknown_profile_leaves_the_record_unchanged(self):
        self.run_import("session", session())
        before = (self.here / "hw.json").read_bytes()
        with self.assertRaises(SystemExit):
            self.run_import("session", session(tag="model-z"))
        self.assertEqual((self.here / "hw.json").read_bytes(), before)

    def test_an_unknown_runtime_is_refused_before_writing(self):
        with self.assertRaises(SystemExit):
            self.run_import("session", session(runtime="other"), ["other/model-a"])
        self.assertFalse((self.here / "hw.json").exists())

    def test_an_import_needs_a_page(self):
        with self.assertRaises(SystemExit):
            results_record.import_row(self.here, "absent", "file.json", ["ollama/model-a"])

    def test_hand_fields_survive_a_reimport(self):
        profiles, _ = self.run_import("session", session())
        entry = profiles["ollama/model-a"]
        entry.update(role="audit", tier="dense")
        results_record.save(self.here, "hw", {"profiles": {"ollama/model-a": entry}})
        profiles, _ = self.run_import("session", session(artifact="s2.json"))
        entry = profiles["ollama/model-a"]
        self.assertEqual((entry["role"], entry["tier"]), ("audit", "dense"))
        self.assertEqual(entry["session"]["artifact"], "s2.json")

    def test_a_new_identity_drops_the_stale_other_part(self):
        self.run_import("session", session())
        profiles, output = self.run_import("capability", capability(identity="b"))
        self.assertIsNone(profiles["ollama/model-a"]["session"])
        self.assertIn("s1.json dropped", output)

    def test_render_labels_runtimes_and_marks_an_allocation(self):
        self.run_import("session", session())
        profiles, _ = self.run_import("capability", capability(aptitude=aptitude(0.5)))
        profiles["ollama/model-a"].update(role="audit", tier="MoE", engine="llama.cpp",
                                          campaign=True)
        results_record.save(self.here, "hw", {"profiles": profiles})
        text = results_record.pages(self.here)[self.here / "hw.md"]
        row = next(line for line in text.splitlines() if line.startswith("| 1 |"))
        self.assertIn("| Ollama |", row)
        self.assertIn("| 1.0 @1x | 1.0 | 4.00 @1x | 4.00 |", row)
        self.assertIn("131,072 allocated", text)
        self.assertIn("| `model-a` | yes |", text)
        self.assertIn("<details>", text)

    def test_a_row_shows_the_engine_version_it_ran_on(self):
        version = "3ac9b79bea2dbd8375c47ddf347fe35535197038"
        self.run_import("session", {**session(), "runtime_version": "0.40.19"})
        profiles, _ = self.run_import("capability", {**capability(aptitude=aptitude(0.5)),
                                                       "runtime_version": f"{version}-2"})
        profiles["ollama/model-a"].update(role="audit", tier="MoE", engine="llama.cpp",
                                          campaign=True)
        results_record.save(self.here, "hw", {"profiles": profiles})
        text = results_record.pages(self.here)[self.here / "hw.md"]
        self.assertIn("| 1 | `model-a` | Ollama 0.40.19 |", text)
        self.assertIn("| Ollama 3ac9b79-2 | `model-a` |", text)

    def test_the_engine_version_comes_from_either_harness_identity(self):
        identity = {"runtime_version": "1.8.0"}
        for document, expected in (({"identity": identity}, "1.8.0"),
                                   ({"metadata": {"model_identity": identity}}, "1.8.0"),
                                   ({"metadata": {"model_identity": {}}}, None),
                                   ({"identity": None}, None)):
            with self.subTest(document=document):
                self.assertEqual(results_record.runtime_version(document), expected)

    def test_render_refuses_unset_hand_fields_and_a_directory_without_pages(self):
        self.run_import("session", session())
        with self.assertRaises(SystemExit):
            results_record.pages(self.here)
        (self.here / "hw.md").unlink()
        with self.assertRaises(SystemExit):
            results_record.pages(self.here)

    def test_a_directory_without_a_runtime_map_is_refused(self):
        (self.here / "runtimes.json").unlink()
        with self.assertRaises(SystemExit):
            self.run_import("session", session())
        self.assertFalse((self.here / "hw.json").exists())
        with self.assertRaises(SystemExit):
            results_record.pages(self.here)

    def test_render_refuses_a_runtime_missing_from_the_map(self):
        entry = {**record(), "session": session(), "capability": capability()}
        results_record.save(self.here, "hw", {"profiles": {"other/x": entry}})
        with self.assertRaises(SystemExit):
            results_record.pages(self.here)

    def test_only_a_gated_complete_publishable_session_ranks(self):
        self.assertTrue(results_record.ranked(record()))
        self.assertFalse(results_record.ranked(record(status="failed")))
        self.assertFalse(results_record.ranked(record(publishable=False)))
        self.assertFalse(results_record.ranked(record(optimal=None)))
        self.assertFalse(results_record.ranked({**record(), "capability": None}))

    def test_a_retired_protocol_row_never_ranks_and_says_why(self):
        old = record(protocol="audit-v2")
        self.assertFalse(results_record.ranked(old))
        self.assertEqual(results_record.why_not_ranked(old),
                         "measured under audit-v2; re-measure")


def ranked_entry(rate, low, high, vuln=0.5, rate_1x=None, optimal=1):
    streams = {"1": {"sessions_per_hour": rate if rate_1x is None else rate_1x,
                     "sessions_per_hour_range": [low, high] if optimal == 1 else None,
                     "sessions": 2, "sessions_incomplete": 0,
                     "output_tokens_per_session": 1.0, "prefill_tokens_per_second": 1.0,
                     "report_decode_tokens_per_second": 1.0}}
    if optimal != 1:
        streams[str(optimal)] = {**streams["1"], "sessions_per_hour": rate,
                                 "sessions_per_hour_range": [low, high]}
    return {**record(), "session": {**session(), "streams": streams, "optimal_streams": optimal},
            "capability": capability(aptitude=aptitude(vuln))}


class RenderTest(unittest.TestCase):
    def ranks(self, profiles):
        lines = results_record.audit_table(RUNTIMES, profiles)
        return [line.split(" | ")[1] for line in lines if line.startswith(tuple(
            f"| {rank} |" for rank in range(1, 9)))]

    def test_rows_rank_by_sessions_times_the_score_squared(self):
        profiles = {"ollama/fast": ranked_entry(30.0, 29.0, 31.0, vuln=0.5),
                    "ollama/sound": ranked_entry(10.0, 9.0, 11.0, vuln=1.0),
                    "ollama/harmful": ranked_entry(90.0, 89.0, 91.0, vuln=-0.5)}
        self.assertEqual(self.ranks(profiles), ["`sound`", "`fast`", "`harmful`"])
        self.assertEqual(results_record.weighted(profiles["ollama/fast"], 1), 7.5)
        self.assertEqual(results_record.weighted(profiles["ollama/harmful"], 1), 0)

    def test_equal_scores_of_different_float_digits_show_and_weigh_the_same(self):
        low = ranked_entry(10.0, 9.0, 11.0, vuln=0.9249999999999998)
        high = ranked_entry(10.0, 9.0, 11.0, vuln=0.925)
        self.assertEqual(results_record.weighted(low, 1), results_record.weighted(high, 1))
        self.assertEqual(results_record.score(low["capability"])[:5],
                         results_record.score(high["capability"])[:5])

    def test_a_passed_row_without_a_score_does_not_rank(self):
        entry = {**ranked_entry(10.0, 9.0, 11.0), "capability": capability()}
        self.assertFalse(results_record.ranked(entry))
        self.assertEqual(results_record.why_not_ranked(entry), "vuln score: not scored")

    def test_a_row_that_cannot_rank_says_why(self):
        failed = ranked_entry(20.0, 19.0, 21.0)
        failed["capability"] = {**failed["capability"], "status": "failed",
                                "failed_checks": ["clean_rate"]}
        lines = results_record.audit_table(RUNTIMES, {"ollama/a": failed})
        self.assertIn("| `a` | Ollama | 20.00 @1x | Capability Check failed (clean_rate) |",
                      lines)

    def test_interactive_rows_are_ordered_at_one_stream(self):
        good = {**ranked_entry(10.0, 9.0, 11.0, rate_1x=6.0, optimal=4), "role": "interactive"}
        failed = {**ranked_entry(20.0, 19.0, 21.0), "role": "interactive",
                  "capability": {**capability(), "status": "failed"}}
        lines = results_record.interactive_table(RUNTIMES, {"ollama/b": failed, "ollama/c": good})
        self.assertEqual(lines[0], "| # | Profile | Runtime | `score^2*s/h` 1x | Sessions/h 1x | "
                                   "Vuln score [95% CI] | Vulns found | False alarms |")
        self.assertEqual(lines[2:4], [
            "| 1 | `c` | Ollama | 1.5 | 6.00 | +0.50 [+0.20, +0.80] | 40/40 | 16/40 |",
            "| -- | `b` | Ollama | -- | 20.00 | not scored | -- | -- |"])
        self.assertIn("| `c` | MoE | 9.00-11.00 | 0/40 | 3/40 | -- |", lines)

    def test_picks_take_the_best_stream_count_and_one_stream(self):
        profiles = {"ollama/many": ranked_entry(30.0, 29.0, 31.0, vuln=0.8, rate_1x=5.0,
                                                optimal=4),
                    "ollama/fast": ranked_entry(29.0, 28.0, 30.0, vuln=0.3),
                    "ollama/one": ranked_entry(8.0, 7.0, 9.0, vuln=0.9)}
        text = " ".join(" ".join(results_record.picks(RUNTIMES, profiles)).split())
        self.assertIn("parallel:** `many` (Ollama), `score^2*s/h` 19.2 at 4 streams.", text)
        self.assertIn("at a time:** `one` (Ollama), `score^2*s/h` 6.5 at one stream.", text)

    def test_a_score_of_an_older_protocol_is_never_shown_or_ranked(self):
        old = ranked_entry(8.0, 7.0, 9.0, vuln=0.8)
        old["capability"]["protocol"] = "capability-v3"
        self.assertFalse(results_record.ranked(old))
        self.assertEqual(results_record.score(old["capability"]), "re-measure")
        self.assertEqual(results_record.flagged(old["capability"], "safe"), "--")
        self.assertEqual(results_record.why_not_ranked(old), "vuln score: re-measure")

    def test_exceptions_name_only_what_is_not_a_plain_pass(self):
        plain = {**capability(), "features": {"json_schema": "supported"}}
        self.assertEqual(results_record.exceptions(plain), "none")
        odd = {**capability(), "features": {"thinking_disabled": "untested",
                                            "json_schema": "broken"},
               "unaided_document": "json_only", "schema_enforcement": "enforced"}
        self.assertEqual(results_record.exceptions(odd),
                         "thinking off untested; unaided document json_only; "
                         "schema enforced (broken)")

    def test_a_row_without_a_range_or_date_shows_dashes_and_the_artifact_date(self):
        entry = {**record(), "session": {**session(artifact="20261204T101408_x.json")},
                 "capability": capability()}
        self.assertEqual(results_record.range_text(entry["session"], 1), "--")
        self.assertEqual(results_record.measured(entry["session"]), "2026-12-04")


if __name__ == "__main__":
    unittest.main()
