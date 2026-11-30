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
            "configured_context": 131072, "active_slots": 1, "kv_pool_tokens": 131072,
            "optimal_streams": 1, "reference": None, "publishable": True,
            "publication_reasons": [],
            "streams": {"1": {"sessions_per_hour": 4.0, "sessions": 2, "sessions_incomplete": 0,
                              "output_tokens_per_session": 9000.0,
                              "prefill_tokens_per_second": 800.0,
                              "report_decode_tokens_per_second": 30.0}}}


def capability(runtime="ollama", tag="model-a", identity="a", artifact="c1.json"):
    return {"runtime": runtime, "tag": tag, "model_identity": identity, "artifact": artifact,
            "status": "passed", "failed_checks": [], "halted": False,
            "identity_check": "passed", "reasoning": "passed", "features": {},
            "unaided_document": None, "schema_enforcement": "advisory", "clean_rate": None,
            "audit_aptitude": {"scored": False}}


def record(status="passed", publishable=True, optimal=1):
    return {
        "role": "audit", "tier": "MoE", "engine": "llama.cpp", "campaign": True,
        "note": None,
        "capability": {"status": status},
        "session": {"publishable": publishable, "optimal_streams": optimal},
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
        profiles, _ = self.run_import("capability", capability())
        profiles["ollama/model-a"].update(role="audit", tier="MoE", engine="llama.cpp",
                                          campaign=True)
        results_record.save(self.here, "hw", {"profiles": profiles})
        text = results_record.pages(self.here)[self.here / "hw.md"]
        row = next(line for line in text.splitlines() if line.startswith("| 1 |"))
        self.assertIn("| Ollama |", row)
        self.assertIn("131,072 allocated", row)
        self.assertIn("| Ollama | `model-a` | yes |", text)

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


if __name__ == "__main__":
    unittest.main()
