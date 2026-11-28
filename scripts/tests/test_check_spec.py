import importlib.util
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check_spec.py"
SPEC = ROOT / "SPEC.md"
LOADER = importlib.util.spec_from_file_location("check_spec", SCRIPT)
CHECK_SPEC = importlib.util.module_from_spec(LOADER)
LOADER.loader.exec_module(CHECK_SPEC)


def check(text):
    with TemporaryDirectory() as directory:
        spec = Path(directory) / "SPEC.md"
        spec.write_text(text, encoding="utf-8")
        return subprocess.run([sys.executable, "-B", str(SCRIPT), "--spec", str(spec)],
                              capture_output=True, text=True)


class CheckSpecTests(unittest.TestCase):
    def test_committed_spec_passes(self):
        result = check(SPEC.read_text(encoding="utf-8"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_entry_points_reject_a_different_valid_claim(self):
        text = SPEC.read_text(encoding="utf-8")
        before, table = text.split(CHECK_SPEC.ENTRY_BEGIN)
        table, after = table.split(CHECK_SPEC.ENTRY_END)
        conditional_history = next(pin.group() for pin in CHECK_SPEC.PIN.finditer(text)
                                   if pin.group(1) == "Claims.Ivc.checked_light_history")
        model_pins = list(CHECK_SPEC.PIN.finditer(table))
        self.assertEqual(len(model_pins), 4)
        for pin in model_pins:
            with self.subTest(claim=pin.group(1)):
                changed = table[:pin.start()] + conditional_history + table[pin.end():]
                errors = list(CHECK_SPEC.entry_point_errors(
                    before + CHECK_SPEC.ENTRY_BEGIN + changed + CHECK_SPEC.ENTRY_END + after))
                self.assertTrue(any(pin.group(1) in error for error in errors), errors)

    def test_open_memory_row_still_needs_its_model_pin(self):
        text = SPEC.read_text(encoding="utf-8")
        row = next(line for line in text.splitlines()
                   if line.startswith("| `nightstream::nebula::Verifier::verify` |"))
        for replacement in ("Open: application proof pending", "No WASM instance"):
            with self.subTest(replacement=replacement):
                changed = text.replace(row, CHECK_SPEC.PIN.sub(replacement, row))
                errors = list(CHECK_SPEC.entry_point_errors(changed))
                self.assertTrue(any("Claims.Nebula.memory_sound" in error for error in errors), errors)

    def test_final_memory_row_preserves_schedule_and_application_status(self):
        text = SPEC.read_text(encoding="utf-8")
        row = next(line for line in text.splitlines()
                   if line.startswith("| `nightstream::nebula::Verifier::verify_final` |"))
        for before, after, expected in (
            ("key30 open", "key30 false", "schedule admissibility"),
            ("key20 open", "key20 proved", "schedule admissibility"),
            ("conditional 128-bit classical work", "128-bit security proved", "schedule admissibility"),
            ("Memory program, round and Rust false-acceptance event", "Proved", "open implementation"),
        ):
            with self.subTest(mutation=after):
                errors = list(CHECK_SPEC.entry_point_errors(text.replace(row, row.replace(before, after))))
                self.assertTrue(any(expected in error for error in errors), errors)

    def test_wasm_row_requires_its_own_coverage_status(self):
        text = SPEC.read_text(encoding="utf-8")
        row = next(line for line in text.splitlines()
                   if line.startswith("| `neo_wasm::nebula::WasmApplication` |"))
        pin = next(pin.group() for pin in CHECK_SPEC.PIN.finditer(text)
                   if pin.group(1) == "Claims.Nebula.memory_sound")
        for replacement, expected in (
            (row.replace("No WASM instance", pin), "no WASM model instance"),
            ("", "missing verifier entry point"),
            (row + "\n" + row, "duplicate entry point"),
        ):
            with self.subTest(expected=expected):
                errors = list(CHECK_SPEC.entry_point_errors(text.replace(row, replacement)))
                self.assertTrue(any(expected in error for error in errors), errors)

    def test_source_scan_distinguishes_owners_and_free_functions(self):
        source = """impl<A: Application> Verifier<A> {
    pub fn verify(&self) {}
}
impl OtherVerifier { pub unsafe fn verify(&self) {} }
pub const fn verify_extra() {}
"""
        self.assertEqual(list(CHECK_SPEC.verifier_methods(source)),
                         ["Verifier::verify", "OtherVerifier::verify", "verify_extra"])

    def test_dead_path_fails(self):
        result = check(SPEC.read_text(encoding="utf-8") + "\nSee `crates/no-such-crate/`.\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("`crates/no-such-crate/`", result.stdout)

    def test_hand_edited_table_fails(self):
        text = SPEC.read_text(encoding="utf-8")
        row = "| `productionProfile.global.expansionT` | `T` | 128 |"
        self.assertIn(row, text)
        result = check(text.replace(row, row.replace("128", "129")))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("parameters table is stale", result.stdout)

    def test_malformed_pin_fails(self):
        result = check(SPEC.read_text(encoding="utf-8") + "\n`Spec.production_parameter_values` (`12ab`)\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not 16 hex digits", result.stdout)

    def test_unpinned_claim_fails(self):
        text = re.sub(r"(`Claims\.Foundations\.chain_norm`) \(`[0-9a-f]{16}`\)", r"\1", SPEC.read_text(encoding="utf-8"))
        result = check(text)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("claim `Claims.Foundations.chain_norm` has no pin", result.stdout)

    def test_unlisted_paper_number_fails(self):
        result = check(SPEC.read_text(encoding="utf-8") +
                       "\nHyperNova Lemma 99, Poseidon2 Section 99, Chiesa and Orrù Theorem 99, "
                       "SuperNeo v1.2 Lemmas 97 and 98, and SuperNeo Lemma 99.\n")
        self.assertNotEqual(result.returncode, 0)
        for citation in ("HyperNova Lemma 99", "Poseidon2 Section 99", "Chiesa and Orrù Theorem 99",
                         "SuperNeo v1.2 Lemma 97", "SuperNeo v1.2 Lemma 98", "SuperNeo Lemma 99"):
            self.assertIn(f"cites {citation}, which is not a row of the papers table", result.stdout)

    def test_named_citations_cover_their_rows(self):
        text = SPEC.read_text(encoding="utf-8").replace(
            "<!-- /papers -->",
            "| Sample Paper | 2026/99999 | 2026-01-01 | Lemma 3 | Example. |\n<!-- /papers -->")
        result = check(text + "\nSuperNeo v1.2 Theorems 12 and 13, SuperNeo Lemmas 1, 4 and 10, "
                       "and Sample Paper Lemma 3. Theorem 99 names no paper.\n")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_named_protocol_paper_fails_when_it_has_no_rows(self):
        text = re.sub(r"^\| HyperNova \|.*\n", "", SPEC.read_text(encoding="utf-8"), flags=re.M)
        result = check(text + "\nHyperNova Lemma 99 has no row.\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cites HyperNova Lemma 99, which is not a row", result.stdout)

    def test_direct_eprint_fails_when_the_paper_has_no_rows(self):
        text = SPEC.read_text(encoding="utf-8")
        text = re.sub(r"^\| Poseidon2 \|.*\n", "", text, flags=re.M)
        result = check(text)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cites ePrint 2023/323 Section 5.3, which is not a row of the papers table",
                      result.stdout)

    def test_specs_folder_fails(self):
        errors = list(CHECK_SPEC.layout_errors(["specs/nebula-superneo.md", "specs/vectors.json"]))
        self.assertEqual(len(errors), 2, errors)
        self.assertIn("`specs/nebula-superneo.md` is in a `specs/` folder", errors[0])

    def test_separate_spec_file_fails(self):
        errors = list(CHECK_SPEC.layout_errors(["formal/nightstream-fprime/NEBULA_SPEC.md"]))
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("is a separate spec file", errors[0])

    def test_known_documents_pass(self):
        paths = [*CHECK_SPEC.SPEC_FILES, "formal/nightstream-fprime/SECURITY_MODEL.md",
                 "decisions/nebula-memory-checking.md", "formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula.lean"]
        self.assertEqual(list(CHECK_SPEC.layout_errors(paths)), [])

    def test_old_citation_fails(self):
        files = [("crates/a.rs", "/// Row O4.\n/// See spec §8.1.\n"), ("b.lean", "/-- SPEC.md section 7.3. -/")]
        errors = list(CHECK_SPEC.citation_errors(files))
        self.assertEqual(errors, ["crates/a.rs:2 cites `spec §`; cite a SPEC.md section or algorithm, or a Lean name"])


if __name__ == "__main__":
    unittest.main()
