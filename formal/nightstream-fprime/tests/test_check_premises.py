import importlib.util
from pathlib import Path
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('premises', PACKAGE / 'scripts' / 'check_premises.py')
premises = importlib.util.module_from_spec(spec)
spec.loader.exec_module(premises)

SPEC = ('### Algorithm 4. Fold verifiers\n'
        '`Claims.Fold.one` (`0123456789abcdef`), `Claims.Fold.two` (`fedcba9876543210`)\n')
ONE = 'Claims.Fold.one\taccepted\tEq\n'
TWO = 'Claims.Fold.two\taccepted\tFalse\n'


def page(lines):
    return (f'{premises.BEGIN}\n| Premise | Head | Lines | Class | Evidence |\n'
            '| --- | --- | --- | --- | --- |\n'
            f'| `accepted` | `*` | {lines} | game | `SPEC.md` Algorithm 4 |\n{premises.END}\n')


def errors(model, lines, spec_text=SPEC):
    context = {'assumptions': set(), 'tests': set(), 'model': model, 'spec': spec_text}
    return premises.check(model, lines, context)[0]


class PremiseGateTests(unittest.TestCase):
    def test_a_row_with_its_line_count_passes(self):
        self.assertEqual(errors(page(1), ONE), [])
        self.assertEqual(errors(page(2), ONE + TWO), [])

    def test_a_new_hypothesis_with_the_name_of_a_row_fails(self):
        found = errors(page(1), ONE + TWO)
        self.assertEqual(len(found), 1)
        self.assertIn('gives 1 lines, but it covers 2', found[0])

    def test_a_row_without_a_line_count_fails(self):
        found = errors(page(1).replace('| 1 | game', '| game'), ONE)
        self.assertEqual(len(found), 1)
        self.assertIn('has 0 rows in the premise table', found[0])

    def test_a_claim_without_a_pin_fails(self):
        found = errors(page(1), ONE, SPEC.replace(' (`0123456789abcdef`)', ''))
        self.assertEqual(found, ['`Claims.Fold.one` has no pin in SPEC.md'])


    def test_public_width_needs_its_own_proof(self):
        for wrong in ('Export.BoundedDepth.StepRelation.keyCubeFits', 'Claims.Fold.two'):
            with self.subTest(theorem=wrong):
                model = page(1).replace('`accepted`', '`publicFits`').replace(
                    'game | `SPEC.md` Algorithm 4', f'lean | `{wrong}`')
                found = errors(model, ONE.replace('accepted\tEq', 'publicFits\tLE.le'))
                self.assertTrue(any('keyPublicFits' in error for error in found), found)

    def test_schedule_class_and_evidence_depend_on_the_key(self):
        label = 'akita.admissible'
        status = 'key20 open, key30 open (conditional 128-bit classical work)'
        key20 = '`Spec.Compression.Akita.Schedule.admissible_key20_iff`'
        key30 = '`Spec.Compression.Akita.Schedule.admissible_key30_iff`'
        lines = ONE.replace('accepted\tEq', label + '\tSpec.Compression.Akita.Schedule.Admissible')
        model = page(1).replace('`accepted`', f'`{label}`').replace(
            'game | `SPEC.md` Algorithm 4', f'{status} | {key20} and {key30}. ' +
            '`tests/AkitaSchedules.lean` and `tests/AkitaQuarticLedger.lean` check the files and work bound.')
        self.assertEqual(errors(model, lines), [])
        for edit in (model.replace(status, 'open').replace(key20, 'Open: ' + key20),
                     model.replace(key30, key20), model.replace(key20, key30),
                     model.replace('tests/AkitaSchedules.lean', 'tests/AxiomsCompression.lean'),
                     model.replace('tests/AkitaQuarticLedger.lean', 'tests/AxiomsCompression.lean')):
            with self.subTest(row=edit):
                self.assertTrue(errors(edit, lines))

    def test_open_public_premises_cannot_take_a_lean_or_game_class(self):
        for name in ('akita.fixedSetup', 'composition', 'programEq', 'round', 'app.sound', 'disjoint', 'inRange',
                     'images', 'reorders', 'bound'):
            claim = 'Claims.Nebula.one'
            spec_text = SPEC.replace('Claims.Fold.one', claim)
            lines = ONE.replace('Claims.Fold.one', claim).replace('accepted', name)
            model = page(1).replace('`accepted`', f'`Nebula.one/{name}`')
            with self.subTest(name=name):
                for edit in (model, model.replace('game | `SPEC.md` Algorithm 4',
                                                   'lean | `Claims.Fold.two`')):
                    self.assertTrue(any("'open' is required" in error
                                        for error in errors(edit, lines, spec_text)))

    def test_akita_acceptance_is_a_game_input(self):
        model = page(1).replace('`accepted`', '`accepts`').replace(
            'game | `SPEC.md` Algorithm 4', 'lean | `Claims.Fold.two`')
        lines = 'Claims.Shipped.one\taccepts\tSpec.Compression.Akita.Use.Opens\n'
        found = errors(model, lines, SPEC.replace('Claims.Fold.one', 'Claims.Shipped.one'))
        self.assertTrue(any("'game' is required" in error for error in found), found)

    def test_checked_history_does_not_supply_its_witnesses(self):
        claim = 'Claims.Ivc.checked_light_history'
        model = page(1).replace('`accepted`', '`Ivc.checked_light_history/freshChecks`')
        lines = f'{claim}\tfreshChecks\tExport.BoundedDepth.PublicFoldOracle.WitnessChecksFrom\n'
        spec_text = SPEC.replace('Claims.Fold.one', claim)
        for evidence in ('game | `SPEC.md` Algorithm 4', 'lean | `Claims.Ivc.terminal_bridge`'):
            with self.subTest(evidence=evidence):
                changed = model.replace('game | `SPEC.md` Algorithm 4', evidence)
                self.assertTrue(any("'open' is required" in error
                                    for error in errors(changed, lines, spec_text)))

    def test_akita_openings_require_the_compression_verifier(self):
        model = page(1).replace('`accepted`', '`accepts`').replace(
            'game | `SPEC.md`', 'game | `Spec.Compression.Akita.Use.Opens` per `SPEC.md`')
        lines = 'Claims.Final.one\taccepts\tSpec.Compression.Akita.Use.Opens\n'
        spec_text = SPEC.replace('Claims.Fold.one', 'Claims.Final.one') + '### Algorithm 10. Final verifier\n'
        self.assertEqual(errors(model.replace('Algorithm 4', 'Algorithm 10'), lines, spec_text), [])
        self.assertTrue(any('requires `SPEC.md` Algorithm 10' in error for error in errors(model, lines, spec_text)))

    def test_nebula_sponge_transfer_needs_both_assumptions(self):
        model = page(1).replace('`accepted`', '`Nebula/premise`').replace(
            'game | `SPEC.md` Algorithm 4', 'assumption | `[SPONGE]`')
        lines = 'Claims.Nebula.one\tpremise\tSpec.Sponge.Transfer\n'
        context = {'model': model, 'spec': SPEC.replace('Claims.Fold.one', 'Claims.Nebula.one'),
                   'assumptions': {'SPONGE', 'P2-PERM'}, 'tests': set()}
        self.assertTrue(any('[P2-PERM]' in error for error in premises.check(model, lines, context)[0]))
        model = model.replace('`[SPONGE]`', '`[SPONGE]` under `[P2-PERM]`')
        self.assertEqual(premises.check(model, lines, context)[0], [])


if __name__ == '__main__':
    unittest.main()
