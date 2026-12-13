import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# The circuit framework: rows `a · b + s⁷ = c`, the bridge to v1's CCS, and Poseidon2 re-proved in it

DR-018 (`paper/decisions/DR-018-recursive-verifier.md`), Phase 2, and DR-032
(`paper/decisions/DR-032-superneo-gate.md`). `Implementation/Circuits/` ports SuperNeo's framework of
circuits with proved meanings to rows `a · b + s⁷ = c`, SuperNeo's gate, the row of DR-018's
`F'`. Every builder but the S-box's sets `s = 0`.
Each `def … : Prop` states one claim and the `theorem` after it proves it from the library.

* `CircuitBridge`: a program's rows hold at `z`, read as an assignment, exactly when `z`
  satisfies their compiled CCS, given `1` in column `0`. The compiled CCS has four matrices and
  the terms `[(1, [0, 1]), (−1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]`.
* `Poseidon2Circuit`: Poseidon2's permutation as a program on input forms. Its rows imply that the
  output forms evaluate to `permute`; the prover's assignment makes them hold and changes only its
  own columns, one per S-box `x ↦ x⁷`.
-/

namespace ProtogaLattice.Tests.ExecCircuit

open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.Poseidon2

/-- The compiled CCS of a program's rows has the terms `a · b − c + s⁷`. With `1` in column `0` and at
most `n` rows, `z` satisfies it exactly when every row holds at `z` read as an assignment. -/
def CircuitBridge : Prop :=
  ∀ (q : ℕ) [NeZero q] (n M w : ℕ) (rows : List (Row q)),
    (compile n M w rows).terms = [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])] ∧
    ∀ z : Fin M → Fin q, zAt z 0 = 1 →
      rows.length ≤ n → ((compile n M w rows).satC z = true ↔ RowsHold (zAt z) rows)

theorem circuitBridge : CircuitBridge :=
  fun _ _ _ _ w rows => ⟨rfl, fun z hz hn => satC_compile_iff z w rows hz hn⟩

/-- Poseidon2's permutation as a program on input forms, with `α = 7` and a width divisible by `4`:
its rows imply that its output forms evaluate to `permute` of the inputs; for inputs that depend only
on the columns below its start, the prover's assignment changes only its own columns and makes every row
hold; and it allocates one column per S-box. -/
def Poseidon2Circuit : Prop :=
  ∀ (q : ℕ) [NeZero q] (P : Poseidon2.Params) (xs : List (Lin q)) (n : ℕ), P.alpha = 7 →
    4 ∣ xs.length →
    (∀ env : Env q, RowsHold env (rows ((perm P xs).ops n)) →
      ((perm P xs).output n).map (·.eval env) = permute P (xs.map (·.eval env))) ∧
    ((∀ x ∈ xs, x.DependsBelow n) → ∀ env : Env q,
      AgreesOutside env (fill ((perm P xs).ops n) env) n (width ((perm P xs).ops n)) ∧
        RowsHold (fill ((perm P xs).ops n) env) (rows ((perm P xs).ops n))) ∧
    width ((perm P xs).ops n) = sboxCount P xs.length (P.fullRounds + P.partialRounds)

theorem poseidon2Circuit : Poseidon2Circuit := by
  intro q _ P xs n hα h4
  refine ⟨fun env h => ?_, fun hx env => perm_complete hα hx env, ?_⟩
  · rw [rows_perm] at h
    exact perm_sound hα h
  · rw [width_perm, permRun, (length_permAt P n h4 _).2.1]

open Lean in
run_cmd do
  let compiled ← Elab.Command.liftCoreM <| Compiler.CSimp.replaceConstant (← getEnv) (mkConst ``Circuit.width)
  unless compiled.isConstOf ``Circuit.widthImpl do
    throwError "Compiled Circuit.width must use the constant-stack fold"

#audit_axioms ProtogaLattice.Tests.ExecCircuit.circuitBridge
#audit_axioms ProtogaLattice.Tests.ExecCircuit.poseidon2Circuit

-- The library's theorems that the targets rest on.
#audit_axioms ProtogaLattice.Exec.Circuit.AgreesOutside.trans
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.eval_add
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.eval_compact
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.map_eval_compact
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.sum_insertTerm
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.DependsBelow.compact
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.eval_neg
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.eval_ofConst
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.eval_smul
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.eval_sub
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.eval_toForm
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.eval_var
#audit_axioms ProtogaLattice.Exec.Circuit.Lin.eval_zero
#audit_axioms ProtogaLattice.Exec.Circuit.Program.bind_apply
#audit_axioms ProtogaLattice.Exec.Circuit.Program.pure_apply
#audit_axioms ProtogaLattice.Exec.Circuit.eval_sum_forms
#audit_axioms ProtogaLattice.Exec.Circuit.fill_append
#audit_axioms ProtogaLattice.Exec.Circuit.fill_map_row
#audit_axioms ProtogaLattice.Exec.Circuit.fill_nil
#audit_axioms ProtogaLattice.Exec.Circuit.fill_perm
#audit_axioms ProtogaLattice.Exec.Circuit.fill_perm_sbox
#audit_axioms ProtogaLattice.Exec.Circuit.foldl_width
#audit_axioms ProtogaLattice.Exec.Circuit.length_permAt
#audit_axioms ProtogaLattice.Exec.Circuit.length_permRun_inputs
#audit_axioms ProtogaLattice.Exec.Circuit.next_permRun
#audit_axioms ProtogaLattice.Exec.Circuit.permAt_inputs_append
#audit_axioms ProtogaLattice.Exec.Circuit.permAt_succ
#audit_axioms ProtogaLattice.Exec.Circuit.permRun_input
#audit_axioms ProtogaLattice.Exec.Circuit.perm_complete
#audit_axioms ProtogaLattice.Exec.Circuit.perm_sound
#audit_axioms ProtogaLattice.Exec.Circuit.ptracks_succ
#audit_axioms ProtogaLattice.Exec.Circuit.ptracks_zero
#audit_axioms ProtogaLattice.Exec.Circuit.rowValC_compile
#audit_axioms ProtogaLattice.Exec.Circuit.rowsHold_append
#audit_axioms ProtogaLattice.Exec.Circuit.rowsHold_cons
#audit_axioms ProtogaLattice.Exec.Circuit.rowsHold_nil
#audit_axioms ProtogaLattice.Exec.Circuit.rows_append
#audit_axioms ProtogaLattice.Exec.Circuit.rows_nil
#audit_axioms ProtogaLattice.Exec.Circuit.rows_perm
#audit_axioms ProtogaLattice.Exec.Circuit.satC_compile_iff
#audit_axioms ProtogaLattice.Exec.Circuit.sboxRow_iff
#audit_axioms ProtogaLattice.Exec.Circuit.sboxIn_eval
#audit_axioms ProtogaLattice.Exec.Circuit.tracks_of_sbox
#audit_axioms ProtogaLattice.Exec.Circuit.width_append
#audit_axioms ProtogaLattice.Exec.Circuit.width_eq
#audit_axioms ProtogaLattice.Exec.Circuit.width_map_row
#audit_axioms ProtogaLattice.Exec.Circuit.width_nil
#audit_axioms ProtogaLattice.Exec.Circuit.width_perm

end ProtogaLattice.Tests.ExecCircuit
