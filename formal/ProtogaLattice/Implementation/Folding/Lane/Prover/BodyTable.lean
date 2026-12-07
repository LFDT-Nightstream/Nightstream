import ProtogaLattice.Implementation.Folding.Lane.Prover.Snapshot.Read
import ProtogaLattice.Implementation.Folding.Lane.Verifier.PrefixTable

/-!
# Finite-table implementation of the normalized honest prover for the fixed v1 parameters
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverBodyTable

open Turing Circuit Protocols.IVC BytePipeline CompilerModel BytePolynomial FoldProverSnapshot
open FoldProverInput (IndexSemantics.body)
open VerifierPrefixTable (Prefix takePrefix)

attribute [local instance] fact_nonSquare_v1

def result (p : ProverInput) := FoldProverInput.IndexSemantics.body p.setup.lane p.state

noncomputable def table (key : Prefix bound) : List UInt8 := by
  classical
  exact if h : ∃ p, bytes p = key.val then result h.choose else []

theorem lookup_correct (congruent : ∀ a b, Agrees a b → result a = result b) (p : ProverInput) :
    table (takePrefix bound (bytes p)) = result p := by
  have short : (takePrefix bound (bytes p)).val = bytes p := List.take_of_length_le (size p)
  have witness : ∃ q : ProverInput, bytes q = (takePrefix bound (bytes p)).val := ⟨p,short.symm⟩
  rw [table,dite_eq_left witness]
  exact congruent _ _ (FoldProverSnapshot.readback _ _ (witness.choose_spec.trans short))

theorem table_program {k : ℕ} (entries : Prefix k → List UInt8) :
    Computes id (fun xs => entries (takePrefix k xs)) := by
  let m := VerifierPrefixTable.program entries
  refine ⟨⟨m⟩,Polynomial.X+1,fun xs => ?_⟩
  have start : initList m.tm xs = VerifierPrefixTable.cfg entries (takePrefix k []) none xs := by congr 1
  refine ⟨{steps := xs.length+1,steps_le_m := by simp,evals_in_steps := ?_}⟩
  change (flip bind m.tm.step)^[xs.length+1] (some (initList m.tm xs)) =
    some (haltList m.tm (entries (takePrefix k xs)))
  rw [start]
  simpa only [List.nil_append] using VerifierPrefixTable.run entries [] xs none

theorem full (congruent : ∀ a b, Agrees a b → result a = result b) :
    Computes ProverInput.bytes ProverInput.output := by
  have read := (table_program table).on bytes
  have output : Computes bytes result := by simpa only [id_eq,lookup_correct congruent] using read
  have all := (writer.follow output).append FoldProverInput.successor
  exact all

theorem labels : 256^bound ≤ controlSize (VerifierPrefixTable.program table).tm :=
  VerifierPrefixTable.labels_lower table

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverBodyTable
