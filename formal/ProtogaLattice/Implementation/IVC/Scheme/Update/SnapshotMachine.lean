import ProtogaLattice.Proofs.Cost.Update.Snapshot
import ProtogaLattice.Implementation.Folding.Lane.Verifier.PrefixTable

/-!
# The affine lookup machine on bounded update snapshots
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateSnapshotMachine

open Turing Protocols.IVC BytePipeline CompilerModel UpdateCount UpdateCountSnapshot
open VerifierPrefixTable (Prefix takePrefix)

noncomputable def table (key : Prefix bound) : List UInt8 := by
  classical
  exact if h : ∃ a : AcceptedUpdate, bytes a = key.val then h.choose.val.nextBytes else []

theorem lookup (agree : ∀ a b : AcceptedUpdate, bytes a = bytes b → a.val.nextBytes = b.val.nextBytes)
    (a : AcceptedUpdate) : table (takePrefix bound (bytes a)) = a.val.nextBytes := by
  have short : (takePrefix bound (bytes a)).val = bytes a := List.take_of_length_le (size a)
  have hit : ∃ b : AcceptedUpdate, bytes b = (takePrefix bound (bytes a)).val := ⟨a,short.symm⟩
  rw [table,dite_eq_left hit]
  exact agree _ _ (hit.choose_spec.trans short)

theorem prefix_program {k : ℕ} (entries : Prefix k → List UInt8) :
    ByteTime.Timed (controlSize (VerifierPrefixTable.program entries).tm) (fun xs : List UInt8 => xs.length+1)
      id (fun xs => entries (takePrefix k xs)) := by
  let m := VerifierPrefixTable.program entries
  refine ⟨⟨m⟩,le_rfl,fun xs => ?_⟩
  have start : initList m.tm xs = VerifierPrefixTable.cfg entries (takePrefix k []) none xs := by congr 1
  refine ⟨{steps := xs.length+1, steps_le_m := le_rfl, evals_in_steps := ?_}⟩
  change (flip bind m.tm.step)^[xs.length+1] (some (initList m.tm xs)) =
    some (haltList m.tm (entries (takePrefix k xs)))
  rw [start]
  simpa only [List.nil_append] using VerifierPrefixTable.run entries [] xs none

theorem table_program (agree : ∀ a b : AcceptedUpdate, bytes a = bytes b → a.val.nextBytes = b.val.nextBytes) :
    Affine bytes (fun a => a.val.nextBytes) := by
  have run : Affine id (fun xs => table (takePrefix bound xs)) :=
    ⟨_,1,1,by simpa only [id_eq,Nat.one_mul] using prefix_program table⟩
  simpa only [id_eq,lookup agree] using run.on bytes

theorem uniform (agree : ∀ a b : AcceptedUpdate, bytes a = bytes b → a.val.nextBytes = b.val.nextBytes) :
    ∃ (M : TM2ComputableAux UInt8 UInt8) (a b : ℕ), (∀ k, Finite (M.tm.Γ k)) ∧
      ∀ u : Update, Update.Accepted u →
        Nonempty (TM2OutputsInTime M.tm (u.inputBytes.map M.inputAlphabet.invFun)
          (some (u.nextBytes.map M.outputAlphabet.invFun)) (a*u.inputBytes.length+b)) := by
  obtain ⟨_,a,b,run⟩ := writer.follow (table_program agree)
  obtain ⟨M,finite,_,execute⟩ := run.realizes
  exact ⟨M,a,b,finite,fun u hu => execute ⟨u,hu⟩⟩

theorem table_size : 256^287424109959450640 ≤ controlSize (VerifierPrefixTable.program table).tm := by
  have length : bound = 287424109959450640 := by decide
  exact length ▸ VerifierPrefixTable.labels_lower table

end ProtogaLattice.Exec.IVC.LaneCost.UpdateSnapshotMachine
