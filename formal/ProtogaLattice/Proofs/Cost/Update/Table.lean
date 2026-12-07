import ProtogaLattice.Proofs.Cost.Update.Coefficient
import ProtogaLattice.Implementation.Folding.Lane.Verifier.Compact.Codec

/-!
# Fixed coordinate tables for the sparse row coefficients
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateCount

open Turing Protocols.IVC BytePipeline CompilerModel CompilerCCS

theorem Affine.const {α : Type} (src : α → List UInt8) (bs : List UInt8) : Affine src (fun _ => bs) := by
  refine ⟨_,1,3,⟨DimensionWriter.constant bs⟩,le_rfl,fun x => ?_⟩
  change Nonempty (TM2OutputsInTime (DimensionWriter.constant bs).tm (src x) (some bs) (1*(src x).length+3))
  rw [Nat.one_mul]
  exact DimensionWriter.constant_time bs (src x)

theorem Affine.tabulate {α β : Type} {src : α → List UInt8} (n : ℕ) (enc : β → List UInt8)
    (f : α → Fin n → β) (entry : ∀ i, Affine src (fun x => enc (f x i))) :
    Affine src (fun x => encodeFn enc n (f x)) := by
  induction n with
  | zero => exact Affine.const src []
  | succ n ih =>
    have tail := ih (fun x i => f x i.succ) (fun i => entry i.succ)
    simpa only [encodeFn_succ] using (entry 0).append tail

theorem field_injective : Function.Injective FieldMachine.packed := by
  intro a b same
  have h := List.ofFn_injective same
  apply Fin.ext
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i < 64
  · have bit := congrFun h ⟨i,hi⟩
    have ascii : Function.Injective CompilerAig.ascii := by decide
    exact ascii bit
  · have below (x : F) := (FieldCircuit.field_width x).trans_le (Nat.pow_le_pow_right (by decide : 0<2) (show 64 ≤ i by omega))
    rw [Nat.testBit_lt_two_pow (below a),Nat.testBit_lt_two_pow (below b)]

def coefficients (R C : ℕ) (u : Update) (l : Fin 4) (i : Fin R) (j : Fin C) : F := (formAt l i.val u).coeffAt j.val

def rowsEncoder (R C : ℕ) := encodeFn (encodeFn FieldMachine.packed C) R

def table (R C : ℕ) (u : Update) := encodeFn (rowsEncoder R C) 4 (coefficients R C u)

theorem table_time (R C : ℕ) : Affine (fun u : AcceptedUpdate => u.val.inputBytes) (fun u => table R C u.val) := by
  apply Affine.tabulate
  intro l
  apply Affine.tabulate
  intro i
  apply Affine.tabulate
  exact fun j => update_coefficient l i.val j.val

theorem table_size (R C : ℕ) (u : Update) : (table R C u).length = 4*(R*(C*64)) := by
  apply length_encodeFn
  intro rows
  apply length_encodeFn
  intro row
  exact length_encodeFn _ _ (fun _ => List.length_ofFn) C row

theorem table_readback (R C : ℕ) (a b : Update) (h : table R C a=table R C b) :
    coefficients R C a = coefficients R C b := by
  have row := VerifierCompact.encodeFn_injective field_injective (fun _ => List.length_ofFn) C
  have uniform (v : Fin C → F) := length_encodeFn FieldMachine.packed 64 (fun _ => List.length_ofFn) C v
  have rows := VerifierCompact.encodeFn_injective row uniform R
  have size (v : Fin R → Fin C → F) := length_encodeFn (encodeFn FieldMachine.packed C) (C*64) uniform R v
  exact VerifierCompact.encodeFn_injective rows size 4 h

end ProtogaLattice.Exec.IVC.LaneCost.UpdateCount
