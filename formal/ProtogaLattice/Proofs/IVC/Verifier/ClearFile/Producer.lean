import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.QueryWord
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ReplayWork
import ProtogaLattice.Proofs.Security.Oracle.FirstDifference

/-! # A single seeded machine that can query the permutation before submission -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer

open Protocols.IVC Kind14History CheckpointChosenApplication CheckpointChosenTape
open CheckpointPermutation (Block)
open CheckpointBlockChosen (World)
open scoped Classical BigOperators
local notation "fixed" => CheckpointDeployedWorld.world

def reuse {n : ℕ} (r : Fin n → Bool) (m : ℕ) (i : Fin m) : Bool :=
  if h : i.val < n then r ⟨i.val,h⟩ else false

theorem reuse_self {n : ℕ} (r : Fin n → Bool) : reuse r n = r := by
  funext i
  simp only [reuse,dite_eq_left i.isLt]

variable {bits : ℕ → ℕ} (A : Run bits) {n : ℕ} (r : Fin n → Bool)

def play : ℕ → List Bool → Raw
  | 0, x => .pure (A x (reuse r _))
  | q+1, x =>
    let bs := A x (reuse r _)
    match read bs with
    | none => .pure bs
    | some ask => .query ask fun y => play q (x ++ word y)

theorem play_bound (q : ℕ) (x : List Bool) : (play A r q x).QueryBound q := by
  induction q generalizing x with
  | zero => exact .pure _ _
  | succ q ih =>
    rw [play]
    split
    · exact .pure _ _
    · exact .query fun y => ih (x ++ word y)

theorem trace_bound (q : ℕ) (x : List Bool) (P : Block → Block) :
    ((play A r q x).trace P).length ≤ q := by
  induction q generalizing x with
  | zero => exact Nat.le_refl 0
  | succ q ih =>
    rw [play]
    split
    · exact Nat.zero_le _
    · exact Nat.succ_le_succ (ih _)

variable (q : ℕ)

def execute (P : Block → Block) : Run bits := fun x t => (play A t q x).run P

theorem no_queries (P : Block → Block) : execute A 0 P = A := by
  funext x t
  simp only [execute,play,reuse_self,RoK.OracleComp.run]

def original (z : Seed) (t : Tape bits) : Raw :=
  play A (fun i => t (Fin.cast (congrArg bits (input_length z)) i)) q (seedBits (List.ofFn z))

theorem original_eq (z : Seed) (t : Tape bits) (P : Block → Block) :
    (original A q z t).run P = bytes (execute A q P) t z := rfl

def source : ReplaySource (execute A q fixed) :=
  ⟨original A q,fun _ _ => rfl⟩

theorem original_bound (z : Seed) (t : Tape bits) : (original A q z t).QueryBound q :=
  play_bound ..

theorem agree_through_cap (b : ReplayBudget) (room : q ≤ b.queries) (z : Seed) (t : Tape bits) :
    boundedSource b (source A q) z t = original A q z t := by
  suffices ∀ (c : Raw) (k : ℕ), c.QueryBound k → capped k c = c from
    this _ _ ((original_bound A q z t).mono room)
  intro c k bound
  induction bound with
  | pure v k => cases k <;> rfl
  | @query x next k _ ih =>
    change RoK.OracleComp.query x (fun y => capped k (next y)) = _
    simp only [ih]

theorem overrun_zero (b : ReplayBudget) (room : q ≤ b.queries) :
    overrun b (source A q) = 0 :=
  within_cutoff b _ fun _ _ => (trace_bound A _ q _ _).trans room

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer
