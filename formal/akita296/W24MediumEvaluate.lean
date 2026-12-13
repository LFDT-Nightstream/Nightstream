import W24MediumLaneZero
import W24MediumNativeChecks
import W24MediumScalarValue

set_option autoImplicit false
set_option maxRecDepth 4096
set_option maxHeartbeats 360000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open Exec
open Exec.Memory (fieldModulus)
open Pieces.V2.Linked (Draws)
open Wire.Native (claim claim_eq)
open Factored.Small.Ideal (Schedule)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 fieldModulus 2

structure Evaluations where
  terms : Fin 5 → List (E × List (Fin 4))
  mask : Fin 5 → E
  constant : Fin 5 → Fin 4 → E
  weights : Fin 5 → Fin 5 → E

namespace Evaluations

def known (v : Evaluations) (c : Fin 5) : Option (Fin 5) → E
  | none => v.mask c
  | some j => Fin.cases 0 (v.constant c) j

noncomputable def ofStatement (st : Pieces.V2.Registered) (d : Draws) : Evaluations :=
  ⟨freshTerms st, fun c => freshKnown st d c none,
    fun c m => freshKnown st d c (some m.succ), scalarValues st d⟩

theorem known_eq {l : Ledger} (r : Registration l) (e : Entry l) (d : Draws) :
    let st := r.statement e
    (ofStatement st d).known = freshKnown st d := by
  intro st
  funext c e
  cases e with
  | none => rfl
  | some j =>
    cases j using Fin.cases with
    | zero => exact (freshKnown_lane_zero r e d c).symm
    | succ => rfl

variable {raw : ByteArray} (v : Evaluations) (a : Body raw) (d : Draws)

def fresh (g : Fin 2) : Bool :=
  let last := (Factored.scan (fun i => Factored.freshRow (d.alpha g i) (d.fresh g i) (a.fresh g i)) 0).2
  decide (last = freshValue v.terms v.known a.named d g)

def scalar : Bool :=
  let last := (Factored.scan (fun i => Factored.scalarRow (d.main i) (a.main i))
    (claim a.named d.omega d.mu)).2
  decide (last = a.value * claim v.weights d.omega d.mu)

def check : Bool :=
  v.fresh a d 0 && v.fresh a d 1 && v.scalar a d

attribute [local irreducible] Factored.scan Pieces.V2.Linked.Argument.weight claim freshValue
attribute [local irreducible] IVC.DirectFresh.terminal IVC.DirectFresh.combinedClaim

private theorem pair (P : Fin 2 → Prop) : P 0 ∧ P 1 ↔ ∀ i, P i :=
  ⟨fun ⟨h₀, h₁⟩ i => by fin_cases i <;> assumption, fun h => ⟨h 0, h 1⟩⟩

theorem check_iff {l : Ledger} (r : Registration l) (e : Entry l) :
    let st := r.statement e
    (ofStatement st d).check a d = true ↔ a.Checked st d := by
  intro st
  have hf (g : Fin 2) :
      (ofStatement st d).fresh a d g = true ↔
        a.last d g = IVC.DirectFresh.terminal (st.batches g) (a.result st d g) a.named := by
    unfold fresh
    dsimp only [st]
    rw [known_eq r e]
    simp only [decide_eq_true_eq]
    rw [← freshValue_eq (r.statement e) a d g]
    rfl
  have hs : (ofStatement st d).scalar a d = true ↔
      (a.scalarBatch d).2 = a.value * a.weight st d := by
    unfold scalar
    refine decide_eq_true_iff.trans ?_
    have main : (Factored.scan (fun i => Factored.scalarRow (d.main i) (a.main i))
        (claim a.named d.omega d.mu)).2 = (a.scalarBatch d).2 :=
      congrArg (fun x => (Factored.scan (fun i => Factored.scalarRow (d.main i) (a.main i)) x).2)
        (claim_eq a.named d.omega d.mu)
    exact iff_of_eq (congrArg₂ (fun x y => x = a.value * y) main (claim_scalarValues a st d))
  rw [check, Bool.and_eq_true, Bool.and_eq_true, hf, hf, hs, Pieces.V2.Linked.Argument.Checked]
  exact and_congr_left' (pair fun g => a.last d g =
    IVC.DirectFresh.terminal (st.batches g) (a.result st d g) a.named)

end Evaluations

variable {l : Ledger}

def Opening.draws (o : Opening l) : Draws :=
  (transcript (runWords l o.packet.entry) o.body).1

def verifyWith (schedule : Schedule) (l : Ledger) (evaluate : Entry l → Draws → Evaluations)
    (raw : ByteArray) : Bool :=
  match readOpening l raw with
  | none => false
  | some o => (evaluate o.packet.entry o.draws).check o.body o.draws &&
      decide (o.replay schedule = .verdict .accept)

theorem verifyWith_iff (r : Registration l) (raw : ByteArray) :
    verifyWith r.schedule l (fun e d => Evaluations.ofStatement (r.statement e) d) raw = true ↔
      Accepts r raw := by
  unfold verifyWith Accepts
  cases parsed : readOpening l raw with
  | none => simp
  | some o =>
    simp only [Option.some.injEq, exists_eq_left', Bool.and_eq_true, decide_eq_true_eq,
      Evaluations.check_iff]
    rfl

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Evaluations.known_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.Evaluations.check_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.verifyWith_iff
