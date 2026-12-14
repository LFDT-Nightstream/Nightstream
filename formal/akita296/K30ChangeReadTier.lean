import K30ChangeReadCells

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open Extract (settle advance sample)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

open Extract (Tier)

variable {α : Type} (x : Written) (answers : Replies)

def residual (base : ℕ) (g : Game α) : ℕ → Game α
  | 0 => g
  | t+1 =>
    let prev := residual base g t
    let k := base+t
    advance (Extract.view (answers k)) (settle reader (decodePage (x.atStage k) prev) prev 0)

theorem residual_eq {answers' : Replies} (base : ℕ) (g : Game α) (t : ℕ)
    (same : ∀ j < base+t, answers j = answers' j) :
    residual x answers base g t = residual x answers' base g t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [residual, residual, ih (fun j h => same j (by omega)), same _ (by omega)]

variable {B : Type} {R : B → Type} {Stmt Brk Wit Weak Result Source : Type}
  (T : Tier B R Stmt Brk Wit Weak Msg Coord (Replay.CodeSlot E) Result Source)
  [∀ b, Zero (R b)] (m : Msg) (source : Source)

def tierPage (k : ℕ) : Page :=
  if T.start < k then
    let sparse := fun b => (T.decode b (answers T.start (T.block b))).getD 0
    let game := T.check (visible m T.start) sparse source
    decodePage (x.atStage k) (residual x answers (T.start+1) game (k-(T.start+1)))
  else (x.atStage k).pack 0

theorem tierPage_eq {m' : Msg} {answers' : Replies} (k : ℕ)
    (same : ∀ j < k, answers j = answers' j)
    (released : ∀ j < k, visible m j = visible m' j) :
    tierPage x answers T m source k = tierPage x answers' T m' source k := by
  unfold tierPage
  split
  · rename_i lt
    rw [released _ lt, same _ lt]
    exact congrArg (decodePage _) (residual_eq x answers _ _ _ fun j hj => same j (by omega))
  · rfl

theorem tierPage_nonce (k : ℕ) :
    reader.nonce (tierPage x answers T m source k) = (x.atStage k).response.val := by
  unfold tierPage
  split <;> rfl

theorem residual_position (base : ℕ) (g : Game α) (t : ℕ) :
    let pages := fun i => decodePage (x.atStage (base+i)) (residual x answers base g i)
    (List.range t).foldl (fun h i => advance (Extract.view (answers (base+i)))
      (settle reader (pages i) h 0)) g = residual x answers base g t := by
  dsimp only
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ih]
    rfl

end
end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.residual_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tierPage_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tierPage_nonce
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.residual_position
