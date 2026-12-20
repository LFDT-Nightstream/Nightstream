import K30JointReached
import W22LedgerBound

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Ledger.Fold

open Exec Exec.IVC.Lane Exec.IVC.Lane.Live Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic

noncomputable section

attribute [local instance low] Classical.propDecidable

abbrev Slot (v : Folded) := Σ c, Fin (v.val c).val
abbrev Draw (v : Folded) (Coin : Type) := Slot v → Coin
abbrev LaneTypes (R : Registry) (c : Fin 3) (a : Seed) :=
  ((R.run c).app.lane (List.ofFn a)).types

/-- The caller supplies a family of efficient local extractors. A call gets the seed, setup,
original tape and observed Akita queries, one private draw and the reached fold claim. -/
structure Extractors (R : Registry) (bytes : ℕ) (Tape Coin : Type) where
  Code : Fin 3 → Type
  idle : ∀ c, Code c
  run : ∀ c, Code c → ∀ a, Supply → Tape → Log R a bytes → Coin →
    K30.Walk.Solver (LaneTypes R c a)

abbrev Plan {R : Registry} {bytes : ℕ} {Tape Coin : Type} (v : Folded)
    (P : Extractors R bytes Tape Coin) := ∀ c, Fin (v.val c).val → P.Code c

variable (R : Registry) (v : Folded) {bytes : ℕ} {Tape Coin : Type}
  (parse : Reader (Body bytes)) (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Extractors R bytes Tape Coin) (x : Plan v P)
  (d : Draw v Coin) (a : Seed) (s : Supply) (z : Tape) (b : Bank R a bytes) (c : Fin 3)

def call (u : P.Code c) (coin : Coin) : K30.Walk.Solver (LaneTypes R c a) :=
  P.run c u a s z ((p a s z).observed (oracle R a b)) coin

def solver : K30.Joint.Stage.Solver (deploy R a v) :=
  fun j f =>
    if h : f.folds < (v.val j).val then
      let k : Fin (v.val j).val := ⟨f.folds, h⟩
      call R p P a s z b j (x j k) (d ⟨j,k⟩) f
    else none

def result :=
  K30.Joint.Stage.traverse (deploy R a v) parse (arm R p pad a b (some v)) s z (b (some v))
    (solver R v p P x d a s z b) c

def request (k : Fin (v.val c).val) : Option (FoldClaim (LaneTypes R c a)) :=
  if chosen R p a s z b = some v ∧ Automatic.accepted R parse p a s z b then
    let D := deploy R a v
    let q := arm R p pad a b (some v) s z
    let t := b (some v)
    K30.Joint.Walk.reached (D.run c) D.seed (D.prior c)
      ((K30.Joint.original D q t).state.names c) (K30.Joint.W D parse s q t c)
      (K30.Joint.w D parse s q t c) (solver R v p P x d a s z b c) k.val
  else none

theorem request_congr (y : Plan v P) (e : Draw v Coin) (k : Fin (v.val c).val)
    (codes : ∀ j, k < j → x c j = y c j)
    (coins : ∀ j, k < j → d ⟨c,j⟩ = e ⟨c,j⟩) :
    request R v parse p pad P x d a s z b c k = request R v parse p pad P y e a s z b c k := by
  unfold request
  refine ite_congr rfl (fun _ => ?_) (fun _ => rfl)
  apply K30.Joint.Walk.reached_congr
  intro f gt
  unfold solver
  refine dite_congr rfl (fun lt => ?_) (fun _ => rfl)
  let j : Fin (v.val c).val := ⟨f.folds, lt⟩
  dsimp only
  rw [codes j gt, coins j gt]

theorem request_update (k : Fin (v.val c).val) (coin : Coin) :
    request R v parse p pad P x (Function.update d ⟨c,k⟩ coin) a s z b c k =
      request R v parse p pad P x d a s z b c k := by
  refine request_congr R v parse p pad P x _ a s z b c x d k (fun _ _ => rfl) ?_
  intro j gt
  exact Function.update_of_ne (show (⟨c,j⟩ : Slot v) ≠ ⟨c,k⟩ by
    intro eq
    exact gt.ne (eq_of_heq (Sigma.mk.inj eq).2).symm) _ _

end
end ProtogaLattice.Akita.Automatic.Ledger.Fold

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.call
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.solver
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.request
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.request_congr
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.request_update
