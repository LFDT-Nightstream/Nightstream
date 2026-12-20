import K30ChangeExperiment

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Fold

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

attribute [local instance low] Classical.propDecidable

abbrev Slot := Fin 4 × Fin 2
abbrev Draw (Coin : Type) := Slot → Coin
abbrev LaneTypes (r : Programs) (c : Fin 4) (a : Seed) := ((r.deploy a).lane c).types

structure Extractors (r : Programs) (Msg Tape Coin : Type) where
  Code : Fin 4 → Type
  idle : ∀ c, Code c
  run : ∀ c, Code c → ∀ a, Supply → Tape → Log r Msg a → Coin → K30.Walk.Solver (LaneTypes r c a)

abbrev Plan {r : Programs} {Msg Tape Coin : Type} (P : Extractors r Msg Tape Coin) :=
  ∀ c, Fin 2 → P.Code c

variable (r : Programs) {X Msg Tape Coin : Type} (parse : Reader Msg) (guard : Filter r X)
  (p : Producer r X Msg Tape) (P : Extractors r Msg Tape Coin) (x : Plan P)
  (d : Draw Coin) (a : Seed) (s : Supply) (z : Tape) (t : Coins (r.deploy a) Msg) (c : Fin 4)

noncomputable def call (u : P.Code c) (coin : Coin) : K30.Walk.Solver (LaneTypes r c a) :=
  P.run c u a s z (observed r p a s z t) coin

noncomputable def solver : K30.Walk.Solver (LaneTypes r c a) := fun f =>
  if h : f.folds < 2 then
    let k : Fin 2 := ⟨f.folds, h⟩
    call r p P a s z t c (x c k) (d (c,k)) f
  else none

noncomputable def result :=
  let D := r.deploy a
  Walk.run (D.app c) D.seed 2 ((original D (p a s z) t).state.names c)
    (W D parse s (p a s z) t c) (w D parse s (p a s z) t c) (solver r p P x d a s z t c)

noncomputable def request (k : Fin 2) : Option (FoldClaim (LaneTypes r c a)) :=
  let D := r.deploy a
  if Accepted D parse (guard a) s (p a s z) t then
    Walk.reached (D.app c) D.seed 2 ((original D (p a s z) t).state.names c)
      (W D parse s (p a s z) t c) (w D parse s (p a s z) t c) (solver r p P x d a s z t c) k.val
  else none

theorem request_congr (y : Plan P) (e : Draw Coin) (k : Fin 2)
    (codes : ∀ j, k < j → x c j = y c j)
    (coins : ∀ j, k < j → d (c,j) = e (c,j)) :
    request r parse guard p P x d a s z t c k = request r parse guard p P y e a s z t c k := by
  unfold request
  refine ite_congr rfl (fun _ => ?_) (fun _ => rfl)
  apply Walk.reached_congr
  intro f gt
  unfold solver
  refine dite_congr rfl (fun lt => ?_) (fun _ => rfl)
  let j : Fin 2 := ⟨f.folds, lt⟩
  dsimp only
  rw [codes j gt, coins j gt]

theorem request_update (k : Fin 2) (coin : Coin) :
    request r parse guard p P x (Function.update d (c,k) coin) a s z t c k =
      request r parse guard p P x d a s z t c k := by
  refine request_congr r parse guard p P x _ a s z t c x d k (fun _ _ => rfl) ?_
  intro j gt
  exact Function.update_of_ne (show (c,j) ≠ (c,k) from
    fun eq => gt.ne (congrArg Prod.snd eq).symm) _ _

end
end ProtogaLattice.Akita.K30.Change.Fold

#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.call
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.solver
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.result
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.request
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.request_congr
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.request_update
