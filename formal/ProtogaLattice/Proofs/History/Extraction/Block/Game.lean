import ProtogaLattice.Proofs.History.Extraction.Block.Search
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game

/-!
# Recovering histories of arbitrary fitting blocks in the adaptive v1 experiment

HyperNova Definition 29. Search checks the concrete application rows at each
step. The decoded claim supplies both endpoints and its requested length.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.BlockHistoryGame

open Protocols.IVC Circuit BlockHistorySearch
attribute [local instance] fact_nonSquare_v1

abbrev Statement (a : Application) (seed : List UInt8) :=
  Claim (a.lane seed).types (a.lane seed).types.RunningWitness

def recover (a : Application) (seed : List UInt8) (c : Statement a seed) :=
  search a.block c.z0 c.zn c.steps

theorem lane_path {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (x y : State q X.zw) (ws : List (Witness X.app)) :
    BlockHistorySearch.Path X.app x ws y ↔ X.scheme.ValidRun x ws ∧ ws.foldl X.scheme.step x = y := by
  induction ws generalizing x with
  | nil => exact ⟨fun h => ⟨trivial,h⟩,And.right⟩
  | cons w ws ih =>
    change (X.app.valid x w ∧ BlockHistorySearch.Path X.app (X.app.step x w) ws y) ↔
      (X.app.valid x w ∧ X.scheme.ValidRun (X.app.step x w) ws) ∧ ws.foldl X.scheme.step (X.app.step x w) = y
    rw [ih,and_assoc]

theorem path_iff (a : Application) (seed : List UInt8) (x y : State Params.v1Modulus 4)
    (ws : List (Witness a.block)) : BlockHistorySearch.Path a.block x ws y ↔
    (a.scheme seed).ValidRun x ws ∧ ws.foldl (a.scheme seed).step x = y :=
  lane_path (a.lane seed) x y ws

theorem sound (a : Application) (seed : List UInt8) (c : Statement a seed) (ws : List (Witness a.block))
    (hit : recover a seed c = some ws) :
    (Extraction.history ws).Valid (a.scheme seed) (a.relation seed) c := by
  obtain ⟨len,path⟩ := (correct a.block c.z0 c.zn c.steps).sound ws hit
  exact ⟨len,(path_iff a seed c.z0 c.zn ws).mp path⟩

theorem none_iff (a : Application) (seed : List UInt8) (c : Statement a seed) :
    recover a seed c = none ↔ ¬ ∃ ws, (Extraction.history ws).Valid (a.scheme seed) (a.relation seed) c := by
  constructor
  · rintro empty ⟨ws,len,run,last⟩
    exact (correct a.block c.z0 c.zn c.steps).complete ws len ((path_iff ..).mpr ⟨run,last⟩) empty
  · intro absent
    cases h : recover a seed c with
    | none => rfl
    | some ws => exact (absent ⟨ws,sound a seed c ws h⟩).elim

theorem recovery (a : Application) (seed : List UInt8) (c : Statement a seed) :
    (∀ ws, recover a seed c = some ws → (Extraction.history ws).Valid (a.scheme seed) (a.relation seed) c) ∧
    (recover a seed c = none ↔ ¬ ∃ ws, (Extraction.history ws).Valid (a.scheme seed) (a.relation seed) c) :=
  ⟨sound a seed c,none_iff a seed c⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.BlockHistoryGame
