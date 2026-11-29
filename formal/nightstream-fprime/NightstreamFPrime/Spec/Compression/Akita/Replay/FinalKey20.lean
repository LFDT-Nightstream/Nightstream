import NightstreamFPrime.Spec.Compression.Akita.Replay.FinalGame
import NightstreamFPrime.Spec.Compression.Akita.Replay.Schedules

/-! The games of the packing levels of `key20.aks` when `runProof` accepts, with no hypothesis
of the layout (Akita revision `d50f700`; the folds of `layout20`, `Key20.root`, `Key20.level₁`).

- `fold_field`: a field of the fold `F` at the place `i` of a list of folds is the value that the
  list computes there. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

theorem fold_field {l : List Fold} {i : ℕ} {F : Fold} (fold : l[i]? = some F) {α : Type}
    (f : Fold → α) {x : α} (computed : l[i]?.map f = some x) : f F = x := by
  rw [fold] at computed
  exact Option.some.inj computed

end NightstreamFPrime.Spec.Compression.Akita.Replay
