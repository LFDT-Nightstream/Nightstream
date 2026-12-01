import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinCount
import NightstreamFPrime.Spec.Compression.Akita.Extract.PresentChecks

/-! A level with the tensor reduction of its final claim is presentable when the level is
(`Tier.tensored_presentable`; Akita revision `d50f700`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix Packs)

open Replayer

section Levels

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}

omit [Fintype Coord] [DecidableEq Coord] in
/-- A level with the tensor reduction of its final claim is presentable when the level is. -/
theorem Tier.tensored_presentable [Nonempty Coord] {S : Shape} {O : OpeningShape S}
    {fold : Descriptor} {Ring Stmt Brk Wire : Type}
    (T : Tier (Fin S.blocks) (fun _ => Ring) Stmt Brk (Witness O fold) (Weak O) Wire Coord
      (CodeSlot E) (Option (List E × E)) Table) (ν : ℕ) {wire : Wire} {c : Fin S.blocks → Ring}
    {source : Table} [Fintype Coord] [DecidableEq Coord]
    (checks : Extract.Presentable (Coord → CodeSlot E) (List E) (T.check wire c source)) :
    Extract.Presentable (Coord → CodeSlot E) (List E) ((T.tensored ν).check wire c source) := by
  refine Extract.Presentable.bind checks fun result => ?_
  rcases result with _ | ⟨r2, v⟩
  · exact trivial
  · exact Extract.presentable_tensorCheck ν source r2 v

end Levels

end NightstreamFPrime.Spec.Compression.Akita.Replay
