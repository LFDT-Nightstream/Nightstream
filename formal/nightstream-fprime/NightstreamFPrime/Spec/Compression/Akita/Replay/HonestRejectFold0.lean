import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestRejectFold

/-! The path of the offloaded fold of the code when its range proof passes and the end check of
its fused sum-check fails (Akita, ePrint 2026/1983, revision of 2026-11-23, Figure 4, steps 4 and
5, (132) and (134); `offloadPath` of `Replay/LevelPack.lean`, `offloadCheck` of
`Extract/Offload.lean`).

- `offloadPathIn_cut`: then the path of the offloaded fold is the path of the fold and the claim
  `σ` of Stage 3: the game reads `v_W` and `σ` and stops before the first challenge of Stage 3. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (pub : Public)

/-- When the last check of the range proof accepts on the state `s` and the fused sum-check ends
in `none` (its end check fails), the path of the offloaded fold is the path of the fold and the
claim `σ` of Stage 3. -/
theorem offloadPathIn_cut (s : Replayer) (level : ℕ) (F : Fold) (setup : Array Fq)
    (vars batch : ℕ) (plain : F.euclidean = false)
    (ranged : ((stageValue pub s (rangeCheckOf level F)).map StageOut.accepts).getD false =
      true)
    (fails : fusedRun (stage2In pub s level F).fused (wordsIn s level F).rounds
      (finishIn setup s level F) = none) :
    offloadPathIn E pub s level F setup vars batch =
      foldPathIn E pub s level F setup vars batch ++
        [Move.recv ((firstIn s ⟨level, "stage3.setup_claim", none⟩).into : E)] := by
  rw [rangeCheckOf_plain level F plain] at ranged
  have range : (rangeRun (2 ^ F.logBasis) (wordsIn s level F).stages
      (roundsIn s ⟨level, "range.leaf", none⟩) (wordsIn s level F).image
      ((wordsIn s level F).point F.low)).isSome = true := ranged
  obtain ⟨x, found⟩ := Option.isSome_iff_exists.mp range
  simp only [offloadPathIn, foldPathIn, plain, Bool.false_eq_true, ↓reduceIte]
  unfold offloadPath foldPath fusedPath
  rw [found, fails]
  simp only [List.append_assoc, List.cons_append, List.nil_append]

end NightstreamFPrime.Spec.Compression.Akita.Replay
