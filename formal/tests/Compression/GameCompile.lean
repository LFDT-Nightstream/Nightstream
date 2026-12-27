import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Sound
import Mathlib.Data.ZMod.Basic
import tests.Meta.AxiomAudit

/-!
# The compile theorem at a game of one message and one challenge

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.
`Game.compiled_le_density` (`Proofs.Transcript.Duplex.GameCompile.Sound`) at a game over `ZMod 7`
whose prover sends one element and whose verifier draws one, with the bad set `{0}`, compiled over
a sponge of rate 2 and capacity 2. Each hypothesis of the theorem is discharged, and the bound is
evaluated.

* `oneRound`, `oneRoundCodec len`: the game, and the codec that encodes the message as itself and
  decodes the challenge as the first of `len` squeezed elements, a regular map that is not
  injective (`regular_eval`).
* `oneBlock`: with `len = 2` the challenge is read from one permutation answer, the verifier
  calls the permutation once, and an adversary that makes no query has the verifier accept with
  the bad challenge on at most a `31/168` share of the permutations.
* `threeBlocks`: with `len = 5` the challenge is read over three permutation answers, the
  verifier calls three times, and the share is at most `7/10`.
-/

namespace ProtogaLattice.Tests.GameCompile

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.Compression ProtogaLattice.Compression.Game

/-- The field of the test. -/
abbrev F := ZMod 7

/-- Reading one coordinate of a vector is regular. -/
theorem regular_eval {n : ℕ} (i : Fin n) : Regular fun w : Fin n → F => w i := by
  intro a b
  refine Nat.card_congr ⟨fun w => ⟨Function.update w.1 i b, by simp⟩,
    fun w => ⟨Function.update w.1 i a, by simp⟩, fun w => ?_, fun w => ?_⟩
  · obtain ⟨w, rfl⟩ := w
    simp
  · obtain ⟨w, rfl⟩ := w
    simp

/-- The prover sends an element, the verifier draws one, and zero is the bad challenge. -/
def oneRound : Game (F × F) :=
  .recv F fun m => .draw F {0} fun c => .pure (m, c)

/-- The message is encoded as itself, and the challenge is the first of `len` elements. -/
def oneRoundCodec (len : ℕ) (positive : 0 < len) : Codec F oneRound :=
  show (l : ℕ) × {enc : F → Fin l → F // Function.Injective enc} ×
      (∀ m, Codec F (Game.draw F {0} fun c => Game.pure (m, c))) from
    ⟨1, ⟨fun m _ => m, fun _ _ same => congrFun same 0⟩, fun m =>
      show (l : ℕ) × {dec : (Fin l → F) → F // Regular dec} ×
          (∀ c, Codec F (Game.pure (m, c))) from
        ⟨len, ⟨fun w => w ⟨0, positive⟩, regular_eval _⟩, fun _ => ()⟩⟩

theorem oneRoundCodec_positive (len : ℕ) (positive : 0 < len) :
    Codec.Positive oneRound (oneRoundCodec len positive) :=
  fun _ => ⟨positive, fun _ => trivial⟩

theorem oneRound_runs : RunsLe 1 oneRound 0 :=
  fun _ => ⟨Nat.one_pos, fun _ => trivial⟩

theorem oneRound_avoids : oneRound.Avoids fun a => a.2 ≠ 0 :=
  fun _ c notBad => show c ≠ 0 by simpa using notBad

theorem oneRound_density : oneRound.DensityLe (1 / 7) :=
  fun _ => ⟨by simp [ZMod.card], fun _ => trivial⟩

theorem calls_oneBlock : calls oneRound (oneRoundCodec 2 (by decide)) 2 = 1 := by
  simp [calls, Codec.callsFrom, oneRound, oneRoundCodec, ciSup_const, Duplex.absorbCalls,
    Duplex.squeezeCalls, Duplex.succPos]

theorem calls_threeBlocks : calls oneRound (oneRoundCodec 5 (by decide)) 2 = 3 := by
  simp [calls, Codec.callsFrom, oneRound, oneRoundCodec, ciSup_const, Duplex.absorbCalls,
    Duplex.squeezeCalls, Duplex.succPos]

theorem card_block : Fintype.card (Block F 2 2) = 2401 := by
  simp [Fintype.card_prod, ZMod.card]

open Classical in
/-- **One block.** For the challenge read from one permutation answer, an adversary that makes no
query has the compiled verifier accept with the bad challenge on at most a `31/168` share of the
permutations: `1/7` for the challenge and `1/24` for the capacity collisions. -/
theorem oneBlock (tag : Fin 2 → F) (proof : List F) :
    (#{σ : Perm (Block F 2 2) | CompiledFails oneRound tag (oneRoundCodec 2 (by decide))
        (fun a => ¬ a.2 ≠ 0) (.pure proof) σ} : ℝ) /
      (Fintype.card (Block F 2 2)).factorial ≤ 31 / 168 := by
  have bound := compiled_le_density oneRound (oneRoundCodec 2 (by decide))
    (oneRoundCodec_positive 2 (by decide)) oneRound_runs (by decide : 0 < 2) (mem_singleton_self tag)
    (fun a => a.2 ≠ 0) oneRound_avoids oneRound_density (by norm_num) (.pure proof 0)
    (by rw [calls_oneBlock, ZMod.card]; decide) (by rw [ZMod.card]; decide)
  refine bound.trans (le_of_eq ?_)
  rw [calls_oneBlock, card_block, ZMod.card]
  simp [permSlack, Duplex.spongeError]
  norm_num

open Classical in
/-- **Three blocks.** For the challenge read over three permutation answers, the same adversary
has the compiled verifier accept with the bad challenge on at most a `7/10` share. -/
theorem threeBlocks (tag : Fin 2 → F) (proof : List F) :
    (#{σ : Perm (Block F 2 2) | CompiledFails oneRound tag (oneRoundCodec 5 (by decide))
        (fun a => ¬ a.2 ≠ 0) (.pure proof) σ} : ℝ) /
      (Fintype.card (Block F 2 2)).factorial ≤ 7 / 10 := by
  have bound := compiled_le_density oneRound (oneRoundCodec 5 (by decide))
    (oneRoundCodec_positive 5 (by decide)) oneRound_runs (by decide : 0 < 2) (mem_singleton_self tag)
    (fun a => a.2 ≠ 0) oneRound_avoids oneRound_density (by norm_num) (.pure proof 0)
    (by rw [calls_threeBlocks, ZMod.card]; decide) (by rw [ZMod.card]; decide)
  refine bound.trans ?_
  rw [calls_threeBlocks, card_block, ZMod.card]
  simp [permSlack, Duplex.spongeError, prod_range_succ]
  norm_num

#audit_axioms ProtogaLattice.Tests.GameCompile.regular_eval
#audit_axioms ProtogaLattice.Tests.GameCompile.oneRoundCodec_positive
#audit_axioms ProtogaLattice.Tests.GameCompile.oneRound_runs
#audit_axioms ProtogaLattice.Tests.GameCompile.oneRound_avoids
#audit_axioms ProtogaLattice.Tests.GameCompile.oneRound_density
#audit_axioms ProtogaLattice.Tests.GameCompile.calls_oneBlock
#audit_axioms ProtogaLattice.Tests.GameCompile.calls_threeBlocks
#audit_axioms ProtogaLattice.Tests.GameCompile.card_block
#audit_axioms ProtogaLattice.Tests.GameCompile.oneBlock
#audit_axioms ProtogaLattice.Tests.GameCompile.threeBlocks

end ProtogaLattice.Tests.GameCompile
