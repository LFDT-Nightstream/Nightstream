import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinAccept
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinDrawn

/-! Theorem B of the join, direction "←", at the terminal of `key20.aks` (Akita revision
`d50f700`, `fold/terminal.rs`, `VerifierFoldDraw`; ePrint 2026/1983, revision of 2026-11-23,
Section 8.2 with (127) to (131); `step_terminal_accepts` of `Replay/TerminalJoin.lean`).

- `coefficient_ne_zero`, `pairs_nonzero`, `sample_nonzero`, `sparseValid_of`,
  `foldChallenges_valid`: the fold challenges that the sampler of the code gives for a group of
  stride 1 are as many as the coordinates of the group, and each one is a valid sparse challenge
  of the terminal check (`sparseValid`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

section Sampler

theorem coefficient_ne_zero (ones signs i : ℕ) : coefficient ones signs i ≠ 0 := by
  unfold coefficient
  split_ifs <;> decide

theorem pairs_nonzero (ones signs : ℕ) (positions : List ℕ) :
    ∀ x ∈ pairs ones signs positions, x.2 ≠ 0 := by
  intro x member
  unfold pairs at member
  obtain ⟨i, inside, rfl⟩ := List.mem_mapIdx.mp member
  exact coefficient_ne_zero _ _ _

/-- Each coefficient of a challenge of the sampler is not zero. -/
theorem sample_nonzero {G : FoldGroup} {bytes : ByteArray} {cs : List Sparse}
    (sampled : sample G bytes = some cs) : ∀ c ∈ cs, ∀ x ∈ c, x.2 ≠ 0 := by
  have each : ∀ {value : ℕ} {c : Sparse}, candidate G Nat.choose value = some c →
      ∀ x ∈ c, x.2 ≠ 0 := by
    intro value c found
    obtain ⟨ones, twos, rfl, -, -⟩ := candidate_shape found
    exact pairs_nonzero _ _ _
  cases filtered : G.filtered with
  | true =>
      obtain ⟨rfl, -⟩ := sample_filtered filtered sampled
      intro c member
      obtain ⟨j, -, decoded⟩ := List.mem_filterMap.mp (List.mem_of_mem_take member)
      exact each (Option.filter_eq_some_iff.mp decoded).1
  | false =>
      simp only [sample, filtered, Bool.false_eq_true, ite_false, candidate_table] at sampled
      split_ifs at sampled
      cases sampled
      intro c member
      obtain ⟨j, -, found⟩ := List.mem_filterMap.mp member
      exact each found

/-- A valid sparse challenge with no zero coefficient passes `sparseValid` of the terminal. -/
theorem sparseValid_of {d : ℕ} {c : Sparse} (valid : Sparse.Valid d c)
    (nonzero : ∀ x ∈ c, x.2 ≠ 0) : sparseValid d c = true := by
  unfold sparseValid
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, bne_iff_ne, ne_eq]
  exact ⟨fun x member => ⟨valid.bounded x member, nonzero x member⟩, valid.distinct⟩

/-- The fold challenges of the sampler of the code for a group of stride 1: one for each
coordinate of the group, and each one passes `sparseValid` of the degree of the group. -/
theorem foldChallenges_valid {G : FoldGroup} (positive : 0 < G.degree) (same : G.ring = G.degree)
    {bytes : ByteArray} {cs : List Sparse} (drawn : foldChallenges G bytes = some cs) :
    cs.length = G.coordinates ∧ cs.all (sparseValid G.degree) = true := by
  have : NeZero G.degree := ⟨Nat.ne_of_gt positive⟩
  obtain ⟨cs₀, sampled, rfl⟩ := Option.map_eq_some_iff.mp drawn
  rw [List.map_congr_left fun c _ => ambient_one positive same c, List.map_id']
  exact ⟨(sample_mem sampled).1, List.all_eq_true.mpr fun c member =>
    sparseValid_of (sample_valid sampled c member) (sample_nonzero sampled c member)⟩

end Sampler

end NightstreamFPrime.Spec.Compression.Akita.Replay
