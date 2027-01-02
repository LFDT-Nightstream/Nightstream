import ProtogaLattice.Proofs.Compression.Fresh.Direct.PairMain
import ProtogaLattice.Proofs.Compression.Game.Path

/-!
# The main sum-check on two committed tables along a path, and weights over aligned blocks

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 21.

`mle_blocks` reads a table that is zero outside aligned blocks of one size through one value
of each block's table. Here the blocks may have different sizes, so the statement covers a
run of cells that is no aligned block: a run of cells is a union of few aligned blocks. And
the last check of `pairMainGame` is stated at the final point of a path of the game.

* `mle_block`, `mle_cover`, `mle_onCells_cover`: **a table that is zero outside aligned blocks
  of any sizes is read at a point through one value of each block's table**, at the first
  coordinates of the point, and so are weights restricted to a union of such blocks.
* `PairRun`, `pairEnd`, `pairRun`, `pairEnd_point`: the messages, the challenges and the end
  of a path of `pairMainGame`.
* `pairMainGame_result`: **the result of a path is the last check at the path's final
  point.**
* `pairMainGame_reads`: **at the final point of a path, the last check takes one value of
  each aligned block's table of `F`**, at the first coordinates of that point.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section Blocks

variable {E : Type} [Field E]

/-- **A table that is zero outside one aligned block of `2^n` cells is read at a point of at
least `n` coordinates through one value of the block's table**, at the point's first `n`
coordinates. -/
theorem mle_block (ρ : List E) (F : ℕ → E) (n b : ℕ) (short : n ≤ ρ.length)
    (off : ∀ x, x / 2 ^ n ≠ b → F x = 0) :
    mle ρ F = mle (ρ.drop n) (fun j => if j = b then 1 else 0) *
      mle (ρ.take n) (blockTable n b F) := by
  have length : (ρ.take n).length = n := by rw [List.length_take]; exact Nat.min_eq_left short
  have split := mle_blocks (k := 1) (ρ.take n) (ρ.drop n) F (fun _ => b)
    (fun i j _ => Subsingleton.elim i j) fun x other => off x (by rw [← length]; exact other 0)
  rw [List.take_append_drop, Fin.sum_univ_one, length] at split
  exact split

/-- **A table that is zero outside aligned blocks of any sizes is read at a point through one
value of each block's table.** Block `j` is the `2^(size j)` cells from `2^(size j) · block j`.
Its factor is the value at the later coordinates of the table that is one at `block j`, which
reads no table. -/
theorem mle_cover {k : ℕ} (ρ : List E) (F : ℕ → E) (size block : Fin k → ℕ)
    (short : ∀ j, size j ≤ ρ.length)
    (apart : ∀ x j j', x / 2 ^ size j = block j → x / 2 ^ size j' = block j' → j = j')
    (off : ∀ x, (∀ j, x / 2 ^ size j ≠ block j) → F x = 0) :
    mle ρ F = ∑ j, mle (ρ.drop (size j)) (fun i => if i = block j then 1 else 0) *
      mle (ρ.take (size j)) (blockTable (size j) (block j) F) := by
  have parts : F = fun x => ∑ j, if x / 2 ^ size j = block j then F x else 0 := by
    funext x
    by_cases held : ∃ j, x / 2 ^ size j = block j
    · obtain ⟨j, here⟩ := held
      rw [Finset.sum_eq_single j (fun j' _ other => ite_eq_right fun there =>
        other (apart x j' j there here)) (fun out => absurd (Finset.mem_univ j) out),
        ite_eq_left here]
    · have none : ∀ j, x / 2 ^ size j ≠ block j := fun j here => held ⟨j, here⟩
      rw [off x none, Finset.sum_eq_zero fun j _ => ite_eq_right (none j)]
  conv_lhs => rw [parts]
  rw [mle_finset_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [mle_block ρ _ (size j) (block j) (short j) fun x other => ite_eq_right other]
  congr 1
  have length : (ρ.take (size j)).length = size j := by
    rw [List.length_take]
    exact Nat.min_eq_left (short j)
  refine mle_congr _ fun y small => ?_
  rw [length] at small
  unfold blockTable
  refine ite_eq_left ?_
  rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt small, zero_add]

/-- **Weights restricted to a union of aligned blocks of any sizes have, at a point, the
value `∑ c_j · g_j`**, where `g_j` is the value of block `j`'s table of the weights at the
point's first `size j` coordinates and `c_j` reads no weight. -/
theorem mle_onCells_cover {k : ℕ} (ρ : List E) (A : ℕ → Bool) (G : ℕ → E)
    (size block : Fin k → ℕ) (short : ∀ j, size j ≤ ρ.length)
    (apart : ∀ x j j', x / 2 ^ size j = block j → x / 2 ^ size j' = block j' → j = j')
    (cover : ∀ x, A x = true ↔ ∃ j, x / 2 ^ size j = block j) :
    mle ρ (onCells A G) =
      ∑ j, mle (ρ.drop (size j)) (fun i => if i = block j then 1 else 0) *
        mle (ρ.take (size j)) (blockTable (size j) (block j) G) := by
  rw [mle_cover ρ (onCells A G) size block short apart fun x none => by
    unfold onCells
    refine ite_eq_right fun inside => ?_
    obtain ⟨j, here⟩ := (cover x).mp inside
    exact absurd here (none j)]
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  have length : (ρ.take (size j)).length = size j := by
    rw [List.length_take]
    exact Nat.min_eq_left (short j)
  refine mle_congr _ fun y small => ?_
  rw [length] at small
  unfold blockTable onCells
  refine ite_eq_left ((cover _).mpr ⟨j, ?_⟩)
  rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt small, zero_add]

end Blocks

variable {E : Type} [Field E] [Fintype E] [DecidableEq E]

/-- **The messages and the challenges of a play of the main sum-check on two committed
tables**: the two batching challenges, and a message of two elements and a challenge in each
of the `w` rounds. -/
structure PairRun (E : Type) [Field E] (w : ℕ) where
  ω : E
  μ : E
  msgs : Fin w → (RoundCodec.derived (K := E) 1).Msg
  coins : Fin w → E

variable {wVars k eCount : ℕ} {early : ℕ → Bool} {F M : ℕ → E}
  {G : Fin k → Fin eCount → ℕ → E} {v : Fin k → Fin eCount → E}

/-- The point and the claim at the end of the rounds of a path of the main sum-check. -/
noncomputable def pairEnd (p : Path (pairMainGame wVars k eCount early F M G v)) :
    List E × E :=
  Path.result _ (Path.unbind (codedSumcheck (RoundCodec.derived 1)
    (combRound wVars (pairTables early F M (combinedG G p.1 p.2.1)) pairComb) wVars []
    (combinedClaim v p.1 p.2.1)) _ p.2.2).1

/-- **The messages and the challenges of a path of the main sum-check.** -/
noncomputable def pairRun (p : Path (pairMainGame wVars k eCount early F M G v)) :
    PairRun E wVars where
  ω := p.1
  μ := p.2.1
  msgs := (sumcheckRun _ _ wVars [] _ (Path.unbind (codedSumcheck (RoundCodec.derived 1)
    (combRound wVars (pairTables early F M (combinedG G p.1 p.2.1)) pairComb) wVars []
    (combinedClaim v p.1 p.2.1)) _ p.2.2).1).1
  coins := (sumcheckRun _ _ wVars [] _ (Path.unbind (codedSumcheck (RoundCodec.derived 1)
    (combRound wVars (pairTables early F M (combinedG G p.1 p.2.1)) pairComb) wVars []
    (combinedClaim v p.1 p.2.1)) _ p.2.2).1).2

/-- **The final point of a path is its challenges**, `wVars` of them. -/
theorem pairEnd_point (p : Path (pairMainGame wVars k eCount early F M G v)) :
    (pairEnd p).1 = List.ofFn (pairRun p).coins ∧ (pairEnd p).1.length = wVars := by
  have point := sumcheckRun_point (RoundCodec.derived 1)
    (combRound wVars (pairTables early F M (combinedG G p.1 p.2.1)) pairComb) wVars []
    (combinedClaim v p.1 p.2.1) (Path.unbind (codedSumcheck (RoundCodec.derived 1)
      (combRound wVars (pairTables early F M (combinedG G p.1 p.2.1)) pairComb) wVars []
      (combinedClaim v p.1 p.2.1)) _ p.2.2).1
  rw [List.nil_append] at point
  exact ⟨point, by rw [pairEnd, point, List.length_ofFn]⟩

/-- **The result of a path of the main sum-check on two committed tables is its last check
at the path's final point**: the final claim against the value of `F` there with the combined
weights of the cells of `early`, plus the value of `M` there with the combined weights of the
other cells. -/
theorem pairMainGame_result (p : Path (pairMainGame wVars k eCount early F M G v)) :
    Path.result _ p =
      decide ((pairEnd p).2 =
        mle (pairEnd p).1 F *
            mle (pairEnd p).1 (onCells early (combinedG G (pairRun p).ω (pairRun p).μ)) +
          mle (pairEnd p).1 M *
            mle (pairEnd p).1 (offCells early (combinedG G (pairRun p).ω (pairRun p).μ))) := by
  obtain ⟨ω, μ, rest⟩ := p
  exact Path.result_unbind _ _ rest

/-- **At the final point of a path, the last check takes one value of each aligned block's
table of `F`.** When `F` is zero outside `count` aligned blocks of `2^n` cells and the table
has at least `n` variables, the value of `F` that the last check takes at the final point `ρ`
of the path is `∑ c_i · t_i`, where `t_i` is the value of block `i`'s table at the first `n`
coordinates of `ρ` and `c_i` reads no table. -/
theorem pairMainGame_reads {count : ℕ} (n : ℕ) (block : Fin count → ℕ)
    (apart : Function.Injective block) (short : n ≤ wVars)
    (off : ∀ x, (∀ i, x / 2 ^ n ≠ block i) → F x = 0)
    (p : Path (pairMainGame wVars k eCount early F M G v)) :
    Path.result _ p =
      decide ((pairEnd p).2 =
        (∑ i, mle ((pairEnd p).1.drop n) (fun j => if j = block i then 1 else 0) *
            mle ((pairEnd p).1.take n) (blockTable n (block i) F)) *
            mle (pairEnd p).1 (onCells early (combinedG G (pairRun p).ω (pairRun p).μ)) +
          mle (pairEnd p).1 M *
            mle (pairEnd p).1 (offCells early (combinedG G (pairRun p).ω (pairRun p).μ))) := by
  have long : n ≤ (pairEnd p).1.length := short.trans_eq (pairEnd_point p).2.symm
  rw [pairMainGame_result p, mle_cover (pairEnd p).1 F (fun _ => n) block (fun _ => long)
    (fun x i j here there => apart (here.symm.trans there)) off]

end ProtogaLattice.Exec.IVC.DirectFresh
