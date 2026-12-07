import ProtogaLattice.Proofs.Folding.Boot.Extract
import ProtogaLattice.Proofs.Folding.Boot.Homog

/-!
# PGL-Boot on the homogenized accumulator: extraction by rewinding

DR-001 item 8 (`paper/decisions/DR-001-homogenized-fold.md`) with Theorem 3's extraction. Paper:
Theorem 3 (lines 719–725) and Appendix D.5 "Soundness" (lines 1395–1437) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

`hboot_extract` is `boot_extract` for `f_u = f^h(u, ·)` (`homogAt`), with the input's slack `u`
kept by the output: the same extractor, collision vectors and bounds, and the conclusion in the
homogenized relation (`hAccRel_iff`). `f` needs no degree bound, since `deg f_u ≤ d` always
(`totalDegree_homogAt_le`).

With `k' = 2` digits there is one challenge `y_1`, so AFK22's tree of transcripts (its
Definition 6) has one level: a set `S` of challenges below the root message. The grid `S^1` is that
tree, and `hboot_extract` at `k = 1` says that PGL-Boot is `(d + 1)`-special sound, with the binding
break as an alternative output. For `k' > 2` the challenges `y_1, …, y_{k'−1}` are sent together,
and the grid `S^{k'−1}` is a special set of tuples, not a tree of AFK22's shape.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations
open scoped Matrix

variable {R : Type*} [CommRing R] {κ m k : ℕ}

/-- PGL-Boot knowledge soundness without probability on the homogenized accumulator (DR-001
item 8; Theorem 3; D.5 "Soundness"). Let `S` be a subset of the challenge set `C` with
`d < |S|`, `d ≥ 2`, and public digits `∑_j b^j x_j = x`. Suppose the verifier accepts the
message `msg` at every `y ∈ S^k`, with output witnesses `w*(y)` of slack `1` in the homogenized
relation with bound `γ` and the input's slack `u`. Rewind at `y, y' ∈ S^k` with `y_i ≠ y'_i`.
Then `s = ∏_i (y_i − y'_i)` is a unit, the digit openings satisfy `A w̄_j = t_j`, and:

* at every `y'' ∈ S^k` the collision `bootCollision w y y' y''` is `0` or a solution of
  `MSIS_{2k'(2T)^{k'−1}γ}`;
* if every collision is `0`, the input accumulator has the relaxed witness `(∑_j b^j w̄_j, s)` in
  the homogenized relation with bound `γ_ext = bootExtBound k T γ b` and `ϱ = (2T)^{k'−1}`. -/
theorem hboot_extract {n mRP t d γ b : ℕ} {N : NormModel R} (Ch : ChallengeSet N) {S : Finset R}
    (hSC : S ⊆ Ch.C) (hd : 2 ≤ d) (hcard : d < S.card) {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} {inp : HAccInst R κ mRP t}
    {xs : Fin (k + 1) → Fin mRP → R} (hxs : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = inp.x)
    {msg : BootMsg R κ k} {w : (Fin k → R) → Fin m → R}
    (hacc : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      bootChecks d (b : R) inp.toAccInst msg ∧
        HAccRel N A f d γ 1 (hbootVerifier inp xs msg y) ⟨w y, 1⟩)
    {y y' : Fin k → R} (hy : ∀ j, y j ∈ S) (hy' : ∀ j, y' j ∈ S) (hne : ∀ j, y j ≠ y' j) :
    IsUnit (rewindSlack y y') ∧ (∀ j, A *ᵥ bootExtract w y y' j = msg.cms j) ∧
      (∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
        bootCollision w y y' y'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ) (bootCollision w y y' y'')) ∧
      ((∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) → bootCollision w y y' y'' = 0) →
        HAccRel N A f d (bootExtBound k Ch.T γ b) ((2 * Ch.T) ^ k) inp
          ⟨∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • bootExtract w y y' j, rewindSlack y y'⟩) := by
  obtain ⟨hs, hopen, hcoll, hvalid⟩ := boot_extract (f := fun i => homogAt d inp.u (f i))
    (inp := inp.toAccInst) (msg := msg) (w := w) Ch hSC hd hcard
    (fun i => totalDegree_homogAt_le d inp.u (f i)) hxs
    (fun y hy => ⟨(hacc y hy).1, (hAccRel_iff N A f d γ 1 _ _).mp (hacc y hy).2⟩) hy hy' hne
  exact ⟨hs, hopen, hcoll, fun hzero => (hAccRel_iff N A f d _ _ inp _).mpr (hvalid hzero)⟩

end ProtogaLattice.Protocols
