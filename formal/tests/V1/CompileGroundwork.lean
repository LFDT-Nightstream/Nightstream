import ProtogaLattice.Proofs.Transcript.Duplex.CompileTarget
import ProtogaLattice.Proofs.Transcript.Duplex.IndexDraw
import tests.Meta.AxiomAudit
import tests.V1.HashTree

/-!
# The permutation-model groundwork at v1's sponge

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1. The lemmas
behind `Proofs.Transcript.Duplex.CompileTarget`, at DR-008's sponge of rate 12 and capacity 4
over `q = 2^64 − 59`, with a tree of three children a node and digests of four elements. Each
size hypothesis is discharged, and each bound is evaluated in exact rational arithmetic.

* `V1TreeStable` (`HashTree.SpongeTree.readWord_append_ne_le`), `V1SpongeEscapes`
  (`spongeEscapes_le`), `V1WalkDraw` (`MultiBlock.card_walkEvent_le`), `V1SqueezeDraw`
  (`Duplex.card_squeezeEvent_le`), `V1PositionDraw` (`IndexDraw.density_position_le_linear` at
  `2^23` positions drawn 132 at a time).
* The collisions at `N = 2^64` queries and eight roots: `treeError` below `2^-125`,
  `spongeError` for a bad set of 33 extension elements below `2^-127`, `walkError` for that set as
  a draw of one block below `2^-126`, and `walkError`'s collisions for a draw of 11 blocks below
  `2^-123`.
* The largest power of two of queries at which each stays below `2^-120`: `2^66` for the tree,
  `2^67` for the sponge and for a draw of one block, `2^65` for a draw of 11 blocks.
* The bad sets: a bad set of rates of density `δ` costs at most `N δ (1 + 2^-255)` in
  `spongeError`, a bad set of 11 blocks of density `δ` at most `N δ (1 + 2^-256)` in `walkError`
  at `N = 2^64`, and positions cost a factor of at most `1 + 2^-32` in density. These terms are
  below `2^-120` only while `N δ` is.
-/

namespace ProtogaLattice.Tests.CompileGroundwork

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.HashTree ProtogaLattice.RoK.Duplex
  ProtogaLattice.RoK.PermQuery ProtogaLattice.Tests.Knowledge

theorem card_v1Rate : Fintype.card (Fin 12 → Fin Params.v1Modulus) = Params.v1Modulus ^ 12 := by
  simp

theorem card_v1Capacity :
    Fintype.card (Fin 4 → Fin Params.v1Modulus) = Params.v1Modulus ^ 4 := by
  simp

theorem card_v1SpongeState : Fintype.card V1SpongeState = Params.v1Modulus ^ 16 := by
  rw [Fintype.card_prod, card_v1Rate, card_v1Capacity, ← pow_add]

/-- `HashTree.SpongeTree.readWord_append_ne_le` at v1's sponge, for a tree of three children a
node and digests of four elements, of any leaf width. An adversary of `Q₁` queries outputs at
most `m` roots and continues with `Q₂` queries, `N = Q₁ + Q₂ ≤ q^12`. The word under one of the
roots changes after the first part on at most a `treeError` share of the permutations:
`(N² + #roots · N)/(q^4 − 1) + (4 N (N − 1) + 2 (3 + m) N)/q^4`. -/
def V1TreeStable : Prop :=
  ∀ (β γ : Type) (width : ℕ) (leafRoot nodeRoot : Fin 4 → Fin Params.v1Modulus)
    (roots : Finset (Fin 4 → Fin Params.v1Modulus)) (n h Q₁ Q₂ m : ℕ),
    let T : SpongeTree (Fin Params.v1Modulus) 4 := ⟨3, width, 4, leafRoot, nodeRoot⟩
    ∀ (A : OracleComp (PermQuery V1SpongeState) V1SpongeState (Finset T.Digest × β))
      (B : Finset T.Digest × β → OracleComp (PermQuery V1SpongeState) V1SpongeState γ),
    leafRoot ∈ roots → nodeRoot ∈ roots → A.QueryBound Q₁ → (∀ o, (B o).QueryBound Q₂) →
    (A.Ensures fun o => #o.1 ≤ m) → Q₁ + Q₂ ≤ Params.v1Modulus ^ 12 →
    (#{σ : Perm V1SpongeState | ∃ rt ∈ (A.run (answer σ)).1,
        T.readWord n h ((A.bind B).trace (answer σ)) rt ≠
          T.readWord n h (A.trace (answer σ)) rt} : ℚ) /
        (Fintype.card V1SpongeState).factorial ≤
      treeError #roots 3 m (Params.v1Modulus ^ 4) (Params.v1Modulus ^ 4) (Q₁ + Q₂)

theorem v1TreeStable : V1TreeStable := by
  intro β γ width leafRoot nodeRoot roots n h Q₁ Q₂ m T A B hleaf hnode hA hB hm hN
  have hq : Fintype.card (Fin Params.v1Modulus) = Params.v1Modulus := Fintype.card_fin _
  have hb := treeError_bounds T (r := 12) hleaf hnode (show 4 ≤ 12 by norm_num)
    (show 3 * 4 ≤ 12 by norm_num) n h hA hB hm (by rw [hq]; exact hN)
    (by rw [hq, Params.v1Modulus_eq]; norm_num)
  rw [hq] at hb
  exact hb

/-- `spongeEscapes_le` at v1's sponge. A computation of `Q ≤ q^12` queries draws a fresh answer
of a known capacity, or one whose rate is in the bad set of the queried state's name, on at most
a `spongeError` share of the permutations, `(Q² + #roots · Q)/(q^4 − 1) + Q β q^4/(q^12 (q^4 − 1))`,
where every bad set has at most `β` rates. -/
def V1SpongeEscapes : Prop :=
  ∀ (α : Type) (roots : Finset (Fin 4 → Fin Params.v1Modulus))
    (bad : (Fin 4 → Fin Params.v1Modulus) × List (Fin 12 → Fin Params.v1Modulus) →
      Finset (Fin 12 → Fin Params.v1Modulus)) (β Q : ℕ)
    (A : OracleComp (PermQuery V1SpongeState) V1SpongeState α),
    (∀ nd, #(bad nd) ≤ β) → A.QueryBound Q → Q ≤ Params.v1Modulus ^ 12 →
    (#{σ : Perm V1SpongeState | PermEscapes (spongeEsc roots bad) A [] σ} : ℚ) /
        (Fintype.card V1SpongeState).factorial ≤
      spongeError #roots β (Params.v1Modulus ^ 12) (Params.v1Modulus ^ 4) Q

theorem v1SpongeEscapes : V1SpongeEscapes := by
  intro α roots bad β Q A hβ hA hQ
  have hb := spongeError_bounds roots hβ hA (by rw [card_v1Rate]; exact hQ)
    (by rw [card_v1Capacity, Params.v1Modulus_eq]; norm_num)
  rw [card_v1Rate, card_v1Capacity] at hb
  exact hb

open Classical in
/-- `MultiBlock.card_walkEvent_le` at v1's sponge. A computation of `Q` queries, `Q + m ≤ q^16`,
makes a forward query, which the earlier pairs do not answer, at a state whose next `m` rates are
in a bad set of at most `β` tuples, on at most a `walkError` share of the permutations. -/
def V1WalkDraw : Prop :=
  ∀ (α : Type) (m β Q : ℕ)
    (bad : List (V1SpongeState × V1SpongeState) → V1SpongeState →
      Finset (Fin m → Fin 12 → Fin Params.v1Modulus))
    (A : OracleComp (PermQuery V1SpongeState) V1SpongeState α),
    (∀ h x, #(bad h x) ≤ β) → A.QueryBound Q → Q + m ≤ Params.v1Modulus ^ 16 →
    (#{σ : Perm V1SpongeState |
        PermutationVisits.visits (MultiBlock.walkEvent m bad) A [] σ ()} : ℚ) /
        (Fintype.card V1SpongeState).factorial ≤
      walkError (Params.v1Modulus ^ 12) (Params.v1Modulus ^ 4) Q m β

theorem v1WalkDraw : V1WalkDraw := by
  intro α m β Q bad A hβ hA hroom
  have hfact : (0 : ℚ) < (Fintype.card V1SpongeState).factorial := by
    exact_mod_cast Nat.factorial_pos _
  have hb := MultiBlock.card_walkEvent_le m β bad hβ hA (by rw [card_v1SpongeState]; exact hroom)
  rw [div_le_iff₀ hfact, walkError, ← card_v1Rate, ← card_v1Capacity, ← Fintype.card_prod]
  exact hb

open Classical in
/-- `Duplex.card_squeezeEvent_le` at v1's sponge. A computation of `Q` queries, `Q + m ≤ q^16`,
makes a forward query, which the earlier pairs do not answer, at a state from which the sponge
squeezes `n ≤ 12 m` elements in a bad set of at most `β` lists, on at most a `walkError` share
of the permutations, with `β q^(12 m − n)` bad tuples of rates. -/
def V1SqueezeDraw : Prop :=
  ∀ (α : Type) (m n β Q : ℕ)
    (bad : List (V1SpongeState × V1SpongeState) → V1SpongeState →
      Finset (List (Fin Params.v1Modulus)))
    (A : OracleComp (PermQuery V1SpongeState) V1SpongeState α),
    n ≤ m * 12 → (∀ h x, #(bad h x) ≤ β) → A.QueryBound Q → Q + m ≤ Params.v1Modulus ^ 16 →
    (#{σ : Perm V1SpongeState |
        PermutationVisits.visits (squeezeEvent n bad) A [] σ ()} : ℚ) /
        (Fintype.card V1SpongeState).factorial ≤
      walkError (Params.v1Modulus ^ 12) (Params.v1Modulus ^ 4) Q m
        (β * Params.v1Modulus ^ (m * 12 - n))

theorem v1SqueezeDraw : V1SqueezeDraw := by
  intro α m n β Q bad A hn hβ hA hroom
  have hq : Fintype.card (Fin Params.v1Modulus) = Params.v1Modulus := Fintype.card_fin _
  have hb := walkError_bounds m n β hn bad hβ hA (by rw [card_v1SpongeState]; exact hroom)
  rw [card_v1Rate, card_v1Capacity, hq] at hb
  exact hb

/-- `IndexDraw.density_position_le_linear` at v1's field, for 132 positions among `2^23`, each
the value of a field element modulo `2^23`. The hypothesis `2 · 132 · 2^23 ≤ q` holds, and a set
of 132-tuples of positions of density `#B / (2^23)^132` has density at most that times
`1 + 2^-32` among the 132-tuples of field elements. -/
def V1PositionDraw : Prop :=
  ∀ B : Finset (Fin 132 → Fin (2 ^ 23)),
    (#{xs : Fin 132 → Fin Params.v1Modulus |
        (fun i => IndexDraw.position Fin.val (2 ^ 23) (xs i)) ∈ B} : ℝ) /
        Fintype.card (Fin 132 → Fin Params.v1Modulus) ≤
      (#B : ℝ) / ((2 ^ 23 : ℕ) : ℝ) ^ 132 * (1 + 1 / 2 ^ 32)

theorem v1PositionDraw : V1PositionDraw := by
  intro B
  have hb := IndexDraw.density_position_le_linear (X := Fin Params.v1Modulus) (val := Fin.val)
    (q := Params.v1Modulus) (n := 2 ^ 23) Fin.val_injective (fun x => x.isLt) (Fintype.card_fin _)
    (by rw [Params.v1Modulus_eq]; norm_num) (t := 132)
    (by rw [Params.v1Modulus_eq]; norm_num) B
  refine hb.trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
  rw [Params.v1Modulus_eq]
  norm_num

/-! ## The bounds at `2^64` queries -/

/-- At `N = 2^64` queries, eight roots among the tags and eight roots in a transcript, v1's
`treeError` is below `2^-125`. -/
theorem v1TreeError_small :
    treeError 8 3 8 (Params.v1Modulus ^ 4) (Params.v1Modulus ^ 4) (2 ^ 64) < 1 / 2 ^ 125 := by
  rw [treeError, Params.v1Modulus_eq]
  norm_num

/-- v1's `treeError` is below `2^-120` at `2^66` queries and above it at `2^67`. -/
theorem v1TreeError_tolerates :
    treeError 8 3 8 (Params.v1Modulus ^ 4) (Params.v1Modulus ^ 4) (2 ^ 66) < 1 / 2 ^ 120 ∧
      1 / 2 ^ 120 < treeError 8 3 8 (Params.v1Modulus ^ 4) (Params.v1Modulus ^ 4) (2 ^ 67) := by
  rw [treeError, treeError, Params.v1Modulus_eq]
  constructor <;> norm_num

/-- At `N = 2^64` queries and eight roots, with bad sets of the rates that hold one of 33
elements of the degree-4 extension, `33 q^8` of the `q^12` rates, v1's `spongeError` is below
`2^-127`. -/
theorem v1SpongeError_small :
    spongeError 8 (33 * Params.v1Modulus ^ 8) (Params.v1Modulus ^ 12) (Params.v1Modulus ^ 4)
      (2 ^ 64) < 1 / 2 ^ 127 := by
  rw [spongeError, Params.v1Modulus_eq]
  norm_num

/-- That `spongeError` is below `2^-120` at `2^67` queries and above it at `2^68`. -/
theorem v1SpongeError_tolerates :
    spongeError 8 (33 * Params.v1Modulus ^ 8) (Params.v1Modulus ^ 12) (Params.v1Modulus ^ 4)
        (2 ^ 67) < 1 / 2 ^ 120 ∧
      1 / 2 ^ 120 < spongeError 8 (33 * Params.v1Modulus ^ 8) (Params.v1Modulus ^ 12)
        (Params.v1Modulus ^ 4) (2 ^ 68) := by
  rw [spongeError, spongeError, Params.v1Modulus_eq]
  constructor <;> norm_num

/-- The bad rates' share in v1's `spongeError` (`spongeError_eq_add`) is at most the density
`β/q^12` of a bad set times `1 + 2^-255`. -/
theorem v1SpongeError_density (β : ℕ) :
    ((β * Params.v1Modulus ^ 4 : ℕ) : ℚ) /
        (Params.v1Modulus ^ 12 * (Params.v1Modulus ^ 4 - 1) : ℕ) ≤
      (β : ℚ) / (Params.v1Modulus ^ 12 : ℕ) * (1 + 1 / 2 ^ 255) := by
  have key : ((Params.v1Modulus ^ 4 : ℕ) : ℚ) /
      (Params.v1Modulus ^ 12 * (Params.v1Modulus ^ 4 - 1) : ℕ) ≤
      1 / (Params.v1Modulus ^ 12 : ℕ) * (1 + 1 / 2 ^ 255) := by
    rw [Params.v1Modulus_eq]
    norm_num
  calc ((β * Params.v1Modulus ^ 4 : ℕ) : ℚ) /
        (Params.v1Modulus ^ 12 * (Params.v1Modulus ^ 4 - 1) : ℕ)
      = (β : ℚ) * (((Params.v1Modulus ^ 4 : ℕ) : ℚ) /
          (Params.v1Modulus ^ 12 * (Params.v1Modulus ^ 4 - 1) : ℕ)) := by
        rw [Nat.cast_mul, mul_div_assoc]
    _ ≤ (β : ℚ) * (1 / (Params.v1Modulus ^ 12 : ℕ) * (1 + 1 / 2 ^ 255)) :=
        mul_le_mul_of_nonneg_left key (Nat.cast_nonneg _)
    _ = _ := by ring

/-- At `N = 2^64` queries, for a challenge of one block with the 33 bad extension elements of
`v1SpongeError_small`, v1's `walkError` is below `2^-126`. -/
theorem v1WalkError_block_small :
    walkError (Params.v1Modulus ^ 12) (Params.v1Modulus ^ 4) (2 ^ 64) 1
      (33 * Params.v1Modulus ^ 8) < 1 / 2 ^ 126 := by
  rw [walkError, MultiBlock.walkRate, Params.v1Modulus_eq]
  norm_num

/-- That `walkError` is below `2^-120` at `2^67` queries and above it at `2^68`. -/
theorem v1WalkError_block_tolerates :
    walkError (Params.v1Modulus ^ 12) (Params.v1Modulus ^ 4) (2 ^ 67) 1
        (33 * Params.v1Modulus ^ 8) < 1 / 2 ^ 120 ∧
      1 / 2 ^ 120 < walkError (Params.v1Modulus ^ 12) (Params.v1Modulus ^ 4) (2 ^ 68) 1
        (33 * Params.v1Modulus ^ 8) := by
  rw [walkError, walkError, MultiBlock.walkRate, MultiBlock.walkRate, Params.v1Modulus_eq]
  constructor <;> norm_num

/-- At `N = 2^64` queries, for a challenge of 11 blocks, the 132 elements that name 132
positions, the collisions of v1's `walkError` (`walkError_eq_add`) are below `2^-123`. -/
theorem v1WalkError_indices_small :
    walkError (Params.v1Modulus ^ 12) (Params.v1Modulus ^ 4) (2 ^ 64) 11 0 < 1 / 2 ^ 123 := by
  rw [walkError, MultiBlock.walkRate, Params.v1Modulus_eq]
  norm_num

/-- Those collisions are below `2^-120` at `2^65` queries and above it at `2^66`. -/
theorem v1WalkError_indices_tolerates :
    walkError (Params.v1Modulus ^ 12) (Params.v1Modulus ^ 4) (2 ^ 65) 11 0 < 1 / 2 ^ 120 ∧
      1 / 2 ^ 120 <
        walkError (Params.v1Modulus ^ 12) (Params.v1Modulus ^ 4) (2 ^ 66) 11 0 := by
  rw [walkError, walkError, MultiBlock.walkRate, MultiBlock.walkRate, Params.v1Modulus_eq]
  constructor <;> norm_num

/-- At `N = 2^64` queries, the bad tuples' share in v1's `walkError` for 11 blocks
(`walkError_eq_add`) is at most the density `β/q^132` of a bad set times `1 + 2^-256`. -/
theorem v1WalkError_indices_density (β : ℕ) :
    ((β * (Params.v1Modulus ^ 4) ^ 11 : ℕ) : ℚ) /
        ((Params.v1Modulus ^ 12 * Params.v1Modulus ^ 4 - 2 ^ 64 - 11 + 1) ^ 11 : ℕ) ≤
      (β : ℚ) / (Params.v1Modulus ^ 132 : ℕ) * (1 + 1 / 2 ^ 256) := by
  have key : (((Params.v1Modulus ^ 4) ^ 11 : ℕ) : ℚ) /
      ((Params.v1Modulus ^ 12 * Params.v1Modulus ^ 4 - 2 ^ 64 - 11 + 1) ^ 11 : ℕ) ≤
      1 / (Params.v1Modulus ^ 132 : ℕ) * (1 + 1 / 2 ^ 256) := by
    rw [Params.v1Modulus_eq]
    norm_num
  calc ((β * (Params.v1Modulus ^ 4) ^ 11 : ℕ) : ℚ) /
        ((Params.v1Modulus ^ 12 * Params.v1Modulus ^ 4 - 2 ^ 64 - 11 + 1) ^ 11 : ℕ)
      = (β : ℚ) * ((((Params.v1Modulus ^ 4) ^ 11 : ℕ) : ℚ) /
          ((Params.v1Modulus ^ 12 * Params.v1Modulus ^ 4 - 2 ^ 64 - 11 + 1) ^ 11 : ℕ)) := by
        rw [Nat.cast_mul, mul_div_assoc]
    _ ≤ (β : ℚ) * (1 / (Params.v1Modulus ^ 132 : ℕ) * (1 + 1 / 2 ^ 256)) :=
        mul_le_mul_of_nonneg_left key (Nat.cast_nonneg _)
    _ = _ := by ring

#audit_axioms ProtogaLattice.Tests.CompileGroundwork.card_v1Rate
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.card_v1Capacity
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.card_v1SpongeState
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1TreeStable
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1SpongeEscapes
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1WalkDraw
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1SqueezeDraw
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1PositionDraw
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1TreeError_small
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1TreeError_tolerates
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1SpongeError_small
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1SpongeError_tolerates
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1SpongeError_density
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1WalkError_block_small
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1WalkError_block_tolerates
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1WalkError_indices_small
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1WalkError_indices_tolerates
#audit_axioms ProtogaLattice.Tests.CompileGroundwork.v1WalkError_indices_density

end ProtogaLattice.Tests.CompileGroundwork
