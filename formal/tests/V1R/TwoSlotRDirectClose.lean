import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCalls
import tests.V1R.DirectCloseNumbers
import tests.V1R.CertTagsR

/-!
# The ideal direct close of variant R at its sizes: the error in closed form

Decision record: `paper/decisions/DR-044-direct-close.md`. `directClose_knowledgeSound_trace`
and `directClose_history_trace` at `rScheme`, for any updates `Ms` of the side state whose step
circuits are sound with no check of a certificate, with the spot-check deciders of
`directCloseDeciders` at `directClosePositions = 134` positions a kind.

Two permutations appear, as in `tests.V1R.TwoSlotRIdeal`. The step circuits, the state hash and
the pending, accumulator and export digests use DR-008's fixed Poseidon2 sponge. The
certificates' transcript and trees and the spot-check deciders call the permutation `σ` that
the bound counts, which the adversary queries forward and backward.

* `directCloseRoot_two`, `directCloseRoot_ne_rootOf`, `directCloseRoot_ne_certRoot`,
  `directCloseRoot_injective`: **a spot-check decider's capacity is `Duplex.rootOf` of no tag,
  none of a certificate's five capacities, and the two kinds' differ**, for `7 < q`.
* `rSpot`, `rDirectRoots`, `card_rDirectRoots_le`: the deciders at v1, and the six capacities
  that the bound reads.
* `rCompiled_spotCalls`, `rScheme_spotCalls`, `rScheme_directCalls`: a decider makes 701,361
  calls, and the ideal direct close `rDirectCalls`.
* `rCompiled_spotBound_le`, `rCompiled_spotError_le`, `rScheme_spotError_le`,
  `rScheme_directError_le`: **`directError` at variant R's sizes is at most `rDirectError`**,
  up to `2^66` queries in all.
* `rDirect_sound`, `rDirect_history`: **knowledge soundness of the ideal direct close at
  variant R's sizes, at most a `2^-54` share of the permutations**, from the soundness of the
  ideal step circuits for their layouts.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectClose

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.TwoSlotCertificateV1
  ProtogaLattice.Tests.TwoSlotStepCount ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal ProtogaLattice.Tests.DirectCloseNumbers
  ProtogaLattice.Tests.CertTagsR ProtogaLattice.RoK.HashTree ProtogaLattice.RoK.Duplex
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The capacities of the spot-check deciders -/

section Generic

variable {q : ℕ} [NeZero q]

theorem directCloseRoot_two (params : List ℕ) (kind : CircuitKind) :
    directCloseRoot q params kind ⟨2, by norm_num⟩ = (directCloseIndex kind : ZMod q) :=
  rfl

theorem directCloseIndex_bounds (kind : CircuitKind) :
    5 < directCloseIndex kind ∧ directCloseIndex kind ≤ 7 := by
  cases kind <;> exact ⟨by decide, by decide⟩

/-- **A spot-check decider's capacity is `Duplex.rootOf` of no tag**, for `7 < q`: its third
element is `6` or `7`, which is not `0`. -/
theorem directCloseRoot_ne_rootOf (hq : 7 < q) (params : List ℕ) (kind : CircuitKind)
    (tag : Fin q × Fin q) :
    directCloseRoot q params kind ≠ fun j => toZ (Duplex.rootOf tag j) := fun h => by
  have h2 := congrFun h ⟨2, by norm_num⟩
  rw [directCloseRoot_two, rootOf_two, ZMod.natCast_eq_zero_iff] at h2
  have := Nat.le_of_dvd (by have := (directCloseIndex_bounds kind).1; omega) h2
  have := (directCloseIndex_bounds kind).2
  omega

/-- **A spot-check decider's capacity is none of a certificate's five**, for `7 < q`: the third
elements are `6` or `7`, and `1` to `5`. -/
theorem directCloseRoot_ne_certRoot (hq : 7 < q) (params params' : List ℕ)
    (kind : CircuitKind) (role : CertRole) :
    directCloseRoot q params kind ≠ certRoot q params' role := fun h => by
  have h2 := congrFun h ⟨2, by norm_num⟩
  rw [directCloseRoot_two, certRoot_two, ZMod.natCast_eq_natCast_iff, Nat.ModEq,
    Nat.mod_eq_of_lt (lt_of_le_of_lt (directCloseIndex_bounds kind).2 hq),
    Nat.mod_eq_of_lt (lt_of_le_of_lt ((index_pos_le role).2.trans (by norm_num)) hq)] at h2
  have := (directCloseIndex_bounds kind).1
  have := (index_pos_le role).2
  omega

/-- **The two kinds' spot-check deciders start from different capacities**, for `7 < q`. -/
theorem directCloseRoot_injective (hq : 7 < q) (params : List ℕ) :
    Function.Injective (directCloseRoot q params) := fun a b h => by
  have h2 := congrFun h ⟨2, by norm_num⟩
  rw [directCloseRoot_two, directCloseRoot_two, ZMod.natCast_eq_natCast_iff, Nat.ModEq,
    Nat.mod_eq_of_lt (lt_of_le_of_lt (directCloseIndex_bounds a).2 hq),
    Nat.mod_eq_of_lt (lt_of_le_of_lt (directCloseIndex_bounds b).2 hq)] at h2
  cases a <;> cases b <;> first | rfl | exact absurd h2 (by decide)

end Generic

theorem seven_lt_modulus : 7 < Q := by
  rw [Params.v1Modulus_eq]
  norm_num

/-- **The spot-check deciders of the direct close at v1** over the parameter words: the
capacities `directCloseRoot` and 134 positions a kind. -/
def rSpot (params : List ℕ) : CircuitKind → SpotDecider (ZMod Q) 4 :=
  directCloseDeciders Q params directClosePositions

/-- The capacities that the bound of the direct close reads: the two deciders', and the four of
the trees. -/
def rDirectRoots (params : List ℕ) (T : V1Tags) : Finset (Fin 4 → ZMod Q) :=
  insert (directCloseRoot Q params .light) (insert (directCloseRoot Q params .refresh) (rRoots T))

theorem card_rDirectRoots_le (params : List ℕ) (T : V1Tags) : #(rDirectRoots params T) ≤ 8 := by
  have h4 : #(rRoots T) ≤ 4 :=
    card_le_four (a := T.freshLeaf) (b := T.freshNode) (c := T.accLeaf) (d := T.accNode)
  have h1 := card_insert_le (directCloseRoot Q params .refresh) (rRoots T)
  have h2 := card_insert_le (directCloseRoot Q params .light)
    (insert (directCloseRoot Q params .refresh) (rRoots T))
  unfold rDirectRoots
  omega

/-! ## A spot-check decider on the compiled step -/

section Compiled

variable {κ : ℕ} (S : EquationSystem (ZMod Q) 26 κ (2 ^ 21)) (T : V1Tags) (tags : List ℕ)
  (kind : CircuitKind)

/-- **A spot-check decider of 134 positions makes 701,361 calls at variant R's sizes** and 8
public elements: the sponge absorbs 8,388,856 elements and squeezes 134, and each of the 134
paths of 16 steps takes 17 calls. -/
theorem rCompiled_spotCalls (S : EquationSystem (ZMod Q) 26 (4 + 4) (2 ^ 21)) :
    (rCompiled S T).spotCalls (rSpot tags kind) 12 = rSpotCalls 134 := by
  have hpath : ∀ n d : ℕ, hashCalls 12 n d = (n - 1) / 12 + (d + 12 - 1) / 12 :=
    fun n d => hashCalls_eq (by norm_num) n d
  rw [CompiledStep.spotCalls, SpongeTree.pathCalls]
  simp only [hpath]
  change (4 + (25 + 1 + 26 + (4 + 4) + 1) * 4 + 2 ^ 21 * 4 - 1) / 12 + (134 + 12 - 1) / 12 +
    134 * ((4 - 1) / 12 + (4 + 12 - 1) / 12 + 16 * ((3 * 4 - 1) / 12 + (4 + 12 - 1) / 12)) =
      rSpotCalls 134
  norm_num [rSpotCalls]

/-- **The bad lists of a spot-check decider at variant R's sizes have density at most
`rSpotDensity 134`** among the lists of 134 elements. -/
theorem rCompiled_spotBound_le :
    ((((rCompiled S T).spotBound (rSpot tags kind) : ℕ) : ℚ)) ≤
      rSpotDensity 134 * (Q : ℚ) ^ 134 := by
  have hx : ((((rCompiled S T).spotBound (rSpot tags kind) : ℕ) : ℝ)) ≤
      ((rSpotDensity 134 * (Q : ℚ) ^ 134 : ℚ) : ℝ) := by
    have hfloor : ((((rCompiled S T).spotBound (rSpot tags kind) : ℕ) : ℝ)) ≤
        (((2 ^ 25 - 15728640 - 1 : ℕ) : ℝ) / (2 ^ 25 : ℕ)) ^ 134 *
          (1 + (2 ^ 25 : ℝ) / Fintype.card (ZMod Q)) ^ 134 *
            (Fintype.card (ZMod Q) : ℝ) ^ 134 :=
      Nat.floor_le (by positivity)
    refine hfloor.trans (le_of_eq ?_)
    rw [card_v1Field, rSpotDensity]
    push_cast
    ring
  exact_mod_cast hx

/-- **The error of a spot-check decider at variant R's sizes is at most `N · rSpotRate 134`**,
up to `2^66` queries and under at most 8 capacities. -/
theorem rCompiled_spotError_le {n N : ℕ} (hn : n ≤ 8) (hN : N ≤ 2 ^ 66) :
    (rCompiled S T).spotError (rSpot tags kind) 12 n N ≤ N * rSpotRate 134 := by
  have hc : Fintype.card (ZMod Q) = Q := card_v1Field
  have hB : 2 ^ 66 ≤ Fintype.card (ZMod Q) ^ 12 := by
    rw [hc, Params.v1Modulus_eq]
    norm_num
  have hC : 2 ≤ Fintype.card (ZMod Q) ^ 4 := by
    rw [hc, Params.v1Modulus_eq]
    norm_num
  have hδ : ((((rCompiled S T).spotBound (rSpot tags kind) : ℕ) : ℚ)) ≤
      rSpotDensity 134 * (Fintype.card (ZMod Q) : ℚ) ^ 134 := by
    rw [hc]
    exact rCompiled_spotBound_le S T tags kind
  have hroom : squeezeBlocks 12 134 * (2 ^ 66 + squeezeBlocks 12 134) <
      Fintype.card (ZMod Q) ^ 12 * Fintype.card (ZMod Q) ^ 4 := by
    rw [hc, Params.v1Modulus_eq]
    norm_num [squeezeBlocks]
  have h := spotError_le_mul (Z := rCompiled S T) (D := rSpot tags kind) (r := 12) n hN hB hC
    (by norm_num) (show 4 ≤ 12 by norm_num) hδ hroom
  refine h.trans (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
  have hcast : ((2 ^ 66 + n : ℕ) : ℚ) ≤ ((2 ^ 66 + 8 : ℕ) : ℚ) := by
    exact_mod_cast Nat.add_le_add_left hn _
  show ((2 ^ 66 + n : ℕ) : ℚ) / (Fintype.card (ZMod Q) ^ 4 - 1 : ℕ) +
      (((3 + 2) * 2 ^ 66 + 2 * (3 + 1) : ℕ) : ℚ) / (Fintype.card (ZMod Q) ^ 4 : ℕ) +
      squeezeRate (Fintype.card (ZMod Q)) 12 4 134 (rSpotDensity 134) (2 ^ 66) ≤ rSpotRate 134
  rw [hc, rSpotRate]
  exact add_le_add (add_le_add
    (div_le_div_of_nonneg_right hcast (Nat.cast_nonneg _)) le_rfl) le_rfl

end Compiled

/-! ## The ideal direct close at `rScheme` -/

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐒" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

theorem rScheme_spotCalls (kind : CircuitKind) :
    ((𝐑).steps kind).spotCalls (rSpot tags kind) 12 = rSpotCalls 134 :=
  rCompiled_spotCalls (rKindTags T kind) tags kind
    (rSystems children hK params seed circuits B T Ms lays words kind)

/-- The ideal direct close's calls at variant R's sizes are `rDirectCalls` at 134 positions. -/
theorem rScheme_directCalls (bound : CircuitKind → ℕ) :
    directCalls (𝐑).steps (rSpot tags) 12 bound =
      rDirectCalls 134 (bound .light) (bound .refresh) := by
  rw [directCalls, directKindCalls, directKindCalls, rScheme_verifyCalls, rScheme_verifyCalls,
    rScheme_spotCalls, rScheme_spotCalls]
  rfl

theorem rScheme_spotError_le (kind : CircuitKind) {n N : ℕ} (hn : n ≤ 8) (hN : N ≤ 2 ^ 66) :
    ((𝐑).steps kind).spotError (rSpot tags kind) 12 n N ≤ N * rSpotRate 134 :=
  rCompiled_spotError_le (rSystems children hK params seed circuits B T Ms lays words kind)
    (rKindTags T kind) tags kind hn hN

/-- **`directError` at variant R's sizes is at most its closed form**, up to `2^66` queries in
all. -/
theorem rScheme_directError_le (bound : CircuitKind → ℕ) {N : ℕ} (hN : N ≤ 2 ^ 66) :
    directError (𝐑).steps (rSpot tags) 12 (rDirectRoots tags T) rStepError bound N ≤
      ((rDirectError 134 (bound .light) (bound .refresh) N : ℚ) : ℝ) := by
  have hesc := (Rat.cast_le (K := ℝ)).mpr (v1TreeEscapeShare_le (card_rDirectRoots_le tags T)
    (hN.trans (by norm_num)))
  have hspot := fun kind => (Rat.cast_le (K := ℝ)).mpr
    (rScheme_spotError_le children hK params seed circuits B T Ms lays words tags kind
      (card_rDirectRoots_le tags T) hN)
  have hl := hspot .light
  have hr := hspot .refresh
  have hfresh : ∀ kind, ((𝐑).steps kind).fresh.digest = 4 := fun _ => rfl
  have hacc : ∀ kind, ((𝐑).steps kind).acc.digest = 4 := fun _ => rfl
  rw [directError_eq, rScheme_verifyCalls, rScheme_verifyCalls, hfresh, hfresh, hacc, hacc,
    rDirectError]
  simp only [rStepError]
  push_cast at hesc hl hr ⊢
  linarith

open Classical in
/-- **Knowledge soundness of the ideal direct close at variant R's sizes.** Let each kind's
step circuit be sound for its layout with no check of a certificate, and the layouts read
depths below `q`. For an adversary of at most `n ≤ 2^64` forward and backward queries to the
permutation and at most `2^49` exported certificates a kind, the permutations on which the
ideal direct close accepts the adversary's claim and the extractor returns neither the
witnesses of a valid run from `z_0` to `z_n` nor a collision of a fixed Poseidon2 sponge are at
most `rDirectError` at 134 positions and the adversary's and the verifier's queries, which is
below a `2^-54` share. The deciders' capacities are `directCloseRoot` over any words `tags`. -/
theorem rDirect_sound (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind))
    (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      ((𝐑).DirectCloseIdealClaim (rSpot tags)))
    {n : ℕ} (hA : A.QueryBound n)
    (hn : n ≤ 2 ^ 64) (bound : CircuitKind → ℕ) (hb : ∀ kind, bound kind ≤ 2 ^ 49) :
    (#{σ : Perm (Block (ZMod Q) 12 4) |
        (𝐑).DirectCloseIdealAccepts (rSpot tags) σ bound (A.run (answer σ)) ∧
        ¬ (𝐑).IdealValid (A.run (answer σ)).1.statement
          ((𝐑).directExtractionOf (rSpot tags) L rStepCode (rStepCorrector RField)
            ((logGame A (directCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
            (A.run (answer σ)))} : ℝ) ≤
      ((rDirectError 134 (bound .light) (bound .refresh)
        (n + rDirectCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) *
        (Fintype.card (Block (ZMod Q) 12 4)).factorial ∧
      rDirectError 134 (bound .light) (bound .refresh)
        (n + rDirectCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54 := by
  have hcalls : rDirectCalls 134 (bound .light) (bound .refresh) ≤
      rDirectCalls 134 (2 ^ 49) (2 ^ 49) := rDirectCalls_mono (hb .light) (hb .refresh)
  have hN : n + rDirectCalls 134 (bound .light) (bound .refresh) ≤ 2 ^ 66 :=
    (Nat.add_le_add hn hcalls).trans rSpotCalls_values.2.2.2
  have h := (𝐑).directClose_knowledgeSound_trace (Ds := rSpot tags) (lay := L)
    (roots := rDirectRoots tags T) sound ranged
    (rSteps_compiles children hK params seed circuits B T Ms lays words) cap_lt
    (by norm_num [Params.v1Modulus])
    (rScheme_stepSound children hK params seed circuits B T Ms lays words)
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun kind => by cases kind <;> simp [rDirectRoots, rSpot, directCloseDeciders])
    (fun _ => by show 4 ≤ 12; norm_num) (fun _ => by show 0 < 4; norm_num)
    (fun _ => by show 4 ≤ 12; norm_num) (fun _ => by show 3 * 4 ≤ 12; norm_num) (by norm_num)
    (fun _ => by show 0 < 4; norm_num) (fun _ => by show 0 < 164; norm_num)
    (fun _ => by show 0 < 134; norm_num) (fun _ => ZMod.val_injective Q)
    (fun _ x => by rw [card_v1Field]; exact ZMod.val_lt x) hA bound
  rw [rScheme_directCalls] at h
  exact ⟨h.trans (mul_le_mul_of_nonneg_right
      (rScheme_directError_le children hK params seed circuits B T Ms lays words tags bound hN)
      (Nat.cast_nonneg _)),
    lt_of_le_of_lt (rDirectError_mono (hb .light) (hb .refresh) (Nat.add_le_add hn hcalls))
      rDirectError_values.2.1⟩

open Classical in
/-- **Under a bound on the collisions that the extractor returns, an accepted claim of the
ideal direct close has a valid history**, at variant R's sizes. Take the hypotheses of
`rDirect_sound`, and let `ε` bound the share of the permutations on which the ideal direct
close accepts the adversary's claim and the extractor returns a collision of a fixed Poseidon2
sponge. Then the share on which the verifier accepts and the extractor does not return the
witnesses of a valid run from `z_0` to `z_n` is at most `rDirectError` plus `ε`, below
`2^-54 + ε`. The bound `ε` is a hypothesis on the adversary and the fixed sponges, and is not
proved here. -/
theorem rDirect_history (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind))
    (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      ((𝐑).DirectCloseIdealClaim (rSpot tags)))
    {n : ℕ} (hA : A.QueryBound n)
    (hn : n ≤ 2 ^ 64) (bound : CircuitKind → ℕ) (hb : ∀ kind, bound kind ≤ 2 ^ 49) {ε : ℝ}
    (hcol : (#{σ : Perm (Block (ZMod Q) 12 4) |
        (𝐑).DirectCloseIdealAccepts (rSpot tags) σ bound (A.run (answer σ)) ∧
        (𝐑).IsCollision ((𝐑).directExtractionOf (rSpot tags) L rStepCode
          (rStepCorrector RField)
          ((logGame A (directCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
          (A.run (answer σ)))} : ℝ) ≤ ε * (Fintype.card (Block (ZMod Q) 12 4)).factorial) :
    (#{σ : Perm (Block (ZMod Q) 12 4) |
        (𝐑).DirectCloseIdealAccepts (rSpot tags) σ bound (A.run (answer σ)) ∧
        ¬ (𝐑).IsHistory (A.run (answer σ)).1.statement
          ((𝐑).directExtractionOf (rSpot tags) L rStepCode (rStepCorrector RField)
            ((logGame A (directCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
            (A.run (answer σ)))} : ℝ) ≤
      (((rDirectError 134 (bound .light) (bound .refresh)
        (n + rDirectCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) + ε) *
        (Fintype.card (Block (ZMod Q) 12 4)).factorial := by
  have hcalls : rDirectCalls 134 (bound .light) (bound .refresh) ≤
      rDirectCalls 134 (2 ^ 49) (2 ^ 49) := rDirectCalls_mono (hb .light) (hb .refresh)
  have hN : n + rDirectCalls 134 (bound .light) (bound .refresh) ≤ 2 ^ 66 :=
    (Nat.add_le_add hn hcalls).trans rSpotCalls_values.2.2.2
  have h := (𝐑).directClose_history_trace (Ds := rSpot tags) (lay := L)
    (roots := rDirectRoots tags T) sound ranged
    (rSteps_compiles children hK params seed circuits B T Ms lays words) cap_lt
    (by norm_num [Params.v1Modulus])
    (rScheme_stepSound children hK params seed circuits B T Ms lays words)
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun kind => by cases kind <;> simp [rDirectRoots, rSpot, directCloseDeciders])
    (fun _ => by show 4 ≤ 12; norm_num) (fun _ => by show 0 < 4; norm_num)
    (fun _ => by show 4 ≤ 12; norm_num) (fun _ => by show 3 * 4 ≤ 12; norm_num) (by norm_num)
    (fun _ => by show 0 < 4; norm_num) (fun _ => by show 0 < 164; norm_num)
    (fun _ => by show 0 < 134; norm_num) (fun _ => ZMod.val_injective Q)
    (fun _ x => by rw [card_v1Field]; exact ZMod.val_lt x) hA bound hcol
  rw [rScheme_directCalls] at h
  have he := rScheme_directError_le children hK params seed circuits B T Ms lays words tags
    bound hN
  exact h.trans (mul_le_mul_of_nonneg_right (by linarith) (Nat.cast_nonneg _))

end Scheme

end ProtogaLattice.Tests.TwoSlotRDirectClose

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.directCloseRoot_two
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.directCloseIndex_bounds
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.directCloseRoot_ne_rootOf
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.directCloseRoot_ne_certRoot
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.directCloseRoot_injective
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.seven_lt_modulus
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.card_rDirectRoots_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.rCompiled_spotCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.rCompiled_spotBound_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.rCompiled_spotError_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.rScheme_spotCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.rScheme_directCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.rScheme_spotError_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.rScheme_directError_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.rDirect_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectClose.rDirect_history
