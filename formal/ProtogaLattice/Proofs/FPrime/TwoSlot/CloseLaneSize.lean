import ProtogaLattice.Proofs.FPrime.TwoSlot.CloseLane
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepSize

/-!
# The size of the closing lane of variant R

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). Exact
column and row counts of `closeLaneFC` (`Implementation.FPrime.TwoSlot.CloseLane`) as closed
forms, and their values at variant R's sizes with the number `tq` of openings a kind left free.
No step folds the lane, so it is not held to a step circuit's budget.

* `closeOpenWidth`, `closeOpenHeight`: one opening.
* `closeKindWidth`, `closeKindHeight`, `closeKindFC_sized`: a kind's part.
* `closeStateWidth`, `closeStateHeight`, `closeStateFC_sized`: the state hash's opening.
* `closeLaneWidth`, `closeLaneHeight`, `closeLaneFC_sized`: **the closing lane's size.**
* `closeLane_r`: at variant R's sizes the lane is `95,472 + 5,712 tq` columns and
  `95,631 + 5,756 tq` rows, with 17 permutation calls a path.
* `closeLane_r_132`, `closeLane_r_134`, `closeLane_r_140`: 849,456 columns and 855,423 rows at
  132 openings a kind, 860,880 and 866,935 at 134, and 895,152 and 901,471 at 140: below `2^20`
  of each.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.HashTree
open FormalCircuit

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_five_lt_v1

theorem eachFC_sized {k w k' : ℕ} (f : Fin k → FormalCircuit Q Unit)
    (h : ∀ i, (f i).Sized w k') : (eachFC f).Sized (k * w) (k * k') :=
  (forFC_sized () f h).mapOut _

theorem eqsFC_sized {k : ℕ} (x y : Fin k → Lin Q) : (eqsFC x y).Sized (k * 0) (k * 1) :=
  eachFC_sized _ fun _ => eqCircuit_sized _ _

theorem pendSlotsFC_sized (tag : Fin Q × Fin Q) {pw : ℕ} :
    ∀ (places : List (Lin Q × List (Lin Q))) (d : Fin 4 → Lin Q),
      (∀ place ∈ places, place.2.length = pw) →
        (pendSlotsFC tag d places).Sized (places.length * (digestSize (1 + 4 + pw) + 4))
          (places.length * (digestSize (1 + 4 + pw) + 4))
  | [], d, _ => by
    rw [pendSlotsFC]
    exact (pureFC_sized d).congr (by simp) (by simp)
  | place :: places, d, h => by
    have sized : (pendSlotsFC tag d (place :: places)).Sized
        (digestSize (1 + 4 + pw) + (4 * 1 + places.length * (digestSize (1 + 4 + pw) + 4)))
        (digestSize (1 + 4 + pw) + (4 * 1 + places.length * (digestSize (1 + 4 + pw) + 4))) := by
      rw [pendSlotsFC]
      refine (digestFC_sized tag _ (n := 1 + 4 + pw) ?_).andThen fun _ => ?_
      · rw [List.length_cons, List.length_append, List.length_ofFn, h place List.mem_cons_self]
        omega
      · exact (pickFC_sized _ _ _).andThen fun _ =>
          pendSlotsFC_sized tag places _ fun other ho => h other (List.mem_cons_of_mem _ ho)
    exact sized.congr (by rw [List.length_cons]; ring) (by rw [List.length_cons]; ring)

/-- One opening's columns: the position's, 150 for each permutation call of the path, and the
children of each level. In the ideal mode they are the position's alone. -/
def closeOpenWidth (T : SpongeTree (ZMod Q) 4) [mode : CloseMode T] (h : ℕ) : ℕ :=
  match mode.hashed with
  | true => 66 + h * T.arity + (150 * T.pathCalls 12 h + h * (T.arity * T.digest))
  | false => 66 + h * T.arity

/-- One opening's rows. In the ideal mode they are the position's alone. -/
def closeOpenHeight (T : SpongeTree (ZMod Q) 4) [mode : CloseMode T] (h : ℕ) : ℕ :=
  match mode.hashed with
  | true => 68 + h * (T.arity + 1) + (150 * T.pathCalls 12 h + h * (T.arity * T.digest) + T.digest)
  | false => 68 + h * (T.arity + 1)

theorem closeOpenWidth_deployed (T : SpongeTree (ZMod Q) 4) (h : ℕ) :
    closeOpenWidth T (mode := .deployed) h =
      66 + h * T.arity + (150 * T.pathCalls 12 h + h * (T.arity * T.digest)) :=
  rfl

theorem closeOpenHeight_deployed (T : SpongeTree (ZMod Q) 4) (h : ℕ) :
    closeOpenHeight T (mode := .deployed) h =
      68 + h * (T.arity + 1) + (150 * T.pathCalls 12 h + h * (T.arity * T.digest) + T.digest) :=
  rfl

theorem closeOpenWidth_ideal (T : SpongeTree (ZMod Q) 4) (h : ℕ) :
    closeOpenWidth T (mode := .ideal) h = 66 + h * T.arity :=
  rfl

theorem closeOpenHeight_ideal (T : SpongeTree (ZMod Q) 4) (h : ℕ) :
    closeOpenHeight T (mode := .ideal) h = 68 + h * (T.arity + 1) :=
  rfl

/-- A kind's columns: `cap` places of a digest and a selection, the accumulator's digest, and
`tq` openings. -/
def closeKindWidth (T : SpongeTree (ZMod Q) 4) [mode : CloseMode T] (cap pw m' κ' ν h tq : ℕ) : ℕ :=
  cap * (digestSize (1 + 4 + pw) + 4) + digestSize (T.digest + (ν + 1 + m' + κ' + 1) * 4) +
    tq * closeOpenWidth T h

/-- A kind's rows: its columns', a row for each place's bit, 4 for each of its two checks of a
digest, and each opening's. -/
def closeKindHeight (T : SpongeTree (ZMod Q) 4) [mode : CloseMode T] (cap pw m' κ' ν h tq : ℕ) : ℕ :=
  cap + cap * (digestSize (1 + 4 + pw) + 4) + 4 +
    (digestSize (T.digest + (ν + 1 + m' + κ' + 1) * 4) + 4) + tq * closeOpenHeight T h

section Kind

variable (C : RConsts) (T : SpongeTree (ZMod Q) 4) (hT : 0 < T.arity) (hT2 : 2 * T.arity ≤ Q)
  {cap pw m' κ' ν h tq : ℕ}

theorem closePendFC_sized (side : Fin 13 → Lin Q) (live : Fin cap → Lin Q)
    (pubs : Fin cap → Fin pw → Lin Q) :
    (closePendFC C side live pubs).Sized (cap * (digestSize (1 + 4 + pw) + 4))
      (cap + cap * (digestSize (1 + 4 + pw) + 4) + 4) := by
  have sized : (closePendFC C side live pubs).Sized
      (cap * 0 + ((List.ofFn fun j => (live j, List.ofFn (pubs j))).length *
        (digestSize (1 + 4 + pw) + 4) + 4 * 0))
      (cap * 1 + ((List.ofFn fun j => (live j, List.ofFn (pubs j))).length *
        (digestSize (1 + 4 + pw) + 4) + 4 * 1)) := by
    unfold closePendFC
    refine (eachFC_sized _ fun j => bitCircuit_sized (live j)).andThen fun _ => ?_
    refine (pendSlotsFC_sized C.pend _ _ (pw := pw) fun place hp => ?_).andThen fun _ =>
      eqsFC_sized _ _
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
    exact List.length_ofFn
  exact sized.congr (by rw [List.length_ofFn]; ring) (by rw [List.length_ofFn]; ring)

theorem closeAccFC_sized {d : ℕ} (side : Fin 13 → Lin Q) (inst : AccInstForms d m' κ' ν) :
    (closeAccFC C side inst).Sized (digestSize (d + (ν + 1 + m' + κ' + 1) * 4))
      (digestSize (d + (ν + 1 + m' + κ' + 1) * 4) + 4) := by
  have sized : (closeAccFC C side inst).Sized
      (digestSize (d + (ν + 1 + m' + κ' + 1) * 4) + 4 * 0)
      (digestSize (d + (ν + 1 + m' + κ' + 1) * 4) + 4 * 1) := by
    unfold closeAccFC
    exact (digestFC_sized _ _ (accInst_length _)).andThen fun _ =>
      eachFC_sized _ fun _ => condEqCircuit_sized _ _ _
  exact sized.congr (by ring) (by ring)

theorem closeOpensFC_sized [mode : CloseMode T] (ν : ℕ) (root : Fin T.digest → Lin Q) (draws : Fin tq → Lin Q)
    (leaves : Fin tq → Fin T.width → Lin Q)
    (kids : Fin tq → Fin h → Fin T.arity → Fin T.digest → Lin Q) :
    (closeOpensFC T hT hT2 ν root draws leaves kids).Sized (tq * closeOpenWidth T h)
      (tq * closeOpenHeight T h) := by
  obtain ⟨_ | _⟩ := mode
  · exact eachFC_sized _ fun _ => (positionFC_sized _ ν T.arity h hT hT2).mapOut _
  · exact eachFC_sized _ fun _ =>
      (openFC_sized T hT hT2 _ ν h root _ _ List.length_ofFn).mapOut _

/-- **A kind's part of the closing lane takes `closeKindWidth` columns and `closeKindHeight`
rows.** -/
theorem closeKindFC_sized [CloseMode T] (side : Fin 13 → Lin Q) (I : CloseKindIn T cap pw m' κ' ν h tq) :
    (closeKindFC C T hT hT2 side I).Sized (closeKindWidth T cap pw m' κ' ν h tq)
      (closeKindHeight T cap pw m' κ' ν h tq) := by
  have sized : (closeKindFC C T hT hT2 side I).Sized
      (cap * (digestSize (1 + 4 + pw) + 4) +
        (digestSize (T.digest + (ν + 1 + m' + κ' + 1) * 4) + tq * closeOpenWidth T h))
      (cap + cap * (digestSize (1 + 4 + pw) + 4) + 4 +
        (digestSize (T.digest + (ν + 1 + m' + κ' + 1) * 4) + 4 + tq * closeOpenHeight T h)) := by
    unfold closeKindFC
    refine (closePendFC_sized C side I.live I.pubs).andThen fun _ => ?_
    exact (closeAccFC_sized C side I.inst).andThen fun _ =>
      closeOpensFC_sized T hT hT2 ν I.inst.root I.draws I.leaves I.kids
  exact sized.congr (by unfold closeKindWidth; ring) (by unfold closeKindHeight; ring)

end Kind

/-- The columns of the state hash's opening: both running accumulators' digests and the state
hash. -/
def closeStateWidth (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w : ℕ) : ℕ :=
  2 * laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + rSlotsHashSize zw w

/-- The rows of the state hash's opening: its columns', 5 for each side state, one for the bit
and one for each element of the hash. -/
def closeStateHeight (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w : ℕ) : ℕ :=
  closeStateWidth N κ ℓ₀ ℓ₁ s ℓ₂ t zw w + 11 + w

/-- **The closing lane's columns**: the state hash's opening and both kinds' parts. -/
def closeLaneWidth (T : SpongeTree (ZMod Q) 4) [mode : CloseMode T] (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w cap pw m' κ' ν h tq : ℕ) :
    ℕ :=
  closeStateWidth N κ ℓ₀ ℓ₁ s ℓ₂ t zw w + 2 * closeKindWidth T cap pw m' κ' ν h tq

/-- **The closing lane's rows.** -/
def closeLaneHeight (T : SpongeTree (ZMod Q) 4) [mode : CloseMode T] (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w cap pw m' κ' ν h tq : ℕ) :
    ℕ :=
  closeStateHeight N κ ℓ₀ ℓ₁ s ℓ₂ t zw w + 2 * closeKindHeight T cap pw m' κ' ν h tq

section Lane

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]
  (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (C : RConsts)
  (T : SpongeTree (ZMod Q) 4) (hT : 0 < T.arity) (hT2 : 2 * T.arity ≤ Q)
  {cap pw m' κ' ν h tq : ℕ} (I : CloseIn X T cap pw m' κ' ν h tq)

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem closeHashFC_sized :
    (closeHashFC X C T I).Sized (closeStateWidth N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w)
      (closeStateWidth N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w) := by
  have sized : (closeHashFC X C T I).Sized
      (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        rSlotsHashSize X.zw X.w))
      (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        rSlotsHashSize X.zw X.w)) := by
    unfold closeHashFC
    refine (laneAccDigestFC_sized' X.params _).andThen fun _ => ?_
    refine (laneAccDigestFC_sized' X.params _).andThen fun _ => ?_
    exact rStateHashFC_sized X _ _ _ _ _ _ _ _ _ _ _ _ (length_sideElems _ _)
  exact sized.congr (by unfold closeStateWidth; ring) (by unfold closeStateWidth; ring)

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem closeStateFC_sized :
    (closeStateFC X C T I).Sized (closeStateWidth N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w)
      (closeStateHeight N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w) := by
  have sized : (closeStateFC X C T I).Sized
      (0 + 4 * 0 + (0 + 4 * 0 + (0 + (closeStateWidth N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w + X.w * 0))))
      (1 + 4 * 1 + (1 + 4 * 1 + (1 + (closeStateWidth N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w + X.w * 1)))) := by
    unfold closeStateFC
    refine (wfFC_sized _).andThen fun _ => ?_
    refine (wfFC_sized _).andThen fun _ => ?_
    refine (bitCircuit_sized _).andThen fun _ => ?_
    exact (closeHashFC_sized X C T I).andThen fun _ => eqsFC_sized _ _
  exact sized.congr (by ring) (by unfold closeStateHeight; ring)

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- **The closing lane takes `closeLaneWidth` columns and `closeLaneHeight` rows**, from any
start. -/
theorem closeLaneFC_sized [CloseMode T] :
    (closeLaneFC X C T hT hT2 I).Sized
      (closeLaneWidth T N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w cap pw m' κ' ν h tq)
      (closeLaneHeight T N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w cap pw m' κ' ν h tq) := by
  have sized : (closeLaneFC X C T hT hT2 I).Sized
      (closeStateWidth N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w + (closeKindWidth T cap pw m' κ' ν h tq +
        closeKindWidth T cap pw m' κ' ν h tq))
      (closeStateHeight N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w + (closeKindHeight T cap pw m' κ' ν h tq +
        closeKindHeight T cap pw m' κ' ν h tq)) := by
    unfold closeLaneFC
    refine (closeStateFC_sized X C T I).andThen fun _ => ?_
    exact (closeKindFC_sized C T hT hT2 _ _).andThen fun _ => closeKindFC_sized C T hT hT2 _ _
  exact sized.congr (by unfold closeLaneWidth; ring) (by unfold closeLaneHeight; ring)

end Lane

/-! ## Variant R's sizes -/

section R

variable (T : SpongeTree (ZMod Q) 4)

/-- A hash's permutation calls at rate 12. -/
theorem hashCalls_rate_twelve (n d : ℕ) :
    Duplex.hashCalls 12 n d = (n - 1) / 12 + (d + 11) / 12 :=
  hashCalls_eq (by norm_num) n d

/-- **A path of an accumulator's tree at variant R's sizes is 17 permutation calls**: one for a
leaf of 4 elements and one for each of 16 nodes of 3 children of 4 elements. -/
theorem pathCalls_r (ha : T.arity = 3) (hw : T.width = 4) (hd : T.digest = 4) :
    T.pathCalls 12 16 = 17 := by
  rw [SpongeTree.pathCalls, ha, hw, hd, hashCalls_rate_twelve, hashCalls_rate_twelve]

/-- **The closing lane at variant R's sizes**, with `tq` openings a kind: the lane dimensions
`N = 64`, `κ = 17`, `ℓ₀ + ℓ₁ = 26`, a state of 4 elements and a hash of 4, 64 places of 8
elements a kind, an accumulator with `ν = 25` over 26 variables and 8 public elements, and
trees of arity 3 and height 16 with leaves and digests of 4 elements. It is
`95,472 + 5,712 tq` columns and `95,631 + 5,756 tq` rows. -/
theorem closeLane_r (ha : T.arity = 3) (hw : T.width = 4) (hd : T.digest = 4) (tq : ℕ) :
    closeLaneWidth T 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 tq = 95472 + 5712 * tq ∧
      closeLaneHeight T 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 tq = 95631 + 5756 * tq := by
  simp only [closeLaneWidth, closeLaneHeight, closeStateWidth, closeStateHeight, closeKindWidth,
    closeKindHeight, closeOpenWidth_deployed, closeOpenHeight_deployed, pathCalls_r T ha hw hd, ha,
    hd,
    laneDigestSize, laneAccLen, rSlotsHashSize, digestSize, hashCalls_rate_twelve]
  constructor <;> ring

/-- **The ideal closing lane at variant R's sizes**, with `tq` positions a kind and no hash of
a tree: `95,472 + 228 tq` columns and `95,631 + 264 tq` rows. -/
theorem closeLane_ideal_r (ha : T.arity = 3) (hd : T.digest = 4) (tq : ℕ) :
    closeLaneWidth T (mode := .ideal) 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 tq =
        95472 + 228 * tq ∧
      closeLaneHeight T (mode := .ideal) 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 tq =
        95631 + 264 * tq := by
  simp only [closeLaneWidth, closeLaneHeight, closeStateWidth, closeStateHeight, closeKindWidth,
    closeKindHeight, closeOpenWidth_ideal, closeOpenHeight_ideal, ha, hd,
    laneDigestSize, laneAccLen, rSlotsHashSize, digestSize, hashCalls_rate_twelve]
  constructor <;> ring

/-- **The ideal closing lane with 134 positions a kind**: 126,024 columns and 131,007 rows,
below `2^17` of each. -/
theorem closeLane_ideal_r_134 (ha : T.arity = 3) (hd : T.digest = 4) :
    closeLaneWidth T (mode := .ideal) 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 134 = 126024 ∧
      closeLaneHeight T (mode := .ideal) 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 134 = 131007 ∧
      131007 < 2 ^ 17 := by
  obtain ⟨hw', hh'⟩ := closeLane_ideal_r T ha hd 134
  rw [hw', hh']
  norm_num

/-- **The closing lane with 132 openings a kind**: 849,456 columns and 855,423 rows, below
`2^20` of each. -/
theorem closeLane_r_132 (ha : T.arity = 3) (hw : T.width = 4) (hd : T.digest = 4) :
    closeLaneWidth T 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 132 = 849456 ∧
      closeLaneHeight T 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 132 = 855423 ∧
      855423 < 2 ^ 20 := by
  obtain ⟨hw', hh'⟩ := closeLane_r T ha hw hd 132
  rw [hw', hh']
  norm_num

/-- **The closing lane with 134 openings a kind**, the direct close's count
(`directClosePositions`): 860,880 columns and 866,935 rows, below `2^20` of each. -/
theorem closeLane_r_134 (ha : T.arity = 3) (hw : T.width = 4) (hd : T.digest = 4) :
    closeLaneWidth T 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 134 = 860880 ∧
      closeLaneHeight T 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 134 = 866935 ∧
      866935 < 2 ^ 20 := by
  obtain ⟨hw', hh'⟩ := closeLane_r T ha hw hd 134
  rw [hw', hh']
  norm_num

/-- **The closing lane with 140 openings a kind**: 895,152 columns and 901,471 rows, below
`2^20` of each. -/
theorem closeLane_r_140 (ha : T.arity = 3) (hw : T.width = 4) (hd : T.digest = 4) :
    closeLaneWidth T 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 140 = 895152 ∧
      closeLaneHeight T 64 17 6 20 4 3 1 4 4 64 8 26 8 25 16 140 = 901471 ∧
      901471 < 2 ^ 20 := by
  obtain ⟨hw', hh'⟩ := closeLane_r T ha hw hd 140
  rw [hw', hh']
  norm_num

end R

end ProtogaLattice.Exec.Circuit.TwoSlotStep
