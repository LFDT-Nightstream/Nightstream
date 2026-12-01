import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Range2

/-! The closed facts of the range proofs of the levels 5 and 6 of the rows of `key30.aks` on the
Euclidean route (Akita revision `d50f700`, `verify_fold` of `fold/mod.rs`, `stages/stage1.rs` and
`verify_physical_l2_norm`; ePrint 2026/1983, revision of 2026-11-23, Figure 6, Section 6.3 and
Section 7.3).

- `isEnergyAt`: the check `norm.integer` of `E_resp` against the cap of the fold.
- `normFits30 r ℓ …`: the level `ℓ` has the product stages of the arities 2 and 4 with their checks
  `range.0.end` at `c0` and `range.1.end` at `c1`, the reads of the claims of their children at
  `ch0` and `ch1`, the read of `E_resp` at `en`, the reads of `z̃(r_virt)` and `s_claim` at `vi`
  and `im`, the check `norm.integer` at `En` and the check `norm.end` at `R`. The values that the
  checks read are kept up to the last state of the level, and the stages of the reads are the
  stages of the cuts of `Honest30RangeCut.lean`. `normFits30_of₅`, `normFits30_of₆` are the kernel
  computations for both rows. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

/-- The check `norm.integer` of the fold `F` at `level`: `E_resp` against the cap of `F`. -/
def isEnergyAt (level : ℕ) (F : Fold) : Op → Bool
  | .check _ (.energy e limit) => e == ⟨level, "norm.response_l2_sq", none⟩ && limit == F.limit
  | _ => false

theorem isEnergyAt_sound {level : ℕ} {F : Fold} {op : Op} (h : isEnergyAt level F op = true) :
    ∃ key, op = .check key (.energy ⟨level, "norm.response_l2_sq", none⟩ F.limit) := by
  unfold isEnergyAt at h
  split at h
  next key e limit =>
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨key, rfl⟩
  next => cases h

/-- The keys of the values of the range proof of the level `ℓ` on the Euclidean route that the
cut `normCut30` reads after its product stages. -/
def normKeys30 (ℓ : Fin 7) : List Key :=
  [⟨ℓ, "tau0", none⟩, ⟨ℓ, s!"range.{0}.children", none⟩, ⟨ℓ, s!"range.{0}.batch", none⟩,
    ⟨ℓ, s!"range.{1}.children", none⟩, ⟨ℓ, s!"range.{1}.batch", none⟩,
    ⟨ℓ, "norm.response_l2_sq", none⟩, ⟨ℓ, "norm.merge", none⟩,
    ⟨ℓ, "norm.virtual_evaluations", none⟩, ⟨ℓ, "range.image", none⟩]

/-- The closed facts of the range proof of the level `ℓ` of `layout30 r` on the Euclidean route
with the product stages of the arities 2 and 4. -/
def normFits30 (r : Key30.Row) (ℓ : Fin 7) (a0 e0 c0 a1 e1 c1 ch0 ch1 en vi im En R fin : ℕ) :
    Prop :=
  ((productStages (fold30 r ℓ).logBasis).map (·.1) = [2, 4] ∧
    ((skeleton (layout30 r 0 0))[R]?).any (isRangeCheck ℓ (fold30 r ℓ)) = true ∧
    rangeShape ((sk30 r).take R) ℓ (fold30 r ℓ) = true ∧
    heldOn (layout30 r 0 0) R (last30 r ℓ) (normKeys30 ℓ) = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars R (last30 r ℓ) = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ, s!"range.{1}", none⟩ (fold30 r ℓ).vars R (last30 r ℓ) = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ, "norm.sumcheck", none⟩ (fold30 r ℓ).vars R (last30 r ℓ) = true) ∧
    (((skeleton (layout30 r 0 0))[En]?).any (isEnergyAt ℓ (fold30 r ℓ)) = true ∧
    rangeShape ((sk30 r).take En) ℓ (fold30 r ℓ) = true ∧
    heldOn (layout30 r 0 0) En (last30 r ℓ) (normKeys30 ℓ) = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars En (last30 r ℓ) = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ, s!"range.{1}", none⟩ (fold30 r ℓ).vars En (last30 r ℓ) = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ, "norm.sumcheck", none⟩ (fold30 r ℓ).vars En (last30 r ℓ) = true) ∧
    (stage0At (sk30 r) ℓ (fold30 r ℓ) R 2 a0 e0 c0 = true ∧
    stage1At (sk30 r) ℓ (fold30 r ℓ) R 2 2 4 e0 c0 a1 e1 c1 = true ∧
    heldOn (layout30 r 0 0) c0 (last30 r ℓ)
      [⟨ℓ, "tau0", none⟩, ⟨ℓ, s!"range.{0}.children", none⟩] = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars c0 (last30 r ℓ) = true ∧
    drawnCount ⟨ℓ, "tau0", none⟩ ((sk30 r).take c0) = some (fold30 r ℓ).vars ∧
    roundsAt ((sk30 r).take c0) ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars 2 = true ∧
    heldOn (layout30 r 0 0) c1 (last30 r ℓ)
      [⟨ℓ, "tau0", none⟩, ⟨ℓ, s!"range.{0}.children", none⟩, ⟨ℓ, s!"range.{0}.batch", none⟩,
        ⟨ℓ, s!"range.{1}.children", none⟩] = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars c1 (last30 r ℓ) = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ, s!"range.{1}", none⟩ (fold30 r ℓ).vars c1 (last30 r ℓ) = true ∧
    drawnCount ⟨ℓ, "tau0", none⟩ ((sk30 r).take c1) = some (fold30 r ℓ).vars ∧
    roundsAt ((sk30 r).take c1) ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars 2 = true ∧
    roundsAt ((sk30 r).take c1) ⟨ℓ, s!"range.{1}", none⟩ (fold30 r ℓ).vars 4 = true) ∧
    ((⟨first30 ℓ + ((fold30 r ℓ).vars + 2) + 1, 0, ⟨ℓ, s!"range.{0}.children", none⟩, 1 * 2,
      .listed⟩ : Slot) ∈ sends30 r ℓ ∧
    writer30 r ⟨ℓ, s!"range.{0}.children", none⟩ = ch0 ∧
    extsAt (skeleton (layout30 r 0 0)) ch0 ⟨ℓ, s!"range.{0}.children", none⟩ = true ∧
    stageAt (skeleton (layout30 r 0 0)) ch0 = first30 ℓ + ((fold30 r ℓ).vars + 2) + 1 ∧
    (⟨first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 3) + 1, 0,
      ⟨ℓ, s!"range.{1}.children", none⟩, 1 * 2 * 4, .listed⟩ : Slot) ∈ sends30 r ℓ ∧
    writer30 r ⟨ℓ, s!"range.{1}.children", none⟩ = ch1 ∧
    extsAt (skeleton (layout30 r 0 0)) ch1 ⟨ℓ, s!"range.{1}.children", none⟩ = true ∧
    stageAt (skeleton (layout30 r 0 0)) ch1 =
      first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 3) + 1) ∧
    ((⟨first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 4) + 1, 0,
      ⟨ℓ, "norm.response_l2_sq", none⟩, 0, .integer⟩ : Slot) ∈ sends30 r ℓ ∧
    writer30 r ⟨ℓ, "norm.response_l2_sq", none⟩ = en ∧
    (⟨first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + (fold30 r ℓ).vars + 5) + 1, 0,
      ⟨ℓ, "norm.virtual_evaluations", none⟩, 1, .left⟩ : Slot) ∈ sends30 r ℓ ∧
    writer30 r ⟨ℓ, "norm.virtual_evaluations", none⟩ = vi ∧
    extsAt (skeleton (layout30 r 0 0)) vi ⟨ℓ, "norm.virtual_evaluations", none⟩ = true ∧
    stageAt (skeleton (layout30 r 0 0)) vi =
      first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + (fold30 r ℓ).vars + 5) + 1 ∧
    (⟨first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + (fold30 r ℓ).vars + 5) + 1, 0,
      ⟨ℓ, "range.image", none⟩, 1, .right⟩ : Slot) ∈ sends30 r ℓ ∧
    writer30 r ⟨ℓ, "range.image", none⟩ = im) ∧
    (ch0 < c0 ∧ c0 < ch1 ∧ ch1 < c1 ∧ c1 < en ∧ en < vi ∧ vi < im ∧ im < En ∧ En < R ∧
    first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + (fold30 r ℓ).vars + 5) < fin ∧ fin < 587)

theorem normFits30_w26_5 :
    normFits30 Key30.w26 5 1277 1329 1331 1334 1386 1388 1330 1387 1391 1447 1448 1449 1450 492 := by
  unfold normFits30
  decide +kernel

theorem normFits30_w27_5 :
    normFits30 Key30.w27 5 1277 1329 1331 1334 1386 1388 1330 1387 1391 1447 1448 1449 1450 492 := by
  unfold normFits30
  decide +kernel

theorem normFits30_w26_6 :
    normFits30 Key30.w26 6 1580 1632 1634 1637 1689 1691 1633 1690 1694 1750 1751 1752 1753 586 := by
  unfold normFits30
  decide +kernel

theorem normFits30_w27_6 :
    normFits30 Key30.w27 6 1580 1632 1634 1637 1689 1691 1633 1690 1694 1750 1751 1752 1753 586 := by
  unfold normFits30
  decide +kernel

theorem normFits30_of₅ {r : Key30.Row} (member : r ∈ Key30.rows) :
    normFits30 r 5 1277 1329 1331 1334 1386 1388 1330 1387 1391 1447 1448 1449 1450 492 := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact normFits30_w26_5
  · exact normFits30_w27_5

theorem normFits30_of₆ {r : Key30.Row} (member : r ∈ Key30.rows) :
    normFits30 r 6 1580 1632 1634 1637 1689 1691 1633 1690 1694 1750 1751 1752 1753 586 := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact normFits30_w26_6
  · exact normFits30_w27_6

end NightstreamFPrime.Spec.Compression.Akita.Replay
