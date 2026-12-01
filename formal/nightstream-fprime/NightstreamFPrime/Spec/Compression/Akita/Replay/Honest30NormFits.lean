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
  computations for both rows.
- `normPass30` and `normFits30_of_pass`: these facts on the index of the skeleton
  (`Replay/OpTable.lean`). -/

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

section Table

/-- `stage1At` on the table `t` of the script `l`. -/
def stage1Pass (t : OpTable) (l : List (Op × ℕ)) (level : ℕ) (F : Fold)
    (R arity nodes arity1 e0 c0 a1 e1 c1 : ℕ) : Bool :=
  (l[a1]?.any fun x => isClaim1 level x.1) && (l[e1]?.any fun x => isEnd1 level F.vars x.1) &&
    (l[c1]?.any fun x => isCheck1 level nodes arity1 x.1) && decide (c0 < a1) && decide (a1 < e1) &&
    decide (e1 < c1) && decide (c1 < R) && nodes == 1 * arity &&
    t.frees a1 R [⟨level, s!"range.{0}.batch", none⟩] [] &&
    t.frees e0 R [⟨level, s!"range.{0}" ++ ".point", none⟩] [] &&
    OpTable.drawn (t.entries ⟨level, s!"range.{0}" ++ ".point", none⟩ 0 e0) == some F.vars &&
    OpTable.sent (t.entries ⟨level, s!"range.{0}.children", none⟩ 0 c1) == some (1 * arity) &&
    OpTable.sent (t.entries ⟨level, s!"range.{0}.children", none⟩ 0 R) == some (1 * arity) &&
    t.frees 0 a1 [⟨level, s!"range.{1}" ++ ".claim", none⟩] [] &&
    t.frees 0 e1 [⟨level, s!"range.{1}" ++ ".output", none⟩] [⟨level, s!"range.{1}", none⟩] &&
    t.frees c1 R [⟨level, s!"range.{1}.output", none⟩, ⟨level, s!"range.{1}.children", none⟩] []

theorem stage1At_table (ops : List Op) (level : ℕ) (F : Fold)
    (R arity nodes arity1 e0 c0 a1 e1 c1 : ℕ) :
    stage1At ops.zipIdx level F R arity nodes arity1 e0 c0 a1 e1 c1 =
      stage1Pass (.of ops) ops.zipIdx level F R arity nodes arity1 e0 c0 a1 e1 c1 := by
  simp only [stage1At, stage1Pass, OpTable.frees_take_table, OpTable.frees_table,
    OpTable.drawnCount_table, OpTable.extsCount_table]

/-- The part of `normFits30` at a check `c` after the product stages, on the table `t`. -/
def normCutPass (t : OpTable) (r : Key30.Row) (ℓ : Fin 7) (c last : ℕ) : Bool :=
  rangeShapePass t c ℓ (fold30 r ℓ) && t.held c last (normKeys30 ℓ) &&
    t.roundsPass ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars c last &&
    t.roundsPass ⟨ℓ, s!"range.{1}", none⟩ (fold30 r ℓ).vars c last &&
    t.roundsPass ⟨ℓ, "norm.sumcheck", none⟩ (fold30 r ℓ).vars c last

/-- `normFits30` on the table `t` of the skeleton, with the works from the work `w` and the last
state before `last`. -/
def normPass30 (t : OpTable) (r : Key30.Row) (ℓ : Fin 7)
    (a0 e0 c0 a1 e1 c1 ch0 ch1 en vi im En R fin w last : ℕ) : Bool :=
  (Nat.beq (last30 r ℓ) last && decide ((productStages (fold30 r ℓ).logBasis).map (·.1) = [2, 4]) &&
    ((skeleton (layout30 r 0 0))[R]?).any (isRangeCheck ℓ (fold30 r ℓ)) &&
    normCutPass t r ℓ R last &&
    ((skeleton (layout30 r 0 0))[En]?).any (isEnergyAt ℓ (fold30 r ℓ)) &&
    normCutPass t r ℓ En last) &&
  (stage0Pass t (sk30 r) ℓ (fold30 r ℓ) R 2 a0 e0 c0 &&
    stage1Pass t (sk30 r) ℓ (fold30 r ℓ) R 2 2 4 e0 c0 a1 e1 c1 &&
    t.held c0 last [⟨ℓ, "tau0", none⟩, ⟨ℓ, s!"range.{0}.children", none⟩] &&
    t.roundsPass ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars c0 last &&
    decide (OpTable.drawn (t.entries ⟨ℓ, "tau0", none⟩ 0 c0) = some (fold30 r ℓ).vars) &&
    t.rounds c0 ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars 2 &&
    t.held c1 last [⟨ℓ, "tau0", none⟩, ⟨ℓ, s!"range.{0}.children", none⟩,
      ⟨ℓ, s!"range.{0}.batch", none⟩, ⟨ℓ, s!"range.{1}.children", none⟩] &&
    t.roundsPass ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars c1 last &&
    t.roundsPass ⟨ℓ, s!"range.{1}", none⟩ (fold30 r ℓ).vars c1 last &&
    decide (OpTable.drawn (t.entries ⟨ℓ, "tau0", none⟩ 0 c1) = some (fold30 r ℓ).vars) &&
    t.rounds c1 ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars 2 &&
    t.rounds c1 ⟨ℓ, s!"range.{1}", none⟩ (fold30 r ℓ).vars 4) &&
  (decide ((⟨first30 ℓ + ((fold30 r ℓ).vars + 2) + 1, 0, ⟨ℓ, s!"range.{0}.children", none⟩, 1 * 2,
      .listed⟩ : Slot) ∈ sends30 r ℓ) &&
    t.first ⟨ℓ, s!"range.{0}.children", none⟩ ch0 &&
    t.reads ⟨ℓ, s!"range.{0}.children", none⟩ ch0 &&
    stagePass t.works w ch0 (first30 ℓ + ((fold30 r ℓ).vars + 2) + 1) &&
    decide ((⟨first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 3) + 1, 0,
      ⟨ℓ, s!"range.{1}.children", none⟩, 1 * 2 * 4, .listed⟩ : Slot) ∈ sends30 r ℓ) &&
    t.first ⟨ℓ, s!"range.{1}.children", none⟩ ch1 &&
    t.reads ⟨ℓ, s!"range.{1}.children", none⟩ ch1 &&
    stagePass t.works w ch1 (first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 3) + 1)) &&
  (decide ((⟨first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 4) + 1, 0,
      ⟨ℓ, "norm.response_l2_sq", none⟩, 0, .integer⟩ : Slot) ∈ sends30 r ℓ) &&
    t.first ⟨ℓ, "norm.response_l2_sq", none⟩ en &&
    decide ((⟨first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + (fold30 r ℓ).vars + 5) + 1, 0,
      ⟨ℓ, "norm.virtual_evaluations", none⟩, 1, .left⟩ : Slot) ∈ sends30 r ℓ) &&
    t.first ⟨ℓ, "norm.virtual_evaluations", none⟩ vi &&
    t.reads ⟨ℓ, "norm.virtual_evaluations", none⟩ vi && stagePass t.works w vi
      (first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + (fold30 r ℓ).vars + 5) + 1) &&
    decide ((⟨first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + (fold30 r ℓ).vars + 5) + 1, 0,
      ⟨ℓ, "range.image", none⟩, 1, .right⟩ : Slot) ∈ sends30 r ℓ) &&
    t.first ⟨ℓ, "range.image", none⟩ im) &&
  decide (ch0 < c0 ∧ c0 < ch1 ∧ ch1 < c1 ∧ c1 < en ∧ en < vi ∧ vi < im ∧ im < En ∧ En < R ∧
    first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + (fold30 r ℓ).vars + 5) < fin ∧ fin < 587)

theorem normFits30_of_pass {r : Key30.Row} {t : OpTable} {ℓ : Fin 7}
    {a0 e0 c0 a1 e1 c1 ch0 ch1 en vi im En R fin : ℕ} (w last : ℕ)
    (table : OpTable.of (skeleton (layout30 r 0 0)) = t)
    (pass : normPass30 t r ℓ a0 e0 c0 a1 e1 c1 ch0 ch1 en vi im En R fin w last = true) :
    normFits30 r ℓ a0 e0 c0 a1 e1 c1 ch0 ch1 en vi im En R fin := by
  subst table
  unfold normPass30 normCutPass at pass
  simp only [Bool.and_eq_true, Nat.beq_eq] at pass
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨end_, arities⟩, check⟩, ⟨⟨⟨range, held⟩, p₀⟩, p₁⟩, p₂⟩, energy⟩,
    ⟨⟨⟨range', held'⟩, p₀'⟩, p₁'⟩, p₂'⟩,
    ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨s₀, s₁⟩, h₀⟩, q₀⟩, d₀⟩, a₀⟩, h₁⟩, q₁⟩, q₁'⟩, d₁⟩, a₁⟩, a₁'⟩,
    ⟨⟨⟨⟨⟨⟨x₀, w₀⟩, r₀⟩, k₀⟩, x₁⟩, w₁⟩, r₁⟩, k₁⟩,
    ⟨⟨⟨⟨⟨⟨x₂, w₂⟩, x₃⟩, w₃⟩, r₃⟩, k₃⟩, x₄⟩, w₄⟩, order⟩ := pass
  unfold normFits30
  rw [end_]
  exact ⟨⟨of_decide_eq_true arities, check, (rangeShape_table _ _ _ _).trans range,
      (heldOn_table rfl _ _ _).trans held, roundsOn_of_pass rfl p₀, roundsOn_of_pass rfl p₁,
      roundsOn_of_pass rfl p₂⟩,
    ⟨energy, (rangeShape_table _ _ _ _).trans range', (heldOn_table rfl _ _ _).trans held',
      roundsOn_of_pass rfl p₀', roundsOn_of_pass rfl p₁', roundsOn_of_pass rfl p₂'⟩,
    ⟨(stage0At_table _ _ _ _ _ _ _ _).trans s₀, (stage1At_table _ _ _ _ _ _ _ _ _ _ _ _).trans s₁,
      (heldOn_table rfl _ _ _).trans h₀, roundsOn_of_pass rfl q₀,
      (OpTable.drawnCount_table _ _ _).trans (of_decide_eq_true d₀),
      (OpTable.roundsAt_table _ _ _ _ _).trans a₀, (heldOn_table rfl _ _ _).trans h₁,
      roundsOn_of_pass rfl q₁, roundsOn_of_pass rfl q₁',
      (OpTable.drawnCount_table _ _ _).trans (of_decide_eq_true d₁),
      (OpTable.roundsAt_table _ _ _ _ _).trans a₁, (OpTable.roundsAt_table _ _ _ _ _).trans a₁'⟩,
    ⟨of_decide_eq_true x₀, writer30_of_pass rfl w₀, extsAt_of_pass r₀, stageAt_of_pass k₀,
      of_decide_eq_true x₁, writer30_of_pass rfl w₁, extsAt_of_pass r₁, stageAt_of_pass k₁⟩,
    ⟨of_decide_eq_true x₂, writer30_of_pass rfl w₂, of_decide_eq_true x₃, writer30_of_pass rfl w₃,
      extsAt_of_pass r₃, stageAt_of_pass k₃, of_decide_eq_true x₄, writer30_of_pass rfl w₄⟩,
    of_decide_eq_true order⟩

end Table

theorem normFits30_w26_5 :
    normFits30 Key30.w26 5 1277 1329 1331 1334 1386 1388 1330 1387 1391 1447 1448 1449 1450 492 :=
  normFits30_of_pass 398 1812 table30_w26 (by decide +kernel)

theorem normFits30_w27_5 :
    normFits30 Key30.w27 5 1277 1329 1331 1334 1386 1388 1330 1387 1391 1447 1448 1449 1450 492 :=
  normFits30_of_pass 398 1812 table30_w27 (by decide +kernel)

theorem normFits30_w26_6 :
    normFits30 Key30.w26 6 1580 1632 1634 1637 1689 1691 1633 1690 1694 1750 1751 1752 1753 586 :=
  normFits30_of_pass 492 1877 table30_w26 (by decide +kernel)

theorem normFits30_w27_6 :
    normFits30 Key30.w27 6 1580 1632 1634 1637 1689 1691 1633 1690 1694 1750 1751 1752 1753 586 :=
  normFits30_of_pass 492 1877 table30_w27 (by decide +kernel)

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
