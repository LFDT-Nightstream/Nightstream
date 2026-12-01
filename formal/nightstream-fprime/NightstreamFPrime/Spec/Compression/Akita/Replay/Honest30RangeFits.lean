import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30RangeCut

/-! The closed facts of the range proofs of the levels 1 to 4 of the rows of `key30.aks` on the
coefficient route (Akita revision `d50f700`, `verify_fold` of `fold/mod.rs` and
`stages/stage1.rs`; ePrint 2026/1983, revision of 2026-11-23, Figure 6 and Section 7.3).

- `rangeFits30 r ℓ a R a0 e0 c0 ch im`: the level `ℓ` has one product stage of the arity `a`, its
  check `range.0.end` at `c0` (with the shape `stage0At` and the claim at `a0` and the end at
  `e0`), the read of the claims of its children at `ch`, the read of `range.image` at `im` and its
  check `range.leaf.end` at `R`. The values that the checks read are kept up to the last state of
  the level, and the stages of the reads are the stages of the cuts of `Honest30RangeCut.lean`.
  `rangeFits30_of₁` to `rangeFits30_of₄` are the kernel computations for both rows.
- `rangePass30` and `rangeFits30_of_pass`: these facts on the index of the skeleton
  (`Replay/OpTable.lean`).
- `ranTo_of_exts`, `ran_of_le`: a run with no stop before an operation after a read of the stage
  `k + 1` has no stop before `limitAt k`, and no stop before each earlier operation. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

/-- The closed facts of the range proof of the level `ℓ` of `layout30 r` on the coefficient route
with one product stage of the arity `a`. -/
def rangeFits30 (r : Key30.Row) (ℓ : Fin 7) (a R a0 e0 c0 ch im fin : ℕ) : Prop :=
  (productStages (fold30 r ℓ).logBasis).map (·.1) = [a] ∧
    ((skeleton (layout30 r 0 0))[R]?).any (isRangeCheck ℓ (fold30 r ℓ)) = true ∧
    rangeShape ((sk30 r).take R) ℓ (fold30 r ℓ) = true ∧
    heldOn (layout30 r 0 0) R (last30 r ℓ) [⟨ℓ, "tau0", none⟩, ⟨ℓ, s!"range.{0}.children", none⟩,
      ⟨ℓ, s!"range.{0}.batch", none⟩, ⟨ℓ, "range.image", none⟩] = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars R (last30 r ℓ) = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ, "range.leaf", none⟩ (fold30 r ℓ).vars R (last30 r ℓ) = true ∧
    stage0At (sk30 r) ℓ (fold30 r ℓ) R a a0 e0 c0 = true ∧
    heldOn (layout30 r 0 0) c0 (last30 r ℓ)
      [⟨ℓ, "tau0", none⟩, ⟨ℓ, s!"range.{0}.children", none⟩] = true ∧
    roundsOn (layout30 r 0 0) ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars c0 (last30 r ℓ) = true ∧
    drawnCount ⟨ℓ, "tau0", none⟩ ((sk30 r).take c0) = some (fold30 r ℓ).vars ∧
    roundsAt ((sk30 r).take c0) ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars a = true ∧
    (⟨first30 ℓ + ((fold30 r ℓ).vars + 2) + 1, 0, ⟨ℓ, s!"range.{0}.children", none⟩, 1 * a,
      .listed⟩ : Slot) ∈ sends30 r ℓ ∧
    writer30 r ⟨ℓ, s!"range.{0}.children", none⟩ = ch ∧ ch < c0 ∧
    extsAt (skeleton (layout30 r 0 0)) ch ⟨ℓ, s!"range.{0}.children", none⟩ = true ∧
    stageAt (skeleton (layout30 r 0 0)) ch = first30 ℓ + ((fold30 r ℓ).vars + 2) + 1 ∧
    (⟨first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 3) + 1, 0, ⟨ℓ, "range.image", none⟩, 1,
      .single⟩ : Slot) ∈ sends30 r ℓ ∧
    writer30 r ⟨ℓ, "range.image", none⟩ = im ∧ im < R ∧
    extsAt (skeleton (layout30 r 0 0)) im ⟨ℓ, "range.image", none⟩ = true ∧
    stageAt (skeleton (layout30 r 0 0)) im =
      first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 3) + 1 ∧
    first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 3) < fin ∧ fin < 587

section Table

/-- The operation `c` is the first operation that writes the key. -/
def OpTable.first (t : OpTable) (key : Key) (c : ℕ) : Bool :=
  (t.entries key 0 c).isEmpty && !(t.entries key c (c + 1)).isEmpty

/-- The operation `c` reads the elements of the key. -/
def OpTable.reads (t : OpTable) (key : Key) (c : ℕ) : Bool :=
  (t.entries key c (c + 1)).any fun e => Nat.beq e.kind 2

theorem writer30_of_pass {r : Key30.Row} {t : OpTable} {key : Key} {c : ℕ}
    (table : OpTable.of (skeleton (layout30 r 0 0)) = t) (pass : t.first key c = true) :
    writer30 r key = c := by
  subst table
  unfold OpTable.first at pass
  rw [Bool.and_eq_true] at pass
  have some_ : ∃ e, e ∈ (OpTable.of (skeleton (layout30 r 0 0))).entries key c (c + 1) := by
    cases found : (OpTable.of (skeleton (layout30 r 0 0))).entries key c (c + 1) with
    | nil =>
        rw [found] at pass
        exact (Bool.false_ne_true pass.2).elim
    | cons e l => exact ⟨e, List.mem_cons_self⟩
  obtain ⟨e, inside⟩ := some_
  obtain ⟨op, at_, writes, -, -, late, early⟩ := OpTable.entry_op inside
  rw [show e.at_ = c by omega] at at_
  refine writer30_eq ?_ at_ writes
  rw [OpTable.frees_take_table]
  unfold OpTable.frees
  rw [List.all_cons, pass.1]
  rfl

theorem extsAt_of_pass {ops : List Op} {key : Key} {c : ℕ}
    (pass : (OpTable.of ops).reads key c = true) : extsAt ops c key = true := by
  obtain ⟨e, inside, kind⟩ := List.any_eq_true.mp pass
  obtain ⟨op, at_, writes, kindOf, -, late, early⟩ := OpTable.entry_op inside
  rw [show e.at_ = c by omega] at at_
  rw [kindOf] at kind
  unfold extsAt
  rw [at_]
  cases op with
  | exts k n => exact decide_eq_true (List.mem_singleton.mp writes).symm
  | _ => exact (Bool.false_ne_true kind).elim

/-- `stage0At` on the table `t` of the script `l`. -/
def stage0Pass (t : OpTable) (l : List (Op × ℕ)) (level : ℕ) (F : Fold) (R arity a e c : ℕ) :
    Bool :=
  (l[a]?.any fun x => isClaim0 level x.1) && (l[e]?.any fun x => isEnd0 level F.vars F.low x.1) &&
    (l[c]?.any fun x => isCheck0 level arity x.1) && decide (a < e) && decide (e < c) &&
    decide (c < R) && t.frees 0 a [⟨level, s!"range.{0}" ++ ".claim", none⟩] [] &&
    t.frees 0 e [⟨level, s!"range.{0}" ++ ".output", none⟩] [⟨level, s!"range.{0}", none⟩] &&
    t.frees e R [⟨level, "tau0", none⟩] [] &&
    t.frees c R [⟨level, s!"range.{0}.output", none⟩, ⟨level, s!"range.{0}.children", none⟩] []

theorem stage0At_table (ops : List Op) (level : ℕ) (F : Fold) (R arity a e c : ℕ) :
    stage0At ops.zipIdx level F R arity a e c =
      stage0Pass (.of ops) ops.zipIdx level F R arity a e c := by
  simp only [stage0At, stage0Pass, OpTable.frees_take_table, OpTable.frees_table]

/-- `rangeFits30` on the table `t` of the skeleton, with the works from the work `w` and the last
state before `last`. -/
def rangePass30 (t : OpTable) (r : Key30.Row) (ℓ : Fin 7) (a R a0 e0 c0 ch im fin w last : ℕ) :
    Bool :=
  (Nat.beq (last30 r ℓ) last && decide ((productStages (fold30 r ℓ).logBasis).map (·.1) = [a]) &&
    (((skeleton (layout30 r 0 0))[R]?).any (isRangeCheck ℓ (fold30 r ℓ)) &&
    rangeShapePass t R ℓ (fold30 r ℓ) && t.held R last [⟨ℓ, "tau0", none⟩,
      ⟨ℓ, s!"range.{0}.children", none⟩, ⟨ℓ, s!"range.{0}.batch", none⟩,
      ⟨ℓ, "range.image", none⟩] &&
    t.roundsPass ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars R last &&
    t.roundsPass ⟨ℓ, "range.leaf", none⟩ (fold30 r ℓ).vars R last)) &&
  (stage0Pass t (sk30 r) ℓ (fold30 r ℓ) R a a0 e0 c0 && t.held c0 last
      [⟨ℓ, "tau0", none⟩, ⟨ℓ, s!"range.{0}.children", none⟩] &&
    t.roundsPass ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars c0 last &&
    decide (OpTable.drawn (t.entries ⟨ℓ, "tau0", none⟩ 0 c0) = some (fold30 r ℓ).vars) &&
    t.rounds c0 ⟨ℓ, s!"range.{0}", none⟩ (fold30 r ℓ).vars a) &&
  (decide ((⟨first30 ℓ + ((fold30 r ℓ).vars + 2) + 1, 0, ⟨ℓ, s!"range.{0}.children", none⟩, 1 * a,
      .listed⟩ : Slot) ∈ sends30 r ℓ) &&
    t.first ⟨ℓ, s!"range.{0}.children", none⟩ ch && decide (ch < c0) &&
    t.reads ⟨ℓ, s!"range.{0}.children", none⟩ ch &&
    stagePass t.works w ch (first30 ℓ + ((fold30 r ℓ).vars + 2) + 1)) &&
  (decide ((⟨first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 3) + 1, 0,
      ⟨ℓ, "range.image", none⟩, 1, .single⟩ : Slot) ∈ sends30 r ℓ) &&
    t.first ⟨ℓ, "range.image", none⟩ im && decide (im < R) && t.reads ⟨ℓ, "range.image", none⟩ im &&
    stagePass t.works w im (first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 3) + 1) &&
    decide (first30 ℓ + ((fold30 r ℓ).vars + (fold30 r ℓ).vars + 3) < fin) && decide (fin < 587))

theorem rangeFits30_of_pass {r : Key30.Row} {t : OpTable} {ℓ : Fin 7}
    {a R a0 e0 c0 ch im fin : ℕ} (w last : ℕ) (table : OpTable.of (skeleton (layout30 r 0 0)) = t)
    (pass : rangePass30 t r ℓ a R a0 e0 c0 ch im fin w last = true) :
    rangeFits30 r ℓ a R a0 e0 c0 ch im fin := by
  subst table
  unfold rangePass30 at pass
  simp only [Bool.and_eq_true, Nat.beq_eq] at pass
  obtain ⟨⟨⟨⟨⟨end_, arities⟩, ⟨⟨⟨check, range⟩, held⟩, stage⟩, leaf⟩,
    ⟨⟨⟨shape, held₀⟩, rounds₀⟩, drawn⟩, stage₀⟩, ⟨⟨⟨slot, first⟩, lt⟩, reads⟩, at_⟩,
    ⟨⟨⟨⟨⟨slot', first'⟩, lt'⟩, reads'⟩, place⟩, before⟩, few⟩ := pass
  unfold rangeFits30
  rw [end_]
  exact ⟨of_decide_eq_true arities, check, (rangeShape_table _ _ _ _).trans range,
    (heldOn_table rfl _ _ _).trans held, roundsOn_of_pass rfl stage, roundsOn_of_pass rfl leaf,
    (stage0At_table _ _ _ _ _ _ _ _).trans shape, (heldOn_table rfl _ _ _).trans held₀,
    roundsOn_of_pass rfl rounds₀,
    (OpTable.drawnCount_table _ _ _).trans (of_decide_eq_true drawn),
    (OpTable.roundsAt_table _ _ _ _ _).trans stage₀, of_decide_eq_true slot,
    writer30_of_pass rfl first, of_decide_eq_true lt, extsAt_of_pass reads, stageAt_of_pass at_,
    of_decide_eq_true slot', writer30_of_pass rfl first', of_decide_eq_true lt',
    extsAt_of_pass reads', stageAt_of_pass place, of_decide_eq_true before, of_decide_eq_true few⟩

end Table

theorem rangeFits30_w26_1 : rangeFits30 Key30.w26 1 2 447 294 367 369 368 446 166 :=
  rangeFits30_of_pass 87 747 table30_w26 (by decide +kernel)

theorem rangeFits30_w27_1 : rangeFits30 Key30.w27 1 2 447 294 367 369 368 446 166 :=
  rangeFits30_of_pass 87 747 table30_w27 (by decide +kernel)

theorem rangeFits30_w26_2 : rangeFits30 Key30.w26 2 2 676 541 605 607 606 675 236 :=
  rangeFits30_of_pass 166 949 table30_w26 (by decide +kernel)

theorem rangeFits30_w27_2 : rangeFits30 Key30.w27 2 2 676 541 605 607 606 675 236 :=
  rangeFits30_of_pass 166 949 table30_w27 (by decide +kernel)

theorem rangeFits30_w26_3 : rangeFits30 Key30.w26 3 2 884 761 819 821 820 883 319 :=
  rangeFits30_of_pass 236 1204 table30_w26 (by decide +kernel)

theorem rangeFits30_w27_3 : rangeFits30 Key30.w27 3 2 884 761 819 821 820 883 319 :=
  rangeFits30_of_pass 236 1204 table30_w27 (by decide +kernel)

theorem rangeFits30_w26_4 : rangeFits30 Key30.w26 4 4 1142 1025 1080 1082 1081 1141 398 :=
  rangeFits30_of_pass 319 1509 table30_w26 (by decide +kernel)

theorem rangeFits30_w27_4 : rangeFits30 Key30.w27 4 4 1142 1025 1080 1082 1081 1141 398 :=
  rangeFits30_of_pass 319 1509 table30_w27 (by decide +kernel)

theorem rangeFits30_of₁ {r : Key30.Row} (member : r ∈ Key30.rows) :
    rangeFits30 r 1 2 447 294 367 369 368 446 166 := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact rangeFits30_w26_1
  · exact rangeFits30_w27_1

theorem rangeFits30_of₂ {r : Key30.Row} (member : r ∈ Key30.rows) :
    rangeFits30 r 2 2 676 541 605 607 606 675 236 := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact rangeFits30_w26_2
  · exact rangeFits30_w27_2

theorem rangeFits30_of₃ {r : Key30.Row} (member : r ∈ Key30.rows) :
    rangeFits30 r 3 2 884 761 819 821 820 883 319 := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact rangeFits30_w26_3
  · exact rangeFits30_w27_3

theorem rangeFits30_of₄ {r : Key30.Row} (member : r ∈ Key30.rows) :
    rangeFits30 r 4 4 1142 1025 1080 1082 1081 1141 398 := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact rangeFits30_w26_4
  · exact rangeFits30_w27_4

section Limits

variable {r : Key30.Row} {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- A run with no stop before `i` has no stop before each `c ≤ i`. -/
theorem ran_of_le {c i : ℕ} (le : c ≤ i)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take i) (channelStart pub)).1 =
      .ok ()) :
    (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok () := by
  have cut := runFrom_take_ok pub proof messages _ c _ before
  rwa [List.take_take, Nat.min_eq_left le] at cut

/-- A run with no stop before `i`, after a read `.exts` at `c` in the stage `k + 1`, has no stop
before `limitAt k`. -/
theorem ranTo_of_exts {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) {c i k : ℕ} {key : Key}
    (reads : extsAt (skeleton (layout30 r 0 0)) c key = true)
    (staged : stageAt (skeleton (layout30 r 0 0)) c = k + 1) (lt : c < i)
    (before : (runFrom pub proof messages (pub.ops.zipIdx.toList.take i) (channelStart pub)).1 =
      .ok ()) :
    (runFrom pub proof messages (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k))
      (channelStart pub)).1 = .ok () := by
  have erased := erased30 layout scripted
  obtain ⟨count, at_⟩ := extsAt_sound reads
  have mapped : (pub.ops.toList.map Op.erase)[c]? = some (.exts key count) := by
    rw [erased]
    exact at_
  rw [List.getElem?_map, Array.getElem?_toList] at mapped
  obtain ⟨op, opAt, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
  obtain rfl := erase_exts erasedOp
  have stage : stageAt pub.ops.toList c = k + 1 := by
    rw [← stageAt_erase, erased]
    exact staged
  have le := limitAt_le pub.ops.toList k (c := c) (by rw [Array.getElem?_toList]; exact opAt) rfl
    (by rw [stage]; omega)
  exact ran_of_le (by omega) before

end Limits

end NightstreamFPrime.Spec.Compression.Akita.Replay
