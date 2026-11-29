import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalTrace
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinBits
import NightstreamFPrime.Spec.Compression.Akita.Replay.PlanBits
import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeLayout30
import NightstreamFPrime.Spec.Compression.Akita.Replay.VerifierRun

/-! The closed facts of the skeleton of `layout30` for the two rows of `key30.aks` (Akita, ePrint
2026/1983, revision of 2026-11-23, Section 8.2, (146) and Appendix E.1; Akita revision `d50f700`).
They are the forms for `key30.aks` of the facts of the skeleton of `layout20` that do not read the
model (`Replay/JoinShape.lean`, `Replay/JoinPresent.lean`, `Replay/CausalTrace.lean`,
`Replay/StageReadings.lean`, `Replay/StageMaps.lean`, `Replay/SpongeFreeBases.lean`,
`Replay/DigestFree.lean`, `Replay/VerifierRun20.lean`).

- `sk30 r` is the skeleton of `layout30 r 0 0` with its indices: 1878 operations
  (`skeleton30_length`), 587 works (`workIndices30_length`, `askCount30`), one terminal as the
  last operation (`digestCount30`, `skeleton30_free`), and no work and no draw before the first
  work (`skeleton30_start`).
- `stageFits30 r k` is the check of the stage `k`. `stage30_w26_0` to `stage30_w27_7` are the
  kernel computations, one for the stages of each level. `stage30_of` joins them, and its parts
  are `skeleton30_fits` (at most 5 messages of at most 16384 absorbed bytes and no payload of
  `z`: the sizes of `Key30.Note.trace`), `skeleton30_draws`, `skeleton30_counts` (a field draw has
  at most 28 values), `drawCount30_le` (at most 3 draws after a work), `workIndices30_lt`,
  `workIndices30_mono` and `skeleton30_quiet`.
- `bits30` lists the work bits of the stages, the same list for the two rows. `planBits30`: the
  rule of the planner of the code gives them. `bits30_le_word`, `bits30_max`: the largest is 12.
- `drawBytes30` is the largest count of the bytes of a draw: 8256, the message of the group of
  512 coordinates of the root (`drawBytes30_max`). `skeleton30_bytes`: no draw squeezes more. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

section Stages

/-- The skeleton of `layout30 r` with its indices. -/
abbrev sk30 (r : Key30.Row) : List (Op × ℕ) := (skeleton (layout30 r 0 0)).zipIdx

/-- The indices of the works of the skeleton of `layout30 r`: one for each stage. -/
def workIndices30 (r : Key30.Row) : List ℕ := ((sk30 r).filter fun x => isWork x.1).map (·.2)

/-- The operations of the skeleton of `layout30 r` after the work of the stage `k - 1` up to and
with the work of the stage `k`. -/
def stageOps30 (r : Key30.Row) (k : ℕ) : List (Op × ℕ) :=
  ((sk30 r).take ((workIndices30 r).getD k 0 + 1)).drop
    (if k = 0 then 0 else (workIndices30 r).getD (k - 1) 0 + 1)

/-- The stage `k` has at most 5 messages, no payload of `z`, and each message has at most 16384
absorbed bytes. -/
def fits30 (r : Key30.Row) (k : ℕ) : Bool :=
  decide (((stageOps30 r k).filter fun x => x.1.sends).length ≤ 5) &&
    (stageOps30 r k).all fun x => !isBounded x.1 && decide (x.1.cap ≤ 16384)

/-- The count of the draws directly after the work of the stage `k`. -/
def drawCount30 (r : Key30.Row) (k : ℕ) : ℕ :=
  (((sk30 r).drop ((workIndices30 r).getD k 0 + 1)).takeWhile fun x => isDraw x.1).length

/-- The draws of the stage `k`: the operations directly after its work. -/
def stageDraws30 (r : Key30.Row) (k : ℕ) : List (Op × ℕ) :=
  ((sk30 r).take ((workIndices30 r).getD k 0 + 1 + drawCount30 r k)).drop
    ((workIndices30 r).getD k 0 + 1)

/-- The draws of the stage `k` are one `.challenge` of at most 28 values, or `.squeeze`
operations and one or more of them, and no operation after them and before the next work is a
draw. -/
def drawsFit30 (r : Key30.Row) (k : ℕ) : Bool :=
  (match stageDraws30 r k with
    | [(.challenge _ count, _)] => decide (count ≤ 28)
    | draws => !draws.isEmpty && draws.all fun x =>
        match x.1 with
        | .squeeze .. => true
        | _ => false) &&
    (stageDraws30 r k).all (fun x => isDraw x.1) &&
    (((sk30 r).drop ((workIndices30 r).getD k 0 + 1 + drawCount30 r k)).takeWhile
      fun x => !isWork x.1).all fun x => !isDraw x.1

/-- The key and the count of the field draw directly after the work of the stage `k`. -/
def fieldDraw30 (r : Key30.Row) (k : ℕ) : Option (Key × ℕ) :=
  ((sk30 r)[(workIndices30 r).getD k 0 + 1]?).bind fun x =>
    match x.1 with
    | .challenge key count => some (key, count)
    | _ => none

/-- The field draw of the stage `k` has at most 28 values. -/
def countFits30 (r : Key30.Row) (k : ℕ) : Bool :=
  match fieldDraw30 r k with
  | some (_, count) => decide (count ≤ 28)
  | none => true

/-- The draws of the stage `k` end before the work of the stage `k + 1`, and no operation after
them and before this work is a work or a draw. -/
def quietFit30 (r : Key30.Row) (k : ℕ) : Bool :=
  decide ((workIndices30 r).getD k 0 + 1 + drawCount30 r k ≤ (workIndices30 r).getD (k + 1) 0) &&
    (((sk30 r).take ((workIndices30 r).getD (k + 1) 0)).drop
      ((workIndices30 r).getD k 0 + 1 + drawCount30 r k)).all fun x => !isWork x.1 && !isDraw x.1

/-- The check of the stage `k` of the skeleton of `layout30 r`: `fits30`, `drawsFit30`,
`countFits30`, at most 3 draws, and for a stage before the last one a larger index of the next
work and `quietFit30`. -/
def stageFits30 (r : Key30.Row) (k : ℕ) : Bool :=
  fits30 r k && (drawsFit30 r k && (countFits30 r k && (decide (drawCount30 r k ≤ 3) &&
    (decide (587 ≤ k + 1) ||
      (decide ((workIndices30 r).getD k 0 < (workIndices30 r).getD (k + 1) 0) &&
        quietFit30 r k)))))

theorem stage30_w26_0 : (List.range' 0 86).all (stageFits30 Key30.w26) = true := by
  decide +kernel

theorem stage30_w26_1 : (List.range' 86 80).all (stageFits30 Key30.w26) = true := by
  decide +kernel

theorem stage30_w26_2 : (List.range' 166 70).all (stageFits30 Key30.w26) = true := by
  decide +kernel

theorem stage30_w26_3 : (List.range' 236 64).all (stageFits30 Key30.w26) = true := by
  decide +kernel

theorem stage30_w26_4 : (List.range' 300 80).all (stageFits30 Key30.w26) = true := by
  decide +kernel

theorem stage30_w26_5 : (List.range' 380 95).all (stageFits30 Key30.w26) = true := by
  decide +kernel

theorem stage30_w26_6 : (List.range' 475 94).all (stageFits30 Key30.w26) = true := by
  decide +kernel

theorem stage30_w26_7 : (List.range' 569 18).all (stageFits30 Key30.w26) = true := by
  decide +kernel

theorem stage30_w27_0 : (List.range' 0 86).all (stageFits30 Key30.w27) = true := by
  decide +kernel

theorem stage30_w27_1 : (List.range' 86 80).all (stageFits30 Key30.w27) = true := by
  decide +kernel

theorem stage30_w27_2 : (List.range' 166 70).all (stageFits30 Key30.w27) = true := by
  decide +kernel

theorem stage30_w27_3 : (List.range' 236 64).all (stageFits30 Key30.w27) = true := by
  decide +kernel

theorem stage30_w27_4 : (List.range' 300 80).all (stageFits30 Key30.w27) = true := by
  decide +kernel

theorem stage30_w27_5 : (List.range' 380 95).all (stageFits30 Key30.w27) = true := by
  decide +kernel

theorem stage30_w27_6 : (List.range' 475 94).all (stageFits30 Key30.w27) = true := by
  decide +kernel

theorem stage30_w27_7 : (List.range' 569 18).all (stageFits30 Key30.w27) = true := by
  decide +kernel

/-- A check on the stages of each level of `key30.aks` is a check on each of the 587 stages. -/
theorem stages30_join {p : ℕ → Bool} (c₀ : (List.range' 0 86).all p = true)
    (c₁ : (List.range' 86 80).all p = true) (c₂ : (List.range' 166 70).all p = true)
    (c₃ : (List.range' 236 64).all p = true) (c₄ : (List.range' 300 80).all p = true)
    (c₅ : (List.range' 380 95).all p = true) (c₆ : (List.range' 475 94).all p = true)
    (c₇ : (List.range' 569 18).all p = true) {k : ℕ} (inside : k < 587) : p k = true := by
  have pick : ∀ {a n : ℕ}, (List.range' a n).all p = true → a ≤ k → k < a + n → p k = true :=
    fun checked low high => List.all_eq_true.mp checked k (List.mem_range'_1.mpr ⟨low, high⟩)
  rcases Nat.lt_or_ge k 86 with lt₁ | ge₁
  · exact pick c₀ (Nat.zero_le k) (by omega)
  rcases Nat.lt_or_ge k 166 with lt₂ | ge₂
  · exact pick c₁ ge₁ (by omega)
  rcases Nat.lt_or_ge k 236 with lt₃ | ge₃
  · exact pick c₂ ge₂ (by omega)
  rcases Nat.lt_or_ge k 300 with lt₄ | ge₄
  · exact pick c₃ ge₃ (by omega)
  rcases Nat.lt_or_ge k 380 with lt₅ | ge₅
  · exact pick c₄ ge₄ (by omega)
  rcases Nat.lt_or_ge k 475 with lt₆ | ge₆
  · exact pick c₅ ge₅ (by omega)
  rcases Nat.lt_or_ge k 569 with lt₇ | ge₇
  · exact pick c₆ ge₆ (by omega)
  · exact pick c₇ ge₇ (by omega)

/-- Each stage of the skeleton of `layout30` for a row of `key30.aks` has `stageFits30`. -/
theorem stage30_of {r : Key30.Row} (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) :
    stageFits30 r k = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact stages30_join stage30_w26_0 stage30_w26_1 stage30_w26_2 stage30_w26_3 stage30_w26_4
      stage30_w26_5 stage30_w26_6 stage30_w26_7 inside
  · exact stages30_join stage30_w27_0 stage30_w27_1 stage30_w27_2 stage30_w27_3 stage30_w27_4
      stage30_w27_5 stage30_w27_6 stage30_w27_7 inside

theorem stageFits30_parts {r : Key30.Row} {k : ℕ} (checked : stageFits30 r k = true) :
    fits30 r k = true ∧ drawsFit30 r k = true ∧ countFits30 r k = true ∧ drawCount30 r k ≤ 3 ∧
      (k + 1 < 587 → (workIndices30 r).getD k 0 < (workIndices30 r).getD (k + 1) 0 ∧
        quietFit30 r k = true) := by
  simp only [stageFits30, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at checked
  obtain ⟨fits, draws, counts, few, next⟩ := checked
  exact ⟨fits, draws, counts, few, fun before => next.resolve_left (by omega)⟩

variable {r : Key30.Row}

/-- Each stage of the skeleton of `layout30` has at most 5 messages of at most 16384 absorbed
bytes, and no payload of `z`. -/
theorem skeleton30_fits (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) :
    fits30 r k = true :=
  (stageFits30_parts (stage30_of member inside)).1

/-- The draws of each stage of the skeleton of `layout30` are directly after its work: one
`.challenge` of at most 28 values, or `.squeeze` operations. -/
theorem skeleton30_draws (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) :
    drawsFit30 r k = true :=
  (stageFits30_parts (stage30_of member inside)).2.1

theorem skeleton30_counts (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) :
    countFits30 r k = true :=
  (stageFits30_parts (stage30_of member inside)).2.2.1

/-- The field draw of a stage of the skeleton of `layout30` has at most 28 values. -/
theorem fieldDraw30_le (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) {key : Key}
    {count : ℕ} (draw : fieldDraw30 r k = some (key, count)) : count ≤ 28 := by
  have fit := skeleton30_counts member inside
  unfold countFits30 at fit
  rw [draw] at fit
  have small : decide (count ≤ 28) = true := fit
  exact of_decide_eq_true small

/-- Each stage of the skeleton of `layout30` has at most 3 draws after its work. -/
theorem drawCount30_le (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) :
    drawCount30 r k ≤ 3 :=
  (stageFits30_parts (stage30_of member inside)).2.2.2.1

/-- The indices of the works of the skeleton of `layout30` grow. -/
theorem workIndices30_lt (member : r ∈ Key30.rows) {k : ℕ} (inside : k + 1 < 587) :
    (workIndices30 r).getD k 0 < (workIndices30 r).getD (k + 1) 0 :=
  ((stageFits30_parts (stage30_of member (by omega))).2.2.2.2 inside).1

theorem workIndices30_mono (member : r ∈ Key30.rows) {j k : ℕ} (le : j ≤ k) (inside : k < 587) :
    (workIndices30 r).getD j 0 ≤ (workIndices30 r).getD k 0 := by
  induction k with
  | zero =>
      have zero : j = 0 := by omega
      subst zero
      exact Nat.le_refl _
  | succ k ih =>
      rcases Nat.lt_or_ge j (k + 1) with lt | ge
      · exact Nat.le_trans (ih (by omega) (by omega))
          (Nat.le_of_lt (workIndices30_lt member inside))
      · have last : j = k + 1 := by omega
        subst last
        exact Nat.le_refl _

/-- In the skeleton of `layout30`, the draws of the stage `k` end before the work of the stage
`k + 1`, and no operation after them and before this work is a work or a draw. -/
theorem skeleton30_quiet (member : r ∈ Key30.rows) {k : ℕ} (inside : k + 1 < 587) :
    quietFit30 r k = true :=
  ((stageFits30_parts (stage30_of member (by omega))).2.2.2.2 inside).2

end Stages

section Bytes

/-- The largest count of the bytes that a draw of the opening of `key30.aks` squeezes. -/
def drawBytes30 : ℕ := 8256

/-- A field draw has at most 28 values, and the message of a fold group has at most
`drawBytes30` bytes. -/
def drawFits30 : Op → Bool
  | .challenge _ count => decide (count ≤ 28)
  | .squeeze _ _ G => decide (G.messageBytes ≤ drawBytes30)
  | _ => true

/-- The pool of a field draw of at most 28 values has at most `drawBytes30` bytes. -/
theorem poolBytes30_le : ∀ n : Fin 29, poolBytes (2 * n) ≤ drawBytes30 := by decide +kernel

theorem drawBytes_le_of_fits {op : Op} (fits : drawFits30 op = true) :
    op.drawBytes ≤ drawBytes30 := by
  cases op with
  | challenge key count =>
      have small : count ≤ 28 := of_decide_eq_true fits
      exact poolBytes30_le ⟨count, by omega⟩
  | squeeze level group G => exact of_decide_eq_true fits
  | _ => exact Nat.zero_le _

end Bytes

section Closed

/-- The closed facts of the skeleton of `layout30 r` other than the facts of a stage: 1878
operations, 587 works, 587 sponge queries and 2 digest queries of the verifier, no work and no
draw before the first work, the terminal only as the last operation, and `drawFits30` for each
operation. -/
def closedFits30 (r : Key30.Row) : Prop :=
  (skeleton (layout30 r 0 0)).length = 1878 ∧ (workIndices30 r).length = 587 ∧
    Verifier.askCount (sk30 r) false = 587 ∧ Verifier.digestCount (sk30 r) = 2 ∧
    ((sk30 r).take ((workIndices30 r).getD 0 0)).all (fun x => !isWork x.1 && !isDraw x.1) = true ∧
    ((skeleton (layout30 r 0 0)).take 1877).all (fun op => !op.isTerminal) = true ∧
    (skeleton (layout30 r 0 0)).all drawFits30 = true

instance (r : Key30.Row) : Decidable (closedFits30 r) := by
  unfold closedFits30
  infer_instance

theorem closed30_w26 : closedFits30 Key30.w26 := by decide +kernel

theorem closed30_w27 : closedFits30 Key30.w27 := by decide +kernel

theorem closed30_of {r : Key30.Row} (member : r ∈ Key30.rows) : closedFits30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact closed30_w26
  · exact closed30_w27

variable {r : Key30.Row}

theorem skeleton30_length (member : r ∈ Key30.rows) :
    (skeleton (layout30 r 0 0)).length = 1878 :=
  (closed30_of member).1

theorem workIndices30_length (member : r ∈ Key30.rows) : (workIndices30 r).length = 587 :=
  (closed30_of member).2.1

/-- The skeleton of `layout30` has 587 works, and each draw is directly after a work or a
draw. -/
theorem askCount30 (member : r ∈ Key30.rows) : Verifier.askCount (sk30 r) false = 587 :=
  (closed30_of member).2.2.1

/-- The skeleton of `layout30` has one terminal. -/
theorem digestCount30 (member : r ∈ Key30.rows) : Verifier.digestCount (sk30 r) = 2 :=
  (closed30_of member).2.2.2.1

/-- In the skeleton of `layout30`, no operation before the first work is a work or a draw. -/
theorem skeleton30_start (member : r ∈ Key30.rows) :
    ((sk30 r).take ((workIndices30 r).getD 0 0)).all (fun x => !isWork x.1 && !isDraw x.1) =
      true :=
  (closed30_of member).2.2.2.2.1

/-- No operation before the last one of the skeleton of `layout30` is the terminal. -/
theorem skeleton30_free (member : r ∈ Key30.rows) :
    ((skeleton (layout30 r 0 0)).take 1877).all (fun op => !op.isTerminal) = true :=
  (closed30_of member).2.2.2.2.2.1

/-- No draw of the skeleton of `layout30` squeezes more than `drawBytes30` bytes. -/
theorem skeleton30_bytes (member : r ∈ Key30.rows) {op : Op}
    (found : op ∈ skeleton (layout30 r 0 0)) : op.drawBytes ≤ drawBytes30 :=
  drawBytes_le_of_fits (List.all_eq_true.mp (closed30_of member).2.2.2.2.2.2 op found)

/-- The first group of the fold draw of the root of each row squeezes `drawBytes30` bytes. -/
theorem drawBytes30_max (member : r ∈ Key30.rows) :
    ((skeleton (layout30 r 0 0))[12]?).map Op.drawBytes = some drawBytes30 := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl <;> decide +kernel

end Closed

section Bits

/-- The work bits of each stage of the opening of a row of `key30.aks`, in the order of the
stages: the weights draw of the root, the fold stage and the checks of level 0 with the 23
rounds of Stage 3, the weights draw of level 1, the fold stage and the checks of each level 1 to
6 (with the tensor reduction of the next level from level 3), and the fold stage of the
terminal. -/
def bits30 : List (List ℕ) :=
  [[2],
    9 :: [12, 5, 3] ++ List.replicate 28 3 ++ [1, 1] ++ List.replicate 28 2 ++
      List.replicate 23 2,
    [2],
    8 :: [10, 5, 3] ++ List.replicate 24 2 ++ [1] ++ List.replicate 24 3 ++ [1, 1] ++
      List.replicate 24 2,
    6 :: [8, 5, 3] ++ List.replicate 21 2 ++ [1] ++ List.replicate 21 3 ++ [1, 1] ++
      List.replicate 21 2,
    5 :: [8, 5, 3] ++ List.replicate 19 2 ++ [1] ++ List.replicate 19 3 ++ [1, 1] ++
      List.replicate 19 2 ++ 1 :: List.replicate 18 2,
    2 :: [8, 5, 3] ++ List.replicate 18 3 ++ [2] ++ List.replicate 18 3 ++ [1, 1] ++
      List.replicate 18 2 ++ 1 :: List.replicate 17 2,
    3 :: squaredBits20 17,
    3 :: squaredBits20 17,
    [3]]

/-- The count of the stages of the opening of a row of `key30.aks`: 587. -/
theorem stages30 : (bits30.map List.length).sum = 587 := by decide

theorem bits30_length : bits30.flatten.length = 587 := by decide +kernel

/-- Each work bit count of the opening of `key30.aks` is at most 12. -/
theorem bits30_le_word : ∀ bits ∈ bits30.flatten, bits ≤ 12 := by decide +kernel

/-- Each stage of the opening of `key30.aks` has a work bit or more. -/
theorem bits30_pos : ∀ bits ∈ bits30.flatten, 1 ≤ bits := by decide +kernel

/-- A stage of the opening of `key30.aks` has 12 work bits. -/
theorem bits30_max : 12 ∈ bits30.flatten := by decide +kernel

theorem bits30_ne_zero {k : ℕ} (inside : k < 587) : bits30.flatten.getD k 0 ≠ 0 := by
  have below : k < bits30.flatten.length := by
    rw [bits30_length]
    exact inside
  have member : bits30.flatten.getD k 0 ∈ bits30.flatten := by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem below]
    exact List.getElem_mem below
  exact Nat.ne_of_gt (bits30_pos _ member)

theorem planBits30_w26 : planBits (layout30 Key30.w26 0 0) = bits30.flatten := by decide +kernel

theorem planBits30_w27 : planBits (layout30 Key30.w27 0 0) = bits30.flatten := by decide +kernel

/-- The rule of the planner of the code gives the work bits `bits30` for `layout30` of each row
of `key30.aks`. -/
theorem planBits30 {r : Key30.Row} (member : r ∈ Key30.rows) (zMax rice : ℕ) :
    planBits (layout30 r zMax rice) = bits30.flatten := by
  refine (rfl : planBits (layout30 r zMax rice) = planBits (layout30 r 0 0)).trans ?_
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact planBits30_w26
  · exact planBits30_w27

end Bits

end NightstreamFPrime.Spec.Compression.Akita.Replay
