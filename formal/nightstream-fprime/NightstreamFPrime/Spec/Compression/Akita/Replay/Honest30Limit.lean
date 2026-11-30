import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Table
import NightstreamFPrime.Spec.Compression.Akita.Replay.Path30Needs
import NightstreamFPrime.Spec.Compression.Akita.Replay.Draws30Key
import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeRange

/-! The stages before `limitAt` of the replay of a script of a row of `key30.aks` (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 10.3).

- `stageAt_indices`, `stageAt_erase`, `stageAt_succ`: the stage of an operation from the indices
  of the works. `stageAt_work30`: the work of the stage `k` of a script of `layout30` is in the
  stage `k`.
- `le_limitAt`, `limitAt_le`: the bounds of `limitAt`. `limitAt30_lower`: the draws of the stage
  `k` are before `limitAt k`. `limitAt30_le`: `limitAt k` is not after a reading operation after
  the work of the stage `k`.
- `stateBefore_grows`: the state before `c'` grows the state before `c ≤ c'`, also after a stop.
  `drawnIn_grows`, `getD_grows`, `Draw.value_grows`, `weightsAt30_grows`, `weightsAt30₁_grows`:
  a value of the earlier state is the value of the later state.
- `squeezeOf_append`, `squeezeOf_take`, `drawnAt`: the drawn fold challenges after a run with no
  stop of a list whose first squeeze of the group has the family `G`.
- `draws30_length_ends`, `stage30_window`, `draws30_found`: the draw `j` of the path of the
  level `ℓ` is the stage `first30 ℓ + j`, before `ends30`.
- `windowFits30`, `windows30_of`: closed facts of the skeleton: the squeezes of the fold of each
  level and of the terminal are draws of its fold stage, the work after each fold stage and after
  the two weights stages is not after the `fused.end` of the level, the operation 1876 reads, and
  the field draws of the stages 0 and 86 are the weights.
- `recorded30_size`: after the field draw of the stage `k`, its key has `offset k + count`
  values. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Stages

theorem zipIdx_le {α : Type} : ∀ (l : List α) (n : ℕ) (x : α × ℕ), x ∈ l.zipIdx n → n ≤ x.2
  | [], _, _, member => absurd member List.not_mem_nil
  | a :: l, n, x, member => by
      rw [List.zipIdx_cons, List.mem_cons] at member
      rcases member with rfl | member
      · exact le_rfl
      · exact Nat.le_of_succ_le (zipIdx_le l (n + 1) x member)

/-- The count of the works among the first `c` operations of a list is the count of the indices
of its works below `n + c`, for the indices from `n`. -/
theorem works_take_zipIdx : ∀ (l : List Op) (n c : ℕ),
    ((l.take c).filter isWork).length =
      ((((l.zipIdx n).filter fun x => isWork x.1).map (·.2)).filter
        fun i => decide (i < n + c)).length
  | [], _, _ => by simp
  | a :: l, n, 0 => by
      rw [List.take_zero, List.filter_nil, List.length_nil, Nat.add_zero, eq_comm,
        List.length_eq_zero_iff, List.filter_eq_nil_iff]
      intro i member
      obtain ⟨x, listed, rfl⟩ := List.mem_map.mp member
      have low := zipIdx_le (a :: l) n x (List.mem_filter.mp listed).1
      simp only [decide_eq_true_eq, Nat.not_lt]
      exact low
  | a :: l, n, c + 1 => by
      have step := works_take_zipIdx l (n + 1) c
      rw [show n + 1 + c = n + (c + 1) by omega] at step
      rw [List.take_succ_cons, List.zipIdx_cons]
      cases worked : isWork a
      · simpa [List.filter_cons, worked] using step
      · simpa [List.filter_cons, worked] using step

/-- The stage of the operation `c` is the count of the indices of the works below `c`. -/
theorem stageAt_indices (ops : List Op) (c : ℕ) :
    stageAt ops c =
      (((ops.zipIdx.filter fun x => isWork x.1).map (·.2)).filter
        fun i => decide (i < c)).length := by
  unfold stageAt
  rw [works_take_zipIdx ops 0 c, Nat.zero_add]

/-- The stage does not change under `Op.erase`. -/
theorem stageAt_erase (ops : List Op) (c : ℕ) : stageAt (ops.map Op.erase) c = stageAt ops c := by
  unfold stageAt
  rw [← List.map_take, List.filter_map, List.length_map]
  congr 2
  funext op
  exact isWork_erase op

/-- The stage after the operation `c`: one more after a work. -/
theorem stageAt_succ (ops : List Op) {c : ℕ} {op : Op} (at_ : ops[c]? = some op) :
    stageAt ops (c + 1) = stageAt ops c + if isWork op then 1 else 0 := by
  unfold stageAt
  rw [List.take_add_one, at_, Option.toList_some, List.filter_append, List.length_append]
  cases worked : isWork op <;> simp [worked]

theorem length_filter_range (n k : ℕ) :
    ((List.range n).filter fun j => decide (j < k)).length = min n k := by
  induction n with
  | zero => simp
  | succ n induction =>
      rw [List.range_succ, List.filter_append, List.length_append, induction]
      have single : ([n].filter fun j => decide (j < k)).length = if n < k then 1 else 0 := by
        by_cases below : n < k <;> simp [below]
      rw [single]
      split <;> omega

variable {r : Key30.Row}

/-- The work of the stage `k` of a script of `layout30` is in the stage `k`. -/
theorem stageAt_work30 (member : r ∈ Key30.rows) {ops : List Op}
    (erased : ops.map Op.erase = skeleton (layout30 r 0 0)) {k : ℕ} (inside : k < 587) :
    stageAt ops ((stageTable30 r).work k) = k := by
  rw [← stageAt_erase, erased, stageAt_indices]
  have works : ((skeleton (layout30 r 0 0)).zipIdx.filter fun x => isWork x.1).map (·.2) =
      (List.range 587).map (stageTable30 r).work := (closed30 member).works
  rw [works, List.filter_map, List.length_map]
  have same : (List.range 587).filter
      ((fun i => decide (i < (stageTable30 r).work k)) ∘ (stageTable30 r).work) =
        (List.range 587).filter fun j => decide (j < k) := by
    refine List.filter_congr fun j listed => ?_
    have small := List.mem_range.mp listed
    show decide ((stageTable30 r).work j < (stageTable30 r).work k) = decide (j < k)
    rw [decide_eq_decide]
    constructor
    · intro lt
      by_contra ge
      exact absurd ((closed30 member).work_mono (Nat.le_of_not_lt ge) small) (Nat.not_le.mpr lt)
    · intro lt
      exact (closed30 member).work_lt lt inside
  rw [same, length_filter_range, Nat.min_eq_right (Nat.le_of_lt inside)]

end Stages

section Limit

theorem limitAt_spec (ops : List Op) (k : ℕ) :
    ops.length ≤ limitAt ops k ∨ ∃ op, ops[limitAt ops k]? = some op ∧ op.reads = true ∧
      k < stageAt ops (limitAt ops k) := by
  unfold limitAt
  exact @Nat.find_spec (fun c => ops.length ≤ c ∨ ∃ op, ops[c]? = some op ∧ op.reads = true ∧
    k < stageAt ops c) (Classical.decPred _) ⟨ops.length, Or.inl le_rfl⟩

/-- `limitAt ops k` is not before `c ≤ ops.length` when each reading operation before `c` is in a
stage up to `k`. -/
theorem le_limitAt (ops : List Op) (k : ℕ) {c : ℕ} (inside : c ≤ ops.length)
    (early : ∀ i < c, ∀ op, ops[i]? = some op → op.reads = true → stageAt ops i ≤ k) :
    c ≤ limitAt ops k := by
  by_contra less
  rw [Nat.not_le] at less
  rcases limitAt_spec ops k with long | ⟨op, at_, reading, late⟩
  · omega
  · exact absurd (early _ less op at_ reading) (Nat.not_le.mpr late)

/-- `limitAt ops k` is not after a reading operation of a stage after `k`. -/
theorem limitAt_le (ops : List Op) (k : ℕ) {c : ℕ} {op : Op} (at_ : ops[c]? = some op)
    (reading : op.reads = true) (late : k < stageAt ops c) : limitAt ops k ≤ c := by
  unfold limitAt
  exact @Nat.find_min' _ (Classical.decPred _) _ _ (Or.inr ⟨op, at_, reading, late⟩)

theorem isDraw_reads {op : Op} (draw : isDraw op = true) : op.reads = false := by
  cases op <;> first | rfl | cases draw

variable {r : Key30.Row} {pub : Public}

/-- The operations of a script of `layout30` erase to the skeleton. -/
theorem erased30 {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) :
    pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
  rw [layout] at scripted
  rw [script_erase scripted, skeleton30]

/-- The draws of the stage `k` of a script of `layout30` are before `limitAt k`. -/
theorem limitAt30_lower (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0)) {k : ℕ} (inside : k < 587) :
    (stageTable30 r).work k + 1 + (stageTable30 r).drawCount k ≤ limitAt pub.ops.toList k := by
  have length : pub.ops.toList.length = 1878 := by
    rw [Array.length_toList, size_skeleton erased, skeleton30_length member]
  have last : (stageTable30 r).work 586 + 1 + (stageTable30 r).drawCount 586 ≤ 1877 :=
    ((closed30 member).quietLast (k := 586) (last := 1877) rfl (skeleton30_length member)).1
  refine le_limitAt _ _ ?_ fun i lt op at_ reading => ?_
  · rw [length]
    rcases Nat.lt_or_ge (k + 1) 587 with more | top
    · have quiet := ((closed30 member).quiet more).1
      have mono := (closed30 member).work_mono (j := k + 1) (k := 586) (by omega)
        (Nat.lt_succ_self 586)
      omega
    · obtain rfl : k = 586 := by omega
      omega
  · by_cases before : i ≤ (stageTable30 r).work k
    · exact (stageAt_mono _ before).trans (stageAt_work30 member erased inside).le
    · exfalso
      have window : ∀ x ∈ (pub.ops.zipIdx.toList.take (i + 1)).drop
          ((stageTable30 r).stageIndex pub k + 1), isDraw x.1 = true :=
        (table30 r member).draws_of erased inside
          (show i + 1 ≤ (stageTable30 r).stageIndex pub k + 1 + (stageTable30 r).drawCount k by
            rw [(stageTable30 r).stageIndex_lt pub inside]
            omega)
      have listed : (op, i) ∈ (pub.ops.zipIdx.toList.take (i + 1)).drop
          ((stageTable30 r).stageIndex pub k + 1) := by
        rw [(stageTable30 r).stageIndex_lt pub inside]
        refine List.mem_iff_getElem?.mpr ⟨i - ((stageTable30 r).work k + 1), ?_⟩
        rw [List.getElem?_drop, Nat.add_sub_cancel' (by omega),
          List.getElem?_take_of_lt (Nat.lt_succ_self i), Array.toList_zipIdx,
          List.getElem?_zipIdx, at_]
        simp
      rw [isDraw_reads (window _ listed)] at reading
      cases reading

/-- `limitAt k` of a script of `layout30` is not after a reading operation after the work of the
stage `k`. -/
theorem limitAt30_le (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (bits : (stageTable30 r).Bits pub) {k : ℕ} (inside : k < 587) {c : ℕ}
    (after : (stageTable30 r).work k + 1 ≤ c) {op : Op} (at_ : pub.ops.toList[c]? = some op)
    (reading : op.reads = true) : limitAt pub.ops.toList k ≤ c := by
  refine limitAt_le _ _ at_ reading ?_
  obtain ⟨site, level, worked⟩ := bits k inside
  rw [(stageTable30 r).stageIndex_lt pub inside] at worked
  have succ := stageAt_succ pub.ops.toList (c := (stageTable30 r).work k)
    (by rw [Array.getElem?_toList]; exact worked)
  rw [stageAt_work30 member erased inside] at succ
  have mono := stageAt_mono pub.ops.toList after
  have one : (if isWork (Op.work site level ((stageTable30 r).bits k)) = true then 1 else 0) = 1 :=
    rfl
  rw [one] at succ
  omega

/-- `limitAt k` of a script of `layout30` is not after the work of the stage `k + 1`. -/
theorem limitAt30_next (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (bits : (stageTable30 r).Bits pub) {k : ℕ} (inside : k + 1 < 587) :
    limitAt pub.ops.toList k ≤ (stageTable30 r).work (k + 1) := by
  obtain ⟨site, level, worked⟩ := bits (k + 1) inside
  rw [(stageTable30 r).stageIndex_lt pub inside] at worked
  have at_ : pub.ops.toList[(stageTable30 r).work (k + 1)]? =
      some (.work site level ((stageTable30 r).bits (k + 1))) := by
    rw [Array.getElem?_toList]
    exact worked
  have step : (stageTable30 r).work k + 1 ≤ (stageTable30 r).work (k + 1) :=
    (closed30 member).work_lt (Nat.lt_succ_self k) inside
  refine limitAt30_le member erased bits (Nat.lt_of_succ_lt inside) step at_ ?_
  show (stageTable30 r).bits (k + 1) != 0
  exact bne_iff_ne.mpr ((closed30 member).bits_ne_zero inside)

end Limit

section Grows

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- The state before `c'` grows the state before `c ≤ c'`, also after a stop before `c'`. -/
theorem stateBefore_grows (ops : Array Op) {c c' : ℕ} (le : c ≤ c') :
    ∃ W, Grows W (stateBefore pub proof messages ops c)
      (stateBefore pub proof messages ops c') := by
  have cut : ops.zipIdx.toList.take c' =
      ops.zipIdx.toList.take c ++ (ops.zipIdx.toList.take c').drop c := by
    conv_lhs => rw [← List.take_append_drop c (ops.zipIdx.toList.take c')]
    rw [List.take_take, Nat.min_eq_left le]
  unfold stateBefore
  rw [cut, runFrom_append]
  rcases runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub) with
    ⟨_ | _, s₁⟩
  · exact ⟨[], Grows.refl _ _⟩
  · exact ⟨_, runFrom_grows pub proof messages _ s₁⟩

variable {pub proof messages}

/-- A drawn group of a state is the drawn group of each state that grows it. -/
theorem drawnIn_grows {s s' : Replayer} (grows : s.derived.drawn.toList <+: s'.derived.drawn.toList)
    {level group : ℕ} (nonempty : drawnIn s level group ≠ []) :
    drawnIn s' level group = drawnIn s level group := by
  unfold drawnIn at nonempty ⊢
  rcases found : s.derived.drawn.find? (fun x => x.1 == level && x.2.1 == group) with _ | x
  · rw [found] at nonempty
    exact absurd rfl nonempty
  · rw [find_drawn_grows grows found, found]

theorem getD_grows {α : Type} {l l' : List α} (grows : l <+: l') {i : ℕ} (inside : i < l.length)
    (d : α) : l'.getD i d = l.getD i d := by
  obtain ⟨t, rfl⟩ := grows
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_append_left inside]

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

/-- The challenge of a draw whose values are in the recorded values of a state is the challenge
on each state that grows it. -/
theorem Draw.value_grows {s s' : Replayer} (d : Draw)
    (grows : (recordedIn s d.key).toList <+: (recordedIn s' d.key).toList)
    (inside : d.index + d.count ≤ (recordedIn s d.key).size) : d.value E s' = d.value E s := by
  cases d with
  | one key index =>
      have grows' : (recordedIn s key).toList <+: (recordedIn s' key).toList := grows
      have small : index < (recordedIn s key).toList.length := by
        rw [Array.length_toList]
        exact Nat.lt_of_lt_of_le (Nat.lt_succ_self index) inside
      show (((recordedIn s' key).toList.getD index Ext.zero).into : E) =
        (((recordedIn s key).toList.getD index Ext.zero).into : E)
      rw [getD_grows grows' small]
  | many key count =>
      funext i
      have small : (i : ℕ) < ((recordedIn s key).toList.map (Ext.into (E := E))).length := by
        rw [List.length_map, Array.length_toList]
        exact Nat.lt_of_lt_of_le i.isLt (Nat.le_trans (Nat.le_add_left _ _) inside)
      show ((recordedIn s' key).toList.map (Ext.into (E := E))).getD i 0 =
        ((recordedIn s key).toList.map (Ext.into (E := E))).getD i 0
      exact getD_grows (grows.map _) small 0

/-- The weights of the root on a state with three recorded weights are the weights on each state
that grows it. -/
theorem weightsAt30_grows {s s' : Replayer}
    (grows : (recordedIn s ⟨0, "row_coefficients", none⟩).toList <+:
      (recordedIn s' ⟨0, "row_coefficients", none⟩).toList)
    (inside : 3 ≤ (recordedIn s ⟨0, "row_coefficients", none⟩).size) :
    weightsAt30 s' E = weightsAt30 s E := by
  funext g
  unfold weightsAt30
  rw [Array.getD_eq_getD_getElem?, Array.getD_eq_getD_getElem?, ← Array.getElem?_toList,
    ← Array.getElem?_toList, ← List.getD_eq_getElem?_getD, ← List.getD_eq_getElem?_getD,
    getD_grows grows (by rw [Array.length_toList]; omega)]

/-- `weightsAt30_grows` for the two weights of level 1. -/
theorem weightsAt30₁_grows {s s' : Replayer}
    (grows : (recordedIn s ⟨1, "row_coefficients", none⟩).toList <+:
      (recordedIn s' ⟨1, "row_coefficients", none⟩).toList)
    (inside : 2 ≤ (recordedIn s ⟨1, "row_coefficients", none⟩).size) :
    weightsAt30₁ s' E = weightsAt30₁ s E := by
  funext g
  unfold weightsAt30₁
  rw [Array.getD_eq_getD_getElem?, Array.getD_eq_getD_getElem?, ← Array.getElem?_toList,
    ← Array.getElem?_toList, ← List.getD_eq_getElem?_getD, ← List.getD_eq_getElem?_getD,
    getD_grows grows (by rw [Array.length_toList]; omega)]

end Grows

section Squeeze

theorem squeezeOf_append (level group : ℕ) :
    ∀ l₁ l₂ : List (Op × ℕ),
      squeezeOf level group (l₁ ++ l₂) = (squeezeOf level group l₁).or (squeezeOf level group l₂)
  | [], _ => by simp [squeezeOf]
  | x :: l₁, l₂ => by
      simp only [List.cons_append, squeezeOf, squeezeOf_append level group l₁ l₂, Option.or_assoc]

/-- The first squeeze of a group in the first `c` indexed operations is its first squeeze in the
first `c' ≥ c`. -/
theorem squeezeOf_take {level group : ℕ} {l : List (Op × ℕ)} {c c' : ℕ} (le : c ≤ c')
    {G : FoldGroup} (first : squeezeOf level group (l.take c) = some G) :
    squeezeOf level group (l.take c') = some G := by
  have cut : l.take c' = l.take c ++ (l.take c').drop c := by
    conv_lhs => rw [← List.take_append_drop c (l.take c')]
    rw [List.take_take, Nat.min_eq_left le]
  rw [cut, squeezeOf_append, first]
  rfl

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- On the state of a run with no stop of the first `c` operations, whose first squeeze of the
group `group` of `level` has the family `G`, the drawn challenges of the group are the
challenges `cs` of the sampler on a message, moved by `ambient`. -/
theorem drawnAt {c level group : ℕ} {G : FoldGroup}
    (first : squeezeOf level group (pub.ops.zipIdx.toList.take c) = some G)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) :
    ∃ bytes cs, sample G bytes = some cs ∧
      drawnIn (stateBefore pub proof messages pub.ops c) level group = cs.map (ambient G) := by
  obtain ⟨bytes, drawn⟩ := drawnIn_sampled pub proof messages level group G _ _
    (by simp [channelStart]) first ran
  unfold foldChallenges at drawn
  obtain ⟨cs, sampled, mapped⟩ := Option.map_eq_some_iff.mp drawn
  exact ⟨bytes, cs, sampled, mapped.symm⟩

end Squeeze

section Windows

variable {r : Key30.Row}

/-- The paths of the levels have `ends30 - first30` draws. -/
theorem draws30_length_ends (member : r ∈ Key30.rows) (ℓ : Fin 7) :
    (draws30 r ℓ).length = ends30.getD ℓ 0 - first30 ℓ := by
  have counts : (draws30 r ℓ).length = (drawCounts30 r).getD ℓ 0 := by
    simp [drawCounts30, List.getD_eq_getElem?_getD]
  rw [counts]
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · rw [drawCounts30_w26]
    revert ℓ
    decide
  · rw [drawCounts30_w27]
    revert ℓ
    decide

/-- The check of the kind `.draw ℓ j` of a stage `k`: it is the stage `first30 ℓ + j`, strictly
between the fold stage of the level and `ends30`. -/
def drawWindow30 (k : ℕ) : Bool :=
  match stage30 k with
  | .draw ℓ j => decide (first30 ℓ + j = k ∧ starts30.getD ℓ 0 < k ∧ k < ends30.getD ℓ 0)
  | _ => true

theorem drawWindows30 : ∀ k < 587, drawWindow30 k = true := by
  decide +kernel

/-- A stage `k < 587` of the kind `.draw ℓ j` is the stage `first30 ℓ + j`, strictly between the
fold stage of the level and `ends30`. -/
theorem stage30_window {k : ℕ} (inside : k < 587) {ℓ : Fin 7} {j : ℕ}
    (stage : stage30 k = .draw ℓ j) :
    first30 ℓ + j = k ∧ starts30.getD ℓ 0 < k ∧ k < ends30.getD ℓ 0 := by
  have window := drawWindows30 k inside
  unfold drawWindow30 at window
  rw [stage] at window
  exact of_decide_eq_true window

/-- The draw `j` of the path of the level `ℓ` at a stage `k < 587` of the kind `.draw ℓ j`. -/
theorem draws30_found (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) {ℓ : Fin 7} {j : ℕ}
    (stage : stage30 k = .draw ℓ j) : ∃ d, (draws30 r ℓ)[j]? = some d := by
  obtain ⟨at_, -, below⟩ := stage30_window inside stage
  have length := draws30_length_ends member ℓ
  exact ⟨_, List.getElem?_eq_getElem (by omega)⟩

/-- The index after the draws of the stage `k` of the skeleton of `layout30 r`. -/
abbrev drawEnd30 (r : Key30.Row) (k : ℕ) : ℕ :=
  (stageTable30 r).work k + 1 + (stageTable30 r).drawCount k

/-- The closed facts of the skeleton of `layout30 r` for the readings of the honest prover: the
squeezes of the fold of each level and of the terminal are draws of its fold stage, the work after
each fold stage and after the two weights stages is not after the `fused.end` of the level, the
operation 1876 reads, and the field draws of the stages 0 and 86 are the weights. -/
def windowFits30 (r : Key30.Row) : Prop :=
  (∀ ℓ : Fin 7, drawnShape ((sk30 r).take (drawEnd30 r (starts30.getD ℓ 0))) ℓ
      (fold30 r ℓ).groups = true ∧
    (stageTable30 r).work (starts30.getD ℓ 0 + 1) ≤ fusedIndex (layout30 r 0 0) ℓ) ∧
  squeezeOf 7 0 ((sk30 r).take (drawEnd30 r 586)) = some (layout30 r 0 0).terminal.group ∧
  (stageTable30 r).work 1 ≤ fusedIndex (layout30 r 0 0) 0 ∧
  (stageTable30 r).work 87 ≤ fusedIndex (layout30 r 0 0) 1 ∧
  ((sk30 r)[1876]?.map fun x => x.1.reads) = some true ∧
  (stageTable30 r).fieldDraw 0 = some (⟨0, "row_coefficients", none⟩, 3) ∧
  (stageTable30 r).fieldDraw 86 = some (⟨1, "row_coefficients", none⟩, 2)

instance (r : Key30.Row) : Decidable (windowFits30 r) := by
  unfold windowFits30
  infer_instance

theorem windows30_w26 : windowFits30 Key30.w26 := by decide +kernel

theorem windows30_w27 : windowFits30 Key30.w27 := by decide +kernel

theorem windows30_of (member : r ∈ Key30.rows) : windowFits30 r := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · exact windows30_w26
  · exact windows30_w27

variable {pub : Public}

/-- The first squeeze of each group of the fold of the level `ℓ` before each index from the end of
the draws of its fold stage has the family of the group. -/
theorem squeeze30 (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0)) (ℓ : Fin 7) {g : ℕ}
    {G : FoldGroup} (listed : (fold30 r ℓ).groups[g]? = some G) {c : ℕ}
    (le : drawEnd30 r (starts30.getD ℓ 0) ≤ c) :
    squeezeOf ℓ g (pub.ops.zipIdx.toList.take c) = some G := by
  refine squeezeOf_take le ?_
  rw [← squeezeOf_erase, take_erase erased]
  exact squeezeOf_of_shape ((windows30_of member).1 ℓ).1 listed

/-- `squeeze30` for the group of the terminal. -/
theorem squeeze30L (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0)) {c : ℕ}
    (le : drawEnd30 r 586 ≤ c) :
    squeezeOf 7 0 (pub.ops.zipIdx.toList.take c) = some (layout30 r 0 0).terminal.group := by
  refine squeezeOf_take le ?_
  rw [← squeezeOf_erase, take_erase erased]
  exact (windows30_of member).2.1

/-- The draws of the stage `k` end at `drawEnd30 r k`. -/
theorem drawEnd30_le (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0)) {k : ℕ} (inside : k < 587) :
    drawEnd30 r k ≤ limitAt pub.ops.toList k :=
  limitAt30_lower member erased inside

/-- The operation 1876 of a script of `layout30` reads. -/
theorem reads30_1876 (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0)) :
    ∃ op, pub.ops.toList[1876]? = some op ∧ op.reads = true := by
  have read := (windows30_of member).2.2.2.2.1
  obtain ⟨x, found, reads⟩ := Option.map_eq_some_iff.mp read
  obtain ⟨op, at_, same⟩ := op_of_sk erased found
  refine ⟨op, by rw [Array.getElem?_toList]; exact at_, ?_⟩
  rw [← same] at reads
  cases op <;> first | exact reads | cases reads

/-- `limitAt 586` of a script of `layout30` is before the terminal. -/
theorem limitAt30_last (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0))
    (bits : (stageTable30 r).Bits pub) : limitAt pub.ops.toList 586 ≤ pub.ops.size - 1 := by
  have last : (stageTable30 r).work 586 + 1 + (stageTable30 r).drawCount 586 ≤ 1877 :=
    ((closed30 member).quietLast (k := 586) (last := 1877) rfl (skeleton30_length member)).1
  have drawn := of_decide_eq_true (Bool.and_eq_true_iff.mp (drawFits30_of member
    (k := 586) (by decide))).1
  obtain ⟨op, at_, reading⟩ := reads30_1876 member erased
  have before := limitAt30_le member erased bits (k := 586) (by decide) (by omega) at_ reading
  rw [size_skeleton erased, skeleton30_length member]
  omega

/-- After a run with no stop before `c`, at or after the field draw of the stage `k`, the key of
the draw has the `offset k` values of the draws before it and the `count` values of the draw. -/
theorem recorded30_size (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0)) {proof : ByteArray}
    {messages : Array Message} {k : ℕ} (inside : k < 587) {key : Key} {count : ℕ}
    (draw : (stageTable30 r).fieldDraw k = some (key, count)) {c : ℕ}
    (later : (stageTable30 r).work k + 1 + 1 ≤ c)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ()) :
    (stageTable30 r).offset k + count ≤
      (recordedIn (stateBefore pub proof messages pub.ops c) key).size := by
  have fits := drawFits30_of member inside
  have index : (stageTable30 r).stageIndex pub k = (stageTable30 r).work k :=
    (stageTable30 r).stageIndex_lt pub inside
  have later' : (stageTable30 r).stageIndex pub k + 1 + 1 ≤ c := by
    rw [index]
    exact later
  obtain ⟨before, -, -⟩ := stateBefore_le pub proof messages pub.ops later' ran
  have first := runFrom_take_ok pub proof messages _ ((stageTable30 r).stageIndex pub k + 1) _
    before
  rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at first
  have size : (recordedIn (stateBefore pub proof messages pub.ops
      ((stageTable30 r).stageIndex pub k + 1)) key).size = (stageTable30 r).offset k :=
    (table30 r member).offset_size erased inside fits draw first
  have at_ : pub.ops[(stageTable30 r).stageIndex pub k + 1]? = some (.challenge key count) :=
    (table30 r member).fieldDraw_op erased inside draw
  obtain ⟨stepped, after⟩ := stateBefore_succ pub proof messages pub.ops at_ before
  have grown := step_drawsInto pub proof messages _ _ key _ (c := count)
    (by simp [Op.drawsInto]) stepped
  rw [← after, size] at grown
  obtain ⟨W, grows⟩ := stateBefore_grows pub proof messages pub.ops later'
  have longer := (grows.prefix_ key).length_le
  rw [Array.length_toList, Array.length_toList, grown] at longer
  exact longer

end Windows

end NightstreamFPrime.Spec.Compression.Akita.Replay
