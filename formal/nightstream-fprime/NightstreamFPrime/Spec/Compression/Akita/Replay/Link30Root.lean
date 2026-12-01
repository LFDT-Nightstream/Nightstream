import NightstreamFPrime.Spec.Compression.Akita.Replay.Link30
import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkRoot

/-! The link from the offloaded root to the two groups of level 1 of a row of `key30.aks` on the
replay side (Akita revision `d50f700`, `fold/suffix.rs`; ePrint 2026/1983, revision of
2026-11-23, Section 9 with (136) and Lemma 9.1; `Tier.Offloaded` of `Extract/Groups.lean` and the
second `RootLinked` of `offLinks`, `Extract/OffTower.lean`).

After the root with Stage 3, the code absorbs `point.0` from the recorded `stage3.point` (the
point `ρ_S`), `point.1` from the recorded `fused.point` (the point `r_2`), and `openings` from the
recorded `stage3.prefix_evaluation` and `witness_evaluation` (`s_{ρ_S}` and `v_W`), and draws 2
weights `row_coefficients` of level 1 (`Build.prefix_`, `Build.fold`). The commitment rows of the
group 0 of level 1 are `Public.setupRows`.

- `into_dot_two`: `Σ_i a_i·b_i` for two entries.
- `segments_fit`: the lengths of the segments of a point.
- `stage3Point_before`: the recorded `stage3.point` has the rounds of Stage 3 as its length.
- `stage3In_some`, `offloadRunIn_some`, `stage3In_before`, `offloadRunIn_before`: the claim of
  Stage 3 of the root is the recorded `stage3.point` with the first value of
  `stage3.prefix_evaluation`, the point and the value that level 1 absorbs.
- `key30_offLink_before`: on the state before `c'`, the statement `batchStatementFor` of level 1
  is the folding statement of the claim with the payload of the group 0 from `Public.setupRows`
  and of the group 1 from the words `next_witness` of the root, the weights `ϑ` of
  `row_coefficients`, the target `ϑ_0·s_{ρ_S} + ϑ_1·v_W`, and the points `ρ_S` and `r_2` in
  segments of the lengths of `RootLinked` (`Key30.level₁_points`).
- `verifyProof_key30_offLink`: the same when `runProof` accepts.
- `key30_rootLink_before`: the first `RootLinked`: the statement `batchStatementFor` of the root
  is the folding statement of the claim with the commitments, the points and the values of the 3
  public groups (Akita Section 5.4, (72) with `φ = 1`; `Key30.root_points`).

The premise of Akita Lemma 9.1 ("correct preprocessing") is not a theorem here: no theorem
states that the payload of `Public.setupRows` is the commitment of the setup prefix. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

omit [Fintype E] [DecidableEq E] in
/-- `Σ_i a_i·b_i` for two entries. -/
theorem into_dot_two {a b : Array Ext} (two : a.size = 2) (two' : b.size = 2) :
    ((dot a b).into : E) = ∑ g : Fin 2, (a.getD g Ext.zero).into * (b.getD g Ext.zero).into := by
  rcases a with ⟨_ | ⟨a0, _ | ⟨a1, _ | ⟨a2, l⟩⟩⟩⟩ <;> simp at two
  rcases b with ⟨_ | ⟨b0, _ | ⟨b1, _ | ⟨b2, l⟩⟩⟩⟩ <;> simp at two'
  unfold dot
  rw [← Array.foldl_toList, Array.toList_zip]
  simp [Fin.sum_univ_two, Ext.into_add, Ext.into_mul, Ext.into_zero]

omit [Fintype E] [DecidableEq E] in
/-- The segments `(r_pack, r_tail, r_pos, r_blk)` of a point of `n` coordinates have the lengths
of `RootLinked`, for numbers `k·h_car = 2^a`, `d_car = 2^b`, `M = 2^m` and `B ≤ 2^{n-a-b-m}`. -/
theorem segments_fit (blocks blockLength stride carrier a b m : ℕ) (r : List Ext) {n : ℕ}
    (long : r.length = n) (strided : stride = 2 ^ a) (carried : carrier = 2 ^ b)
    (lengthed : blockLength = 2 ^ m) (fits : a + b + m ≤ n)
    (blocked : blocks ≤ 2 ^ (n - (a + b + m))) :
    blocks ≤ 2 ^ ((r.drop (a + b + m)).map (Ext.into (E := E))).length ∧
      blockLength = 2 ^ (((r.drop (a + b)).take m).map (Ext.into (E := E))).length ∧
      stride = 2 ^ ((r.take a).map (Ext.into (E := E))).length ∧
      carrier = 2 ^ (((r.drop a).take b).map (Ext.into (E := E))).length ∧
      (r.take a).map (Ext.into (E := E)) ++ (((r.drop a).take b).map Ext.into ++
        (((r.drop (a + b)).take m).map Ext.into ++ (r.drop (a + b + m)).map Ext.into)) =
          r.map Ext.into := by
  obtain ⟨packLength, tailLength, positionLength, blockLength'⟩ :=
    point_lengths a b m r (long ▸ fits)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [List.length_map, blockLength', long]
    exact blocked
  · rw [List.length_map, positionLength]
    exact lengthed
  · rw [List.length_map, packLength]
    exact strided
  · rw [List.length_map, tailLength]
    exact carried
  · rw [← List.map_append, ← List.map_append, ← List.map_append, point_segments]

section Proof

variable (pub : Public) (proof : ByteArray) {ops : Array Op}

/-- The recorded `stage3.point` of a level with `ν` rounds of Stage 3 has `ν` coordinates on the
state before `c`, when the run before `c` has no stop. -/
theorem stage3Point_before {messages : Array Message}
    (aligned : ReadsAligned messages ops.zipIdx.toList 0) {c level ν : ℕ}
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    (setupShape : roundsAt (ops.zipIdx.toList.take c) ⟨level, "stage3", none⟩ ν 2 = true) :
    (recordedIn (stateBefore pub proof messages ops c) ⟨level, "stage3.point", none⟩).toList.length
      = ν := by
  obtain ⟨e, shaped⟩ := roundsAt_sound setupShape
  obtain ⟨count, _, points⟩ := rounds_facts pub proof messages _ (channelStart_fresh pub)
    (channelStart_empty pub) _ _ _ _ e shaped (aligned_take messages _ c _ aligned) before
  calc (recordedIn (stateBefore pub proof messages ops c)
        ⟨level, "stage3.point", none⟩).toList.length
      = ((roundsIn (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).2
          ⟨level, "stage3", none⟩).map (·.2)).length := congrArg List.length points.symm
    _ = ν := by rw [List.length_map]; exact count

/-- A result of `stage3In` is the challenges of the rounds of Stage 3 with the recorded
`stage3.prefix_evaluation` (`stage3.rs:62`). -/
theorem stage3In_some {s : Replayer} {level : ℕ} {plan : SetupPlan} {o : List Ext × Ext}
    (found : stage3In s level plan = some o) :
    o = ((roundsIn s ⟨level, "stage3", none⟩).map (·.2),
      firstIn s ⟨level, "stage3.prefix_evaluation", none⟩) := by
  unfold stage3In stage3Run at found
  split at found
  · rw [plainRun_point] at found
    exact (Option.some.inj found).symm
  · cases found

/-- The second claim of a result of `offloadRunIn` is the challenges of the rounds of Stage 3 with
the recorded `stage3.prefix_evaluation`. -/
theorem offloadRunIn_some {s : Replayer} {level : ℕ} {F : Fold} {plan : SetupPlan}
    {o : (List Ext × Ext) × (List Ext × Ext)} (found : offloadRunIn pub s level F plan = some o) :
    o.2 = ((roundsIn s ⟨level, "stage3", none⟩).map (·.2),
      firstIn s ⟨level, "stage3.prefix_evaluation", none⟩) := by
  unfold offloadRunIn at found
  obtain ⟨setup, -, found⟩ := Option.bind_eq_some_iff.mp found
  rw [offloadRun_if] at found
  split at found
  · obtain ⟨c, -, found⟩ := Option.bind_eq_some_iff.mp found
    obtain ⟨o', ran, rfl⟩ := Option.map_eq_some_iff.mp found
    unfold stage3Run at ran
    split at ran
    · rw [plainRun_point] at ran
      exact (Option.some.inj ran).symm
    · cases ran
  · cases found

/-- The claim of Stage 3 of `Tier.Offloaded` on the replay (Akita (136)): on the state before `c`,
after a run with no stop and the `ν` rounds of Stage 3, a result of `stage3In` is the recorded
`stage3.point` with the first value of `stage3.prefix_evaluation`. -/
theorem stage3In_before {messages : Array Message}
    (aligned : ReadsAligned messages ops.zipIdx.toList 0) {c level ν : ℕ}
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    (setupShape : roundsAt (ops.zipIdx.toList.take c) ⟨level, "stage3", none⟩ ν 2 = true)
    {plan : SetupPlan} {o : List Ext × Ext}
    (found : stage3In (stateBefore pub proof messages ops c) level plan = some o) :
    o = ((recordedIn (stateBefore pub proof messages ops c) ⟨level, "stage3.point", none⟩).toList,
      firstIn (stateBefore pub proof messages ops c) ⟨level, "stage3.prefix_evaluation", none⟩) := by
  obtain ⟨e, shaped⟩ := roundsAt_sound setupShape
  obtain ⟨-, -, points⟩ := rounds_facts pub proof messages _ (channelStart_fresh pub)
    (channelStart_empty pub) _ _ _ _ e shaped (aligned_take messages _ c _ aligned) before
  exact (stage3In_some found).trans (Prod.ext points rfl)

/-- `stage3In_before` for the second claim of a result of `offloadRunIn`. -/
theorem offloadRunIn_before {messages : Array Message}
    (aligned : ReadsAligned messages ops.zipIdx.toList 0) {c level ν : ℕ}
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    (setupShape : roundsAt (ops.zipIdx.toList.take c) ⟨level, "stage3", none⟩ ν 2 = true)
    {F : Fold} {plan : SetupPlan} {o : (List Ext × Ext) × (List Ext × Ext)}
    (found : offloadRunIn pub (stateBefore pub proof messages ops c) level F plan = some o) :
    o.2 = ((recordedIn (stateBefore pub proof messages ops c)
        ⟨level, "stage3.point", none⟩).toList,
      firstIn (stateBefore pub proof messages ops c) ⟨level, "stage3.prefix_evaluation", none⟩) := by
  obtain ⟨e, shaped⟩ := roundsAt_sound setupShape
  obtain ⟨-, -, points⟩ := rounds_facts pub proof messages _ (channelStart_fresh pub)
    (channelStart_empty pub) _ _ _ _ e shaped (aligned_take messages _ c _ aligned) before
  exact (offloadRunIn_some pub found).trans (Prod.ext points rfl)

omit [Fintype E] [DecidableEq E] in
/-- `Tier.Offloaded` and the second `RootLinked` for a row of `key30.aks` on the replay (Akita
(136)), when the run before `c'` has no stop: the root with Stage 3 ends at `c`, and level 1
absorbs `point.0` at `p₀` from `stage3.point`, `point.1` at `p₁` from `fused.point` and `openings`
at `o` from `stage3.prefix_evaluation` and `witness_evaluation`, and draws 2 weights
`row_coefficients` before `c'`. On the state before `c'` the statement `batchStatementFor` of
level 1 is the folding statement of the claim with the payload of the group 0 from
`Public.setupRows`, the payload of the group 1 from the words `next_witness` of the root, the
weights `ϑ_g`, the target `ϑ_0·s_{ρ_S} + ϑ_1·v_W`, and the points `ρ_S` and `r_2` of the root as
`Point.ofSegments` of their segments `(r_pack, r_tail, r_pos, r_blk)`. -/
theorem key30_offLink_before {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    {messages : Array Message} (aligned : ReadsAligned messages ops.zipIdx.toList 0)
    {c p₀ p₁ o c' : ℕ} {G F : Fold}
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c') (channelStart pub)).1 =
      .ok ())
    (root : (layout30 r zMax rice).folds[0]? = some G)
    (game : gameShape (ops.zipIdx.toList.take c) 0 G = true)
    (setupShape : roundsAt (ops.zipIdx.toList.take c) ⟨0, "stage3", none⟩ Key30.setupVars 2 =
      true)
    (prefixOne : extsCount ⟨0, "stage3.prefix_evaluation", none⟩ (ops.zipIdx.toList.take c) =
      some 1)
    (valueOne : extsCount ⟨0, "witness_evaluation", none⟩ (ops.zipIdx.toList.take c) = some 1)
    (fold : (layout30 r zMax rice).folds[1]? = some F)
    (weights : drawnCount ⟨1, "row_coefficients", none⟩ (ops.zipIdx.toList.take c') = some 2)
    (setupAt : ops[p₀]? = some (.absorb ⟨1, "point.0", none⟩
      (.recorded [⟨0, "stage3.point", none⟩])))
    (pointAt : ops[p₁]? = some (.absorb ⟨1, "point.1", none⟩
      (.recorded [⟨0, "fused.point", none⟩])))
    (openingsAt : ops[o]? = some (.absorb ⟨1, "openings", none⟩
      (.recorded [⟨0, "stage3.prefix_evaluation", none⟩, ⟨0, "witness_evaluation", none⟩])))
    (setupBefore : c ≤ p₀) (pointBefore : c ≤ p₁) (openingsBefore : c ≤ o)
    (setupAfter : p₀ + 1 ≤ c') (pointAfter : p₁ + 1 ≤ c') (openingsAfter : o + 1 ≤ c')
    (setupHeld : frees ((ops.zipIdx.toList.take p₀).drop c) [⟨0, "stage3.point", none⟩] [] =
      true)
    (pointHeld : frees ((ops.zipIdx.toList.take p₁).drop c) [⟨0, "fused.point", none⟩] [] = true)
    (openingsHeld : frees ((ops.zipIdx.toList.take o).drop c)
      [⟨0, "stage3.prefix_evaluation", none⟩, ⟨0, "witness_evaluation", none⟩] [] = true)
    (setupFresh : frees (ops.zipIdx.toList.take p₀) [⟨1, "point.0", none⟩] [] = true)
    (pointFresh : frees (ops.zipIdx.toList.take p₁) [⟨1, "point.1", none⟩] [] = true)
    (openingsFresh : frees (ops.zipIdx.toList.take o) [⟨1, "openings", none⟩] [] = true)
    (setupKept : frees ((ops.zipIdx.toList.take c').drop (p₀ + 1)) [⟨1, "point.0", none⟩] [] =
      true)
    (pointKept : frees ((ops.zipIdx.toList.take c').drop (p₁ + 1)) [⟨1, "point.1", none⟩] [] =
      true)
    (openingsKept : frees ((ops.zipIdx.toList.take c').drop (o + 1)) [⟨1, "openings", none⟩] [] =
      true)
    (setup : Array Fq) :
    let s := stateBefore pub proof messages ops c
    let s' := stateBefore pub proof messages ops c'
    let ϑ := fun g : Fin 2 =>
      (((recordedIn s' ⟨1, "row_coefficients", none⟩).getD g Ext.zero).into : E)
    let v := fun g : Fin 2 => ((![firstIn s ⟨0, "stage3.prefix_evaluation", none⟩,
      firstIn s ⟨0, "witness_evaluation", none⟩] g).into : E)
    let ρ := fun g : Fin 2 => ![(recordedIn s ⟨0, "stage3.point", none⟩).toList,
      (recordedIn s ⟨0, "fused.point", none⟩).toList] g
    let a := fun g => Nat.log 2 ((Key30.level₁ r).opening g).stride
    let b := fun g => Nat.log 2 ((Key30.level₁ r).opening g).carrierDegree
    let m := fun g => Nat.log 2 ((Key30.level₁ r).shape g).blockLength
    let pack := fun g => ((ρ g).take (a g)).map (Ext.into (E := E))
    let tail := fun g => (((ρ g).drop (a g)).take (b g)).map (Ext.into (E := E))
    let position := fun g => (((ρ g).drop (a g + b g)).take (m g)).map (Ext.into (E := E))
    let block := fun g => ((ρ g).drop (a g + b g + m g)).map (Ext.into (E := E))
    (∀ g, ((Key30.level₁ r).shape g).blocks ≤ 2 ^ (block g).length ∧
      ((Key30.level₁ r).shape g).blockLength = 2 ^ (position g).length ∧
      ((Key30.level₁ r).opening g).stride = 2 ^ (pack g).length ∧
      (Key30.level₁ r).carrierDegree g = 2 ^ (tail g).length ∧
      pack g ++ (tail g ++ (position g ++ block g)) = (ρ g).map Ext.into) ∧
      batchStatementFor (E := E) (Key30.level₁ r) setup (claimPointIn s' 1) (dataIn pub s' 1)
          key30Source₁ (rowsIn s' 1 F) (claimsIn s' 1 F) =
        (⟨fun g => payloadOf ((Key30.level₁ r).shape g).chain _ _
            (![pub.setupRows, (s'.fields.get? ⟨0, "next_witness", none⟩).getD #[]] g),
          payloadOf (Key30.level₁ r).chain _ _
            ((s'.fields.get? ⟨1, "opening_payload", none⟩).getD #[]),
          fun g => Point.ofSegments ((Key30.level₁ r).opening g) (block g) (position g) (pack g)
            (tail g),
          ϑ, ∑ g, ϑ g * v g⟩ : (Key30.level₁ r).Claim E).statement
          (batchStatementFor (E := E) (Key30.level₁ r) setup (claimPointIn s' 1)
            (dataIn pub s' 1) key30Source₁ (rowsIn s' 1 F) (claimsIn s' 1 F)).key
          (batchStatementFor (E := E) (Key30.level₁ r) setup (claimPointIn s' 1)
            (dataIn pub s' 1) key30Source₁ (rowsIn s' 1 F) (claimsIn s' 1 F)).openKey := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, grouped, plain⟩ := layout30_level1 member fold
  have many : F.groups.length = 2 := by rw [grouped]; rfl
  have cLe : c ≤ c' := le_trans setupBefore (Nat.le_of_succ_le setupAfter)
  have ranC := before_le pub proof messages cLe before
  have vars : (recordedIn (stateBefore pub proof messages ops c)
      ⟨0, "fused.point", none⟩).toList.length = Key30.rootVars :=
    (fusedPoint_before pub proof aligned ranC game).trans (key30Root_fields member root).1
  have setupVars := stage3Point_before pub proof aligned ranC setupShape
  have sizeOf : ∀ key, extsCount key (ops.zipIdx.toList.take c) = some 1 →
      (recordedIn (stateBefore pub proof messages ops c) key).size = 1 := fun key count => by
    unfold stateBefore
    rw [size_extsCount pub proof messages _ _ _ count (aligned_take messages _ c _ aligned) ranC,
      channelStart_fresh]
    rfl
  have coefficients : (recordedIn (stateBefore pub proof messages ops c')
      ⟨1, "row_coefficients", none⟩).size = 2 := by
    unfold stateBefore
    rw [size_drawnCount pub proof messages _ _ _ weights before, channelStart_fresh]
    rfl
  have point₀ := absorbed_before pub proof setupAt (before_le pub proof messages setupAfter before)
    setupFresh setupAfter setupKept
  have point₁ := absorbed_before pub proof pointAt (before_le pub proof messages pointAfter before)
    pointFresh pointAfter pointKept
  have openings := recorded_before pub proof openingsAt
    (before_le pub proof messages openingsAfter before)
    (fun s => [(⟨0, "stage3.prefix_evaluation", none⟩ : Key),
      ⟨0, "witness_evaluation", none⟩].foldl (fun out k => out ++ recordedIn s k) #[])
    (fun s => (step_absorb_recorded pub proof messages o _ _ s).2) openingsFresh openingsAfter
    openingsKept
  obtain ⟨setupFrame, -⟩ := stateBefore_frees pub proof messages setupBefore setupHeld
  obtain ⟨pointFrame, -⟩ := stateBefore_frees pub proof messages pointBefore pointHeld
  obtain ⟨openingsFrame, -⟩ := stateBefore_frees pub proof messages openingsBefore openingsHeld
  rw [(setupFrame _ List.mem_cons_self).1] at point₀
  rw [(pointFrame _ List.mem_cons_self).1] at point₁
  have opened : recordedIn (stateBefore pub proof messages ops c') ⟨1, "openings", none⟩ =
      #[firstIn (stateBefore pub proof messages ops c) ⟨0, "stage3.prefix_evaluation", none⟩,
        firstIn (stateBefore pub proof messages ops c) ⟨0, "witness_evaluation", none⟩] := by
    rw [openings]
    simp only [List.foldl_cons, List.foldl_nil, Array.empty_append]
    rw [(openingsFrame _ List.mem_cons_self).1,
      (openingsFrame ⟨0, "witness_evaluation", none⟩ (by simp)).1]
    apply Array.toList_inj.mp
    rw [Array.toList_append, toList_firstIn _ _ (sizeOf _ prefixOne),
      toList_firstIn _ _ (sizeOf _ valueOne)]
    rfl
  have rows : rowsIn (stateBefore pub proof messages ops c') 1 F =
      recordedIn (stateBefore pub proof messages ops c') ⟨1, "row_coefficients", none⟩ := by
    simp [rowsIn, many]
  have claims : claimsIn (stateBefore pub proof messages ops c') 1 F =
      #[firstIn (stateBefore pub proof messages ops c) ⟨0, "stage3.prefix_evaluation", none⟩,
        firstIn (stateBefore pub proof messages ops c) ⟨0, "witness_evaluation", none⟩] := by
    simp only [claimsIn, plain, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
    exact opened
  have claimed : ∀ g : Fin 2, claimPointIn (stateBefore pub proof messages ops c') 1 g =
      ![(recordedIn (stateBefore pub proof messages ops c) ⟨0, "stage3.point", none⟩).toList,
        (recordedIn (stateBefore pub proof messages ops c) ⟨0, "fused.point", none⟩).toList]
          g := fun g => by
    unfold claimPointIn
    rw [ite_eq_right (by decide : ¬(1 = 0))]
    fin_cases g
    · exact congrArg Array.toList point₀
    · exact congrArg Array.toList point₁
  refine ⟨fun g => ?_, ?_⟩
  · dsimp only
    simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
    rcases member with rfl | rfl <;> fin_cases g
    · exact segments_fit _ _ _ _ _ _ _ _ setupVars (by decide) (by decide) (by decide)
        (by decide) (by decide)
    · exact segments_fit _ _ _ _ _ _ _ _ vars (by decide) (by decide) (by decide) (by decide)
        (by decide)
    · exact segments_fit _ _ _ _ _ _ _ _ setupVars (by decide) (by decide) (by decide)
        (by decide) (by decide)
    · exact segments_fit _ _ _ _ _ _ _ _ vars (by decide) (by decide) (by decide) (by decide)
        (by decide)
  · dsimp only
    have runs : ∀ g : Fin 2, dataIn pub (stateBefore pub proof messages ops c') 1
        (groupRun (fun k => (Key30.level₁ r).shape (groupOrder 2 k)) (Key30.level₁ r).openRank
          (Key30.level₁ r).chain key30Source₁ ((groupOrder 2).symm g)) =
        ![pub.setupRows, ((stateBefore pub proof messages ops c').fields.get?
          ⟨0, "next_witness", none⟩).getD #[]] g := fun g => by
      have source : (groupRun (fun k => (Key30.level₁ r).shape (groupOrder 2 k))
          (Key30.level₁ r).openRank (Key30.level₁ r).chain key30Source₁
            ((groupOrder 2).symm g)).source = key30Source₁ ((groupOrder 2).symm g) := by
        unfold groupRun
        rw [pathRun_source]
      fin_cases g
      · unfold dataIn
        rw [source]
        rfl
      · exact dataIn_witness pub _ 0 (source.trans rfl)
    have payload : dataIn pub (stateBefore pub proof messages ops c') 1
        (openRun (fun k => (Key30.level₁ r).shape (groupOrder 2 k)) (Key30.level₁ r).openRank
          (Key30.level₁ r).openDegree (Key30.level₁ r).chain) =
        ((stateBefore pub proof messages ops c').fields.get? ⟨1, "opening_payload", none⟩).getD #[] :=
      dataIn_payload pub _ 1 (pathRun_source _ _ _ _ _ _)
    have value : ((dot (recordedIn (stateBefore pub proof messages ops c')
        ⟨1, "row_coefficients", none⟩)
        #[firstIn (stateBefore pub proof messages ops c) ⟨0, "stage3.prefix_evaluation", none⟩,
          firstIn (stateBefore pub proof messages ops c) ⟨0, "witness_evaluation", none⟩]).into :
            E) =
        ∑ g : Fin 2, ((recordedIn (stateBefore pub proof messages ops c')
          ⟨1, "row_coefficients", none⟩).getD g Ext.zero).into *
          (![firstIn (stateBefore pub proof messages ops c)
              ⟨0, "stage3.prefix_evaluation", none⟩,
            firstIn (stateBefore pub proof messages ops c) ⟨0, "witness_evaluation", none⟩]
              g).into := by
      rw [into_dot_two coefficients rfl]
      refine Finset.sum_congr rfl fun g _ => ?_
      fin_cases g <;> rfl
    unfold batchStatementFor
    simp only [rows, claims, claimed, runs, payload, value]
    rfl

omit [Fintype E] [DecidableEq E] in
/-- `Tier.Offloaded` and the second `RootLinked` for a row of `key30.aks` on the replay (Akita
(136)): when `runProof` accepts, on the state before `c'` the statement `batchStatementFor` of
level 1 is the folding statement of the claim with the payload of the group 0 from
`Public.setupRows`, the payload of the group 1 from the words `next_witness` of the root, the
weights `ϑ_g` of `row_coefficients`, the target `ϑ_0·s_{ρ_S} + ϑ_1·v_W`, and the points `ρ_S` and
`r_2` of the root in segments of the lengths of `RootLinked`. -/
theorem verifyProof_key30_offLink {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (scripted : script pub.layout pub.plan = .ok ops)
    (ends : endsFit ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest)) {c p₀ p₁ o c' : ℕ} {G F : Fold}
    (root : (layout30 r zMax rice).folds[0]? = some G)
    (game : gameShape (ops.zipIdx.toList.take c) 0 G = true)
    (setupShape : roundsAt (ops.zipIdx.toList.take c) ⟨0, "stage3", none⟩ Key30.setupVars 2 =
      true)
    (prefixOne : extsCount ⟨0, "stage3.prefix_evaluation", none⟩ (ops.zipIdx.toList.take c) =
      some 1)
    (valueOne : extsCount ⟨0, "witness_evaluation", none⟩ (ops.zipIdx.toList.take c) = some 1)
    (fold : (layout30 r zMax rice).folds[1]? = some F)
    (weights : drawnCount ⟨1, "row_coefficients", none⟩ (ops.zipIdx.toList.take c') = some 2)
    (setupAt : ops[p₀]? = some (.absorb ⟨1, "point.0", none⟩
      (.recorded [⟨0, "stage3.point", none⟩])))
    (pointAt : ops[p₁]? = some (.absorb ⟨1, "point.1", none⟩
      (.recorded [⟨0, "fused.point", none⟩])))
    (openingsAt : ops[o]? = some (.absorb ⟨1, "openings", none⟩
      (.recorded [⟨0, "stage3.prefix_evaluation", none⟩, ⟨0, "witness_evaluation", none⟩])))
    (setupBefore : c ≤ p₀) (pointBefore : c ≤ p₁) (openingsBefore : c ≤ o)
    (setupAfter : p₀ + 1 ≤ c') (pointAfter : p₁ + 1 ≤ c') (openingsAfter : o + 1 ≤ c')
    (setupHeld : frees ((ops.zipIdx.toList.take p₀).drop c) [⟨0, "stage3.point", none⟩] [] =
      true)
    (pointHeld : frees ((ops.zipIdx.toList.take p₁).drop c) [⟨0, "fused.point", none⟩] [] = true)
    (openingsHeld : frees ((ops.zipIdx.toList.take o).drop c)
      [⟨0, "stage3.prefix_evaluation", none⟩, ⟨0, "witness_evaluation", none⟩] [] = true)
    (setupFresh : frees (ops.zipIdx.toList.take p₀) [⟨1, "point.0", none⟩] [] = true)
    (pointFresh : frees (ops.zipIdx.toList.take p₁) [⟨1, "point.1", none⟩] [] = true)
    (openingsFresh : frees (ops.zipIdx.toList.take o) [⟨1, "openings", none⟩] [] = true)
    (setupKept : frees ((ops.zipIdx.toList.take c').drop (p₀ + 1)) [⟨1, "point.0", none⟩] [] =
      true)
    (pointKept : frees ((ops.zipIdx.toList.take c').drop (p₁ + 1)) [⟨1, "point.1", none⟩] [] =
      true)
    (openingsKept : frees ((ops.zipIdx.toList.take c').drop (o + 1)) [⟨1, "openings", none⟩] [] =
      true)
    (setup : Array Fq) :
    let s := stateBefore pub proof messages ops c
    let s' := stateBefore pub proof messages ops c'
    let ϑ := fun g : Fin 2 =>
      (((recordedIn s' ⟨1, "row_coefficients", none⟩).getD g Ext.zero).into : E)
    let v := fun g : Fin 2 => ((![firstIn s ⟨0, "stage3.prefix_evaluation", none⟩,
      firstIn s ⟨0, "witness_evaluation", none⟩] g).into : E)
    let ρ := fun g : Fin 2 => ![(recordedIn s ⟨0, "stage3.point", none⟩).toList,
      (recordedIn s ⟨0, "fused.point", none⟩).toList] g
    let a := fun g => Nat.log 2 ((Key30.level₁ r).opening g).stride
    let b := fun g => Nat.log 2 ((Key30.level₁ r).opening g).carrierDegree
    let m := fun g => Nat.log 2 ((Key30.level₁ r).shape g).blockLength
    let pack := fun g => ((ρ g).take (a g)).map (Ext.into (E := E))
    let tail := fun g => (((ρ g).drop (a g)).take (b g)).map (Ext.into (E := E))
    let position := fun g => (((ρ g).drop (a g + b g)).take (m g)).map (Ext.into (E := E))
    let block := fun g => ((ρ g).drop (a g + b g + m g)).map (Ext.into (E := E))
    (∀ g, ((Key30.level₁ r).shape g).blocks ≤ 2 ^ (block g).length ∧
      ((Key30.level₁ r).shape g).blockLength = 2 ^ (position g).length ∧
      ((Key30.level₁ r).opening g).stride = 2 ^ (pack g).length ∧
      (Key30.level₁ r).carrierDegree g = 2 ^ (tail g).length ∧
      pack g ++ (tail g ++ (position g ++ block g)) = (ρ g).map Ext.into) ∧
      batchStatementFor (E := E) (Key30.level₁ r) setup (claimPointIn s' 1) (dataIn pub s' 1)
          key30Source₁ (rowsIn s' 1 F) (claimsIn s' 1 F) =
        (⟨fun g => payloadOf ((Key30.level₁ r).shape g).chain _ _
            (![pub.setupRows, (s'.fields.get? ⟨0, "next_witness", none⟩).getD #[]] g),
          payloadOf (Key30.level₁ r).chain _ _
            ((s'.fields.get? ⟨1, "opening_payload", none⟩).getD #[]),
          fun g => Point.ofSegments ((Key30.level₁ r).opening g) (block g) (position g) (pack g)
            (tail g),
          ϑ, ∑ g, ϑ g * v g⟩ : (Key30.level₁ r).Claim E).statement
          (batchStatementFor (E := E) (Key30.level₁ r) setup (claimPointIn s' 1)
            (dataIn pub s' 1) key30Source₁ (rowsIn s' 1 F) (claimsIn s' 1 F)).key
          (batchStatementFor (E := E) (Key30.level₁ r) setup (claimPointIn s' 1)
            (dataIn pub s' 1) key30Source₁ (rowsIn s' 1 F) (claimsIn s' 1 F)).openKey :=
  key30_offLink_before pub proof member (decode_aligned decoded)
    (before_of_replay pub proof messages
      (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2 _)
    root game setupShape prefixOne valueOne fold weights setupAt pointAt openingsAt setupBefore
    pointBefore openingsBefore setupAfter pointAfter openingsAfter setupHeld pointHeld
    openingsHeld setupFresh pointFresh openingsFresh setupKept pointKept openingsKept setup

omit [Fintype E] [DecidableEq E] in
/-- `RootLinked` for the root of a row of `key30.aks` on the replay (Akita Section 5.4, (72) with
`φ = 1`), when the run before the `fused.end` of the root at `c` has no stop: the statement
`batchStatementFor` of the root on the state before `c` is the folding statement of the claim with
the payload of each group `g` from the commitment of the public group `g`, the opening payload of
the root, the weights `ϑ_g` of `row_coefficients`, the target `Σ_g ϑ_g·v_g` and the point of each
group as `Point.ofSegments` of the segments of the point of the public group `g`. `points` and
`values`: the point of each public group has `30`, `r.vars` and `26` coordinates, and the public
groups have three values. -/
theorem key30_rootLink_before {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    {messages : Array Message} {c o : ℕ} {F : Fold}
    (before : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    (root : (layout30 r zMax rice).folds[0]? = some F)
    (weights : drawnCount ⟨0, "row_coefficients", none⟩ (ops.zipIdx.toList.take c) = some 3)
    (p : Fin 3 → ℕ)
    (pointAt : ∀ g : Fin 3,
      ops[p g]? = some (.absorb ⟨0, s!"root.point.{g.val}", none⟩ (.point g.val)))
    (pointFresh : ∀ g : Fin 3,
      frees (ops.zipIdx.toList.take (p g)) [⟨0, s!"root.point.{g.val}", none⟩] [] = true)
    (pointAfter : ∀ g, p g + 1 ≤ c)
    (pointKept : ∀ g : Fin 3, frees ((ops.zipIdx.toList.take c).drop (p g + 1))
      [⟨0, s!"root.point.{g.val}", none⟩] [] = true)
    (openingsAt : ops[o]? = some (.absorb ⟨0, "openings", none⟩ .values))
    (openingsFresh : frees (ops.zipIdx.toList.take o) [⟨0, "openings", none⟩] [] = true)
    (openingsAfter : o + 1 ≤ c)
    (openingsKept : frees ((ops.zipIdx.toList.take c).drop (o + 1)) [⟨0, "openings", none⟩] [] =
      true)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3) (setup : Array Fq) :
    let s := stateBefore pub proof messages ops c
    let ϑ := fun g : Fin 3 =>
      (((recordedIn s ⟨0, "row_coefficients", none⟩).getD g Ext.zero).into : E)
    let v := fun g : Fin 3 => (((pub.groups.flatMap (·.value)).getD g Ext.zero).into : E)
    let ρ := fun g : Fin 3 => ((pub.groups[g.val]?.map (·.point)).getD #[]).toList
    let a := fun g => Nat.log 2 ((Key30.root r).opening g).stride
    let b := fun g => Nat.log 2 ((Key30.root r).opening g).carrierDegree
    let m := fun g => Nat.log 2 ((Key30.root r).shape g).blockLength
    let pack := fun g => ((ρ g).take (a g)).map (Ext.into (E := E))
    let tail := fun g => (((ρ g).drop (a g)).take (b g)).map (Ext.into (E := E))
    let position := fun g => (((ρ g).drop (a g + b g)).take (m g)).map (Ext.into (E := E))
    let block := fun g => ((ρ g).drop (a g + b g + m g)).map (Ext.into (E := E))
    let run := fun g => groupRun (fun k => (Key30.root r).shape (groupOrder 3 k))
      (Key30.root r).openRank (Key30.root r).chain (fun k => .root (groupOrder 3 k).val)
      ((groupOrder 3).symm g)
    (∀ g, ((Key30.root r).shape g).blocks ≤ 2 ^ (block g).length ∧
      ((Key30.root r).shape g).blockLength = 2 ^ (position g).length ∧
      ((Key30.root r).opening g).stride = 2 ^ (pack g).length ∧
      (Key30.root r).carrierDegree g = 2 ^ (tail g).length ∧
      pack g ++ (tail g ++ (position g ++ block g)) = (ρ g).map Ext.into) ∧
      batchStatementFor (E := E) (Key30.root r) setup (claimPointIn s 0) (dataIn pub s 0)
          (fun k => .root (groupOrder 3 k).val) (rowsIn s 0 F) (claimsIn s 0 F) =
        (⟨fun g => payloadOf ((Key30.root r).shape g).chain _ _
            (commitmentRows ((pub.groups[g.val]?.map (·.commitment)).getD .empty)
              ((run g).degree * (run g).count)),
          payloadOf (Key30.root r).chain _ _
            ((s.fields.get? ⟨0, "opening_payload", none⟩).getD #[]),
          fun g => Point.ofSegments ((Key30.root r).opening g) (block g) (position g) (pack g)
            (tail g),
          ϑ, ∑ g, ϑ g * v g⟩ : (Key30.root r).Claim E).statement
          (batchStatementFor (E := E) (Key30.root r) setup (claimPointIn s 0) (dataIn pub s 0)
            (fun k => .root (groupOrder 3 k).val) (rowsIn s 0 F) (claimsIn s 0 F)).key
          (batchStatementFor (E := E) (Key30.root r) setup (claimPointIn s 0) (dataIn pub s 0)
            (fun k => .root (groupOrder 3 k).val) (rowsIn s 0 F) (claimsIn s 0 F)).openKey := by
  have many : F.groups.length = 3 := by
    rw [(key30Root_fields member root).2.2.2.2.2.2.2.2.1]
    rfl
  have plain : F.trace = none := by
    have at0 := root
    rw [folds30] at at0
    simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
    rcases member with rfl | rfl <;> exact foldAt_field at0 Fold.trace rfl
  have coefficients : (recordedIn (stateBefore pub proof messages ops c)
      ⟨0, "row_coefficients", none⟩).size = 3 := by
    unfold stateBefore
    rw [size_drawnCount pub proof messages _ _ _ weights before, channelStart_fresh]
    rfl
  have openings := recorded_before pub proof openingsAt
    (before_le pub proof messages openingsAfter before) (fun _ => pub.groups.flatMap (·.value))
    (fun s => step_absorb_values pub proof messages o _ s) openingsFresh openingsAfter openingsKept
  have point := fun g : Fin 3 => recorded_before pub proof (pointAt g)
    (before_le pub proof messages (pointAfter g) before)
    (fun _ => (pub.groups[g.val]?.map (·.point)).getD #[])
    (fun s => step_absorb_point pub proof messages (p g) _ g.val s) (pointFresh g) (pointAfter g)
    (pointKept g)
  have rows : rowsIn (stateBefore pub proof messages ops c) 0 F =
      recordedIn (stateBefore pub proof messages ops c) ⟨0, "row_coefficients", none⟩ := by
    simp [rowsIn, many]
  have claims : claimsIn (stateBefore pub proof messages ops c) 0 F =
      pub.groups.flatMap (·.value) := by
    simp only [claimsIn, plain, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
    exact openings
  have claimed : ∀ g : Fin 3, claimPointIn (stateBefore pub proof messages ops c) 0 g =
      ((pub.groups[g.val]?.map (·.point)).getD #[]).toList := fun g => by
    unfold claimPointIn
    rw [ite_eq_left rfl, point g]
  refine ⟨fun g => ?_, ?_⟩
  · have sized : ((pub.groups[g.val]?.map (·.point)).getD #[]).toList.length =
        ![30, r.vars, 26] g := by
      rw [Array.length_toList]
      exact points g
    dsimp only
    simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
    rcases member with rfl | rfl <;> fin_cases g <;>
      exact segments_fit _ _ _ _ _ _ _ _ sized (by decide) (by decide) (by decide) (by decide)
        (by decide)
  · dsimp only
    have runs : ∀ g : Fin 3, dataIn pub (stateBefore pub proof messages ops c) 0
        (groupRun (fun k => (Key30.root r).shape (groupOrder 3 k)) (Key30.root r).openRank
          (Key30.root r).chain (fun k => .root (groupOrder 3 k).val) ((groupOrder 3).symm g)) =
        commitmentRows ((pub.groups[g.val]?.map (·.commitment)).getD .empty)
          ((groupRun (fun k => (Key30.root r).shape (groupOrder 3 k)) (Key30.root r).openRank
            (Key30.root r).chain (fun k => .root (groupOrder 3 k).val)
              ((groupOrder 3).symm g)).degree *
          (groupRun (fun k => (Key30.root r).shape (groupOrder 3 k)) (Key30.root r).openRank
            (Key30.root r).chain (fun k => .root (groupOrder 3 k).val)
              ((groupOrder 3).symm g)).count) := fun g => by
      unfold dataIn
      rw [batchRun_source]
    have payload : dataIn pub (stateBefore pub proof messages ops c) 0
        (openRun (fun k => (Key30.root r).shape (groupOrder 3 k)) (Key30.root r).openRank
          (Key30.root r).openDegree (Key30.root r).chain) =
        ((stateBefore pub proof messages ops c).fields.get? ⟨0, "opening_payload", none⟩).getD #[] :=
      dataIn_payload pub _ 0 (pathRun_source _ _ _ _ _ _)
    have value : ((dot (recordedIn (stateBefore pub proof messages ops c)
        ⟨0, "row_coefficients", none⟩) (pub.groups.flatMap (·.value))).into : E) =
        ∑ g : Fin 3, ((recordedIn (stateBefore pub proof messages ops c)
          ⟨0, "row_coefficients", none⟩).getD g Ext.zero).into *
          ((pub.groups.flatMap (·.value)).getD g Ext.zero).into :=
      into_dot_three coefficients values
    unfold batchStatementFor
    simp only [rows, claims, claimed, runs, payload, value]
    rfl

omit [Fintype E] [DecidableEq E] in
/-- `RootLinked` for the root of a row of `key30.aks` on the replay (Akita Section 5.4, (72) with
`φ = 1`): when `runProof` accepts, the statement `batchStatementFor` of the root on the state
before its `fused.end` at `c` is the folding statement of the claim with the commitments, the
points and the values of the 3 public groups and the weights `row_coefficients`. -/
theorem verifyProof_key30_rootLink {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (scripted : script pub.layout pub.plan = .ok ops)
    (ends : endsFit ops.zipIdx.toList = true) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode ops proof = .ok (messages, rest)) {c o : ℕ} {key : Key} {F : Fold}
    (at_ : ops[c]? = some (.check key (.fused 0 F)))
    (root : (layout30 r zMax rice).folds[0]? = some F)
    (weights : drawnCount ⟨0, "row_coefficients", none⟩ (ops.zipIdx.toList.take c) = some 3)
    (p : Fin 3 → ℕ)
    (pointAt : ∀ g : Fin 3,
      ops[p g]? = some (.absorb ⟨0, s!"root.point.{g.val}", none⟩ (.point g.val)))
    (pointFresh : ∀ g : Fin 3,
      frees (ops.zipIdx.toList.take (p g)) [⟨0, s!"root.point.{g.val}", none⟩] [] = true)
    (pointAfter : ∀ g, p g + 1 ≤ c)
    (pointKept : ∀ g : Fin 3, frees ((ops.zipIdx.toList.take c).drop (p g + 1))
      [⟨0, s!"root.point.{g.val}", none⟩] [] = true)
    (openingsAt : ops[o]? = some (.absorb ⟨0, "openings", none⟩ .values))
    (openingsFresh : frees (ops.zipIdx.toList.take o) [⟨0, "openings", none⟩] [] = true)
    (openingsAfter : o + 1 ≤ c)
    (openingsKept : frees ((ops.zipIdx.toList.take c).drop (o + 1)) [⟨0, "openings", none⟩] [] =
      true)
    (points : ∀ g : Fin 3,
      ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g)
    (values : (pub.groups.flatMap (·.value)).size = 3) (setup : Array Fq) :
    let s := stateBefore pub proof messages ops c
    let ϑ := fun g : Fin 3 =>
      (((recordedIn s ⟨0, "row_coefficients", none⟩).getD g Ext.zero).into : E)
    let v := fun g : Fin 3 => (((pub.groups.flatMap (·.value)).getD g Ext.zero).into : E)
    let ρ := fun g : Fin 3 => ((pub.groups[g.val]?.map (·.point)).getD #[]).toList
    let a := fun g => Nat.log 2 ((Key30.root r).opening g).stride
    let b := fun g => Nat.log 2 ((Key30.root r).opening g).carrierDegree
    let m := fun g => Nat.log 2 ((Key30.root r).shape g).blockLength
    let pack := fun g => ((ρ g).take (a g)).map (Ext.into (E := E))
    let tail := fun g => (((ρ g).drop (a g)).take (b g)).map (Ext.into (E := E))
    let position := fun g => (((ρ g).drop (a g + b g)).take (m g)).map (Ext.into (E := E))
    let block := fun g => ((ρ g).drop (a g + b g + m g)).map (Ext.into (E := E))
    let run := fun g => groupRun (fun k => (Key30.root r).shape (groupOrder 3 k))
      (Key30.root r).openRank (Key30.root r).chain (fun k => .root (groupOrder 3 k).val)
      ((groupOrder 3).symm g)
    (∀ g, ((Key30.root r).shape g).blocks ≤ 2 ^ (block g).length ∧
      ((Key30.root r).shape g).blockLength = 2 ^ (position g).length ∧
      ((Key30.root r).opening g).stride = 2 ^ (pack g).length ∧
      (Key30.root r).carrierDegree g = 2 ^ (tail g).length ∧
      pack g ++ (tail g ++ (position g ++ block g)) = (ρ g).map Ext.into) ∧
      batchStatementFor (E := E) (Key30.root r) setup (claimPointIn s 0) (dataIn pub s 0)
          (fun k => .root (groupOrder 3 k).val) (rowsIn s 0 F) (claimsIn s 0 F) =
        (⟨fun g => payloadOf ((Key30.root r).shape g).chain _ _
            (commitmentRows ((pub.groups[g.val]?.map (·.commitment)).getD .empty)
              ((run g).degree * (run g).count)),
          payloadOf (Key30.root r).chain _ _
            ((s.fields.get? ⟨0, "opening_payload", none⟩).getD #[]),
          fun g => Point.ofSegments ((Key30.root r).opening g) (block g) (position g) (pack g)
            (tail g),
          ϑ, ∑ g, ϑ g * v g⟩ : (Key30.root r).Claim E).statement
          (batchStatementFor (E := E) (Key30.root r) setup (claimPointIn s 0) (dataIn pub s 0)
            (fun k => .root (groupOrder 3 k).val) (rowsIn s 0 F) (claimsIn s 0 F)).key
          (batchStatementFor (E := E) (Key30.root r) setup (claimPointIn s 0) (dataIn pub s 0)
            (fun k => .root (groupOrder 3 k).val) (rowsIn s 0 F) (claimsIn s 0 F)).openKey :=
  key30_rootLink_before pub proof member
    (replay_step_ok pub proof messages
      (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2 at_).1
    root weights p pointAt pointFresh pointAfter pointKept openingsAt openingsFresh openingsAfter
    openingsKept points values setup

end Proof

end NightstreamFPrime.Spec.Compression.Akita.Replay
