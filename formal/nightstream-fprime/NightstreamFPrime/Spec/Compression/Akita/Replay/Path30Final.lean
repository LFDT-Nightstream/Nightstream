import NightstreamFPrime.Spec.Compression.Akita.Replay.Path30Needs
import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Present

/-! The causal path of each level of an accepted proof of a row of `key30.aks` is the path of the
code (Akita revision `d50f700`, `akita-verifier/src/stages/stage3.rs`; ePrint 2026/1983, revision of
2026-11-23, Section 9 with (134) and (135), Section 10.3; `Replay/Path30.lean`,
`Replay/Join30Present.lean`; `Replay/CausalCells.lean` has the shared parts).

- `heldOn L c c' K`: no operation of the skeleton of the layout `L` from `c` to `c'` writes a key
  of `K`. `held_on`: on a run with no stop, these keys have the same values before `c` and
  before `c'`.
- `roundsOn L key n c last` is the check on the skeleton of `L` that the rounds of the sum-check
  `key` before the operation `c` are `roundsFrom` on the state before `last`, and `rounds_on` is
  its use on a run with no stop.
- `offloadPath_full`: the path of an offloaded fold whose range proof and fused sum-check pass is
  the path of the fold, then the claim of Stage 3 and the path of Stage 3.
  `offloadPathIn_final`: it is `pathAt` with `stage3At` on a state with the same values.
- `finalChecked30 r ℓ` is the check of the last state of the level `ℓ` on the skeleton of
  `layout30 r`. `final30_w26_0` to `final30_w27_6` are the kernel computations on the index of
  the skeleton (`finalPass`, `Replay/OpTable.lean`) and `finalChecked30_of` joins them.
- `last30_values`, `receiver30_last`: the last states of the levels are the states of the path of
  the code. `tensor30_passes`: the tensor reduction of each level from 3 of an accepted proof
  passes.
- `pathAt30_final`: for an accepted proof of `layout30 r`, `pathAt30` on the state before
  `last30 r ℓ` is `path30 … ℓ`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Skeleton

/-- No operation of the skeleton of `L` from `c` to `c'` writes a key of `K`. -/
def heldOn (L : Layout) (c c' : ℕ) (K : List Key) : Bool :=
  decide (c ≤ c') && frees (((skeleton L).zipIdx.take c').drop c) K []

/-- The index of the end of the sum-check `key` with `n` rounds in the skeleton of `L`. -/
def endOn (L : Layout) (key : Key) (n : ℕ) : ℕ :=
  (skeleton L).zipIdx.findIdx fun x => isEndOf key n x.1

/-- The check on the skeleton of `L` that the rounds of the sum-check `key` before the operation
`c` are `roundsFrom` on the state before `last`: its end is before `c`, no earlier operation ends
it, its point has `n` challenges at the end, and no operation from the end to `last` writes its
point or a round message. -/
def roundsOn (L : Layout) (key : Key) (n c last : ℕ) : Bool :=
  ((skeleton L).zipIdx[endOn L key n]?).any (fun x => isEndOf key n x.1) &&
    decide (endOn L key n < c) && decide (c ≤ last) &&
    frees ((skeleton L).zipIdx.take (endOn L key n)) [] [key] &&
    heldOn L (endOn L key n) last (⟨key.level, key.site ++ ".point", none⟩ ::
      (List.range n).map fun r => ⟨key.level, key.site ++ ".round", some r⟩) &&
    (drawnCount ⟨key.level, key.site ++ ".point", none⟩
      ((skeleton L).zipIdx.take (endOn L key n)) == some n)

/-- `heldOn` on the table of the script. -/
def OpTable.held (t : OpTable) (c c' : ℕ) (K : List Key) : Bool :=
  Nat.ble c c' && t.frees c c' K []

theorem heldOn_table {L : Layout} {t : OpTable} (table : OpTable.of (skeleton L) = t) (c c' : ℕ)
    (K : List Key) : heldOn L c c' K = t.held c c' K := by
  unfold heldOn OpTable.held
  rw [OpTable.frees_table, table, Bool.eq_iff_iff, Bool.and_eq_true, Bool.and_eq_true,
    decide_eq_true_eq, Nat.ble_eq]

/-- The check `roundsOn` on the table of the script. -/
def OpTable.roundsPass (t : OpTable) (key : Key) (n c last : ℕ) : Bool :=
  Nat.ble c last && t.ends.any fun e => OpTable.ended key 0 c e && (Nat.beq e.rounds n &&
    (t.frees 0 e.at_ [] [key] && (t.held e.at_ last (⟨key.level, key.site ++ ".point", none⟩ ::
      (List.range n).map fun r => ⟨key.level, key.site ++ ".round", some r⟩) &&
    OpTable.drawn (t.entries ⟨key.level, key.site ++ ".point", none⟩ 0 e.at_) == some n)))

theorem roundsOn_of_pass {L : Layout} {t : OpTable} (table : OpTable.of (skeleton L) = t)
    {key : Key} {n c last : ℕ} (pass : t.roundsPass key n c last = true) : roundsOn L key n c last = true := by
  subst table
  unfold OpTable.roundsPass at pass
  rw [Bool.and_eq_true, Nat.ble_eq, List.any_eq_true] at pass
  obtain ⟨le, e, inside, pass⟩ := pass
  simp only [OpTable.ended_eq, Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq] at pass
  obtain ⟨⟨named, -, lt⟩, count, first, held, drawn⟩ := pass
  obtain ⟨k, n', before, place, at_⟩ := OpTable.mem_ends.mp inside
  simp only [endAt, Option.some.injEq] at at_
  rw [← at_] at named count
  obtain rfl : k = key := Key.eq_iff_codes.mpr named
  obtain rfl : n' = n := count
  have here : (skeleton L).zipIdx[e.at_]? = some (.ended k n' before, e.at_) := by
    rw [List.getElem?_zipIdx, place]
    simp
  have isEnd : isEndOf k n' (.ended k n' before) = true := isEndOf_iff.mpr ⟨before, rfl⟩
  rw [← OpTable.frees_take_table] at first
  have found : endOn L k n' = e.at_ := by
    unfold endOn
    obtain ⟨long, same⟩ := List.getElem?_eq_some_iff.mp here
    rw [List.findIdx_eq long]
    refine ⟨by rw [same]; exact isEnd, fun j early => ?_⟩
    rw [← Bool.not_eq_true]
    intro ends
    obtain ⟨b, other⟩ := isEndOf_iff.mp ends
    have listed : (skeleton L).zipIdx[j] ∈ (skeleton L).zipIdx.take e.at_ :=
      List.mem_take_iff_getElem.mpr ⟨j, by omega, rfl⟩
    have free := frees_ends first List.mem_cons_self _ listed
    rw [other] at free
    exact free List.mem_cons_self
  unfold roundsOn
  rw [found, here, first, heldOn_table rfl, OpTable.drawnCount_table, held, drawn,
    decide_eq_true lt, decide_eq_true le]
  simp [isEnd]

variable {L : Layout} {pub : Public} {proof : ByteArray} {messages : Array Message}
  {ops : Array Op}

/-- On a run of a script of `L` with no stop before `c'`, the keys of `heldOn L c c' K` have the
same recorded values, field message and integer before `c` and before `c'`. -/
theorem held_on (erased : ops.toList.map Op.erase = skeleton L) {c c' : ℕ} {K : List Key}
    (shaped : heldOn L c c' K = true)
    (ok : (runFrom pub proof messages (ops.zipIdx.toList.take c') (channelStart pub)).1 = .ok ()) :
    ∀ k ∈ K, recordedIn (stateBefore pub proof messages ops c') k =
        recordedIn (stateBefore pub proof messages ops c) k ∧
      (stateBefore pub proof messages ops c').fields.get? k =
        (stateBefore pub proof messages ops c).fields.get? k ∧
      (stateBefore pub proof messages ops c').integers.get? k =
        (stateBefore pub proof messages ops c).integers.get? k := by
  unfold heldOn at shaped
  obtain ⟨le, free⟩ := Bool.and_eq_true_iff.mp shaped
  intro k inside
  exact same_between pub proof messages ops (of_decide_eq_true le) ok
    (frees_writes (joined_frees erased _ _ _ _ free) inside)

/-- A sum-check with the check `roundsOn`: its rounds before `c` are `roundsFrom` on the state
before `last`, on a run of a script of `L` with no stop before `last`. -/
theorem rounds_on (erased : ops.toList.map Op.erase = skeleton L) {key : Key} {n c last : ℕ}
    (checked : roundsOn L key n c last = true)
    (ok : (runFrom pub proof messages (ops.zipIdx.toList.take last) (channelStart pub)).1 =
      .ok ()) :
    roundsIn (stateBefore pub proof messages ops c) key =
      roundsFrom (stateBefore pub proof messages ops last) key n := by
  unfold roundsOn at checked
  obtain ⟨checked, count⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨checked, held⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨checked, noEnd⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨checked, le⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨found, lt⟩ := Bool.and_eq_true_iff.mp checked
  have lt := of_decide_eq_true lt
  have le := of_decide_eq_true le
  have count := beq_iff_eq.mp count
  obtain ⟨op, op', isEnd, at_, same⟩ := erased_at erased found
  obtain ⟨before, rfl⟩ := isEndOf_sound isEnd
  rw [Op.erase_ended same] at at_
  have okc := (stateBefore_le pub proof messages ops le ok).1
  have okE := (stateBefore_le pub proof messages ops (Nat.le_trans (Nat.le_of_lt lt) le) ok).1
  rw [rounds_of_end pub proof messages ops lt at_ okc
    (frees_ends (joined_frees_take erased _ _ _ noEnd) List.mem_cons_self)]
  have size := size_drawnCount pub proof messages _ _ (channelStart pub)
    (joined_drawnCount erased _ _ count) okE
  have sized : (recordedIn (stateBefore pub proof messages ops (endOn L key n))
      ⟨key.level, key.site ++ ".point", none⟩).size = n := by
    simpa [stateBefore, channelStart_fresh] using size
  have kept := held_on erased held ok
  unfold endRoundsIn roundsFrom
  rw [(kept _ List.mem_cons_self).1,
    zip_range_getD _ _ Ext.zero (by rw [Array.length_toList]; exact sized)]
  refine List.map_congr_left fun r member => ?_
  rw [(kept _ (List.mem_cons_of_mem _ (List.mem_map_of_mem member))).1]

end Skeleton

section Offload

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

/-- `offloadPath` of a range proof and a fused sum-check that pass: the path of the fold, then
the claim `σ` of Stage 3 and the path of Stage 3. -/
theorem offloadPath_full (vars batch low b : ℕ) (bin : Bool) (W : FoldWords)
    (leaf : List (List Ext × Ext)) (claim : Ext) (finish : List Ext → FusedEnd) (σ : Ext)
    (setupRounds : List (List Ext × Ext)) (prefixValue : Ext)
    (range : (rangeRun b W.stages leaf W.image (W.point low)).isSome = true)
    (fused : (fusedRun claim W.rounds finish).isSome = true) :
    offloadPath E vars batch low b bin W leaf claim finish σ setupRounds prefixValue =
      foldPath E vars batch low b bin W leaf claim finish ++
        Move.recv (σ.into : E) :: stage3Path E σ setupRounds prefixValue := by
  unfold offloadPath foldPath fusedPath
  cases ranged : rangeRun b W.stages leaf W.image (W.point low) with
  | none =>
      rw [ranged] at range
      cases range
  | some x =>
      cases ended : fusedRun claim W.rounds finish with
      | none =>
          rw [ended] at fused
          cases fused
      | some y => simp only [List.cons_append, List.append_assoc, List.nil_append]

/-- The keys of the messages of Stage 3 other than its rounds. -/
def claimKeys (level : ℕ) : List Key :=
  [⟨level, "stage3.setup_claim", none⟩, ⟨level, "stage3.prefix_evaluation", none⟩]

variable (pub : Public)

/-- The path `offloadPathIn` of an offloaded fold that passes on the state `s` is `pathAt` with
`stage3At` on a state `t` with the same values of `foldKeys` and `claimKeys` and whose
`roundsFrom` are the rounds of `s`. -/
theorem offloadPathIn_final {s t : Replayer} (level : ℕ) (F : Fold) (plan : SetupPlan)
    {setup : Array Fq} (vars batch n : ℕ) (plain : F.euclidean = false)
    (found : pub.setupFor F.setupCount = some setup)
    (ran : (offloadRunIn pub s level F plan).isSome = true)
    (keys : ∀ k ∈ foldKeys level F, recordedIn t k = recordedIn s k ∧
      t.fields.get? k = s.fields.get? k ∧ t.integers.get? k = s.integers.get? k)
    (sent : ∀ k ∈ claimKeys level, recordedIn t k = recordedIn s k)
    (rounds : ∀ k ∈ foldRounds level F, roundsIn s k = roundsFrom t k vars)
    (setupRounds : roundsIn s ⟨level, "stage3", none⟩ = roundsFrom t ⟨level, "stage3", none⟩ n) :
    offloadPathIn E pub s level F setup vars batch =
      pathAt E pub t level F F.euclidean F.compressed vars batch
        ((productStages F.logBasis).map (·.1)).zipIdx (stage3At E t level n) := by
  unfold offloadRunIn at ran
  rw [found] at ran
  have ran' : (offloadRun (2 ^ F.logBasis) F.low (wordsIn s level F)
      (roundsIn s ⟨level, "range.leaf", none⟩) (stage2In pub s level F).fused
      (finishIn setup s level F) (firstIn s ⟨level, "stage3.setup_claim", none⟩)
      (roundsIn s ⟨level, "stage3", none⟩) (firstIn s ⟨level, "stage3.prefix_evaluation", none⟩)
      (stage3Weight plan (firstIn s ⟨level, "alpha", none⟩)
        (recordedIn s ⟨level, "tau1", none⟩).toList)).isSome = true := ran
  rw [offloadRun_if] at ran'
  have range : (rangeRun (2 ^ F.logBasis) (wordsIn s level F).stages
      (roundsIn s ⟨level, "range.leaf", none⟩) (wordsIn s level F).image
      ((wordsIn s level F).point F.low)).isSome = true := by
    by_contra fails
    rw [ite_eq_right fails] at ran'
    cases ran'
  rw [ite_eq_left range] at ran'
  have fused : (fusedRun (stage2In pub s level F).fused (wordsIn s level F).rounds
      (finishIn setup s level F)).isSome = true := by
    cases ended : fusedRun (stage2In pub s level F).fused (wordsIn s level F).rounds
        (finishIn setup s level F) with
    | none =>
        rw [ended] at ran'
        cases ran'
    | some c => rfl
  have fold : (foldRunIn pub s level F).isSome = true := by
    unfold foldRunIn
    rw [found]
    simp only [Option.bind_some, plain, Bool.false_eq_true, ↓reduceIte]
    rw [foldRun_if, ite_eq_left range]
    exact fused
  have claim := firstIn_congr (sent ⟨level, "stage3.setup_claim", none⟩ List.mem_cons_self)
  have value := firstIn_congr (sent ⟨level, "stage3.prefix_evaluation", none⟩
    (List.mem_cons_of_mem _ List.mem_cons_self))
  have after : stage3At E t level n =
      Move.recv ((firstIn s ⟨level, "stage3.setup_claim", none⟩).into : E) ::
        stage3Path E (firstIn s ⟨level, "stage3.setup_claim", none⟩)
          (roundsIn s ⟨level, "stage3", none⟩)
          (firstIn s ⟨level, "stage3.prefix_evaluation", none⟩) := by
    unfold stage3At
    rw [claim, value, ← setupRounds]
  rw [after, ← foldPathIn_final E pub level F setup vars batch _ fold keys rounds]
  unfold offloadPathIn foldPathIn
  simp only [plain, Bool.false_eq_true, ↓reduceIte]
  exact offloadPath_full E _ _ _ _ _ _ _ _ _ _ _ _ range fused

end Offload

section Checks

/-- The check of the part of the path after the fused sum-check of the level `ℓ` on the skeleton
of `layout30 r`. No part: the level is 1 or 2. Stage 3: the level is the root on the coefficient
route, no operation from its `fused.end` to `last30 r ℓ` writes a key of `claimKeys`, and the
rounds of Stage 3 have `roundsOn`. Tensor reduction: the level is from 3, its rounds are
`tail30 r ℓ`, and they have `roundsOn` at `last30 r ℓ`. -/
def afterChecked30 (r : Key30.Row) (ℓ : Fin 7) : After → Bool
  | .none => decide (ℓ.val ≠ 0) && decide (ℓ.val < 3)
  | .stage3 n => decide (ℓ.val = 0) && !(fold30 r ℓ).euclidean &&
      heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) ℓ) (last30 r ℓ) (claimKeys ℓ) &&
      roundsOn (layout30 r 0 0) ⟨ℓ, "stage3", none⟩ n (fusedIndex (layout30 r 0 0) ℓ)
        (last30 r ℓ)
  | .tensor ν => decide (3 ≤ ℓ.val) && decide (ν = tail30 r ℓ) &&
      roundsOn (layout30 r 0 0) ⟨ℓ.val + 1, "tensor.sumcheck", none⟩ ν (last30 r ℓ) (last30 r ℓ)

/-- The checks on the skeleton of `layout30 r` for the last state of the level `ℓ`: no operation
from its `fused.end` to `last30 r ℓ` writes a key of `foldKeys`, each sum-check of the fold has
`roundsOn` at its `fused.end`, and the part after the fused sum-check has `afterChecked30`. -/
def finalChecked30 (r : Key30.Row) (ℓ : Fin 7) : Bool :=
  heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) ℓ) (last30 r ℓ)
      (foldKeys ℓ (fold30 r ℓ)) &&
    (foldRounds ℓ (fold30 r ℓ)).all (fun k =>
      roundsOn (layout30 r 0 0) k (fold30 r ℓ).vars (fusedIndex (layout30 r 0 0) ℓ)
        (last30 r ℓ)) &&
    afterChecked30 r ℓ (after30 r ℓ)

/-- `afterChecked30` on the table `t` of the skeleton, for the `fused.end` of the level at `c` and
its last state before `last`. -/
def afterPass (t : OpTable) (r : Key30.Row) (ℓ : Fin 7) (c last : ℕ) : After → Bool
  | .none => decide (ℓ.val ≠ 0) && decide (ℓ.val < 3)
  | .stage3 n => decide (ℓ.val = 0) && (!(fold30 r ℓ).euclidean &&
      (t.held c last (claimKeys ℓ) && t.roundsPass ⟨ℓ, "stage3", none⟩ n c last))
  | .tensor ν => decide (3 ≤ ℓ.val) && (decide (ν = tail30 r ℓ) &&
      t.roundsPass ⟨ℓ.val + 1, "tensor.sumcheck", none⟩ ν last last)

/-- `finalChecked30` on the table `t` of the skeleton, for the `fused.end` of the level at `c` and
its last state before `last`. -/
def finalPass (t : OpTable) (r : Key30.Row) (ℓ : Fin 7) (c last : ℕ) : Bool :=
  Nat.beq (fusedIndex (layout30 r 0 0) ℓ) c && (Nat.beq (last30 r ℓ) last &&
    (t.held c last (foldKeys ℓ (fold30 r ℓ)) && ((foldRounds ℓ (fold30 r ℓ)).all (fun k =>
      t.roundsPass k (fold30 r ℓ).vars c last) && afterPass t r ℓ c last (after30 r ℓ))))

theorem finalChecked30_of_pass {r : Key30.Row} {t : OpTable} {ℓ : Fin 7} {c last : ℕ}
    (table : OpTable.of (skeleton (layout30 r 0 0)) = t) (pass : finalPass t r ℓ c last = true) :
    finalChecked30 r ℓ = true := by
  unfold finalPass at pass
  simp only [Bool.and_eq_true] at pass
  obtain ⟨at_, end_, held, rounds, after⟩ := pass
  rw [Nat.beq_eq] at at_ end_
  unfold finalChecked30
  rw [at_, end_, heldOn_table table, held, Bool.true_and, Bool.and_eq_true]
  refine ⟨List.all_eq_true.mpr fun k listed =>
    roundsOn_of_pass table (List.all_eq_true.mp rounds k listed), ?_⟩
  revert after
  generalize after30 r ℓ = part
  intro after
  cases part with
  | none => exact after
  | stage3 n =>
      simp only [afterPass, Bool.and_eq_true] at after
      obtain ⟨first, route, held, rounds⟩ := after
      simp only [afterChecked30, at_, end_, heldOn_table table, first, route, held,
        roundsOn_of_pass table rounds, Bool.and_self]
  | tensor ν =>
      simp only [afterPass, Bool.and_eq_true] at after
      obtain ⟨late, count, rounds⟩ := after
      simp only [afterChecked30, end_, late, count, roundsOn_of_pass table rounds, Bool.and_self]

theorem final30_w26_0 : finalChecked30 Key30.w26 0 = true :=
  finalChecked30_of_pass (c := 276) (last := 527) table30_w26 (by decide +kernel)

theorem final30_w26_1 : finalChecked30 Key30.w26 1 = true :=
  finalChecked30_of_pass (c := 527) (last := 747) table30_w26 (by decide +kernel)

theorem final30_w26_2 : finalChecked30 Key30.w26 2 = true :=
  finalChecked30_of_pass (c := 747) (last := 949) table30_w26 (by decide +kernel)

theorem final30_w26_3 : finalChecked30 Key30.w26 3 = true :=
  finalChecked30_of_pass (c := 949) (last := 1204) table30_w26 (by decide +kernel)

theorem final30_w26_4 : finalChecked30 Key30.w26 4 = true :=
  finalChecked30_of_pass (c := 1204) (last := 1509) table30_w26 (by decide +kernel)

theorem final30_w26_5 : finalChecked30 Key30.w26 5 = true :=
  finalChecked30_of_pass (c := 1509) (last := 1812) table30_w26 (by decide +kernel)

theorem final30_w26_6 : finalChecked30 Key30.w26 6 = true :=
  finalChecked30_of_pass (c := 1812) (last := 1877) table30_w26 (by decide +kernel)

theorem final30_w27_0 : finalChecked30 Key30.w27 0 = true :=
  finalChecked30_of_pass (c := 276) (last := 527) table30_w27 (by decide +kernel)

theorem final30_w27_1 : finalChecked30 Key30.w27 1 = true :=
  finalChecked30_of_pass (c := 527) (last := 747) table30_w27 (by decide +kernel)

theorem final30_w27_2 : finalChecked30 Key30.w27 2 = true :=
  finalChecked30_of_pass (c := 747) (last := 949) table30_w27 (by decide +kernel)

theorem final30_w27_3 : finalChecked30 Key30.w27 3 = true :=
  finalChecked30_of_pass (c := 949) (last := 1204) table30_w27 (by decide +kernel)

theorem final30_w27_4 : finalChecked30 Key30.w27 4 = true :=
  finalChecked30_of_pass (c := 1204) (last := 1509) table30_w27 (by decide +kernel)

theorem final30_w27_5 : finalChecked30 Key30.w27 5 = true :=
  finalChecked30_of_pass (c := 1509) (last := 1812) table30_w27 (by decide +kernel)

theorem final30_w27_6 : finalChecked30 Key30.w27 6 = true :=
  finalChecked30_of_pass (c := 1812) (last := 1877) table30_w27 (by decide +kernel)

variable {r : Key30.Row}

/-- Each level of each row of `key30.aks` has the checks of its last state. -/
theorem finalChecked30_of (member : r ∈ Key30.rows) (ℓ : Fin 7) : finalChecked30 r ℓ = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · match ℓ with
    | 0 => exact final30_w26_0
    | 1 => exact final30_w26_1
    | 2 => exact final30_w26_2
    | 3 => exact final30_w26_3
    | 4 => exact final30_w26_4
    | 5 => exact final30_w26_5
    | 6 => exact final30_w26_6
  · match ℓ with
    | 0 => exact final30_w27_0
    | 1 => exact final30_w27_1
    | 2 => exact final30_w27_2
    | 3 => exact final30_w27_3
    | 4 => exact final30_w27_4
    | 5 => exact final30_w27_5
    | 6 => exact final30_w27_6

/-- The last states of the levels 0 to 6 of `layout30 r` are before the operations 527, 747, 949,
1204, 1509, 1812 and 1877. -/
theorem last30_values (member : r ∈ Key30.rows) :
    last30 r 0 = 527 ∧ last30 r 1 = 747 ∧ last30 r 2 = 949 ∧ last30 r 3 = 1204 ∧
      last30 r 4 = 1509 ∧ last30 r 5 = 1812 ∧ last30 r 6 = 1877 := by
  obtain ⟨-, f1, f2, f3, f4, f5, f6⟩ := fusedIndex30_values member 0 0
  refine ⟨f1, f2, f3, f4, f5, f6, ?_⟩
  show (skeleton (layout30 r 0 0)).length - 1 = 1877
  rw [skeleton30_length member]

variable {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- On a script of `layout30 r`, the state of the tensor reduction in the path of the code of the
level `ℓ` is the last state of the level. -/
theorem receiver30_last {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0)) (ℓ : Fin 7) :
    receiver30 pub ℓ = last30 r ℓ := by
  unfold receiver30 last30
  rw [layout, size_skeleton erased]
  by_cases small : ℓ.val < 6
  · rw [ite_eq_left small, ite_eq_left (show ℓ.val + 1 < 7 by omega), fusedIndex30]
  · rw [ite_eq_right small, ite_eq_right (show ¬ℓ.val + 1 < 7 by omega)]

/-- The tensor reduction of the claim of each level `ℓ` from 3 of an accepted proof of
`layout30 r` passes on the last state of the level. -/
theorem tensor30_passes (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) (ℓ : Fin 7) (late : 3 ≤ ℓ.val) :
    (tensorOn (stateBefore pub proof messages pub.ops (last30 r ℓ)) ℓ (tail30 r ℓ)).isSome =
      true := by
  obtain ⟨scripted, ends, -, -⟩ := verifyProof_script30 member layout accepted
  have ok := stepOk_of_accept scripted ends terminalSetup accepted decoded
  have frames := verifyProof_frames30 member layout accepted
  obtain ⟨-, -, -, l3, l4, l5, l6⟩ := last30_values member
  match ℓ, late with
  | 0, late => exact absurd late (by decide)
  | 1, late => exact absurd late (by decide)
  | 2, late => exact absurd late (by decide)
  | 3, _ =>
      rw [l3]
      exact tensor_passes frames.tensor₄ (ok _)
  | 4, _ =>
      rw [l4]
      exact tensor_passes frames.tensor₅ (ok _)
  | 5, _ =>
      rw [l5]
      exact tensor_passes frames.tensor₆ (ok _)
  | 6, _ =>
      rw [l6]
      exact tensor_passes frames.tensorL (ok _)

end Checks

section Final

variable (r : Key30.Row) (pub : Public) (proof : ByteArray) (messages : Array Message)
  (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

omit [Fintype E] [DecidableEq E] in
/-- The path of the code of the root is the path of the offloaded fold. -/
theorem path30_root :
    path30 r pub proof messages E 0 =
      offloadPathIn E pub (fused30 pub proof messages 0) 0 (fold30 r 0) (setup30 r pub 0)
        (fold30 r 0).vars (fold30 r 0).batch := by
  unfold path30
  exact ite_eq_left rfl

omit [Fintype E] [DecidableEq E] in
/-- The path of the code of the levels 1 and 2 is the path of the fold. -/
theorem path30_plain {ℓ : Fin 7} (positive : ℓ.val ≠ 0) (small : ℓ.val < 3) :
    path30 r pub proof messages E ℓ =
      foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ)
        (fold30 r ℓ).vars (fold30 r ℓ).batch ++ [] := by
  unfold path30
  exact (ite_eq_right positive).trans (congrArg _ (ite_eq_left small))

omit [Fintype E] [DecidableEq E] in
/-- The path of the code of a level from 3 is the path of the fold and of the tensor reduction of
its claim. -/
theorem path30_tensor {ℓ : Fin 7} (late : 3 ≤ ℓ.val) :
    path30 r pub proof messages E ℓ =
      foldPathIn E pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ) (setup30 r pub ℓ)
          (fold30 r ℓ).vars (fold30 r ℓ).batch ++
        tensoredPath E (tail30 r ℓ)
          (some ((recordedIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
              ⟨ℓ, "fused.point", none⟩).toList,
            firstIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
              ⟨ℓ, "witness_evaluation", none⟩))
          ((recordedIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
            ⟨ℓ + 1, "tensor.partials", none⟩).getD 0 Ext.zero)
          ((recordedIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
            ⟨ℓ + 1, "tensor.partials", none⟩).getD 1 Ext.zero)
          (firstIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
            ⟨ℓ + 1, "tensor.eta", none⟩)
          (roundsIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
            ⟨ℓ + 1, "tensor.sumcheck", none⟩)
          (firstIn (stateBefore pub proof messages pub.ops (receiver30 pub ℓ))
            ⟨ℓ + 1, "tensor.final_claims", none⟩) := by
  unfold path30
  exact (ite_eq_right (show ¬ℓ.val = 0 by omega)).trans
    (congrArg _ (ite_eq_right (show ¬ℓ.val < 3 by omega)))

variable {r pub proof messages}

omit [Fintype E] [DecidableEq E] in
/-- For an accepted proof of `layout30 r`, `pathAt30` on the state before `last30 r ℓ` is the
path `path30 … ℓ` of the code. -/
theorem pathAt30_final (member : r ∈ Key30.rows) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) (ℓ : Fin 7) :
    pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ =
      path30 r pub proof messages E ℓ := by
  obtain ⟨scripted, ends, off, levels⟩ := verifyProof_script30 member layout accepted
  have none_ := (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2
  have erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
    have scripted' := scripted
    rw [layout] at scripted'
    rw [script_erase scripted', skeleton30]
  have ran : ∀ c, (runFrom pub proof messages (pub.ops.zipIdx.toList.take c)
      (channelStart pub)).1 = .ok () := fun c =>
    runFrom_take_ok pub proof messages _ c _ ((replay_none_iff pub pub.ops proof messages).mp none_)
  have fusedAt : fusedIndex pub.layout ℓ = fusedIndex (layout30 r 0 0) ℓ := by
    rw [layout, fusedIndex30]
  have received := receiver30_last layout erased ℓ
  have checked : (heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) ℓ) (last30 r ℓ)
        (foldKeys ℓ (fold30 r ℓ)) &&
      (foldRounds ℓ (fold30 r ℓ)).all (fun k =>
        roundsOn (layout30 r 0 0) k (fold30 r ℓ).vars (fusedIndex (layout30 r 0 0) ℓ)
          (last30 r ℓ)) &&
      afterChecked30 r ℓ (after30 r ℓ)) = true := finalChecked30_of member ℓ
  obtain ⟨checked, tail⟩ := Bool.and_eq_true_iff.mp checked
  obtain ⟨held, rounds⟩ := Bool.and_eq_true_iff.mp checked
  have keys := held_on (pub := pub) (proof := proof) (messages := messages) erased held (ran _)
  have sums : ∀ k ∈ foldRounds ℓ (fold30 r ℓ),
      roundsIn (stateBefore pub proof messages pub.ops (fusedIndex (layout30 r 0 0) ℓ)) k =
        roundsFrom (stateBefore pub proof messages pub.ops (last30 r ℓ)) k (fold30 r ℓ).vars :=
    fun k inside => rounds_on erased (List.all_eq_true.mp rounds k inside) (ran _)
  rw [← fusedAt] at keys sums
  unfold pathAt30
  cases at_ : after30 r ℓ with
  | none =>
      rw [at_] at tail
      have tail : (decide (ℓ.val ≠ 0) && decide (ℓ.val < 3)) = true := tail
      obtain ⟨positive, small⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨r', a, e, shape⟩ := (levels ℓ).shape
      have folded := foldRunIn_of_run pub proof messages (channelStart pub)
        (channelStart_fresh pub) (channelStart_empty pub) _ _ _ ℓ (fold30 r ℓ) shape
        (replay_ran pub proof messages none_ (levels ℓ).at_)
      have passes : (foldRunIn pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).isSome =
          true := Option.isSome_iff_exists.mpr ⟨_, folded⟩
      rw [path30_plain r pub proof messages E (of_decide_eq_true positive)
        (of_decide_eq_true small)]
      exact (foldPathIn_final E pub ℓ (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars
        (fold30 r ℓ).batch [] passes keys sums).symm
  | tensor ν =>
      rw [at_] at tail
      have tail : (decide (3 ≤ ℓ.val) && decide (ν = tail30 r ℓ) &&
          roundsOn (layout30 r 0 0) ⟨ℓ.val + 1, "tensor.sumcheck", none⟩ ν (last30 r ℓ)
            (last30 r ℓ)) = true := tail
      obtain ⟨tail, tensor⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨late, same⟩ := Bool.and_eq_true_iff.mp tail
      have late : 3 ≤ ℓ.val := of_decide_eq_true late
      obtain rfl : ν = tail30 r ℓ := of_decide_eq_true same
      obtain ⟨r', a, e, shape⟩ := (levels ℓ).shape
      have folded := foldRunIn_of_run pub proof messages (channelStart pub)
        (channelStart_fresh pub) (channelStart_empty pub) _ _ _ ℓ (fold30 r ℓ) shape
        (replay_ran pub proof messages none_ (levels ℓ).at_)
      have passes : (foldRunIn pub (fused30 pub proof messages ℓ) ℓ (fold30 r ℓ)).isSome =
          true := Option.isSome_iff_exists.mpr ⟨_, folded⟩
      have passed := tensor30_passes member layout accepted terminalSetup decoded ℓ late
      have sent := rounds_on (pub := pub) (proof := proof) (messages := messages) erased tensor
        (ran _)
      rw [path30_tensor r pub proof messages E late, received]
      refine (foldPathIn_final E pub ℓ (fold30 r ℓ) (setup30 r pub ℓ) (fold30 r ℓ).vars
        (fold30 r ℓ).batch
        (tensorAt E (stateBefore pub proof messages pub.ops (last30 r ℓ)) ℓ (tail30 r ℓ))
        passes keys sums).symm.trans (congrArg _ ?_)
      show _ = tensorPath E (tail30 r ℓ) _ _ _ _ _ _ _
      rw [tensorPath_full E _ _ _ _ _ _ _ _ passed]
      unfold tensorAt
      rw [sent]
  | stage3 n =>
      rw [at_] at tail
      have tail : (decide (ℓ.val = 0) && !(fold30 r ℓ).euclidean &&
          heldOn (layout30 r 0 0) (fusedIndex (layout30 r 0 0) ℓ) (last30 r ℓ) (claimKeys ℓ) &&
          roundsOn (layout30 r 0 0) ⟨ℓ, "stage3", none⟩ n (fusedIndex (layout30 r 0 0) ℓ)
            (last30 r ℓ)) = true := tail
      obtain ⟨tail, setupRounds⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨tail, sent⟩ := Bool.and_eq_true_iff.mp tail
      obtain ⟨zero, route⟩ := Bool.and_eq_true_iff.mp tail
      have plain : (fold30 r ℓ).euclidean = false := by
        cases value : (fold30 r ℓ).euclidean with
        | false => rfl
        | true =>
            rw [value] at route
            cases route
      have claims := held_on (pub := pub) (proof := proof) (messages := messages) erased sent
        (ran _)
      have stage3 := rounds_on (pub := pub) (proof := proof) (messages := messages) erased
        setupRounds (ran _)
      rw [← fusedAt] at claims stage3
      obtain rfl : ℓ = 0 := Fin.ext (of_decide_eq_true zero)
      obtain ⟨r', a, e, b, t, shape⟩ := off.shape
      have run := offloadRunIn_of_run pub proof messages (channelStart pub)
        (channelStart_fresh pub) (channelStart_empty pub) _ _ _ 0 (fold30 r 0) _ shape
        (replay_ran pub proof messages none_ (levels 0).at_)
      have passes : (offloadRunIn pub (fused30 pub proof messages 0) 0 (fold30 r 0)
          (SetupPlan.ofBatch (Key30.root r) (groupOrder 3) (fold30 r 0).low 3)).isSome =
          true := by
        have out := run.1
        obtain ⟨o, result⟩ := Option.isSome_iff_exists.mp run.2
        rw [result] at out
        exact Option.isSome_iff_exists.mpr ⟨_, out⟩
      cases found : pub.setupFor (fold30 r 0).setupCount with
      | none =>
          unfold offloadRunIn at passes
          rw [found] at passes
          cases passes
      | some setup =>
          have here : setup30 r pub 0 = setup := by
            show (pub.setupFor (fold30 r 0).setupCount).getD #[] = setup
            rw [found]
            rfl
          rw [path30_root r pub proof messages E, here]
          exact (offloadPathIn_final E pub 0 (fold30 r 0) _ (fold30 r 0).vars
            (fold30 r 0).batch n plain found passes keys
            (fun k inside => (claims k inside).1) sums stage3).symm

end Final

end NightstreamFPrime.Spec.Compression.Akita.Replay
