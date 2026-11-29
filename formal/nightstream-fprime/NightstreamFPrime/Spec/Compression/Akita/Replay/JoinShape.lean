import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinBits

/-! The schedule facts of the links of `key20.aks` as theorems for each script of `layout20`
(Akita revision `d50f700`; `Replay/ShapeErase.lean`).

- `isAbsorbPoint`, `isAbsorbValues`, `isAbsorbRecorded`: Bools for the absorbs of the links.
- `verifyProof_key20_rootLink20`, `verifyProof_key20_packLink20`, `verifyProof_key20_traceLink20`:
  the links with the layout as the only schedule hypothesis. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Matchers

/-- The absorb of the point of the public group `group` at `key`. -/
def isAbsorbPoint (key : Key) (group : ℕ) : Op → Bool
  | .absorb k (.point g) => k == key && g == group
  | _ => false

/-- The absorb of the values of the public groups at `key`. -/
def isAbsorbValues (key : Key) : Op → Bool
  | .absorb k .values => k == key
  | _ => false

/-- The absorb of the recorded values `keys` at `key`. -/
def isAbsorbRecorded (key : Key) (keys : List Key) : Op → Bool
  | .absorb k (.recorded ks) => k == key && ks == keys
  | _ => false

theorem isAbsorbPoint_sound {key : Key} {group : ℕ} {op : Op}
    (h : isAbsorbPoint key group op = true) : op = .absorb key (.point group) := by
  unfold isAbsorbPoint at h
  split at h
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨rfl, rfl⟩ := h
    rfl
  · cases h

theorem isAbsorbValues_sound {key : Key} {op : Op} (h : isAbsorbValues key op = true) :
    op = .absorb key .values := by
  unfold isAbsorbValues at h
  split at h
  · simp only [beq_iff_eq] at h
    rw [h]
  · cases h

theorem isAbsorbRecorded_sound {key : Key} {keys : List Key} {op : Op}
    (h : isAbsorbRecorded key keys op = true) : op = .absorb key (.recorded keys) := by
  unfold isAbsorbRecorded at h
  split at h
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨rfl, rfl⟩ := h
    rfl
  · cases h

theorem Op.erase_absorb {op : Op} {key : Key} {value : Value} (h : op.erase = .absorb key value) :
    op = .absorb key value := by
  cases op <;> first | exact h | cases h

end Matchers

section Transfer

variable {L : Layout} {ops : Array Op}

/-- An absorb of the skeleton is an absorb of the operations at the same index. -/
theorem erased_absorb (erased : ops.toList.map Op.erase = skeleton L) {c : ℕ} {key : Key}
    {value : Value} (at_ : (skeleton L)[c]? = some (.absorb key value)) :
    ops[c]? = some (.absorb key value) := by
  rw [← erased, List.getElem?_map] at at_
  obtain ⟨op, found, same⟩ := Option.map_eq_some_iff.mp at_
  rw [← Array.getElem?_toList, found, Op.erase_absorb same]

/-- An operation of the skeleton that a Bool accepts, with a soundness lemma for the Bool. -/
theorem erased_matched {p : Op → Bool} {op : Op} (sound : ∀ op', p op' = true → op' = op)
    {c : ℕ} (found : ((skeleton L)[c]?).any p = true) : (skeleton L)[c]? = some op := by
  rcases at_ : (skeleton L)[c]? with _ | op'
  · rw [at_] at found
    cases found
  · rw [at_] at found
    rw [sound op' found]

theorem joined_frees (erased : ops.toList.map Op.erase = skeleton L) (c k : ℕ) (K R : List Key)
    (shaped : frees (((skeleton L).zipIdx.take c).drop k) K R = true) :
    frees ((ops.zipIdx.toList.take c).drop k) K R = true := by
  rw [← frees_erase, List.map_drop, take_erase erased]
  exact shaped

theorem joined_frees_take (erased : ops.toList.map Op.erase = skeleton L) (c : ℕ) (K R : List Key)
    (shaped : frees ((skeleton L).zipIdx.take c) K R = true) :
    frees (ops.zipIdx.toList.take c) K R = true := by
  rw [← frees_erase, take_erase erased]
  exact shaped

theorem joined_drawnCount (erased : ops.toList.map Op.erase = skeleton L) (c : ℕ) (key : Key)
    {n : ℕ} (shaped : drawnCount key ((skeleton L).zipIdx.take c) = some n) :
    drawnCount key (ops.zipIdx.toList.take c) = some n := by
  rw [← drawnCount_erase, take_erase erased]
  exact shaped

theorem joined_roundsAt (erased : ops.toList.map Op.erase = skeleton L) (c : ℕ) (key : Key)
    (n d : ℕ) (shaped : roundsAt ((skeleton L).zipIdx.take c) key n d = true) :
    roundsAt (ops.zipIdx.toList.take c) key n d = true := by
  rw [← roundsAt_erase, take_erase erased]
  exact shaped

end Transfer

section Frames

/-- The schedule facts of the root link before the `fused.end` at
`c`: three weights `row_coefficients`, the absorb of the point of each public group `g` at `3 + g`
and of the values at 6, with no other write of these keys before `c`. -/
structure RootFrame (ops : Array Op) (c : ℕ) : Prop where
  weights : drawnCount ⟨0, "row_coefficients", none⟩ (ops.zipIdx.toList.take c) = some 3
  pointAt : ∀ g : Fin 3,
    ops[3 + g.val]? = some (.absorb ⟨0, s!"root.point.{g.val}", none⟩ (.point g.val))
  pointFresh : ∀ g : Fin 3,
    frees (ops.zipIdx.toList.take (3 + g.val)) [⟨0, s!"root.point.{g.val}", none⟩] [] = true
  pointAfter : ∀ g : Fin 3, 3 + g.val + 1 ≤ c
  pointKept : ∀ g : Fin 3, frees ((ops.zipIdx.toList.take c).drop (3 + g.val + 1))
    [⟨0, s!"root.point.{g.val}", none⟩] [] = true
  openingsAt : ops[6]? = some (.absorb ⟨0, "openings", none⟩ .values)
  openingsFresh : frees (ops.zipIdx.toList.take 6) [⟨0, "openings", none⟩] [] = true
  openingsAfter : 6 + 1 ≤ c
  openingsKept : frees ((ops.zipIdx.toList.take c).drop (6 + 1)) [⟨0, "openings", none⟩] [] =
    true

/-- The schedule facts of the packing link from the `fused.end` of
the level 0 at `c` to the `fused.end` of the level 1 at `c'`: the absorbs of `point.0` at 166 and
of `openings` at 167 of the level 1, and the frames of their keys. -/
structure PackFrame (ops : Array Op) (c c' : ℕ) : Prop where
  pointAt : ops[166]? = some (.absorb ⟨1, "point.0", none⟩ (.recorded [⟨0, "fused.point", none⟩]))
  openingsAt : ops[167]? = some (.absorb ⟨1, "openings", none⟩
    (.recorded [⟨0, "witness_evaluation", none⟩]))
  pointBefore : c ≤ 166
  openingsBefore : c ≤ 167
  pointAfter : 166 + 1 ≤ c'
  openingsAfter : 167 + 1 ≤ c'
  pointHeld : frees ((ops.zipIdx.toList.take 166).drop c) [⟨0, "fused.point", none⟩] [] = true
  openingsHeld : frees ((ops.zipIdx.toList.take 167).drop c)
    [⟨0, "witness_evaluation", none⟩] [] = true
  pointFresh : frees (ops.zipIdx.toList.take 166) [⟨1, "point.0", none⟩] [] = true
  openingsFresh : frees (ops.zipIdx.toList.take 167) [⟨1, "openings", none⟩] [] = true
  pointKept : frees ((ops.zipIdx.toList.take c').drop (166 + 1)) [⟨1, "point.0", none⟩] [] = true
  openingsKept : frees ((ops.zipIdx.toList.take c').drop (167 + 1)) [⟨1, "openings", none⟩] [] =
    true

/-- The schedule facts of the tensor reduction of the level `level + 1` at `t` with `n` rounds for
the claim of the level `level` whose `fused.end` is at `c`, up to `c'` (`verifyProof_tensored`). -/
structure TensorFrame (ops : Array Op) (level n c t c' : ℕ) : Prop where
  at_ : ops[t]? = some (.check ⟨level + 1, "tensor.end", none⟩
    (.tensor (level + 1) n ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩))
  rounds : roundsAt (ops.zipIdx.toList.take t) ⟨level + 1, "tensor.sumcheck", none⟩ n 2 = true
  before : c ≤ t
  after : t ≤ c'
  held : frees ((ops.zipIdx.toList.take t).drop c)
    [⟨level, "fused.point", none⟩, ⟨level, "witness_evaluation", none⟩] [] = true
  kept : frees ((ops.zipIdx.toList.take c').drop t) (tensorKeys level)
    [⟨level + 1, "tensor.sumcheck", none⟩] = true

end Frames

end NightstreamFPrime.Spec.Compression.Akita.Replay
