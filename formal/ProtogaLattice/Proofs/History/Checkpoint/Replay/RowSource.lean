import ProtogaLattice.Proofs.History.Checkpoint.Replay.LocalPrice
import ProtogaLattice.Proofs.Security.Oracle.Row

/-! # The source determined by the accepting execution's checkpoint -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Adaptive
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry Protocols.IVC Finset Fintype RoK
  ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

structure Verdict (I K : Type) where
  key : Option (I × K)
  pre : Prefix
  msg : Transcript

abbrev Program (I K : Type) := OracleComp (I × K) Word (Verdict I K)
abbrev Grid (I K : Type) := I → K → Word

variable {I K : Type} {seed : List UInt8} (stmt : I → Statement seed) (A : Program I K)
  (book : Book (I × K)) (final : I × K → Prop) (J : Grid I K) (i : I)

def verdict : Verdict I K := A.run (Function.uncurry J)

def row : Option I := (verdict A J).key.map Prod.fst

noncomputable def source : Source K where
  pick w := (verdict A (Function.update J i w)).key.bind fun q =>
    if q.1 = i then some q.2 else none
  pre w := (verdict A (Function.update J i w)).pre
  msg w := (verdict A (Function.update J i w)).msg

theorem source_update (w : K → Word) :
    source A (Function.update J i w) i = source A J i := by
  simp only [source,Function.update_idem]

theorem pick_iff (w : K → Word) (k : K) :
    (source A J i).pick w = some k ↔ (verdict A (Function.update J i w)).key = some (i,k) := by
  simp only [source]
  cases (verdict A (Function.update J i w)).key with
  | none => simp
  | some q =>
    obtain ⟨r,x⟩ := q
    by_cases h : r = i <;> simp [h]

theorem pick_none (off : row A J ≠ some i) : (source A J i).pick (J i) = none := by
  cases h : (source A J i).pick (J i) with
  | none => rfl
  | some k =>
    rw [pick_iff,Function.update_eq_self] at h
    exact (off (by simp [row,h])).elim

noncomputable def slice : Book K := fun k rest =>
  book (i,k) fun q =>
    if h : q.val.1 = i then rest ⟨q.val.2, fun e => q.property (Prod.ext h e)⟩
    else J q.val.1 q.val.2

theorem slice_key (w : K → Word) (k : K) :
    atKey (slice book J i) w k =
      atKey book (Function.uncurry (Function.update J i w)) (i,k) := by
  unfold atKey slice
  congr 1
  funext q
  by_cases h : q.val.1 = i
  · simp [h,Function.uncurry]
  · simp [h,Function.uncurry]

def Visits : Prop := ∀ T r k, (verdict A T).key = some (r,k) →
  (r,k) ∈ visited A (Function.uncurry T) ∧ final (r,k)

def Checked : Prop := ∀ T r k, (verdict A T).key = some (r,k) →
  let v := verdict A T
  let p := leaf v.pre (challenge (T r k))
  Replay.checks seed (stmt r) p v.msg ∧ p ∈ paths

def Bound : Prop := ∀ T U r k, (verdict A T).key = some (r,k) →
  (verdict A U).key = some (r,k) →
  (∀ q : I × K, q ≠ (r,k) → U q.1 q.2 = T q.1 q.2) →
  (verdict A T).pre = (verdict A U).pre ∧
  {(verdict A T).msg with opening := (verdict A U).msg.opening} = (verdict A U).msg

def Logs : Prop := ∀ T r k, (verdict A T).key = some (r,k) →
  let log : Log := fun input b => ∃ j, (r,j) ∈ visited A (Function.uncurry T) ∧
    atKey book (Function.uncurry T) (r,j) = input ∧ T r j = b
  let v := verdict A T
  CoveredAt log (Replay.answers v.msg) v.pre v.msg.foldCoefficients

theorem chosen (vis : Visits A final) :
    Selected (source A J i).pick (focus J i A) (fun k => final (i,k)) := by
  intro w k h
  rw [pick_iff] at h
  rw [focus_visit]
  exact vis _ _ _ h

theorem row_visited (vis : Visits A final) (sel : row A J = some i) : i ∈ AddressCharge.rows A J := by
  obtain ⟨⟨r,k⟩,h,rfl⟩ := Option.map_eq_some_iff.mp sel
  exact mem_image_of_mem _ (vis _ _ _ h).1

theorem ready (ok : Checked stmt A) (shared : Bound A) : Ready (source A J i) (stmt i) := by
  refine ⟨?_,?_,?_⟩
  · intro w k h
    have c := (ok _ _ _ ((pick_iff A J i w k).mp h)).1
    rw [Function.update_self] at c
    exact c
  · intro w k h
    have c := (ok _ _ _ ((pick_iff A J i w k).mp h)).2
    rw [Function.update_self] at c
    exact c
  · intro w u k first second outside
    refine shared _ _ _ _ ((pick_iff A J i w k).mp first) ((pick_iff A J i u k).mp second) ?_
    rintro ⟨r,j⟩ ne
    by_cases h : r = i
    · subst r
      simpa only [Function.update_self] using outside j (fun e => ne (Prod.ext rfl e))
    · simp [h]

theorem logged (logs : Logs A book) :
    Logged (source A J i) (slice book J i) (focus J i A) := by
  intro w k h
  have fact := logs _ _ _ ((pick_iff A J i w k).mp h)
  have eq : originalLog (slice book J i) (focus J i A) w =
      fun input b => ∃ j, (i,j) ∈ visited A (Function.uncurry (Function.update J i w)) ∧
        atKey book (Function.uncurry (Function.update J i w)) (i,j) = input ∧
        Function.update J i w i j = b := by
    funext input b
    simp only [originalLog,focus_visit,slice_key,Function.update_self]
  rw [eq]
  exact fact

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Adaptive
