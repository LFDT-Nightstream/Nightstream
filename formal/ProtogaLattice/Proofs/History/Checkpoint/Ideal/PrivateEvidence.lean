import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ObservedLabel

/-! # Evidence for the original statement from the first matching sampled log -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel
attribute [local irreducible] Good candidate joinForks retained visitKey

theorem picked {X : Type} (test : X → Bool) (n : ℕ) (t : Retry.Tape X n) (x : X)
    (out : (Retry.search test n t).1 = some x) : test x = true := by
  induction n with
  | zero => contradiction
  | succ n ih =>
    obtain ⟨y,tail⟩ := t
    cases h : test y with
    | true =>
      simp only [Retry.search,h,ite_true,Option.some.injEq] at out
      exact out ▸ h
    | false => exact ih tail (by simpa only [Retry.search,h,Bool.false_eq_true,ite_false] using out)

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
local notation "R" => retained a seed A slack m
local notation "S" => route a seed A slack m
local notation "D" => draw a seed A slack m N k
local notation "B" => rebuild a seed slack m
local notation "rule" => select a seed A slack m
local notation "T" => Retry.Tape (Coins slack m N k) n

noncomputable def joinLog (i : Sample slack m) (v : View a seed slack m) :=
  (R i).bind (fun x => (R (B v)).bind (joinForks x))

noncomputable def joinLoss : Loss a seed slack m :=
  fun _ i v => indicator (joinLog a seed A slack m i v = none)

noncomputable def second (key : VisitKey) (i : Sample slack m) (t : T) :=
  (Retry.search (done (rule key i) ∘ D key) n t).1.bind (D key)

def prefer {E : Type} (first : Option E) (later : Unit → Option E) :=
  match first with
  | some e => some e
  | none => later ()

noncomputable def resume (key : VisitKey) (i : Sample slack m) (t : T) :=
  prefer ((R i).bind (fun x => joinForks x x)) fun _ => (second a seed A slack m n N k key i t).bind (joinLog a seed A slack m i)

variable (key : VisitKey) (i : Sample slack m)

theorem second_match (t : T) (v : View a seed slack m)
    (got : second a seed A slack m n N k key i t = some v) : S (B v) = some key := by
  obtain ⟨c,found,ok⟩ := Option.bind_eq_some_iff.mp got
  have h := picked (done (rule key i) ∘ D key) n t c found
  simp only [Function.comp_apply,ok,done,Option.map_some,Option.getD_some,select,reached,decide_eq_true_eq] at h
  exact h

theorem resume_sound (hit : S i = some key) (t : T) (e : ReturnProof a seed)
    (out : resume a seed A slack m n N k key i t = some e) :
    ∃ r, result A (initial a seed slack m i) = some r ∧ Proves (statement a seed r.1) e := by
  obtain ⟨x,hx,_⟩ := (retained_route a seed A slack m i key).mp hit
  refine ⟨x.val.first,(retained_origin a seed A slack m i x hx).2.1,?_⟩
  simp only [resume,prefer,hx,Option.bind_some] at out
  split at out
  next early => exact join_sound x x (.inl rfl) e (early.trans out)
  next =>
    obtain ⟨v,got,ok⟩ := Option.bind_eq_some_iff.mp out
    have same := second_match a seed A slack m n N k key i t v got
    obtain ⟨y,hy,_⟩ := (retained_route a seed A slack m (B v) key).mp same
    simp only [joinLog,hx,hy,Option.bind_some] at ok
    exact join_sound x y (route_match a seed A slack m i x (B v) y hx hy (hit.trans same.symm)) e ok

noncomputable def privateMiss :=
  𝔼 t, indicator (resume a seed A slack m n N k key i t = none)

theorem fallback {X Y E : Type} (early : Option E) (u : Option X) (d : X → Option Y) (j : Y → Option E) :
    indicator ((prefer early (fun _ => (u.bind d).bind j)) = none) ≤
      withAbort (withAbort (fun v => indicator (j v = none)) ∘ d) u := by
  cases u with
  | none => cases early <;> simp [prefer,indicator,withAbort]
  | some c =>
    change _ ≤ withAbort _ (d c)
    rw [Option.bind_some]
    cases d c with
    | none => cases early <;> simp [prefer,indicator,withAbort]
    | some v =>
      cases early with
      | none => exact le_rfl
      | some => simp [prefer,withAbort,indicator]; split <;> norm_num

theorem miss_le :
    privateMiss a seed A slack m n N k key i ≤
      privateRisk a seed A slack m n N k rule (joinLoss a seed A slack m) key i := by
  apply expect_le_expect
  intro t _
  exact fallback ((R i).bind (fun x => joinForks x x))
    (Retry.search (done (rule key i) ∘ D key) n t).1 (D key) (joinLog a seed A slack m i)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
