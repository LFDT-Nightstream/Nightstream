import ProtogaLattice.Proofs.History.Checkpoint.Block.Chronology
import VCVio.OracleComp.QueryTracking.QueryBound.Basic

/-! # Counting primitive calls to locate and resume a returned fold file -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockWork
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
open CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure OracleComp OracleSpec RoK.SelectedCheckpoint

variable {α : Type}

theorem locate_length (p : Equiv.Perm Block) (A : OracleComp PermSpec α) (x : Block)
    (h : List (Block × Block)) (s : Site Block α)
    (found : (locate x (forward A) h).run (RoK.PermQuery.answer p) = .found s) :
    ((locate x (forward A) h).trace (RoK.PermQuery.answer p)).length + h.length = s.before.length := by
  induction A using OracleComp.inductionOn generalizing h with
  | pure _ => contradiction
  | query_bind t next ih =>
    change (if t=x then RoK.OracleComp.pure (.found ⟨h,fun y => forward (next y)⟩) else
      RoK.OracleComp.query (.inl t) (fun y => locate x (forward (next y)) ((t,y)::h))).run _ = _ at found
    change ((if t=x then RoK.OracleComp.pure (.found ⟨h,fun y => forward (next y)⟩) else
      RoK.OracleComp.query (.inl t) (fun y => locate x (forward (next y)) ((t,y)::h))).trace _).length + _ = _
    by_cases hit : t=x
    · simp only [ite_eq_left hit,RoK.OracleComp.run_pure',Result.found.injEq] at found
      subst s
      rw [ite_eq_left hit]; exact Nat.zero_add _
    · rw [ite_eq_right hit] at found ⊢
      have nextLen := ih (p t) ((t,p t)::h) found
      change (_ :: (locate x (forward (next (p t))) ((t,p t)::h)).trace _).length + _ = _
      simpa only [List.length_cons,Nat.succ_add,Nat.add_succ] using nextLen

variable (a : Application) (seed : List UInt8)

noncomputable def inputProgram (f : File a seed) : Program Block Block :=
  ((fun out => out.1.block) <$> absorbProgram (tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F)).mapQuery Sum.inl

theorem absorb_value (p : Equiv.Perm Block) (pp : F × F) (pre : Transcript) (payload : List UInt8) :
    (((fun out => out.1.block) <$> absorbProgram pp pre payload).mapQuery Sum.inl).run
      (RoK.PermQuery.answer p) = input p pp pre payload := by
  rw [RoK.OracleComp.run_mapQuery,RoK.OracleComp.run_map,show RoK.PermQuery.answer p ∘ Sum.inl = ⇑p from rfl]
  unfold input
  have eq : (absorbProgram pp pre payload).run p = absorbed p pp pre payload :=
    (Duplex.run_eq ⟨p⟩ pp (pre ++ [HistoryAddressPrefixes.absorb "fold/F" payload])).symm
  rw [eq]

theorem input_value (p : Equiv.Perm Block) (f : File a seed) :
    (inputProgram a seed f).run (RoK.PermQuery.answer p) = finalInput a seed f p := by
  unfold inputProgram finalInput
  exact absorb_value p (tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F)

def addressCalls (tr : Transcript) := RoK.Duplex.calls Duplex.rate (tr.map (Duplex.opOf (q := Params.v1Modulus)))

noncomputable def inputCalls (f : File a seed) :=
  addressCalls (beforeF a seed f ++ [HistoryAddressPrefixes.absorb "fold/F" (RqC.encodeVec f.proof.F)])

theorem input_bound (f : File a seed) : (inputProgram a seed f).QueryBound (inputCalls a seed f) :=
  ((RoK.Duplex.queryBound_run _ _).map).mapQuery _

noncomputable def replayAt (addressProgram : File a seed → Program Block Block)
    (A : OracleComp Mixed (Option (Submission a seed))) :
    Program Block (Option (Block × Result Block (Option (Submission a seed)))) :=
  let B := forward (simulateQ (lower a seed) (guard a seed (verified a seed A)))
  B.bind fun
    | none => pure none
    | some r => (addressProgram r.1).bind fun x =>
      (fun s => some (x,s)) <$> inspect x B []

noncomputable def replayFile (A : OracleComp Mixed (Option (Submission a seed))) :
    Program Block (Option (Block × Result Block (Option (Submission a seed)))) :=
  replayAt a seed (inputProgram a seed) A

noncomputable def mixedCost (p : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed))) :=
  ((runLog (mixedAnswers (Duplex.oracle ⟨p⟩ (tag a seed)) p) (guard a seed (verified a seed A))).map
    (fun e => callBound e.1)).sum

theorem forward_cost (p : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed))) :
    ((forward (simulateQ (lower a seed) (guard a seed (verified a seed A)))).trace (RoK.PermQuery.answer p)).length ≤
      mixedCost a seed p A := by
  rw [forward_trace,List.length_map]
  exact calls a seed p _

theorem found_cost (addressProgram : File a seed → Program Block Block)
    (addressCost : File a seed → ℕ) (p : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed)))
    (r : Submission a seed)
    (produced : (forward (simulateQ (lower a seed) (guard a seed (verified a seed A)))).run
      (RoK.PermQuery.answer p) = some r)
    (x : Block) (s : Site Block (Option (Submission a seed)))
    (address : (addressProgram r.1).run (RoK.PermQuery.answer p) = x)
    (bound : (addressProgram r.1).QueryBound (addressCost r.1))
    (old : RoK.Agrees p s.before)
    (site : (inspect x (forward (simulateQ (lower a seed) (guard a seed (verified a seed A)))) []).run
      (RoK.PermQuery.answer p) = .found s)
    (law : ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
      (forward (simulateQ (lower a seed) (guard a seed (verified a seed A)))).trace (RoK.PermQuery.answer q) =
        s.before.reverse.map forwardEntry ++ (.inl x,q x) :: (s.next (q x)).trace (RoK.PermQuery.answer q)) :
    let B := simulateQ (lower a seed) (guard a seed (verified a seed A))
    let cost := fun q => mixedCost a seed q A
    (replayAt a seed addressProgram A).run (RoK.PermQuery.answer p) = some (x,.found s) ∧
      ((replayAt a seed addressProgram A).trace (RoK.PermQuery.answer p)).length ≤ 2 * cost p + addressCost r.1 ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        s.before.length + (1 + ((s.next (q x)).trace (RoK.PermQuery.answer q)).length) =
          (runLog (answers q) B).length ∧ (runLog (answers q) B).length ≤ cost q := by
  intro B cost
  change (inspect x (forward B) []).run _ = _ at site
  have loc := site
  rw [inspect,ite_eq_right (by simp)] at loc
  have reads : ((inspect x (forward B) []).trace (RoK.PermQuery.answer p)).length = s.before.length := by
    rw [inspect,ite_eq_right (by simp)]
    exact (locate_length p B x [] s loc)
  have suffix (q : Equiv.Perm Block) (ok : RoK.Agrees q s.before) :
      s.before.length + (1 + ((s.next (q x)).trace (RoK.PermQuery.answer q)).length) =
        (runLog (answers q) B).length := by
    have len := congrArg List.length (law q ok)
    simpa only [forward_trace,List.length_map,List.length_append,List.length_cons,List.length_reverse,Nat.add_comm 1] using len.symm
  have price (q : Equiv.Perm Block) : (runLog (answers q) B).length ≤ cost q := calls a seed q _
  refine ⟨?_,?_,fun q ok => ⟨suffix q ok,price q⟩⟩
  · change ((forward B).bind _).run _ = _
    rw [RoK.OracleComp.run_bind,produced]
    change ((addressProgram r.1).bind _).run _ = _
    rw [RoK.OracleComp.run_bind,address,RoK.OracleComp.run_map,site]
  · change (((forward B).bind _).trace _).length ≤ _
    rw [RoK.OracleComp.trace_bind,produced]
    change (_ ++ ((addressProgram r.1).bind _).trace _).length ≤ _
    rw [RoK.OracleComp.trace_bind,address,RoK.OracleComp.trace_map,List.length_append,List.length_append,reads]
    have inputs := trace_bound (RoK.PermQuery.answer p) bound
    have orig : ((forward B).trace (RoK.PermQuery.answer p)).length ≤ cost p := forward_cost a seed p A
    have overhead := suffix p old
    have orig' := price p
    omega


theorem accepted_cost (p : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed)))
    (r : Submission a seed) (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r)
    (accepted : checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof
      (Duplex.oracle ⟨p⟩ (tag a seed))) r.1 r.2) :
    let B := simulateQ (lower a seed) (guard a seed (verified a seed A))
    let x := finalInput a seed r.1 p
    let cost := fun q => mixedCost a seed q A
    ∃ s : Site Block (Option (Submission a seed)),
      (replayFile a seed A).run (RoK.PermQuery.answer p) = some (x,.found s) ∧
      ((replayFile a seed A).trace (RoK.PermQuery.answer p)).length ≤ 2 * cost p + inputCalls a seed r.1 ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        s.before.length + (1 + ((s.next (q x)).trace (RoK.PermQuery.answer q)).length) =
          (runLog (answers q) B).length ∧ (runLog (answers q) B).length ≤ cost q := by
  intro B x cost
  obtain ⟨s,site,old,_fresh,_original,law⟩ := accepted_site a seed p A r returned accepted
  have produced : (forward B).run (RoK.PermQuery.answer p) = some r :=
    (forward_run p B).trans ((guard_value a seed p _).trans ((verified_row a seed p A r).2 ⟨returned,accepted⟩))
  exact ⟨s,found_cost a seed (inputProgram a seed) (inputCalls a seed) p A r produced x s
    (input_value a seed p r.1) (input_bound a seed r.1) old site (fun q ok => (law q ok).2)⟩

variable {β : Type}

theorem forward_bind (A : OracleComp PermSpec α) (k : α → OracleComp PermSpec β) :
    forward (A >>= k) = (forward A).bind (fun v => forward (k v)) := by
  induction A using OracleComp.inductionOn with
  | pure _ => rfl
  | query_bind t next ih => exact congrArg (RoK.OracleComp.query (.inl t)) (funext ih)

theorem forward_map (f : α → β) (A : OracleComp PermSpec α) : forward (f <$> A) = f <$> forward A := by
  rw [← bind_pure_comp]
  exact forward_bind A (fun x => pure (f x))

theorem forward_lift (C : RoK.OracleComp Block Block α) :
    forward (lift C) = C.mapQuery Sum.inl := by
  induction C with
  | pure _ => rfl
  | query t next ih => exact congrArg (RoK.OracleComp.query (.inl t)) (funext ih)

def MixedBound (A : OracleComp Mixed α) (n : ℕ) :=
  A.IsQueryBound n (fun t k => callBound t ≤ k) (fun t k => k - callBound t)

theorem lower_bound (a : AdaptiveFoldGame.Application) (seed : List UInt8) (t : Mixed.Domain) :
    (forward (lower a seed t)).QueryBound (callBound t) := by
  cases t with
  | inl q =>
    change (forward (read a seed q)).QueryBound _
    unfold CheckpointPermutation.read
    rw [forward_map,forward_lift]
    exact ((RoK.Duplex.queryBound_run _ _).mapQuery _).map
  | inr t => exact .query fun _ => .pure _ 0

theorem mixed_bound (a : AdaptiveFoldGame.Application) (seed : List UInt8) (A : OracleComp Mixed α)
    (n : ℕ) (budget : MixedBound A n) :
    (forward (simulateQ (lower a seed) A)).QueryBound n := by
  induction A using OracleComp.inductionOn generalizing n with
  | pure v => exact .pure _ n
  | query_bind t next ih =>
    obtain ⟨cost,remaining⟩ := (isQueryBound_query_bind_iff ..).mp budget
    rw [simulateQ_bind,simulateQ_spec_query,forward_bind]
    have bound := (lower_bound a seed t).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
      (fun u _ => ih u (n-callBound t) (remaining u))
    exact bound.mono (Nat.add_sub_of_le cost).le

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFinalBlock
open Finset Fintype in
open scoped Classical in
theorem mixed_capacity (a : Application) (seed : List UInt8) (A : OracleComp Mixed (Option (Submission a seed)))
    (budget : ℕ) (h : MixedBound (guard a seed (verified a seed A)) budget) (room : budget ≤ Params.v1Modulus^12) :
    let B := forward (simulateQ (lower a seed) (guard a seed (verified a seed A)))
    ((Finset.univ.filter (fun p : Equiv.Perm Block => RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag a seed)})
      [] (B.trace (RoK.PermQuery.answer p)))).card : ℚ) / (Fintype.card Block).factorial ≤
      ((budget^2 + budget : ℕ) : ℚ) / (Params.v1Modulus^4-1 : ℕ) :=
  CheckpointBlockChronology.checked_capacity a seed A budget (mixed_bound a seed _ budget h) room

end ProtogaLattice.Exec.IVC.CheckpointBlockWork
