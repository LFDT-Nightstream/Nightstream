import ProtogaLattice.Proofs.History.Checkpoint.Block.Coverage
import ProtogaLattice.Proofs.Security.Oracle.SelectedCheckpoint

/-! # First exposure of the final permutation input selected by an accepted fold file -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockExposure
open CheckpointPermutation CheckpointFinalBlock AdaptiveFoldGame OracleComp OracleSpec
open RoK (PermQuery)
open RoK.SelectedCheckpoint

variable {α : Type}

def forward : OracleComp PermSpec α → Program Block α
  | .pure v => .pure v
  | .liftBind x next => .query (.inl x) (fun y => forward (next y))

theorem forward_run (p : Equiv.Perm Block) (A : OracleComp PermSpec α) :
    (forward A).run (RoK.PermQuery.answer p) = evalWithAnswerFn (answers p) A := by
  induction A using OracleComp.inductionOn with
  | pure _ => rfl
  | query_bind x next ih => exact ih (p x)

theorem forward_first (p : Equiv.Perm Block) (A : OracleComp PermSpec α) (x : Block)
    (seen : (x,p x) ∈ (runLog (answers p) A).map (fun e => (e.1,e.2))) :
    First x (forward A) p = some true := by
  induction A using OracleComp.inductionOn with
  | pure _ => simp at seen
  | query_bind t next ih =>
    change (if t=x then _ else First x (forward (next (p t))) p) = _
    by_cases eq : t=x
    · simp [eq]
    · rw [ite_eq_right eq]
      apply ih
      rw [runLog_query_bind,List.map_cons,List.mem_cons] at seen
      exact seen.resolve_left (fun h => eq (congrArg Prod.fst h).symm)

def forwardEntry (e : Block × Block) : PermQuery Block × Block := (.inl e.1,e.2)

theorem located_log (p : Equiv.Perm Block) (A : OracleComp PermSpec α) (x : Block)
    (h : List (Block × Block)) (s : Site Block α)
    (found : (locate x (forward A) h).run (RoK.PermQuery.answer p) = .found s)
    (q : Equiv.Perm Block) (ok : RoK.Agrees q s.before) :
    h.reverse.map forwardEntry ++ (forward A).trace (RoK.PermQuery.answer q) =
      s.before.reverse.map forwardEntry ++ (.inl x,q x) :: (s.next (q x)).trace (RoK.PermQuery.answer q) ∧
    RoK.Agrees q h := by
  induction A using OracleComp.inductionOn generalizing h with
  | pure v => contradiction
  | query_bind t next ih =>
    change (if t=x then RoK.OracleComp.pure (.found ⟨h,fun y => forward (next y)⟩) else
      RoK.OracleComp.query (.inl t) (fun y => locate x (forward (next y)) ((t,y)::h))).run _ = _ at found
    by_cases hit : t=x
    · subst t
      simp only [ite_true,RoK.OracleComp.run_pure',Result.found.injEq] at found
      subst s
      exact ⟨rfl,ok⟩
    · rw [ite_eq_right hit] at found
      obtain ⟨tail,rest⟩ := ih (p t) ((t,p t)::h) found
      obtain ⟨same,hq⟩ := RoK.agrees_cons.mp rest
      refine ⟨?_,hq⟩
      change _ ++ (.inl t,q t) :: (forward (next (q t))).trace _ = _
      rw [show q t=p t from same]
      simpa only [List.reverse_cons,List.map_append,List.map_cons,List.map_nil,List.append_assoc,List.cons_append,List.nil_append,forwardEntry] using tail

open HistoryAdaptiveFork.ChosenFile (Submission)
theorem returned_site (a : Application) (seed : List UInt8) (p : Equiv.Perm Block)
    (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r) :
    let B := simulateQ (lower a seed) (guard a seed A)
    let x := finalInput a seed r.1 p
    ∃ s : Site Block (Option (Submission a seed)),
      (inspect x (forward B) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      (s.next (p x)).run (RoK.PermQuery.answer p) = some r ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        evalWithAnswerFn (answers q) B = (s.next (q x)).run (RoK.PermQuery.answer q) ∧
        (forward B).trace (RoK.PermQuery.answer q) =
          s.before.reverse.map forwardEntry ++ (.inl x,q x) :: (s.next (q x)).trace (RoK.PermQuery.answer q) := by
  intro B x
  have seen := CheckpointBlockCoverage.returned_read p a seed A r returned _ (CheckpointBlockCoverage.file_query p a seed r.1 40)
  obtain ⟨s,site⟩ := first_found x (forward B) [] p (by simp) (forward_first p B x seen)
  have atSite := site
  rw [inspect,ite_eq_right (by simp)] at atSite
  obtain ⟨old,fresh,run⟩ := located x (forward B) [] p (by simp [RoK.Agrees]) (by simp) s atSite
  refine ⟨s,site,old,fresh,?_,?_⟩
  · exact (run p old).1.symm.trans ((forward_run p B).trans ((guard_value a seed p A).trans returned))
  · intro q okay
    exact ⟨(forward_run q B).symm.trans (run q okay).1,by simpa using (located_log p B x [] s atSite q okay).1⟩
theorem forward_trace (p : Equiv.Perm Block) (A : OracleComp PermSpec α) :
    (forward A).trace (RoK.PermQuery.answer p) =
      (runLog (answers p) A).map (fun e => forwardEntry (e.1,e.2)) := by
  induction A using OracleComp.inductionOn with
  | pure _ => rfl
  | query_bind t next ih =>
    rw [runLog_query_bind,List.map_cons]
    change (Sum.inl t,p t) :: _ = (Sum.inl t,p t) :: _
    exact congrArg ((Sum.inl t,p t) :: ·) (ih (p t))

open HistoryAddressResume HistoryJointOracle HistoryByteSubmission HistoryCheckpointBytes
variable (a : Application) (seed : List UInt8)

def byteCalls : QueryImpl Spec (OracleComp Mixed) := ⟨fun q => liftM (Mixed.query (.inl q))⟩

noncomputable def verified (A : OracleComp Mixed (Option (Submission a seed))) :=
  (do
    let some r ← A | return none
    if ← simulateQ byteCalls (check a seed r) then return some r else return none :
      OracleComp Mixed (Option (Submission a seed)))

theorem verified_row (p : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed)))
    (r : Submission a seed) :
    let H := Duplex.oracle ⟨p⟩ (tag a seed)
    evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r ↔
      evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r ∧
        checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof H) r.1 r.2 := by
  intro H
  rw [(mixed a seed p _).1,(mixed a seed p A).1]
  let M := mixedAnswers H p
  change evalWithAnswerFn M (verified a seed A) = _ ↔ _
  have eq : (⟨fun q => evalWithAnswerFn M (byteCalls q)⟩ : QueryImpl Spec Id) = answer H := by
    ext q; rfl
  rw [verified,evalWithAnswerFn_bind]
  cases raw : evalWithAnswerFn M A with
  | none => simp
  | some row =>
    change (evalWithAnswerFn M (simulateQ byteCalls (check a seed row) >>= _) = some r) ↔ _
    rw [evalWithAnswerFn_bind,evalWithAnswerFn_simulateQ,eq]
    cases ok : evalWithAnswerFn (answer H) (check a seed row)
    · simp only [Bool.false_eq_true,ite_false,evalWithAnswerFn_pure,reduceCtorEq,false_iff,not_and]
      rintro eqRow hold
      have same : row = r := Option.some.inj eqRow
      subst r
      exact Bool.false_ne_true (ok.symm.trans ((checked_row a seed H row).2 hold))
    · simp only [ite_true,evalWithAnswerFn_pure,Option.some.injEq]
      constructor
      · rintro rfl; exact ⟨rfl,(checked_row a seed H row).1 ok⟩
      · exact And.left

theorem accepted_site (p : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed)))
    (r : Submission a seed) (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r)
    (accepted : checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof
      (Duplex.oracle ⟨p⟩ (tag a seed))) r.1 r.2) :
    let B := simulateQ (lower a seed) (guard a seed (verified a seed A))
    let x := finalInput a seed r.1 p
    ∃ s : Site Block (Option (Submission a seed)),
      (inspect x (forward B) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      (s.next (p x)).run (RoK.PermQuery.answer p) = some r ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        evalWithAnswerFn (answers q) B = (s.next (q x)).run (RoK.PermQuery.answer q) ∧
        (forward B).trace (RoK.PermQuery.answer q) =
          s.before.reverse.map forwardEntry ++ (.inl x,q x) :: (s.next (q x)).trace (RoK.PermQuery.answer q) :=
  returned_site a seed p (verified a seed A) r ((verified_row a seed p A r).2 ⟨returned,accepted⟩)

end ProtogaLattice.Exec.IVC.CheckpointBlockExposure
