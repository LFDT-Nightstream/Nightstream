import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Program

/-! # Primitive calls for locating the original file and trying its alternate final challenges -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairCalls
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressPrefixes CheckpointBlockChosen CheckpointPermutation
  CheckpointBlockWork CheckpointBlockExposure CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockSampling
  CheckpointFinalBlock CheckpointNestedBlock CheckpointPairOracle CheckpointPairProgram
open RoK.SelectedCheckpoint (Program Site locate inspect)
open RoK.PermQuery (answer)
open OracleComp OracleSpec
local notation "Q" => Params.v1Modulus

theorem entry_bound {α : Type} (M : QueryImpl Mixed Id) (A : OracleComp Mixed α) (N : ℕ)
    (bounded : MixedBound A N) (e) (seen : e ∈ runLog M A) : callBound e.1 ≤ N := by
  induction A using OracleComp.inductionOn generalizing N with
  | pure v => simp at seen
  | query_bind t k ih =>
    rw [runLog_query_bind,List.mem_cons] at seen
    obtain ⟨here,tail⟩ := (isQueryBound_query_bind_iff ..).1 bounded
    rcases seen with rfl | rest
    · exact here
    · exact (ih (M t) _ (tail _) rest).trans (Nat.sub_le ..)

theorem prefix_calls {F : Type} {r : ℕ} (p : Fin (r+1) × Fin (r+1)) (xs ys : List (RoK.SpongeOp F)) :
    RoK.Duplex.callsFrom p xs ≤ RoK.Duplex.callsFrom p (xs++ys) := by
  induction xs generalizing p with
  | nil => exact Nat.zero_le _
  | cons t ts ih => exact Nat.add_le_add_left (ih _) _

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (N : ℕ)
local notation "P" => forward (checkedProgram a seed A)
local notation "MixedLimit" => MixedBound (guard a seed (verified a seed A)) N

theorem address_callBound (f : File a seed) :
    inputCalls a seed f ≤ callBound (.inl (HistoryAdaptiveFork.checkpoint a seed f,40)) := by
  change addressCalls (beforeF a seed f ++ [absorb "fold/F" (RqC.encodeVec f.proof.F)]) ≤
    addressCalls (alphaAddress a seed f ++ [LaneFinalFork.request])
  rw [address]
  unfold addressCalls RoK.Duplex.calls
  let pre := beforeF a seed f ++ [absorb "fold/F" (RqC.encodeVec f.proof.F)]
  have eq : (beforeF a seed f ++ [absorb "fold/F" (RqC.encodeVec f.proof.F),squeeze "fold/alpha" kindC 1]) ++ [LaneFinalFork.request] =
      pre ++ [squeeze "fold/alpha" kindC 1,LaneFinalFork.request] := by simp [pre,List.append_assoc]
  rw [eq,List.map_append (f := Duplex.opOf (q := Q)) (l₁ := pre)]
  exact prefix_calls (r := Duplex.rate) (0,Fin.last Duplex.rate) (pre.map Duplex.opOf) _

theorem address_bound (p : World) (r : Row a seed) (row : (P).run (answer p) = some r) (bound : MixedLimit) :
    inputCalls a seed r.1 ≤ N := by
  let V := verified a seed A
  let M := mixedAnswers (Duplex.oracle ⟨p⟩ (tag a seed)) p
  let q : Mixed.Domain := .inl (HistoryAdaptiveFork.checkpoint a seed r.1,40)
  have value : evalWithAnswerFn M V = some r :=
    ((mixed a seed p V).1).symm.trans ((guard_value a seed p V).symm.trans ((forward_run p _).symm.trans row))
  have seen : ⟨q,M q⟩ ∈ runLog M (guard a seed V) := by
    unfold CheckpointPermutation.guard
    rw [runLog_bind,value]
    apply List.mem_append_right
    change _ ∈ runLog M ((liftM (Mixed.query q)) >>= _)
    rw [runLog_query_bind]
    exact List.mem_cons_self
  have price : callBound q ≤ N := entry_bound M (CheckpointPermutation.guard a seed V) N bound ⟨q,M q⟩ seen
  refine LE.le.trans ?_ price
  exact address_callBound a seed r.1

open CheckpointUnusedSampler

theorem scan_stops (p : World) (x : Block) (s : Site Block (Option (Row a seed)))
    (found : (locate x P []).run (answer p) = .found s) (bound : MixedLimit)
    (room : s.before.length < Q^5) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) :
    let agrees := (RoK.SelectedCheckpoint.located x P [] p (by simp [RoK.Agrees]) (by simp) s found).1
    let fresh := (RoK.SelectedCheckpoint.located x P [] p (by simp [RoK.Agrees]) (by simp) s found).2.1
    ((scan a seed x (p x) s.before s.next room slack n bits).trace p).length ≤
      (trial ⟨p,agrees⟩ fresh room (report a seed x s.next s.before) slack n bits).2 * (2*N) := by
  dsimp only
  have whole := mixed_bound a seed _ N bound
  have safe := of_lowered (checkedProgram a seed A)
  have valid := at_location safe [] p s found
  obtain ⟨agrees,fresh,unroll⟩ := RoK.SelectedCheckpoint.located x P [] p (by simp [RoK.Agrees]) (by simp) s found
  let w : Completion s.before := ⟨p,agrees⟩
  let b := key x s.before w
  have each (y : UnusedWords b s.before) : ((readAt a seed x (p x) s.before s.next y.val).trace p).length ≤ 2*N := by
    let q := CheckpointPairOracle.next w fresh room y
    have price := (readAt_law a seed x s.before w fresh room y s.next valid).2
    have same : RoK.Agrees q s.before := (bins x b s.before fresh (hub_free (p x) s.before room)
      (((bins x b s.before fresh (hub_free (p x) s.before room)).symm (own x s.before w room)).1,y)).property.1
    have log := (located_log p (checkedProgram a seed A) x [] s found q same).1
    have total := trace_bound (answer q) whole
    change ((P).trace (answer q)).length ≤ N at total
    simp only [List.reverse_nil,List.map_nil,List.nil_append] at log
    rw [log,List.length_append,List.length_cons] at total
    change _ ≤ ((s.next (q x)).trace (answer q)).length +
      (((s.next (q x)).run (answer q)).map fun r => inputCalls a seed r.1).getD 0 at price
    apply price.trans
    cases hr : (s.next (q x)).run (answer q) with
    | none => simp only [Option.map_none,Option.getD_none,add_zero]; omega
    | some r =>
      have inner := address_bound a seed A N q r ((unroll q same).1.trans hr) bound
      simp only [Option.map_some,Option.getD_some]
      omega
  unfold scan
  rw [RoK.OracleComp.trace_map]
  rw [trial_count]
  apply first_stopped_cost
  · intro y
    rw [RoK.OracleComp.run_map,(readAt_law a seed x s.before w fresh room y s.next valid).1]
    exact Option.isSome_map
  · intro y
    rw [RoK.OracleComp.trace_map]
    exact each y

theorem scan_cost (p : World) (x : Block) (s : Site Block (Option (Row a seed)))
    (found : (locate x P []).run (answer p) = .found s) (bound : MixedLimit)
    (room : s.before.length < Q^5) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) :
    ((scan a seed x (p x) s.before s.next room slack n bits).trace p).length ≤ n*(2*N) := by
  apply (scan_stops a seed A N p x s found bound room slack n bits).trans
  rw [trial_count]
  exact Nat.mul_le_mul_right _ (search_calls_le ..)

theorem run_stops (p : World) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) (budget : MixedLimit) :
    ((CheckpointPairProgram.run a seed A slack n bits).trace p).length ≤
      3*N+1+(CheckpointPhysicalPair.counted a seed A slack n bits p).2*(2*N) := by
  unfold CheckpointPhysicalPair.counted
  dsimp only
  have bounded := mixed_bound a seed _ N budget
  have safe := of_lowered (checkedProgram a seed A)
  have origCost := (lower_law p safe).2.le.trans (trace_bound (answer p) bounded)
  unfold CheckpointPairProgram.run
  rw [RoK.OracleComp.trace_bind,List.length_append,(lower_law p safe).1]
  cases orig : (P).run (answer p) with
  | none =>
    change ((CheckpointPairOracle.lower P).trace p).length + 0 ≤ _
    omega
  | some r =>
    simp only [inspect,List.map_nil,List.not_mem_nil,ite_false]
    have addr := (lower_law p (input_forward a seed r)).1.trans (input_value a seed p r.1)
    have addressCost := (lower_law p (input_forward a seed r)).2.le.trans
      ((trace_bound (answer p) (input_bound a seed r.1)).trans (address_bound a seed A N p r orig budget))
    let x := finalInput a seed r.1 p
    have loc := lower_law p (locate_forward safe x [])
    have locatorCost := trace_bound (answer p) (RoK.SelectedCheckpoint.locate_budget x P [] N bounded)
    simp only [select,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,addr,List.length_append]
    simp only [← show x = finalInput a seed r.1 p from rfl]
    rw [loc.1,loc.2]
    cases chosen : (locate x P []).run (answer p) with
    | previous | absent | inverse =>
      change _ + (_ + (_ + 0)) ≤ _
      omega
    | found s =>
      by_cases room : s.before.length < Q^5
      · obtain ⟨agree,fresh,_⟩ := RoK.SelectedCheckpoint.located x P [] p (by simp [RoK.Agrees]) (by simp) s chosen
        have live := And.intro agree (And.intro fresh room)
        simp only [dite_eq_left live,CheckpointPhysicalPair.resume,atSite,dite_eq_left room,RoK.OracleComp.trace,List.length_cons,RoK.OracleComp.trace_map]
        have loop := scan_stops a seed A N p x s chosen budget room slack n bits
        omega
      · have dead : ¬(RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Q^5) := fun yes => room yes.2.2
        simp only [dite_eq_right dead,atSite,dite_eq_right room,RoK.OracleComp.trace,List.length_nil]
        omega


theorem run_bound (p : World) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) (budget : MixedLimit) :
    ((CheckpointPairProgram.run a seed A slack n bits).trace p).length ≤ 3*N+1+n*(2*N) := by
  exact (run_stops a seed A N p slack n bits budget).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ (CheckpointPhysicalPair.retries_le a seed A slack n bits p)) _)

end ProtogaLattice.Exec.IVC.CheckpointPairCalls
