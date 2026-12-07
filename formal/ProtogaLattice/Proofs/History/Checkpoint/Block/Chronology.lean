import ProtogaLattice.Proofs.History.Checkpoint.Block.Exposure

/-! # Backtracking the accepted file’s absorb operations before its first final block query -/

namespace ProtogaLattice.RoK

open Equiv PermQuery
variable {R C : Type*} [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C]
local notation "B" => R × C

theorem chain_before_reply {roots : Finset C} {p : Perm B} {h : List (B × B)} {t : PermQuery B}
    (agrees : Agrees p h) (ok : ¬ (¬Known h t ∧ answer p t ∈ capEsc roots h t))
    {s : B} (identified : s.2 = t.cap ∨ ∃ v ∈ h, v.1.2 = s.2)
    {ch : List (B × B)} (chain : BTChain roots (reveal t (answer p t)::h) s ch) :
    BTChain roots h s ch := by
  by_cases hk : Known h t
  · have already := reveal_mem_of_known agrees hk
    exact btChain_mono (fun q hq => (List.mem_cons.mp hq).elim (fun eq => eq ▸ already) id) chain
  have hc : (answer p t).2 ∉ knownCaps roots h t := fun hm => ok ⟨hk, by simp [capEsc,hm]⟩
  obtain ⟨hr,hd,old⟩ := not_mem_knownCaps agrees hc
  cases t with
  | inl x =>
    apply (btChain_cons_newOut hr (Ne.symm hd) old chain).1
    rcases identified with hx | ⟨v,hv,hvS⟩
    · exact fun eq => hd (eq.symm.trans hx)
    · exact fun eq => (old v hv).1 (hvS.trans eq)
  | inr y => exact btChain_cons_newIn hr hd old chain

theorem chain_before_tail {roots : Finset C} {p : Perm B} {s : B} {ch : List (B × B)}
    (tail : List (PermQuery B × B)) (h : List (B × B))
    (consistent : ∀ e ∈ tail, e.2 = answer p e.1) (agrees : Agrees p h)
    (marked : ∃ v ∈ h, v.1.2 = s.2)
    (ok : ¬TraceEscapes (capEsc roots) h tail) (chain : BTChain roots (known h tail) s ch) :
    BTChain roots h s ch := by
  induction tail generalizing h with
  | nil => exact chain
  | cons e tail ih =>
    obtain ⟨t,u⟩ := e
    obtain rfl : u = answer p t := consistent _ List.mem_cons_self
    simp only [TraceEscapes, not_or] at ok
    apply chain_before_reply agrees ok.1 (Or.inr marked)
    apply ih (reveal t (answer p t)::h) (fun e he => consistent _ (List.mem_cons_of_mem _ he))
      (agrees_reveal_cons.mpr ⟨agrees,rfl⟩) _ ok.2 chain
    obtain ⟨v,hv,mark⟩ := marked
    exact ⟨v,List.mem_cons_of_mem _ hv,mark⟩

theorem chain_at_forward_query {roots : Finset C} {p : Perm B} {x : B} {ch : List (B × B)}
    (tail : List (PermQuery B × B)) (h : List (B × B))
    (consistent : ∀ e ∈ tail, e.2 = answer p e.1) (agrees : Agrees p h)
    (ok : ¬TraceEscapes (capEsc roots) h ((Sum.inl x,p x)::tail))
    (chain : BTChain roots (known h ((Sum.inl x,p x)::tail)) x ch) :
    BTChain roots h x ch := by
  simp only [TraceEscapes,not_or] at ok
  have tailChain := chain_before_tail tail ((x,p x)::h) consistent
    (agrees_cons.mpr ⟨rfl,agrees⟩) ⟨(x,p x),List.mem_cons_self,rfl⟩ ok.2 chain
  exact chain_before_reply (t := Sum.inl x) agrees ok.1 (Or.inl rfl) tailChain

omit [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C] in
theorem chain_pairs {roots : Finset C} {h : List (B × B)} {s : B} {ch : List (B × B)}
    (chain : BTChain roots h s ch) : ∀ e ∈ ch, e ∈ h := by
  induction ch generalizing s with
  | nil => simp
  | cons e es ih =>
    intro v hv
    rcases List.mem_cons.mp hv with rfl | rest
    · exact chain.1
    · exact ih chain.2.2 _ rest

end ProtogaLattice.RoK

namespace ProtogaLattice.Exec.IVC.CheckpointBlockChronology
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointPermutation CheckpointFinalBlock RoK

theorem absorber_exposed (pp : F × F) (pre : Transcript) (payload : List UInt8) (p : Equiv.Perm Block)
    (h : List (Block × Block)) (tail : List (PermQuery Block × Block))
    (consistent : ∀ e ∈ tail, e.2 = PermQuery.answer p e.1) (agrees : Agrees p h) :
    let roots := ({Duplex.rootOf pp} : Finset (Fin Duplex.capacity → F))
    let x := input p pp pre payload
    let tr := (absorbProgram pp pre payload).trace p
    let rest := (Sum.inl x,p x)::tail
    ¬ TraceEscapes (capEsc roots) h rest → (∀ e ∈ tr, e ∈ known h rest) →
      ∀ e ∈ tr, e ∈ h := by
  intro roots x tr rest clean logged e he
  let ops := ((pre ++ [HistoryAddressPrefixes.absorb "fold/F" payload]).map (Duplex.opOf (q := Params.v1Modulus)))
  have eq : (((RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf pp) ops).run p).1.block) = x := by
    simp only [x, input, absorbed, Duplex.run_eq, ops]
  have follows := RoK.Duplex.follows_run (⇑p) (Duplex.rootOf pp) ops
  rw [eq] at follows
  have chain : BTChain roots (known h rest) x (tr.reverse ++ []) :=
    RoK.Duplex.btChain_follows follows logged (show Duplex.rootOf pp ∈ roots from Finset.mem_singleton_self _)
  exact chain_pairs (chain_at_forward_query tail h consistent agrees clean chain) e (by simpa using he)

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
open CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure OracleComp OracleSpec
open RoK.SelectedCheckpoint

theorem known_forward (h past : List (Block × Block)) :
    RoK.known past (h.reverse.map forwardEntry) = h ++ past := by
  induction h with
  | nil => rfl
  | cons e h ih =>
    rw [List.reverse_cons,List.map_append,RoK.known_append,ih]
    rfl

theorem returned_history (a : Application) (seed : List UInt8) (p : Equiv.Perm Block)
    (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r) :
    let B := simulateQ (lower a seed) (guard a seed A)
    let x := finalInput a seed r.1 p
    let pp := tag a seed
    let tr := (absorbProgram pp (beforeF a seed r.1) (RqC.encodeVec r.1.proof.F)).trace p
    ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf pp}) [] ((forward B).trace (RoK.PermQuery.answer p)) →
    ∃ s : Site Block (Option (Submission a seed)),
      (inspect x (forward B) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ (∀ e ∈ tr, e ∈ s.before) ∧
      (s.next (p x)).run (RoK.PermQuery.answer p) = some r ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        finalInput a seed r.1 q = x ∧
        evalWithAnswerFn (answers q) B = (s.next (q x)).run (RoK.PermQuery.answer q) ∧
        (forward B).trace (RoK.PermQuery.answer q) =
          s.before.reverse.map forwardEntry ++ (.inl x,q x) :: (s.next (q x)).trace (RoK.PermQuery.answer q) := by
  intro B x pp tr clean
  obtain ⟨s,site,old,fresh,original,law⟩ := returned_site a seed p A r returned
  have splitLog := (law p old).2
  let suffix := (Sum.inl x,p x) :: (s.next (p x)).trace (RoK.PermQuery.answer p)
  have known : RoK.known [] (s.before.reverse.map forwardEntry) = s.before := (known_forward s.before []).trans (List.append_nil _)
  change (forward B).trace (RoK.PermQuery.answer p) = s.before.reverse.map forwardEntry ++ suffix at splitLog
  have cleanTail : ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf pp}) s.before suffix := by
    rw [splitLog,RoK.traceEscapes_append,known] at clean
    exact fun h => clean (Or.inr h)
  have seen : ∀ e ∈ tr, e ∈ RoK.known s.before suffix := by
    intro e he
    have full := CheckpointBlockCoverage.returned_read p a seed A r returned e
      ((CheckpointBlockCoverage.file_prefix p a seed r.1 40).subset he)
    change e ∈ (runLog (answers p) B).map (fun z => (z.1,z.2)) at full
    have found : forwardEntry e ∈ (forward B).trace (RoK.PermQuery.answer p) := by
      rw [forward_trace]
      obtain ⟨entry,mem,rfl⟩ := List.mem_map.mp full
      exact List.mem_map_of_mem mem
    have recorded : e ∈ RoK.known [] ((forward B).trace (RoK.PermQuery.answer p)) :=
      RoK.mem_known.mpr (Or.inr ⟨_,found,rfl⟩)
    rwa [splitLog,RoK.known_append,known] at recorded
  have earlier := absorber_exposed pp (beforeF a seed r.1) (RqC.encodeVec r.1.proof.F) p
    s.before ((s.next (p x)).trace (RoK.PermQuery.answer p)) (fun _ he => RoK.OracleComp.eq_of_mem_trace he)
    old cleanTail seen
  refine ⟨s,site,old,fresh,earlier,original,fun q ok => ⟨?_,law q ok⟩⟩
  exact replay_input p pp (beforeF a seed r.1) (RqC.encodeVec r.1.proof.F) q
    (fun e he => ok e (earlier e he))

theorem accepted_history (a : Application) (seed : List UInt8) (p : Equiv.Perm Block)
    (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r)
    (accepted : checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof
      (Duplex.oracle ⟨p⟩ (tag a seed))) r.1 r.2) :
    let B := simulateQ (lower a seed) (guard a seed (verified a seed A))
    let x := finalInput a seed r.1 p
    let pp := tag a seed
    let tr := (absorbProgram pp (beforeF a seed r.1) (RqC.encodeVec r.1.proof.F)).trace p
    ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf pp}) [] ((forward B).trace (RoK.PermQuery.answer p)) →
    ∃ s : Site Block (Option (Submission a seed)),
      (inspect x (forward B) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ (∀ e ∈ tr, e ∈ s.before) ∧
      (s.next (p x)).run (RoK.PermQuery.answer p) = some r ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        finalInput a seed r.1 q = x ∧
        evalWithAnswerFn (answers q) B = (s.next (q x)).run (RoK.PermQuery.answer q) ∧
        (forward B).trace (RoK.PermQuery.answer q) =
          s.before.reverse.map forwardEntry ++ (.inl x,q x) :: (s.next (q x)).trace (RoK.PermQuery.answer q) :=
  returned_history a seed p (verified a seed A) r ((verified_row a seed p A r).2 ⟨returned,accepted⟩)

open Finset Fintype in
open scoped Classical in
theorem checked_capacity (a : Application) (seed : List UInt8)
    (A : OracleComp Mixed (Option (Submission a seed))) (calls : ℕ) :
    let B := forward (simulateQ (lower a seed) (guard a seed (verified a seed A)))
    B.QueryBound calls → calls ≤ Params.v1Modulus^12 →
    ((Finset.univ.filter (fun p : Equiv.Perm Block => RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag a seed)})
      [] (B.trace (RoK.PermQuery.answer p)))).card : ℚ) / (Fintype.card Block).factorial ≤
      ((calls^2 + calls : ℕ) : ℚ) / (Params.v1Modulus^4-1 : ℕ) :=
  CheckpointBlockCoverage.capacity_loss (tag a seed) _ calls

end ProtogaLattice.Exec.IVC.CheckpointBlockChronology
