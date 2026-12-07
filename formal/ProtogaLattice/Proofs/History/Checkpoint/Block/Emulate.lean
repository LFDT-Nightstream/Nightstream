import ProtogaLattice.Proofs.History.Checkpoint.Block.Chosen

/-! # Checking a retry report through the original permutation and its inverse -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockEmulate
open CheckpointPermutation CheckpointFinalBlock CheckpointBlockFamily CheckpointBlockVisit CheckpointBlockVisits
open RoK (PermQuery)
open RoK.PermQuery (answer)
open RoK.SelectedCheckpoint (Program)
local notation "Q" => Params.v1Modulus

def outputChange (old center : Block) (y : Words) : Equiv.Perm Block :=
  (Equiv.swap old center).trans (Equiv.swap center (withFinal old y))

theorem candidate (x : Block) (h : History) (p : Completion h) (fresh : x ∉ h.map Prod.fst)
    (room : h.length < Q^5) (y : UnusedWords (key x h p) h) :
    let center := key x h p
    let e := bins x center h fresh (hub_free (p.val x) h room)
    let next := (e ((e.symm (own x h p room)).1,y)).val
    next = p.val.trans (outputChange (p.val x) center y.val) := by
  intro center e next
  change retryPerm (retryPerm p.val x (finalWords center)) x y.val = _
  have back : withFinal (p.val x) (finalWords center) = center := by
    exact (hub_words (p.val x) (finalWords center) h room).symm.trans (reset center)
  apply Equiv.ext
  intro z
  simp only [retryPerm,Equiv.trans_apply,Equiv.swap_apply_left,back,outputChange]
  rw [show withFinal center y.val = _ from hub_words (p.val x) y.val h room]

def physicalQuery {S : Type} (change : Equiv.Perm S) : PermQuery S → PermQuery S
  | .inl x => .inl x
  | .inr y => .inr (change.symm y)

def virtualAnswer {S : Type} (change : Equiv.Perm S) : PermQuery S → S → S
  | .inl _, v => change v
  | .inr _, v => v

theorem query_law {S : Type} (p change : Equiv.Perm S) (t : PermQuery S) :
    virtualAnswer change t (answer p (physicalQuery change t)) = answer (p.trans change) t := by
  cases t <;> rfl

def logged {S α : Type} (change : Equiv.Perm S) :
    Program S α → List (PermQuery S × S) → Program S (α × List (PermQuery S × S))
  | .pure v,prior => .pure (v,prior.reverse)
  | .query t k,prior => .query (physicalQuery change t) fun b =>
    let u := virtualAnswer change t b
    logged change (k u) ((t,u)::prior)

theorem simulate_law {S α : Type} (p change : Equiv.Perm S) (A : Program S α)
    (prior : List (PermQuery S × S)) :
    (logged change A prior).run (answer p) =
      (A.run (answer (p.trans change)), prior.reverse ++ A.trace (answer (p.trans change))) ∧
      ((logged change A prior).trace (answer p)).length = (A.trace (answer (p.trans change))).length := by
  induction A generalizing prior with
  | pure v => exact ⟨by simp [logged,RoK.OracleComp.trace],rfl⟩
  | query t k ih =>
    simp only [logged,RoK.OracleComp.run,RoK.OracleComp.trace,query_law,List.length_cons]
    obtain ⟨row,cost⟩ := ih (answer (p.trans change) t) ((t,answer (p.trans change) t)::prior)
    exact ⟨by simpa only [List.reverse_cons,List.append_assoc,List.singleton_append] using row,congrArg Nat.succ cost⟩

def resume {α : Type} (x old center : Block) (y : Words) (k : Block → Program Block α) :=
  let b := withFinal old y
  logged (outputChange old center y) (k b) [(.inl x,b)]

theorem candidate_resume {α : Type} (x : Block) (h : History) (p : Completion h) (fresh : x ∉ h.map Prod.fst)
    (room : h.length < Q^5) (y : UnusedWords (key x h p) h) (k : Block → Program Block α) :
    let center := key x h p
    let e := bins x center h fresh (hub_free (p.val x) h room)
    let next := (e ((e.symm (own x h p room)).1,y)).val
    let run := resume x (p.val x) center y.val k
    run.run (answer p.val) =
      ((k (next x)).run (answer next),(.inl x,next x)::(k (next x)).trace (answer next)) ∧
      (run.trace (answer p.val)).length = ((k (next x)).trace (answer next)).length := by
  intro center e next run
  have law := candidate x h p fresh room y
  change next = p.val.trans (outputChange (p.val x) center y.val) at law
  have out : next x = withFinal (p.val x) y.val := by
    rw [law]
    simp [outputChange]
  dsimp only [run,resume]
  rw [← out]
  exact (by simpa only [←law,List.reverse_cons,List.reverse_nil,List.nil_append,List.singleton_append] using
    simulate_law p.val (outputChange (p.val x) center y.val) (k (next x)) [(Sum.inl x,next x)])

open CheckpointBlockChosen CheckpointBlockWork AdaptiveFoldGame

def escapes (root : Fin Duplex.capacity → F) : History → List (PermQuery Block × Block) → Bool
  | _, [] => false
  | h,(t,b)::more =>
    (!decide (RoK.PermQuery.Known h t) && decide (b.2 ∈ RoK.knownCaps {root} h t)) ||
      escapes root (RoK.PermQuery.reveal t b :: h) more

theorem escapes_iff (root : Fin Duplex.capacity → F) (h : History) (tr : List (PermQuery Block × Block)) :
    escapes root h tr = true ↔ RoK.TraceEscapes (RoK.capEsc {root}) h tr := by
  induction tr generalizing h with
  | nil => simp [escapes,RoK.TraceEscapes]
  | cons e _ ih =>
    obtain ⟨t,b⟩ := e
    simp [escapes,RoK.TraceEscapes,RoK.capEsc,ih]

def finish {α : Type} (root : Fin Duplex.capacity → F) (h : History) (x : Block)
    (change : Equiv.Perm Block) (input : α → Program Block Block) :
    Option α × List (PermQuery Block × Block) → Program Block (Option α)
  | (none,_) => .pure none
  | (some r,tr) => (fun v => if v.1 = x ∧ escapes root h tr = false then some r else none) <$>
      logged change (input r) []

def readReport {α : Type} (root : Fin Duplex.capacity → F) (h : History) (x old center : Block)
    (y : Words) (k : Block → Program Block (Option α)) (input : α → Program Block Block) :=
  (resume x old center y k).bind (finish root h x (outputChange old center y) input)

theorem accepted_row (a : Application) (seed : List UInt8) (x : Block) (h : History)
    (q : World) (k : Block → Machine a seed) (r : Row a seed)
    (got : (k (q x)).run (answer q) = some r) :
    let tr := (.inl x,q x)::(k (q x)).trace (answer q)
    report a seed x k h q = if finalInput a seed r.1 q = x ∧
        escapes (Duplex.rootOf (tag a seed)) h tr = false then some r else none := by
  intro tr
  let good := finalInput a seed r.1 q = x ∧ escapes (Duplex.rootOf (tag a seed)) h tr = false
  change _ = if good then some r else none
  by_cases legal : good
  · rw [ite_eq_left legal]
    apply (report_iff ..).mpr
    exact ⟨got,legal.1,fun hit => Bool.false_ne_true (legal.2.symm.trans ((escapes_iff ..).2 hit))⟩
  · rw [ite_eq_right legal]
    cases read : report a seed x k h q with
    | none => rfl
    | some v =>
      obtain ⟨vGot,same,clean⟩ := (report_iff a seed x k h q v).1 read
      have eq : v = r := Option.some.inj (vGot.symm.trans got)
      subst v
      exact (legal ⟨same,Bool.eq_false_iff.mpr (fun esc => clean ((escapes_iff ..).mp esc))⟩).elim

theorem candidate_report (a : Application) (seed : List UInt8) (x : Block) (h : History)
    (p : Completion h) (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^5)
    (y : UnusedWords (key x h p) h) (k : Block → Machine a seed) :
    let center := key x h p
    let e := bins x center h fresh (hub_free (p.val x) h room)
    let next := (e ((e.symm (own x h p room)).1,y)).val
    let call := readReport (Duplex.rootOf (tag a seed)) h x (p.val x) center y.val k (fun r => inputProgram a seed r.1)
    let row := (k (next x)).run (answer next)
    call.run (answer p.val) = report a seed x k h next ∧
      (call.trace (answer p.val)).length ≤ ((k (next x)).trace (answer next)).length +
        ((row.map fun r => inputCalls a seed r.1).getD 0) := by
  intro center e next call row
  have world := candidate x h p fresh room y
  change next = p.val.trans (outputChange (p.val x) center y.val) at world
  obtain ⟨value,cost⟩ := candidate_resume x h p fresh room y k
  let suffix := (.inl x,next x)::(k (next x)).trace (answer next)
  let root := Duplex.rootOf (tag a seed)
  change (resume x (p.val x) center y.val k).run (answer p.val) = (row,suffix) at value
  dsimp only [call,readReport]
  rw [RoK.OracleComp.run_bind,RoK.OracleComp.trace_bind,value,List.length_append,cost]
  cases hr : row with
  | none =>
    constructor
    · change none = report a seed x k h next
      have here : (k (next x)).run (answer next) = none := hr
      simp only [report,record_value,here,bind,Option.bind]
    · exact le_rfl
  | some r =>
    let address := inputProgram a seed r.1
    obtain ⟨addr,calls⟩ := simulate_law p.val (outputChange (p.val x) center y.val) address []
    rw [←world] at addr calls
    have addressEq := input_value a seed next r.1
    change address.run (answer next) = finalInput a seed r.1 next at addressEq
    rw [addressEq] at addr
    constructor
    · change ((fun v => if v.1 = x ∧ escapes root h suffix = false then some r else none) <$>
        logged _ address []).run (answer p.val) = report a seed x k h next
      rw [RoK.OracleComp.run_map,addr]
      have here : (k (next x)).run (answer next) = some r := hr
      rw [accepted_row a seed x h next k r here]
    · simp only [finish,RoK.OracleComp.trace_map,Option.map_some,Option.getD_some]
      apply Nat.add_le_add_left
      exact calls.le.trans (trace_bound (answer next) (input_bound a seed r.1))

end ProtogaLattice.Exec.IVC.CheckpointBlockEmulate
