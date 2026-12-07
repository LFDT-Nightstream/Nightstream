import ProtogaLattice.Proofs.Security.Oracle.OracleSearch
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Fork.Trials

/-!
# Running a coordinate fork using the observed permutation as the only oracle
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalObservedFork

open AkitaTerminalPool AkitaTerminalPoolFields AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding
  AkitaTerminalWorldMap AkitaTerminalPoolSimulation AkitaTerminalPoolPatch AkitaTerminalForkFamily
  AkitaTerminalForkTrials RoK RoK.PermutationWalk Equiv

def reroute (base a b : Tuple) (states : Vector State 38) : Option (Perm State) := do
  let v := pack states
  let m := message v
  if read : Target a m then
    let ref := (bytesBetween base a).symm ⟨m,read⟩
    let dst := bytesBetween base b ref
    let cs := fun i => (states.get i).2
    let back := patch cs (work v) (unused v) m ref.val
    let forth := patch cs (work v) (unused v) ref.val dst.val
    return back.trans forth
  else none

set_option maxRecDepth 8192 in
theorem reroute_chart (h : History) (x : State) (base a b : Tuple) (q : Fiber h x base) :
    let old := retarget h x base a q
    reroute base a b (outputs old.val x) = some ((edit a q).symm.trans (edit b q)) := by
  let raw : RingFiber (base.map ring) := ⟨message (tape q.val x),q.property.2.2.2⟩
  let dst := bytesBetween base a raw
  let old := retarget h x base a q
  have carried := carries h x (profile q.val x) q.property.2.1 (work (tape q.val x)) (unused (tape q.val x))
    raw.val dst.val q.val ⟨q.property.1,observed q.val x⟩
  obtain ⟨_,caps,workEq,msgEq,tailEq⟩ := (realized_iff ..).mp carried
  change profile old.val x = profile q.val x at caps
  change work (tape old.val x) = _ at workEq
  change message (tape old.val x) = dst.val at msgEq
  change unused (tape old.val x) = _ at tailEq
  let msg : RingFiber (a.map ring) := ⟨message (tape old.val x),old.property.2.2.2⟩
  have backEq : (bytesBetween base a).symm msg = raw :=
    (bytesBetween base a).symm_apply_eq.mpr (Subtype.ext msgEq)
  change reroute base a b (outputs old.val x) = _
  simp only [reroute,show pack (outputs old.val x)=tape old.val x from rfl,dite_eq_left old.property.2.2.2,pure]
  change some ((patch (profile old.val x) _ _ msg.val ((bytesBetween base a).symm msg).val).trans
    (patch (profile old.val x) _ _ ((bytesBetween base a).symm msg).val ((bytesBetween base b) ((bytesBetween base a).symm msg)).val)) = _
  rw [backEq,caps,workEq,tailEq,show msg.val=dst.val from msgEq]
  apply congrArg some
  apply congrArg (fun e : Perm State => e.trans (edit b q))
  exact RateSwap.reversed ..

def simulateFrom {α : Type*} (x : State) (base a b : Tuple) (rest : OracleComp (PermQuery State) State α) :=
  collect (continueWith (reroute base a b) rest) [] x 38

theorem switch_chart {S : Type*} (f g p : Perm S) :
    (f.symm.trans g).permCongr (f.permCongr p) = g.permCongr p := by
  ext s
  simp

set_option maxRecDepth 8192 in
theorem simulation {α : Type*} (h : History) (x : State) (base a b : Tuple) (q : Fiber h x base) (rest : OracleComp (PermQuery State) State α) :
    (simulateFrom x base a b rest).runCount (PermQuery.answer (retarget h x base a q).val) =
      (rest.runCount (PermQuery.answer (retarget h x base b q).val)).map some (·+38) := by
  rw [simulateFrom,collect_relay _ _ _ _ (reroute_chart h x base a b q),as_conjugate,as_conjugate,switch_chart]

def tryWord (x : State) (base : Tuple) (i : Fin 5) (rest : Fin 4 → Choice) (current : Choice)
    (verify : Verifier) (r : Word) : OracleComp (PermQuery State) State (Option Bool) :=
  match alternative current r with
  | some c => simulateFrom x base (proposal i rest current) (proposal i rest c) verify
  | none => .pure (some false)

theorem coordinate_simulation {α : Type*} {h : History} {x : State} {base : Tuple} (i : Fin 5) (b : Bin h x base)
    (current c : Choice) (verify : OracleComp (PermQuery State) State α) :
    (simulateFrom x base (proposal i b.2 current) (proposal i b.2 c) verify).runCount
      (PermQuery.answer (coordinates h x base i (b,current)).val) =
    (verify.runCount (PermQuery.answer (coordinates h x base i (b,c)).val)).map some (·+38) :=
  simulation h x base _ _ b.1 verify

set_option maxRecDepth 8192 in
theorem from_observed {h : History} {x : State} {base : Tuple} (i : Fin 5) (b : Bin h x base) (current : Choice)
    (verify : Verifier) (Q : ℕ) (bounded : verify.QueryBound Q) (r : Word) :
    let oracle := PermQuery.answer (coordinates h x base i (b,current)).val
    let checked := (tryWord x base i b.2 current verify r).runCount oracle
    checked.1 = some (test i b current (AkitaTerminalForkTrials.accepted verify) r) ∧ checked.2 ≤ 38+Q := by
  dsimp only
  cases selected : alternative current r with
  | none => simp [tryWord,test,selected,OracleComp.runCount]
  | some c =>
    simp only [tryWord,test,selected,Option.any_some,coordinate_simulation,Prod.map_fst,Prod.map_snd]
    exact ⟨rfl,(Nat.add_le_add_right (OracleComp.runCount_le bounded _) 38).trans_eq (Nat.add_comm ..)⟩

open Finset

def draws (x : State) (base : Tuple) (i : Fin 5) (rest : Fin 4 → Choice) (current : Choice)
    (verify : Verifier) (n : ℕ) (tape : Fin n → Word) :=
  OracleSearch.search (tryWord x base i rest current verify) n tape

set_option maxRecDepth 8192 in
theorem capped {h : History} {x : State} {base : Tuple} (i : Fin 5) (b : Bin h x base) (current : Choice)
    (verify : Verifier) (Q : ℕ) (bounded : verify.QueryBound Q) (n k : ℕ) (positive : 0 < k)
    (many : k < (RetryBins.successes (coordinates h x base i) (fun w => AkitaTerminalForkTrials.accepted verify w=true) b).card) :
    let run := fun tape => (draws x base i b.2 current verify n tape).runCount
      (PermQuery.answer (coordinates h x base i (b,current)).val)
    (∀ tape r, (run tape).1 = some r → ∃ c : Choice, c.val = r ∧ c ≠ current ∧
      AkitaTerminalForkTrials.accepted verify (coordinates h x base i (b,c)) = true) ∧
    Nat.card {tape // (run tape).1 = none} ≤ (2^131-k)^n ∧
    ((∑ tape, (run tape).2 : ℕ) : ℚ) / ((2^131 : ℕ) : ℚ)^n ≤ (38+Q : ℕ) * (((2^131 : ℕ) : ℚ)/k) := by
  classical
  let O := PermQuery.answer (coordinates h x base i (b,current)).val
  let pass := test i b current (AkitaTerminalForkTrials.accepted verify)
  let run := fun tape => (draws x base i b.2 current verify n tape).runCount O
  have law (tape : Fin n → Word) := OracleSearch.search_law (tryWord x base i b.2 current verify)
    pass O (38+Q) (from_observed i b current verify Q bounded) n tape
  have bounds := retry i b current (AkitaTerminalForkTrials.accepted verify) n k positive many
  refine ⟨?_,?_,?_⟩
  · intro tape r ok
    exact (test_iff ..).mp ((law tape).2.1 r ok)
  · have size := Nat.card_congr (Equiv.subtypeEquivRight fun tape => (law tape).1)
    exact size.trans_le bounds.2
  · have total : ∑ tape, (run tape).2 ≤ (38+Q) * ∑ tape : Fin n → Word, searchCost (fun g => pass g=true) tape := by
      rw [Finset.mul_sum]
      exact sum_le_sum fun tape _ => (law tape).2.2
    calc
      _ ≤ (((38+Q) * ∑ tape : Fin n → Word, searchCost (fun g => pass g=true) tape : ℕ) : ℚ) / ((2^131 : ℕ) : ℚ)^n :=
        div_le_div_of_nonneg_right (by exact_mod_cast total) (by positivity)
      _ = (38+Q : ℕ) * mean pass n := by rw [Nat.cast_mul,mean,mul_div_assoc]
      _ ≤ _ := mul_le_mul_of_nonneg_left bounds.1 (by positivity)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalObservedFork
