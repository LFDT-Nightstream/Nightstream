import ProtogaLattice.Implementation.Compression.Akita.Terminal.Transcript.SuffixOracle

/-!
# Five accepting coordinate alternatives for a prover submitting terminal suffix bytes
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileFork

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalForkFamily
  AkitaTerminalForkTrials AkitaTerminalObservedGroup AkitaTerminalCheckpointSearch AkitaTerminalPoolOracle
  AkitaTerminalCheckpointCoverage AkitaTerminalInverseCoverage AkitaTerminalSuffixOracle AkitaTerminalNonceInputs
  AkitaTerminalReplay AkitaTerminalCheck RoK RoK.PermutationVisits

structure Boundary where
  entry : Entrance
  runs : List Run
  offset : ℕ
  budget : ℕ

def submit (b : Boundary) (a : OracleRun (List UInt8)) : OracleRun (Option Receipt) :=
  a.bind fun raw => oracleVerify {b.entry with remaining := raw} b.runs b.offset b.budget

def report (r : Option Receipt) : Report := r.map fun (x,response) => (x,Vector.ofFn response.challenges)

def runFile (b : Boundary) (a : OracleRun (List UInt8)) := checked (submit b a) report

theorem submit_bound (b : Boundary) (a : OracleRun (List UInt8)) (Q : ℕ) (bound : a.QueryBound Q) :
    (submit b a).QueryBound (Q+38) :=
  bound.bind (OracleComp.Ensures.of_forall (fun _ => trivial) a) (fun raw _ => oracle_budget {b.entry with remaining := raw} b.runs b.offset b.budget)

theorem authenticated_file (b : Boundary) (a : OracleRun (List UInt8)) (world : World) (c : Claim)
    (ok : report ((submit b a).run (PermQuery.answer world)) = some c) :
    Tagged c.1 ∧ AkitaTerminalPoolReplay.reader world (fun s => List.ofFn s.1) c.1 = some c.2 := by
  obtain ⟨⟨x,r⟩,accepted,shape⟩ := Option.map_eq_some_iff.mp ok
  cases shape
  rw [submit,OracleComp.run_bind] at accepted
  exact issued _ _ _ _ _ _ _ accepted

theorem report_eq (b : Boundary) (a : OracleRun (List UInt8)) (world : World) :
    (runFile b a).run (PermQuery.answer world) = report ((submit b a).run (PermQuery.answer world)) := by
  cases submitted : report ((submit b a).run (PermQuery.answer world)) with
  | none => simp only [runFile,checked,OracleComp.run_bind,submitted,readClaim,OracleComp.run]
  | some c => exact (authenticated ..).mpr ⟨submitted,(authenticated_file b a world c submitted).2⟩

theorem same_input (b : Boundary) (a : OracleRun (List UInt8)) (world : World)
    (x : AkitaTerminalPoolOrbit.State) (site : SelectedCheckpoint.Site AkitaTerminalPoolOrbit.State Report)
    (found : AtSite key (runFile b a) [] world x site) (w : GoodWorld site.before x) :
    AkitaTerminalForkTrials.accepted (checkpoint key x site.next) w = true ↔
      ∃ r, (submit b a).run (PermQuery.answer w.val) = some (x,r) := by
  rw [selected_again key (runFile b a) [] world (by simp [Agrees]) x site found w,report_eq]
  cases value : (submit b a).run (PermQuery.answer w.val) with
  | none => simp [key,report]
  | some pair =>
    obtain ⟨y,r⟩ := pair
    simp [key,report]

theorem file_loss (b : Boundary) (a : OracleRun (List UInt8)) (base : Tuple) (n k : ℕ) (positive : 0 < k)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+114 ≤ 2^1088) :
    let calls := Q+38
    (SelectedCheckpoint.replay key (runFile b a) []).QueryBound (2*(calls+38)) ∧
    mass [] (Lost key base n (runFile b a) []) ≤
      (inverseLoss calls + (calls+38)*capLoss (calls+38) + (calls+38)*loss n k) *
        mass (S := AkitaTerminalPoolOrbit.State) [] (fun _ (_ : Tape n) => True) := by
  have sub := submit_bound b a Q bounded
  refine ⟨?_,empty_history (submit b a) report (fun p c valid => (authenticated_file b a p c valid).1)
    base n k positive (Q+38) sub (by omega)⟩
  rw [two_mul]
  exact SelectedCheckpoint.replay_budget key _ _ _ (AkitaTerminalPoolOracle.budget _ _ _ sub)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileFork
