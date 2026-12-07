import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Auxiliary
import VCVio.OracleComp.QueryTracking.RandomOracle.Tape
import VCVio.OracleComp.QueryTracking.QueryBound.Basic

/-! # Finite random tapes for the DR-011 auxiliary oracle
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleTape
open KeyOracleAuxiliary
open OracleSpec OracleComp AnswerTape

variable {D R α : Type} [DecidableEq D] [SampleableType R]

def finiteReply [Inhabited R] : QueryImpl (D →ₒ R) (StateM ((D →ₒ R).QueryCache × List R)) :=
  ⟨fun x => fun s => match s.1 x with
    | some r => (r,s)
    | none => match s.2 with
      | r :: rest => (r,s.1.cacheQuery x r,rest)
      | [] => (default,s)⟩

theorem finite_run [Inhabited R] (B : OracleComp (D →ₒ R) α) (cache : (D →ₒ R).QueryCache)
    (tape : List R) (q : ℕ) (bounded : IsTotalQueryBound B q) (fits : q ≤ tape.length) :
    (simulateQ (tapeCachingImpl D R) B).run (cache,tape) =
      pure ((simulateQ finiteReply B).run (cache,tape)) := by
  induction B using OracleComp.inductionOn generalizing cache tape q with
  | pure a => rfl
  | query_bind x k ih =>
    obtain ⟨pos,next⟩ := isTotalQueryBound_query_bind_iff.mp bounded
    simp only [simulateQ_bind,simulateQ_spec_query,StateT.run_bind]
    cases h : cache x with
    | some r =>
      rw [tapeCachingImpl_run_some h,pure_bind]
      simpa [finiteReply,StateT.run,h,Bind.bind] using ih r cache tape (q - 1) (next r) (by omega)
    | none =>
      cases tape with
      | nil => simp at fits; omega
      | cons r rest =>
        rw [tapeCachingImpl_run_cons h,pure_bind]
        simpa [finiteReply,StateT.run,h,Bind.bind] using ih r (cache.cacheQuery x r) rest (q - 1) (next r) (by simp at fits; omega)
theorem finite_law [Inhabited R] (B : OracleComp (D →ₒ R) α) (cache : (D →ₒ R).QueryCache)
    (q : ℕ) (bounded : IsTotalQueryBound B q) :
    letI : MeasurableSpace (α × (D →ₒ R).QueryCache) := ⊤
    𝒟[(simulateQ randomOracle B).run cache] =
      𝒟[(do let v ← answerTape R q
            let z := (simulateQ finiteReply B).run (cache,List.ofFn v)
            return (z.1,z.2.1) : ProbComp _)] := by
  let _ : MeasurableSpace (α × (D →ₒ R).QueryCache) := ⊤
  rw [evalDist_run_randomOracle_eq_tapeList B cache q,tapeList_eq_map_answerTape,bind_map_left]
  have onTape (v : Fin q → R) := finite_run B cache (List.ofFn v) q bounded (by simp)
  simp only [onTape,pure_bind]

open IdealDR011 IdealDR011.KeyOracleGame IdealDR011.KeyOracleSimulator Protocols.IVC

theorem reply_bound (s : SetupSeed) (key : KeyCoefficients) (B : OracleComp Words α)
    (q : ℕ) (h : IsTotalQueryBound B q) :
    IsTotalQueryBound (simulateQ (cachedReply s key) B) q := by
  induction B using OracleComp.inductionOn generalizing q with
  | pure x => simp only [simulateQ_pure]; trivial
  | query_bind x k ih =>
    obtain ⟨pos,tail⟩ := isTotalQueryBound_query_bind_iff.mp h
    rw [simulateQ_bind,simulateQ_spec_query]
    simp only [cachedReply,bind_assoc,pure_bind]
    exact isTotalQueryBound_query_bind_iff.mpr ⟨pos,fun _ => ih _ _ (tail _)⟩

def tapeRun (s : SetupSeed) (key : KeyCoefficients) (B : OracleComp Words α) {q : ℕ}
    (v : Fin q → Stream) : α :=
  ((simulateQ finiteReply (simulateQ (cachedReply s key) B)).run (∅,List.ofFn v)).1

noncomputable def tapeProbability (s : SetupSeed) (key : KeyCoefficients) (B : OracleComp Words α)
    (q : ℕ) (P : α → Prop) : ℝ :=
  letI := SampleableType.ofFintype Stream
  (Pr{let v ← answerTape Stream q}[P (tapeRun s key B v)]).toReal

theorem tape_chance (s : SetupSeed) (key : KeyCoefficients) (B : OracleComp Words α)
    (q : ℕ) (P : α → Prop) (bounded : IsTotalQueryBound B q) :
    lazyProbability (simulateQ (cachedReply s key) B) P = tapeProbability s key B q P := by
  let _ := SampleableType.ofFintype Stream
  unfold lazyProbability tapeProbability
  have e := (evalDistEq_iff_evalDist_eq.mpr (finite_law _ ∅ q (reply_bound s key B q bounded))).prEvent_eq
      (fun z => P z.1)
  simpa only [StateT.run',StateT.run,prEvent_map,prEvent_norm,tapeRun] using congrArg ENNReal.toReal e

theorem tape_card (q : ℕ) : Fintype.card (Fin q → Stream) = 2^(5376*q) := by
  simp only [IdealDR011.Stream,Position,Word,Fintype.card_fun,Fintype.card_fin,←pow_mul]

open KeyOracleWordSolver SeededKernelCoverage KeyOracleSolution
open scoped BigOperators

theorem success (wire : Wire) (s : SetupSeed) (B : OracleComp Words (List Bool)) (q : ℕ)
    (bounded : IsTotalQueryBound B q) :
    (eventMass (uniformWin wire s (simulateQ (simulator s) B)) : ℝ) = 𝔼 key : KeyCoefficients,
      tapeProbability s key B q (wins wire s (ringMatrix key)) := by
  rw [cached]
  simp_rw [tape_chance s _ B q _ bounded]

open IdealDR011.KeyOracleProgramming

def limit : ℕ → KeyOracleWordSolver.Solver → KeyOracleWordSolver.Solver
  | _, .pure out => pure out
  | 0, .queryBind _ _ => pure []
  | q + 1, .queryBind x k => .queryBind x fun r => limit q (k r)

theorem limit_bound (q : ℕ) (B : KeyOracleWordSolver.Solver) : IsTotalQueryBound (limit q B) q := by
  induction B using OracleComp.inductionOn generalizing q with
  | pure x => cases q <;> trivial
  | query_bind x k ih =>
    cases q with
    | zero => trivial
    | succ q => exact ⟨Nat.zero_lt_succ _, fun r => ih r q⟩

theorem limit_result (t : Table) (q : ℕ) (B : KeyOracleWordSolver.Solver) (fits : (runLog ⟨t⟩ B).length ≤ q) :
    evalWithAnswerFn ⟨t⟩ (limit q B) = evalWithAnswerFn ⟨t⟩ B := by
  induction B using OracleComp.inductionOn generalizing q with
  | pure _ => cases q <;> rfl
  | query_bind x k ih =>
    simp only [runLog_query_bind,List.length_cons] at fits
    cases q with
    | zero => omega
    | succ q => exact ih (t x) q (by omega)

theorem consistent_success (wire : Wire) (s : SetupSeed) (B : KeyOracleWordSolver.Solver) (q : ℕ)
    (budget : ∀ t : Table, (runLog ⟨t⟩ B).length ≤ q) :
    (eventMass (uniformWin wire s (simulateQ (simulator s) B)) : ℝ) = 𝔼 key : KeyCoefficients,
      tapeProbability s key (limit q B) q (KeyOracleSolution.wins wire s (ringMatrix key)) := by
  rw [←success wire s (limit q B) q (limit_bound q B)]
  unfold uniformWin
  simp only [simulation,limit_result _ _ _ (budget _)]
end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleTape
