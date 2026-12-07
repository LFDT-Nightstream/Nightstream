import ProtogaLattice.Proofs.History.Checkpoint.Replay.TableResume
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Strategy
import ProtogaLattice.Proofs.History.Extraction.Stages.Answer

/-! # One causal sumcheck strategy for programmed replays of a fixed proof -/

namespace ProtogaLattice.Exec.IVC.HistoryCausalFile

open Protocols AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  HistoryPathFeed InteractiveGame

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths pathHash
set_option maxRecDepth 5000

theorem round_prefix {q r n : ℕ} [NeZero q] (ms : Fin n → List (Fq2 q r))
    (u v : Fin n → Fq2 q r) (c : Fq2 q r) (i : ℕ) (hi : i ≤ n) (eq : ∀ j : Fin n, j.val < i → u j = v j) :
    roundClaim ms u c i hi = roundClaim ms v c i hi := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [roundClaim,roundClaim,ih (by omega) (fun j h => eq j (by omega)),eq ⟨i,hi⟩ (by simp)]

variable (a : Application) (seed : List UInt8) (f : File a seed)
variable (witness : Path → HistoryCheckpointGame.W a seed)

noncomputable def strategy : Strategy :=
  let X := a.lane seed
  let zero : Strategy := f.proof.toSpec (fun _ => 0) (fun _ => 0)
  { rp := fun i => {zero.rp i with
      sc := fun _ beta gamma j prev =>
        let rs := fun k : Fin 25 => if h : k.val < j.val then prev ⟨k.val,h⟩ else 0
        (roundPolys f.proof.msgs rs (gamma^2 * vAccLC X.idx beta (laneToLinC X.idx X.bits f.running).c0) j).toPoly }
    fold := fun p => {zero.fold p with
      out := fun d af c => ⟨fun i => RqC.toRq (witness (p 0,d,af,c 0) i),1⟩} }

theorem messages_at (ch : StackChallenges Params.v1Modulus 2 64 6 (6 + 19) 3) :
    let X := a.lane seed
    let y : Path := stackTuple ch
    let pr : Strategy := f.proof.toSpec (laneRoundPolys X.idx X.bits f.running ch f.proof)
      (fun i => RqC.toRq (witness y i))
    transcript (strategy a seed f witness) y = transcript pr y := by
  intro X y pr
  dsimp only [strategy,pr,transcript,StackProof.toSpec,stackTuple,RoK.SumcheckProver.msgs,laneRoundPolys]
  congr 1
  funext i
  let prior := fun k : Fin 25 => if k.val < i.val then ch.ρ k else 0
  let c := ch.γ^2 * vAccLC X.idx ch.βlo (laneToLinC X.idx X.bits f.running).c0
  exact congrArg (fun z => (roundPoly (f.proof.msgs i) z).toPoly)
    (round_prefix _ prior ch.ρ c i i.isLt.le (fun j h => ite_eq_left h))


theorem messages (y : Path) (inside : y ∈ paths) :
    transcript (strategy a seed f witness) y = transcript (strategyAt a seed f y (witness y)) y := by
  let X := a.lane seed
  let ch := laneChallenges (pathHash a seed f y) (fileStatement a seed f) f.proof
  have h := messages_at a seed f witness ch
  have realized : stackTuple ch = y := realizes a seed f y inside
  dsimp only at h
  rw [realized] at h
  exact h

theorem accepts_iff (y : Path) (inside : y ∈ paths) :
    verifierAt a seed f y (witness y) ↔ accepts seed ⟨a,f.folds,f.running,f.fresh⟩ (strategy a seed f witness) y := by
  let st : Statement seed := ⟨a,f.folds,f.running,f.fresh⟩
  have eq := congrArg (Replay.checks seed st y) (messages a seed f witness y inside)
  exact (verification a seed f y inside (witness y)).trans
    ((Replay.check_eq seed st _ y).symm.trans ((Iff.of_eq eq.symm).trans (Replay.check_eq seed st _ y)))

open HistoryAddressResume HistoryTableResume OracleComp

abbrev WitnessProgram := OracleComp HistoryAddressResume.Spec (HistoryCheckpointGame.W a seed)

noncomputable def replayWitness (A : WitnessProgram a seed) (y : Path) : HistoryCheckpointGame.W a seed :=
  let H := (a.lane seed).xof.toFS.oracle
  let saved := save H (fun tr => ((HistoryFileSchedule.reads a seed f).map Prod.fst).contains tr) A
  evalWithAnswerFn (answer H) (simulateQ (handler (pathCache a seed f y)) saved.2)

noncomputable def replayPlan (A : File a seed → WitnessProgram a seed) : Plan a seed :=
  fun g => strategy a seed g (replayWitness a seed g (A g))

open Classical in
noncomputable def byteAccepts (A : WitnessProgram a seed) (y : ↥paths) : Bool :=
  decide (verifierAt a seed f y.val (evalWithAnswerFn (answer (pathHash a seed f y.val).toFS.oracle) A))

theorem retry_check (A : File a seed → WitnessProgram a seed) (cap : f.folds < (a.lane seed).L) :
    Retry.acceptsPath a seed f (replayPlan a seed A f) = byteAccepts a seed f (A f) := by
  classical
  funext y
  apply Bool.eq_iff_iff.mpr
  simp only [Retry.acceptsPath,byteAccepts,decide_eq_true_eq]
  have eq := (path_replay a seed f y.val (A f)).1
  change replayWitness a seed f (A f) y.val = _ at eq
  rw [← eq]
  exact (Iff.intro (And.intro cap) And.right).trans (accepts_iff a seed f _ y.val y.property).symm

theorem replay_loss (A : File a seed → WitnessProgram a seed) (cap : f.folds < (a.lane seed).L) (slack n : ℕ) :
    let rejection := Retry.rejects (byteAccepts a seed f (A f) ∘ Retry.draw slack)
    pathLoss a seed (replayPlan a seed A) slack n f =
      rejection^n + (3/5^64 + 236/(Params.v1Modulus : ℝ)^2 + 1/2^slack) * Retry.calls rejection n := by
  simp only [pathLoss,retry_check a seed f A cap]

open MeasureTheory HistoryCheckpointGame
open scoped ENNReal
attribute [local instance] HistoryAdaptiveFork.ChosenFile.measure

open Classical in
noncomputable def byteLoss (A : File a seed → WitnessProgram a seed) (k slack n : ℕ)
    (raw : RawTrace a seed k) : ℝ≥0∞ :=
  match raw.1 with
  | none => 0
  | some row =>
    if verified a seed k row then
      let ρ := Retry.rejects (byteAccepts a seed row.file (A row.file) ∘ Retry.draw slack)
      ENNReal.ofReal (ρ^n + (3/5^64 + 236/(Params.v1Modulus : ℝ)^2 + 1/2^slack) * Retry.calls ρ n)
    else 0

noncomputable def meanByteLoss (A : File a seed → WitnessProgram a seed) (k : ℕ)
    (submit : OracleComp Source (Option (Submission a seed))) (slack n : ℕ) : ℝ≥0∞ := by
  let : MeasurableSpace (RawTrace a seed k) := ⊤
  exact ∫⁻ raw, byteLoss a seed A k slack n raw ∂𝒟[(afterSubmit a seed k submit).withQueryLog]

theorem stage (A : File a seed → WitnessProgram a seed) (k : ℕ)
    (submit : OracleComp Source (Option (Submission a seed))) (slack n m : ℕ) (τ : ℝ≥0∞) :
    let plan := replayPlan a seed A
    Pr{let b ← (afterSubmit a seed k submit).withQueryLog >>= checkAnswer a seed k submit plan slack n m}[b = true] ≤
      (meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) +
        (((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^m)) +
        meanByteLoss a seed A k submit slack n := by
  intro plan
  refine (original_stage a seed k submit plan slack n m τ).trans (add_le_add le_rfl ?_)
  apply lintegral_mono
  rintro ⟨_|row,log⟩
  · rfl
  · by_cases ok : verified a seed k row
    · have cap := verified_depth a seed row.file row.words ok.1
      simp only [thirdLoss,byteLoss,ok,ite_true,plan,replay_loss a seed row.file A cap]
      exact le_rfl
    · simp [thirdLoss,byteLoss,ok]

end ProtogaLattice.Exec.IVC.HistoryCausalFile
