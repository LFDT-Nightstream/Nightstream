import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Validity

/-! # Initial sums, stacking and row loss -/

namespace ProtogaLattice.Claims.HistoryFinalFork

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.CheckpointEndRead Exec.IVC.CheckpointPairLoss Exec.IVC.CheckpointNestedPair Exec.IVC.CheckpointRoundRoots
  Exec.IVC.CheckpointReportFork Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission
  HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
/-- Fix the final retry tape and sample the uniform round table. Charge an incorrect initial cube sum
to a discrepancy between the original row and the interpolated witnesses in one of the first five
fresh readings or the last running reading, a concrete break, or the round retry and root bounds. -/
theorem adaptive_initial_sum (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) (m : ℕ) (base : Oracle) :
    let H := field a seed base
    let orig := fun t => original a seed A n xs (H t)
    let P := submit a seed Prod.fst (reports a seed A n xs)
    (𝔼 t : Table a seed, mass (∃ p, orig t = some p ∧ WrongStart a seed (H t) p)) ≤
      (𝔼 t : Table a seed, mass (∃ p, orig t = some p ∧ WrongRead a seed (H t) p)) +
      ((𝔼 t : Table a seed, 𝔼 ys : Retry.Tape Exec.IVC.CheckpointGamma.E m, mass (Exposed a seed A n xs m (H t) ys)) +
        readCost a seed base A * (8/(Params.v1Modulus:ℝ)^2) + readCost a seed base P * Exec.IVC.CheckpointReportFork.loss m) :=
  Exec.IVC.CheckpointEndRead.initial_sum a seed A n xs m base

open Exec.IVC.CheckpointValueLoss Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume
  Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
open Classical in
/-- In the ideal uniform stacking table, a checked file may be chosen after the prover's queries.
The checked file supplies both claimed vectors. Using the selected address and the oracle with
that entry set to zero, the reference selects the fresh or running side and supplies the comparison vector. This bounds the probability that the unequal
vectors have equal weighted sums at the verifier's decoded three-element stacking challenge. -/
theorem adaptive_stacking_collision (a : Application) (seed : List UInt8) (A : Submitter a seed) (base : Oracle)
    (ref : Reference a seed) :
    (𝔼 t : Table a seed, if Returned a seed A base ref t then (1:ℝ) else 0) ≤
      ((𝔼 t : Table a seed, ((atDepth (stageDepth a seed 28) (reads (field a seed base t) A)).length : ℝ)) + 1) *
        (3/(Params.v1Modulus:ℝ)^2) :=
  Exec.IVC.CheckpointValueLoss.adaptive a seed A base ref

open Exec.IVC.CheckpointStackLoss Exec.IVC.CheckpointValueLoss Exec.IVC.CheckpointValueMix Exec.IVC.CheckpointEndRead
  Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission Exec.IVC.CheckpointValueAddress
  Exec.IVC.CheckpointValueCausal Exec.IVC.CheckpointNestedPair Exec.IVC.CheckpointPairLoss Exec.IVC.CheckpointReportFork
  HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- In the uniform stacking table, bound the chance that a final pair has a wrong terminal reading
by the chances of a wrong stacked claim or a concrete break, plus the mixing and retry losses.
The final retry tape is fixed and the stacking retries use independent uniform triples. The
second bound counts expected resumed stacking attempts. -/
theorem adaptive_stacking_readings (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) (m : ℕ) (base : Oracle) :
    let H := field a seed base
    let orig := fun t => Exec.IVC.CheckpointPairLoss.original a seed A n xs (H t)
    let P := submit a seed Prod.fst (reports a seed A n xs)
    ((𝔼 t : Exec.IVC.CheckpointValueLoss.Table a seed, mass (∃ p, orig t = some p ∧ WrongRead a seed (H t) p)) ≤
      (𝔼 t : Exec.IVC.CheckpointValueLoss.Table a seed, mass (∃ p, orig t = some p ∧ Revealed a seed (H t) p)) +
      (𝔼 t : Exec.IVC.CheckpointValueLoss.Table a seed, 𝔼 ys : Retry.Tape Draw m, mass (BreakFound a seed A n xs m (H t) ys)) +
      cost a seed base A * (3/(Params.v1Modulus:ℝ)^2) +
      cost a seed base P * (1/((m:ℝ)+1)+1/(Params.v1Modulus:ℝ)^6)) ∧
      (𝔼 t : Exec.IVC.CheckpointValueLoss.Table a seed, 𝔼 ys : Retry.Tape Draw m, ((evalWithAnswerFn (answer (H t)) (program a seed A n xs m ys)).2 : ℝ)) ≤ cost a seed base P :=
  Exec.IVC.CheckpointStackLoss.charged a seed A n xs m base

open Exec.IVC.CheckpointJointSum Exec.IVC.CheckpointEndRead Exec.IVC.CheckpointSupport
  Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile Fintype Finset in
open scoped BigOperators in
/-- Bound the probability of returning a pair with an incorrect initial sum by the probability of
returning a pair with a nonzero stacked ring-row residual on either interpolated witness, plus
the round and stacking losses.
Both experiments use the original submitter and final retry tape. The base oracle is arbitrary
and the two challenge tables are sampled independently and uniformly. -/
theorem joint_initial_sum (a : Application) (seed : List UInt8) (base : Oracle) (A : Submitter a seed)
    (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) (m k : ℕ) :
    let rate := fun event => mean a seed base (reported a seed A n xs event)
    rate (WrongStart a seed) ≤ rate (NonzeroRow a seed) +
      (𝔼 t : Exec.IVC.CheckpointReportFork.Table a seed, stackingLoss a seed A n xs k (Exec.IVC.CheckpointRoundRoots.field a seed base t)) +
      (𝔼 s : Exec.IVC.CheckpointValueLoss.Table a seed, roundLoss a seed A n xs m (Exec.IVC.CheckpointValueLoss.field a seed base s)) :=
  Exec.IVC.CheckpointJointSum.combined a seed base A n xs m k

open Exec.IVC.CheckpointJointSum Exec.IVC.CheckpointRoundCausal Exec.IVC.CheckpointNestedPair
  Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission Exec.IVC.CheckpointSupport
  HistoryAdaptiveFork.ChosenFile OracleComp in
/-- A returned final pair either exhibits a running-accumulator digest collision or satisfies
the weighted residual identities for the fresh and running witnesses at the original verifier challenges. -/
theorem final_pair_rows (a : Application) (seed : List UInt8) (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n)
    (p : Pair a seed) (got : evalWithAnswerFn (answer H) (reports a seed A n xs) = some p) :
    let f := p.1.1
    let c := ch a seed H f
    let row := residual a seed H p
    Exec.IVC.CheckpointTerminalRows.DigestCollision a seed f p.2.2.1 ∨
      ∀ b : Bool, (row b 0 + c.σ.toRq * row b 1) +
        c.αF.toRq * (c.δ.toRq * row b 1 - (if b then 0 else (f.proof.F 0).toRq)) = 0 :=
  Exec.IVC.CheckpointFoldResidual.identities a seed H A n xs p got

open Math Exec.IVC.CheckpointFinalEntry Finset Fintype in
open scoped BigOperators in
open Classical in
/-- For two fixed ring rows, at least one nonzero, and independent uniform five-word sampler inputs
at fold/sigma and fold/alpha, bound the chance of a zero evaluation. The slope may depend on all five
sigma words. -/
theorem fixed_row_loss (u v : NegaQ Params.v1Modulus 64) (ne : u ≠ 0 ∨ v ≠ 0)
    (slope : Words → NegaQ Params.v1Modulus 64) :
    (𝔼 s : Words, 𝔼 t : Words, if (u + (decode s).toRq * v) + (decode t).toRq * slope s = 0 then (1:ℝ) else 0) ≤
      2*((1+1/2^171)/5^64) :=
  Exec.IVC.CheckpointFoldResidual.fixed_rows u v ne slope

open Exec.IVC.CheckpointRingFork Exec.IVC.CheckpointSupport Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryAddressResume HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
open Classical in
/-- At the selected stage (fold/sigma or fold/alpha), table entries are independent uniform
five-word draws. The checked file can select its address after the prover's queries. The reference
receives the address and the oracle with that entry replaced by zero. For its nonzero affine
polynomial the root probability is at most (one plus expected reads at that depth) times the
sampler's atom bound. -/
theorem adaptive_row_root (a : Application) (seed : List UInt8) (p : Point) (A : Submitter a seed)
    (base : Oracle) (ref : Reference a seed p) :
    (𝔼 t : Table a seed p, if Returned a seed p A base ref t then (1:ℝ) else 0) ≤
      ((𝔼 t : Table a seed p, ((atDepth (stageDepth a seed p.slot) (reads (field a seed p base t) A)).length : ℝ)) + 1) *
        ((1+1/2^171)/5^64) :=
  Exec.IVC.CheckpointRingFork.adaptive a seed p A base ref

open Exec.IVC.CheckpointJointSum Exec.IVC.CheckpointInitialLoss Exec.IVC.CheckpointEndRead Exec.IVC.CheckpointSupport
  Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile in
/-- With independent ideal tables for the scalar rounds, stacking, fold/sigma and fold/alpha,
bound the probability of returning a final pair whose interpolated witnesses give a wrong initial
sum. The loss terms include the probabilities of finding running-accumulator digest collisions
or seeded Module-SIS solutions. Expected read counts multiply the root and retry loss terms.
The base oracle and final retry tape are arbitrary. -/
theorem adaptive_initial_loss (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) (base : Oracle)
    (m k mSigma mAlpha : ℕ) :
    Exec.IVC.CheckpointRingLoss.mean a seed base (fun H => mean a seed H (reported a seed A n xs (WrongStart a seed))) ≤
      mean a seed base (fun H => Exec.IVC.CheckpointRingLoss.total a seed A n xs H mSigma mAlpha) +
        Exec.IVC.CheckpointRingLoss.mean a seed base (fun H => scalarLoss a seed A n xs H m k) :=
  Exec.IVC.CheckpointInitialLoss.initial a seed A n xs base m k mSigma mAlpha

open Exec.IVC.CheckpointPairValidity Exec.IVC.CheckpointNestedPair Exec.IVC.CheckpointSupport
  Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume HistoryAdaptiveFork.ChosenFile HistoryFoldCollision OracleComp in
/-- A returned pair satisfying the lane validity equations gives the v1 predecessor opening for its
original row at the bound for that fold index, or a running-accumulator digest collision. -/
theorem valid_pair_opening (a : Application) (seed : List UInt8) (H : Oracle) (A : Submitter a seed)
    (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) (p : Pair a seed)
    (got : evalWithAnswerFn (answer H) (reports a seed A n xs) = some p)
    (valid : Valid a seed p.1.1 (witnesses a seed H p)) :
    Exec.IVC.CheckpointTerminalRows.DigestCollision a seed p.1.1 p.2.2.1 ∨
      p.1.1.Extracted (a.relation seed) (asOpening (witnesses a seed H p)) :=
  Exec.IVC.CheckpointPairValidity.extraction a seed H A n xs p got valid

open Exec.IVC.CheckpointPairValidity in
open Exec.IVC.CheckpointGamma (E) in
open HistoryAdaptiveFork.ChosenFile HistoryFoldCollision Fintype Finset in
open scoped BigOperators in
open Classical in
/-- For a fixed file and a fixed pair violating lane validity, bound the chance of passing the
initial batching equation under independent uniform extension-field draws of the vectors alpha
and beta and the scalar gamma. -/
theorem fixed_invalid_initial (a : Application) (seed : List UInt8) (f : File a seed) (uv : WitnessPair)
    (invalid : ¬ Exec.IVC.CheckpointPairValidity.Valid a seed f uv) :
    (𝔼 α : Fin 25 → E, 𝔼 β : Fin 6 → E, 𝔼 γ : E,
      if evaluated (freshRange a seed uv) α + γ * evaluated (freshCCS a seed f uv) α +
        γ^2 * evaluated (running a seed f uv) β = 0 then (1:ℝ) else 0) ≤ 27/(Params.v1Modulus:ℝ)^2 :=
  Exec.IVC.CheckpointPairValidity.fixed a seed f uv invalid

end ProtogaLattice.Claims.HistoryFinalFork
