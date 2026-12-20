import ProtogaLattice.Proofs.Folding.Lane.Extraction.Retry.CriticalPair
import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Machine.Machine
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Scan.Time

/-! # Rewinding and interactive fold extraction -/

namespace ProtogaLattice.Claims.Security

open ProtogaLattice.Protocols.IVC

open ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Exec.IVC.InteractiveGame
open scoped BigOperators

/-- On independent bit samples of the path and rewind tape, the accepted rewind miss rate
increases by at most 2⁻¹²⁸ above the capped binding threshold. -/
theorem sampled_rewind (publicEnum : Fin paths.card ≃ paths)
    (privateEnum : Fin privateTapes.card ≃ privateTapes)
    (seed : List UInt8) (s : Statement seed) (pr : Strategy) (cap : s.2.folds < 64) :
    (𝔼 pub, 𝔼 priv, missIndicator seed s pr (sampleRewind privateEnum 129
        (sampleSet paths_nonempty publicEnum 129 pub) priv)) ≤ (Params.v1BindThreshold 236 : ℝ) + 1 / 2 ^ 128 :=
  sampled_rewind_misses publicEnum privateEnum seed s pr cap

/-- One pre-setup output function recovers evidence in the original experiment with uniform
public paths. This bound assumes an enumeration of private tapes. Its machine cost is separate. -/
theorem interactive_extractor_loss {b : ℕ → ℕ} (wire : Exec.IVC.InteractiveGame.Wire) (A : Prover b)
    (enumerate : Fin privateTapes.card ≃ privateTapes) :
    Exec.IVC.InteractiveGame.advantage wire A (rewindRun wire A enumerate) < 1 / 2 ^ 119 :=
  rewind_advantage_lt wire A enumerate

/-- The full interactive claim follows if the finite-control, tape and expected-time
budget admits this extractor for each admitted prover. -/
theorem interactive_fold_of_rewind_cost (wire : Exec.IVC.InteractiveGame.Wire)
    (enumerate : Fin privateTapes.card ≃ privateTapes) (choose play extract : MachineProfile)
    (cost : RewindWithin wire enumerate choose play extract) :
    OpenSecurity.interactive_fold wire choose play extract (Params.v1BindThreshold 236 + 1 / 2 ^ 128) :=
  interactive_of_rewind_cost wire enumerate choose play extract cost

/-- Any profile admitting this fixed-tape extractor reserves more than 2¹⁴⁰ private bits
at every input size. The lower bound counts the alternative paths sampled in advance. -/
theorem interactive_rewind_tape_lower (wire : Exec.IVC.InteractiveGame.Wire)
    (enumerate : Fin privateTapes.card ≃ privateTapes) {bits : ℕ → ℕ} (A : Prover bits)
    (p : MachineProfile)
    (adm : p.Admits (fun _ => sampleWidth privateTapes.card 128) (rewindRun wire A enumerate)) (n : ℕ) :
    2 ^ 140 < p.tape.eval n :=
  rewind_budget_lower wire enumerate A p adm n

/-- Given a fixed prefix, the base-five cyclic scan averages at most two queries over the
uniform final challenge, including the original query. At most one accepting start misses. -/
theorem cyclic_final_challenge (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix) :
    (∑ x : Fin Params.nega64ChallengeSet.C.card, Cycle.queries seed s pr p x) ≤ 2*Params.nega64ChallengeSet.C.card ∧
      (Cycle.missed seed s pr p).card ≤ 1 :=
  Cycle.row_bounds seed s pr p

/-- A single pre-setup extractor using pairwise independent retries recovers openings or
Module-SIS evidence with loss below 2⁻¹¹⁹ in the original public-coin experiment. -/
theorem short_extractor_loss {bits : ℕ → ℕ} (wire : Exec.IVC.InteractiveGame.Wire) (A : Prover bits) :
    Exec.IVC.InteractiveGame.advantage wire A (ShortExtraction.extract wire A) < 1 / 2 ^ 119 :=
  ShortExtraction.advantage_lt wire A

theorem short_extractor_private_bits : ShortExtraction.width < 2 ^ 27 :=
  ShortExtraction.tape_bound

theorem interactive_fold_of_short_cost (wire : Exec.IVC.InteractiveGame.Wire) (choose play cost : MachineProfile)
    (admitRun : ShortExtraction.Within wire choose play cost) :
    OpenSecurity.interactive_fold wire choose play cost ShortExtraction.loss :=
  ShortExtraction.interactive_of_cost wire choose play cost admitRun

/-- For each fixed setup, statement and prover, the mean counts candidate probes up to and
including the first usable break, over the original public path and private retry bits. -/
theorem short_extractor_retry_queries (seed : List UInt8) (s : Statement seed) (pr : Strategy) :
    (𝔼 y : ↥paths, 𝔼 b : ShortExtraction.Coins, (ShortExtraction.retryProbes seed s pr y.val b : ℝ)) ≤ 29770 :=
  ShortExtraction.original_retry_probes seed s pr

/-- At a successful rewind the two cached transcripts and the retry transcript determine
the exact Module-SIS candidate. The formula uses ring addition and multiplication. -/
theorem retry_vector_from_transcripts (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix)
    (i : Fin Params.nega64ChallengeSet.C.card) (won : Cycle.wins seed s pr p i) (y : Path) :
    let c := (Cycle.challenge i).val
    let t := Cycle.rewind p i
    let c' := secondChallenge seed s pr t
    collisionVector seed s pr t y = Candidate.fromThree c c' y.2.2.2
      (transcript pr (p.1,p.2.1,p.2.2,c)).opening.w
      (transcript pr (p.1,p.2.1,p.2.2,c')).opening.w (transcript pr y).opening.w :=
  Candidate.from_transcripts seed s pr p i won y

/-- The transcript returned by replaying an admitted prover's machine on its original tape
determines verifier acceptance on every path. -/
theorem path_acceptance_from_transcript (seed : List UInt8) (s : Statement seed) (pr : Strategy) (y : Path) :
    Replay.checks seed s y (transcript pr y) ↔ accepts seed s pr y :=
  Replay.check_eq seed s pr y

/-- A single sequential scan shares each transcript it reads. The count includes the original
path, the search for a second accepting challenge and the candidate search. -/
theorem short_extractor_transcript_reads (seed : List UInt8) (s : Statement seed) (pr : Strategy) :
    (𝔼 y : ↥paths, 𝔼 b : ShortExtraction.Coins,
      ((ShortScan.run (transcript pr) seed s y.val b).columnCalls +
        (ShortScan.run (transcript pr) seed s y.val b).retryCalls : ℝ)) ≤ 29772 :=
  ShortScan.mean_calls seed s pr

/-- The original prover machine answers the scanner's exact query list. Its mean total
transition cost over the original path and extractor coins is at most 29,772 single-replay
budgets. Constructing queries and checking replies are additional extractor costs. -/
theorem short_extractor_prover_time (wire : Exec.IVC.InteractiveGame.Wire) (choose play : MachineProfile) :
    Replay.ScanTime wire choose play :=
  Replay.scan_time wire choose play

/-- For bounded input and output encodings, a finite table realizes the complete next
recursive stage in input length plus one transitions. Its control is charged to both caps. -/
theorem bounded_stage_advance {T : Types} (S : Scheme T) (R : Relations T)
    (wire : StageWire T) (st : Stage T T.RunningWitness) (E : NifsExtractor st.nifs) (n m : ℕ)
    (inputBound : ∀ t, ((wire.tape (st.next S R E).Tape).encode t).length ≤ n)
    (outputBound : ∀ (t : (st.next S R E).Tape),
      (wire.stage.encode ((st.next S R E).claim t,(st.next S R E).pending t)).length ≤ m) :
    stageAdmitted (FiniteStageAdvance.boundedProfile n m) wire (st.next S R E) :=
  FiniteStageAdvance.next_bounded S R wire st E n m inputBound outputBound

/-- One extractor chosen before setup realizes the short public-coin run on every input in
the experiment. Its profile charges an exponential finite table over the bounded input and tape. -/
theorem interactive_fold (wire : Exec.IVC.InteractiveGame.Wire) (choose play : MachineProfile) :
    OpenSecurity.interactive_fold wire choose play (FoldMachine.profile wire choose) ShortExtraction.loss :=
  FoldMachine.interactive wire choose play

open Exec.IVC.InteractiveGame.RetryBlocks

set_option maxRecDepth 3000 in
theorem critical_pair_evidence (seed : List UInt8) (s : Statement seed) (pr : Strategy)
    (p : Prefix) (c d : ↥Params.nega64ChallengeSet.C)
    (cap : s.2.folds < 64) (distinct : c ≠ d)
    (first : acceptLast seed s pr p c.val) (second : acceptLast seed s pr p d.val) :
    let t := direct p c d
    (validPair seed s pr t ∧ recovered seed s (openingEncoding.encode (pairEvidence seed s pr t))) ∨
      (acceptanceRate seed s pr - (3/(5^64) + 236/(Params.v1Modulus : ℚ)^2) ≤
        ((opportunities seed s pr t).card : ℚ)/paths.card ∧
       ∀ y ∈ opportunities seed s pr t, concreteBreak seed s (collisionVector seed s pr t y.val)) :=
  RetryBlocks.critical_pair seed s pr p c d cap distinct first second

set_option maxRecDepth 3000 in
theorem critical_pair_fallback (seed : List UInt8) (s : Statement seed) (pr : Strategy)
    (p : Prefix) (c d : ↥Params.nega64ChallengeSet.C)
    (cap : s.2.folds < 64) (distinct : c ≠ d)
    (first : acceptLast seed s pr p c.val) (second : acceptLast seed s pr p d.val)
    (invalid : ¬validPair seed s pr (direct p c d))
    (dense : Params.v1BindThreshold 236 ≤ acceptanceRate seed s pr) :
    let targets := opportunities seed s pr (direct p c d)
    (∀ y ∈ targets, concreteBreak seed s (fromLeaves pr p c d y.val)) ∧
    (𝔼 bits, (miss targets (RetryBlocks.sample (Finset.card_pos.mpr paths_nonempty) bits) : ℝ)) ≤
      (1:ℝ)/2^121 + 1/2^128 :=
  RetryBlocks.sampled_extension seed s pr p c d cap distinct first second invalid dense

theorem scaled_fold_threshold :
    let scaled := (2^100 + 1) * Params.v1BindThreshold 236
    (1:ℚ)/2^20 < scaled ∧ scaled < 1/2^19 ∧ 64 * scaled < 1/2^13 :=
  RetryBlocks.scaled_threshold

end ProtogaLattice.Claims.Security
