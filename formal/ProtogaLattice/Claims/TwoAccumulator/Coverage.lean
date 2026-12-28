import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.Folding.TwoSlot.CoverageLoss

/-! # Trace coverage: its two limits and the reverse walk's loss under it -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Exec.TwoSlot ProtogaLattice.Exec.TwoSlot.Coverage
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.TwoSlot.LocalWalk
  ProtogaLattice.Protocols.TwoSlot.ReverseStages
open scoped BigOperators ENNReal

/-- For a verifier that accepts every claim and a depth of at least one, trace coverage forces an
error of at least one once the prover's control covers one hardwired on-schedule claim plus 14
units and its time covers `n + 2`
transitions at every input length `n`. -/
theorem coverage_needs_verifier {κ m : ℕ} (wire : Wire κ m) (key : List UInt8 → Key κ m)
    (cap depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) (positive : 1 ≤ depth)
    (space : (wire.claim.encode (unopenable cap κ)).length + 14 ≤ attackCost.control)
    (time : ∀ n, n + 2 ≤ attackCost.time.eval n)
    (covered : OpenSecurity.two_slot_trace_coverage wire ⟨key, fun _ _ _ => True⟩ cap depth
      attackCost extractCost ε) :
    1 ≤ ε :=
  Coverage.needs_verifier wire key cap depth attackCost extractCost ε positive space time covered

/-- For the verifier that accepts only the empty run from the initial cursor, trace coverage holds
with error zero once the prover's profile has a machine, the extractor's control covers the
encoded empty stream plus 14 units and its time covers `n + 2` transitions at every input length
`n`. At a prover's profile with no machine it is false
(`trace_coverage_false_of_no_control`). -/
theorem empty_run_covered {κ m : ℕ} (wire : Wire κ m) (key : List UInt8 → Key κ m)
    (cap depth : ℕ) (attackCost extractCost : MachineProfile)
    (attackers : attackCost.HasMachine)
    (space : (wire.mixed.encode []).length + 14 ≤ extractCost.control)
    (time : ∀ n, n + 2 ≤ extractCost.time.eval n) :
    OpenSecurity.two_slot_trace_coverage wire (emptyRun key) cap depth attackCost extractCost 0 :=
  Coverage.empty_run_covered wire key cap depth attackCost extractCost attackers space time

/-- Trace coverage holds at the error 1 where the prover's profile and the extractor's each
have a machine. -/
theorem trace_coverage_one {κ m : ℕ} (wire : Wire κ m) (verifier : Verifier κ m) (cap depth : ℕ)
    {attackCost extractCost : MachineProfile} (attackers : attackCost.HasMachine)
    (extractors : extractCost.HasMachine) :
    OpenSecurity.two_slot_trace_coverage wire verifier cap depth attackCost extractCost 1 :=
  Coverage.trace_coverage_one wire verifier cap depth attackers extractors

/-- Trace coverage is false at a prover's profile with no control, at every error: no machine is
within that profile. -/
theorem trace_coverage_false_of_no_control {κ m : ℕ} (wire : Wire κ m) (verifier : Verifier κ m)
    (cap depth : ℕ) (tape time : Polynomial ℕ) (extractCost : MachineProfile) (ε : ℚ) :
    ¬ OpenSecurity.two_slot_trace_coverage wire verifier cap depth ⟨0, tape, time⟩ extractCost ε :=
  Coverage.trace_coverage_false_of_no_control wire verifier cap depth tape time extractCost ε

/-- Trace coverage is false at a negative error. -/
theorem trace_coverage_false_of_neg {κ m : ℕ} (wire : Wire κ m) (verifier : Verifier κ m)
    (cap depth : ℕ) (attackCost extractCost : MachineProfile) {ε : ℚ} (neg : ε < 0) :
    ¬ OpenSecurity.two_slot_trace_coverage wire verifier cap depth attackCost extractCost ε :=
  Coverage.trace_coverage_false_of_neg wire verifier cap depth attackCost extractCost neg

/-- The verifier that accepts only the empty run accepts only claims on the deterministic
schedule. -/
theorem empty_run_scheduled {κ m : ℕ} (key : List UInt8 → Key κ m) (cap : ℕ) :
    OpenSecurity.two_slot_schedule_enforced (emptyRun key) cap :=
  Coverage.empty_run_scheduled key cap

/-- Under trace coverage with error `ε`, every admitted prover has an admitted extractor such
that, over the uniform seed, prover tape and extractor coins, any reverse walk returns a bad
history with probability at most `ε` plus the stage comparisons. The walk must satisfy the
hypotheses of `closure_by_comparison` with the missed draws as its global exception: valid answers
open, each reference law keeps the experiment as its marginal, and outside the missed draws every
bad history has a collision or a failed stage. -/
theorem walk_loss_from_coverage {aBits : ℕ → ℕ} {κ m : ℕ} (wire : Wire κ m)
    (verifier : Verifier κ m) (cap depth : ℕ)
    (attackCost extractCost : MachineProfile) (ε : ℚ)
    (covered : OpenSecurity.two_slot_trace_coverage wire verifier cap depth attackCost
      extractCost ε)
    (A : Run aBits) (admitted : attackCost.Admits aBits A) :
    ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
      ∀ {V Ans X View : Type} (back : V → Ans → V) (read : View → V → Ans × ℕ)
        (attempt : V → Option X) (works : X → Prop) (ok : X → Ans → Prop)
        (collision : V → Prop) (bad : V → List Ans → Prop) (n : ℕ)
        (start : Draw aBits eBits → V) (view : Draw aBits eBits → View)
        (opens : X → Ans → Prop) (_valid : ∀ x a, ok x a → opens x a)
        (ref : Fin n → PMF (Draw aBits eBits × Ans))
        (_same : ∀ i, (ref i).map Prod.fst = experiment aBits eBits)
        (_cover : ∀ t ∈ (experiment aBits eBits).support,
          t ∉ missing wire verifier cap depth A E →
          ∀ xs : List Ans, xs.length = n → bad (start t) xs → ∃ j < xs.length,
            collision (visitAfter back (start t) (xs.take j)) ∨
            StageFails attempt back works ok (start t) xs j),
        (experiment aBits eBits).toOuterMeasure
            {t | bad (start t) (scan back read (view t) n (start t)).1} ≤
          ENNReal.ofReal ε + ∑ i : Fin n, compareStage read attempt works ok collision
            (experiment aBits eBits) (fun t => atStep back read (view t) (start t) i) view
            (missing wire verifier cap depth A E) opens (ref i) :=
  Coverage.walk_loss wire verifier cap depth attackCost extractCost ε covered A admitted

end ProtogaLattice.Claims.TwoAccumulator
