import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.History.Recovery.Reporter.Limit
import ProtogaLattice.Proofs.History.Extraction.Chain.RecursiveReplayTime
import ProtogaLattice.Proofs.History.Extraction.Stage.Stable.Closure
import ProtogaLattice.Proofs.History.Extraction.Stage.Closure.CoinCounterexample
import ProtogaLattice.Proofs.History.Extraction.Stage.NormalizedBudget
import ProtogaLattice.Proofs.History.Extraction.Stage.Physical.Budget

/-! # Recursive closure and physical chain machines -/

namespace ProtogaLattice.Claims.Security

open ProtogaLattice.Protocols.IVC

open ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC.Lane

attribute [local instance] fact_nonSquare_v1

open Exec.IVC.InteractiveGame
open scoped BigOperators

/-- Once a finite extraction chain is supplied, the maximum encoded widths along its
stages and edges determine one profile realizing every stage, pending fold, parent tape and opening. -/
theorem finite_chain_profile {T : Types} {S : Scheme T} {R : Relations T}
    {st : Stage T T.RunningWitness} {k : ℕ} (wire : StageWire T) (ch : Chain S R st k) :
    FiniteStageChain.AdmitsChain wire (FiniteStageChain.budget wire ch) ch :=
  FiniteStageChain.calibrated wire ch

/-- With a finite initial record set, a root tape cap and a depth limit, the indexed
stage wire supports every reverse step at a preselected budget. Actual witnesses charge
both the fold error and the tapes on which extraction returns valid break evidence. -/
theorem bounded_recursive_history (a : Application) (seed : List UInt8)
    (scope : BoundedStageClosure.Scope (StageReachBudget.Record a seed))
    (base : StageWire (a.lane seed).types) (extract : MachineProfile) (ε : ℝ)
    (fold : Assumption1 (a.scheme seed) (a.relation seed)
      (foldAdmitted (BoundedStageClosure.budget scope base extract) (StageIndexedTape.wire base))
      (extractorEfficient extract (StageIndexedTape.wire base)) ε)
    (A : Adversary (a.lane seed).types (a.lane seed).types.RunningWitness)
    (root : Fintype.card A.Tape ≤ 2^scope.rootBits)
    (supports : ∀ t, StageReachBudget.record a seed (A.stage (a.scheme seed) fun _ _ w => w) t ∈ scope.initial)
    (depth : ∀ t, (A.claim t).steps ≤ scope.depth) :
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) scope.depth,
      ch.Efficient (extractorEfficient extract (StageIndexedTape.wire base)) ∧
      ((ch.last.missingWitness (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card : ℝ) ≤
        scope.depth * ε * Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card :=
  BoundedStageClosure.history scope base extract ε fold A root supports depth

/-- For deterministic extraction on indexed tapes, the set of records reachable from the
initial pool supports recursive closure for arbitrarily many rounds at one machine budget. -/
theorem supported_recursive_closure (a : Application) (seed : List UInt8)
    (initial : Finset (StageReachBudget.Record a seed)) (bits : ℕ) (base : StageWire (a.lane seed).types)
    (extract : MachineProfile) (noCoins : extract.tape.eval 0 = 0) :
    Closed (a.scheme seed) (a.relation seed)
      (foldAdmitted (BoundedStageClosure.budget (StableStageClosure.scope a seed initial bits) base extract)
        (StageIndexedTape.wire base))
      (StableStageClosure.Supported a seed initial bits) (extractorEfficient extract (StageIndexedTape.wire base)) :=
  StableStageClosure.closed a seed initial bits base extract noCoins

/-- With zero private bits, the admitted root and its tape-size bound suffice to budget every
stage, fold, parent projection and opening at every depth on the indexed wire. -/
theorem deterministic_chain_budget (a : Application) (seed : List UInt8)
    (base : StageWire (a.lane seed).types) (rootCost extract : MachineProfile) (bits : ℕ)
    (zero : extract.tape.eval 0 = 0) {st : StageReachBudget.State a seed}
    (root : stageAdmitted rootCost (StageIndexedTape.wire base) st) (card : Fintype.card st.Tape ≤ 2^bits)
    {n : ℕ} (ch : Chain (a.scheme seed) (a.relation seed) st n)
    (efficient : ch.Efficient (extractorEfficient extract base)) :
    FiniteStageChain.AdmitsChain (StageIndexedTape.wire base) (StagePhysicalBudget.profile a seed base rootCost bits) ch :=
  StagePhysicalBudget.all_depths a seed base rootCost extract bits zero root card ch efficient

/-- On indexed tapes, unrestricted closure must budget for every typed break report that
an efficient extractor can return from an admitted singleton stage. -/
theorem recursive_closure_output_floor (a : Application) (seed : List UInt8)
    (base : StageWire (a.lane seed).types) (stageCost foldCost : MachineProfile)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) (f : FoldClaim (a.lane seed).types)
    (before : stageAdmitted stageCost (StageIndexedTape.wire base) (StageIndexedClosureLimit.singleton c f))
    (closed : StageCoinClosureCounterexample.relabelledClosure seed a (StageIndexedTape.wire base) stageCost foldCost
      (StageIndexedClosureLimit.reporterCost a seed base)) : 2147483647 ≤ meanOutputBudget stageCost 0 :=
  StageIndexedClosureLimit.necessary_budget a seed base stageCost foldCost c f before closed

/-- With one admitted singleton fold and two distinct reports, the uncharged choice of
a typed coin equivalence permits every balanced labeling of the child tapes. The charged
extractor reads the last of k+1 bits and has fixed control determined by the two outputs. -/
theorem recursive_closure_coin_partitions (a : Application) (seed : List UInt8) (wire : StageWire (a.lane seed).types)
    (stage fold : MachineProfile) (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (f : FoldClaim (a.lane seed).types) (k : ℕ) (lo hi : (a.lane seed).types.Break) (different : lo ≠ hi)
    (before : stageAdmitted stage wire (StageIndexedClosureLimit.singleton c f))
    (closed : StageCoinClosureCounterexample.relabelledClosure seed a wire stage fold (StageCoinBudget.reporterProfile wire k lo hi)) :
    let m := (StageCoinClosureLimit.behaviors wire stage k c hi).card
    (2^(k+1)).choose (2^k) ≤ m ∧ ∀ b : ℕ, m ≤ 2^b → 2^(k+1) ≤ b+k+1 :=
  StageCoinBudget.lower_bound a seed wire stage fold c f k lo hi different before closed

/-- For an admitted singleton pending fold, unrestricted closure fails at the stated
stage controls with 128 or 256 extractor bits. For every finite stage control there is
some coin width at which this same two-report extractor defeats closure. -/
theorem recursive_closure_fails (a : Application) (seed : List UInt8) (wire : StageWire (a.lane seed).types)
    (stage fold : MachineProfile) (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (f : FoldClaim (a.lane seed).types) (lo hi : (a.lane seed).types.Break) (distinct : lo ≠ hi)
    (before : stageAdmitted stage wire (StageIndexedClosureLimit.singleton c f)) :
    (stage.control < 2^30 → ¬ StageCoinClosureCounterexample.relabelledClosure seed a wire stage fold (StageCoinBudget.reporterProfile wire 127 lo hi)) ∧
    (stage.control < 2^61 → ¬ StageCoinClosureCounterexample.relabelledClosure seed a wire stage fold (StageCoinBudget.reporterProfile wire 255 lo hi)) ∧
    ∃ k, ¬ StageCoinClosureCounterexample.relabelledClosure seed a wire stage fold (StageCoinBudget.reporterProfile wire k lo hi) :=
  StageCoinClosureCounterexample.profiles a seed wire stage fold c f lo hi distinct before

/-- Hardwiring the initial stage discharges its admission obligation for any fixed wire.
Some coin width then refutes unrestricted closure at that stage budget and any fold budget. -/
theorem recursive_closure_fixed_stage (a : Application) (seed : List UInt8) (wire : StageWire (a.lane seed).types)
    (fold : MachineProfile) (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (f : FoldClaim (a.lane seed).types) (lo hi : (a.lane seed).types.Break) (distinct : lo ≠ hi) :
    ∃ k, ¬ StageCoinClosureCounterexample.relabelledClosure seed a wire (StageCoinClosureCounterexample.startingBudget a seed wire c f)
      fold (StageCoinBudget.reporterProfile wire k lo hi) :=
  StageCoinClosureCounterexample.singleton_failure a seed wire fold c f lo hi distinct

open StageCoinClosureCounterexample in
/-- Every fixed v1 stage wire has explicit incompatible budgets. The singleton and the
two reports are constructed at the chosen setup. The extractor uses coinIndex(control)+1 bits. -/
theorem recursive_closure_fixed_wire (a : Application) (seed : List UInt8)
    (wire : StageWire (a.lane seed).types) (fold : MachineProfile) :
    let stage := startingBudget a seed wire (initialClaim a seed) (initialFold a seed)
    ¬ StageCoinClosureCounterexample.relabelledClosure seed a wire stage fold
      (StageCoinBudget.reporterProfile wire (coinIndex stage.control) (report a seed 0) (report a seed 1)) :=
  fixed_wire_failure a seed wire fold

/-- HyperNova Definition 7 has the same fold error when the extractor exposes the actual
private bits of its implementing machine. The error counts both missing openings and invalid evidence. -/
theorem physical_fold_knowledge {T : Types} (S : Scheme T) (R : Relations T) (wire : StageWire T)
    (extract : MachineProfile) (admittedFold : NifsAdversary T → Prop) (ε : ℝ) :
    Assumption1 S R admittedFold (extractorEfficient extract wire) ε ↔
      Assumption1 S R admittedFold (StagePhysicalCoins.Efficient extract wire) ε :=
  StagePhysicalCoins.assumption_iff S R admittedFold ε

/-- For every fixed-setup typed prover, all 65 stages fit a profile computed from its initial
records and tapes. Missing accepted witnesses are charged to valid terminal evidence. -/
theorem fixed_clear_chain (a : Application) (seed : List UInt8) (base : StageWire (a.lane seed).types)
    (A : StableStageClosure.Prover a seed) :
    let wire := StageIndexedTape.wire (FoldEvidence.canonical seed a base)
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) 64,
      ch.Efficient (extractorEfficient (ConstantOutput.profile 2147483656) wire) ∧
      (∀ i, stageAdmitted (StableStageClosure.stageBudget a seed base A) wire (FiniteStageChain.stageAt ch i)) ∧
      (ch.last.missingWitness (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card ≤
        (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card :=
  StableStageClosure.history a seed base A

open AdaptiveScopedClosure (Wires Indexed) in
/-- Every extractor in the chain charged by the adaptive witness bound uses its actual private
bits. The admitted attacker selects the application after setup, and its accepted tape fiber must be nonempty. -/
theorem adaptive_physical_chain (wire : Exec.IVC.AdaptiveFoldGame.Wire) (depth : ℕ)
    {bits : ℕ → ℕ} (A : Run bits) (z : Fin 32 → UInt8) (a : Application)
    (attack extract : MachineProfile) (sw : Wires) (ε : ℚ)
    (fold : AdaptiveScopedClosure.Knowledge wire attack (min depth 64) sw extract ε)
    (ok : attack.Admits bits A) (active : (DecodedStageClosure.tapes wire depth A z a).Nonempty) :
    (DecodedHistoryLoss.selected wire depth A z a attack extract sw ε fold ok active).Efficient
      (StagePhysicalCoins.Efficient extract (Indexed sw z a)) :=
  DecodedHistoryLoss.selected_physical wire depth A z a attack extract sw ε fold ok active

open DecodedStageClosure AdaptiveScopedClosure in
/-- Mean total transitions of the admitted extractor calls, averaged over the selected
application’s original tapes and all private extractor coins. -/
theorem adaptive_extractor_call_time (wire : Exec.IVC.AdaptiveFoldGame.Wire) (depth : ℕ) {bits : ℕ → ℕ} (A : Run bits) (z : OutputSupport.Seed)
    (a : Application) (attack extract : MachineProfile) (sw : Wires) (ε : ℚ)
    (fold : Knowledge wire attack (min depth 64) sw extract ε)
    (ok : attack.Admits bits A) (active : (tapes wire depth A z a).Nonempty) :
    let ch := DecodedHistoryLoss.selected wire depth A z a attack extract sw ε fold ok active
    let rounds := min depth 64
    ∃ total, RecursiveReplayTime.Charges extract (sw z a) ch (fun _ => 0) total ∧
      ∑ t, total t ≤ rounds * extract.time.eval (attack.tape.eval 256 + rounds * extract.tape.eval 0) *
        Fintype.card ch.last.Tape :=
  RecursiveReplayTime.selected_time wire depth A z a attack extract sw ε fold ok active

attribute [local instance] Classical.decEq in
open DecodedStageClosure AdaptiveScopedClosure in
/-- Counts terminal tapes with a missing witness or extractor calls exceeding the supplied
transition limit. Both events use the same selected chain and final tape distribution. -/
theorem adaptive_extractor_call_deadline (wire : Exec.IVC.AdaptiveFoldGame.Wire) (depth : ℕ) {bits : ℕ → ℕ} (A : Run bits) (z : OutputSupport.Seed)
    (a : Application) (attack extract : MachineProfile) (sw : Wires) (ε : ℚ)
    (fold : Knowledge wire attack (min depth 64) sw extract ε)
    (ok : attack.Admits bits A) (active : (tapes wire depth A z a).Nonempty) (limit : ℕ) :
    let ch := DecodedHistoryLoss.selected wire depth A z a attack extract sw ε fold ok active
    let rounds := min depth 64
    let cost := rounds * extract.time.eval (attack.tape.eval 256 + rounds * extract.tape.eval 0)
    let missing := ch.last.missingWitness (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) (clearAccepts a (List.ofFn z))
    let breaks := ch.last.validBreaks (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))
    ∃ total, RecursiveReplayTime.Charges extract (sw z a) ch (fun _ => 0) total ∧
      ((missing ∪ RecursiveReplayTime.late total limit).card : ℝ) ≤
        (rounds * (ε : ℝ) + cost / ((limit : ℝ)+1)) * Fintype.card ch.last.Tape + breaks.card :=
  RecursiveReplayTime.selected_deadline wire depth A z a attack extract sw ε fold ok active limit

open AdaptiveScopedClosure (Wires Indexed) in
/-- Each accepted tape retains its multiplicity in the decoded application's tape space.
One fold profile covers the setup draw. The chain and its evidence term are local to the
selected seed and application. -/
theorem decoded_recursive_history (wire : Exec.IVC.AdaptiveFoldGame.Wire) (depth : ℕ)
    {bits : ℕ → ℕ} (A : Run bits) (z : Fin 32 → UInt8) (a : Application)
    (attack extract : MachineProfile) (sw : Wires) (ε : ℝ)
    (fold : AdaptiveScopedClosure.Knowledge wire attack (min depth 64) sw extract ε)
    (admitted : attack.Admits bits A) (active : (DecodedStageClosure.tapes wire depth A z a).Nonempty) :
    ∃ ch : Chain (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))
        ((DecodedStageClosure.adversary wire depth A z a active).stage (a.scheme (List.ofFn z)) fun _ _ w => w) (min depth 64),
      ch.Efficient (extractorEfficient extract (Indexed sw z a)) ∧
      ((ch.last.missingWitness (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) (clearAccepts a (List.ofFn z))).card : ℝ) ≤
        (min depth 64) * ε * Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))).card :=
  DecodedStageClosure.history wire depth A z a attack extract sw ε fold admitted active

/-- A single pre-setup witness selector at the capped table budget. The residual charge
averages the chains’ valid break rates over uniform seeds and weights each application by
its share of the original attacker's tapes. -/
theorem adaptive_history_from_decoded_chains (wire : Exec.IVC.AdaptiveFoldGame.Wire) (depth : ℕ)
    (attack extract : MachineProfile) (sw : AdaptiveScopedClosure.Wires) (ε : ℚ)
    (fold : AdaptiveScopedClosure.Knowledge wire attack (min depth 64) sw extract ε)
    (nonneg : 0 ≤ ε) (δ : ℚ)
    (breaks : ∀ (b : ℕ → ℕ) (A : Run b) (ok : attack.Admits b A),
      DecodedHistoryLoss.charge wire depth A attack extract sw ε fold ok ≤ δ) :
    OpenSecurity.adaptive_ivc depth wire attack (HistorySelection.profile (min depth 64) wire attack) ((min depth 64)*ε + δ) :=
  DecodedHistoryLoss.adaptive wire depth attack extract sw ε fold nonneg δ breaks

/-- Indexed stage and fold maps, parent-tape projection, opening outputs, and the
original randomized extractors fit profiles chosen before the chain. -/
theorem indexed_chain_machines (a : Application) (seed : List UInt8) (base : StageWire (a.lane seed).types)
    (p : MachineProfile) (initial : Finset (StageReachBudget.Record a seed)) (bits depth : ℕ)
    {st : StageReachBudget.State a seed} {k : ℕ} (ch : Chain (a.scheme seed) (a.relation seed) st k)
    (efficient : ch.Efficient (extractorEfficient p base)) (root : Fintype.card st.Tape ≤ 2^bits)
    (within : k ≤ depth) (support : ∀ t, StageReachBudget.record a seed st t ∈ initial) :
    FiniteStageChain.AdmitsChain (StageIndexedTape.wire base)
      (StageIndexedRealization.stageProfile a seed base p initial bits depth) ch ∧
      ch.Efficient (extractorEfficient (StageIndexedRealization.extractProfile a seed base p bits depth)
        (StageIndexedTape.wire base)) :=
  StageIndexedRealization.calibrated a seed base p initial bits depth ch efficient root within support

open StageCoinNormalization in
/-- For an arbitrary tape codec, reindexing a bounded chain by explicit bit tapes
preserves its terminal failure probability and gives stage and fold machines at a preselected profile. -/
theorem normalized_chain_machines (a : Application) (seed : List UInt8) (wire : StageWire (a.lane seed).types)
    (extract : MachineProfile) {st : StageReachBudget.State a seed} {n : ℕ}
    (ch : Chain (a.scheme seed) (a.relation seed) st n) {τ : Type} [Fintype τ] (view : Reindexed st τ)
    (initial : Finset (StageReachBudget.Record a seed)) (depth : ℕ)
    (within : n ≤ depth) (supported : ∀ t, StageReachBudget.record a seed st t ∈ initial)
    (efficient : ch.Efficient (extractorEfficient extract wire)) :
    ∃ norm : Normalized (extract.tape.eval 0) ch view,
      let profile := StageNormalizedBudget.budget a seed wire extract τ initial depth
      let last := norm.lastView.stage
      stageAdmitted profile wire last ∧ foldAdmitted profile wire last.nifs ∧ ∀ accepts,
        ((last.failuresOf (a.scheme seed) (a.relation seed) accepts).card : ℝ) / Fintype.card last.Tape =
          ((ch.last.failuresOf (a.scheme seed) (a.relation seed) accepts).card : ℝ) / Fintype.card ch.last.Tape :=
  StageNormalizedBudget.terminal a seed wire extract ch view initial depth within supported efficient

/-- With at most k private attacker bits at setup, the two reporters reuse the admitted
extractor and charge at most 2k + 274 extra control units for repacking the two tapes. -/
theorem randomized_evidence_reporters (depth : ℕ) (wire : Exec.IVC.AdaptiveFoldGame.Wire)
    (attack ext : MachineProfile) (ε : ℚ)
    (machines : ∀ (a : ℕ → ℕ) (A : Run a), attack.Admits a A → ∃ (e : ℕ → ℕ) (E : Run e), ext.Admits e E ∧
      advantage 32 (residualMiss wire depth reportEvidence reportEvidence) A E ≤ depth * ε) :
    OpenSecurity.adaptive_evidence_reduction depth wire attack ext (CompactReporter.Repack.profile ext 257 (attack.tape.eval 256))
      (CompactReporter.Repack.profile ext 257 (attack.tape.eval 256)) ε :=
  CompactReporter.Repack.reduction depth wire attack ext ε machines

/-- A subunit A2 bound for the repacked reporter requires control below the bound for the
constant-output construction of a common framed collision for each fixed application. -/
theorem reporter_control_for_state_hash (base : Exec.IVC.AdaptiveFoldGame.Wire) (header : Encoding FramedStateHash.Header)
    (a : Application) (ext : MachineProfile) (k : ℕ) (δ : ℚ) (small : δ<1)
    (hard : OpenSecurity.state_hash_advantage (FramedStateHash.wire base header) (CompactReporter.Repack.profile ext 257 k) δ) :
    ext.control + 2*k + 274 < FramedStateHash.evidenceWidth header a + 14 :=
  CompactReporter.Repack.hash_limit base header a ext k δ small hard

end ProtogaLattice.Claims.Security
