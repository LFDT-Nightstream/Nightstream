import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PresetLoader
import ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.IdealMatrix
import ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.Cutoff
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Invocation
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterOutput
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.UniformCall
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthLoader
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.BoundedSolver
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyWord
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryMatrix
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CleanReturn
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.SolverCost
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.LinkedReply
import ProtogaLattice.Proofs.Security.ModuleSIS.Coins
import ProtogaLattice.Claims.Security.Open.Security

/-!
# Public-seed DR-011 games in VCVio

The game can depend on the public seed and choose its next matrix entry from earlier answers.
-/

namespace ProtogaLattice.Claims.KeyOracle

open Exec.IdealDR011 Exec.IdealDR011.KeyOracleGame OracleComp

/-- Interpreting the game's queries with fixed SHAKE128 returns exactly the result of running
the same game on the rank-17 deployed key. -/
theorem deployed {α : Type} (seed : SetupSeed) (game : OracleComp Entries α) :
    evalWithAnswerFn ⟨shakeWords⟩ (simulateQ (expand seed) game) =
      run (fun e t => (Exec.deriveKey Params.v1Modulus 64 17 (2^19) (List.ofFn seed) e.1 e.2).coeff t) game :=
  KeyOracleGame.deployed seed game

open Exec.IVC.AdaptiveFoldGame KeyOracleByteCache in
/-- Starting with serialized cache records and fresh blocks, every adaptive raw-word game
returns the VCVio result and equivalent final state. Each additional record consumes one block. -/
theorem cache_simulation {α : Type} (B : OracleComp Words α) (rs : Records) (fresh : List Stream) :
    ∃ v rs' fresh', ((simulateQ byteImpl B).run (encode rs fresh) = (v,encode rs' fresh')) ∧
      ((simulateQ KeyOracleTape.finiteReply B).run (cache rs,fresh) = (v,cache rs',fresh')) ∧
      fresh'.length + rs'.length = fresh.length + rs.length :=
  KeyOracleByteCache.simulation B rs fresh

open Exec.IVC.AdaptiveFoldGame KeyOracleByteCache in
/-- The programmed solver run from an empty byte cache gives the seeded Module-SIS finite-tape
experiment's answer for every choice of solver, seed, matrix and supplied tape. -/
theorem cached_programmed_run {α : Type} (seed : SetupSeed) (key : KeyCoefficients) (B : OracleComp Words α)
    {q : ℕ} (v : Fin q → Stream) :
    ((simulateQ byteImpl (simulateQ (KeyOracleAuxiliary.cachedReply seed key) B)).run (encode [] (List.ofFn v))).1 =
      KeyOracleTape.tapeRun seed key B v :=
  KeyOracleByteCache.programmed_run seed key B v

open Exec.IVC.LaneCost in
/-- One finite machine reads the query and any number of serialized records, returning the query,
a hit flag and the first matching record’s 672 reply bytes. On a miss the bytes encode the default stream. -/
theorem cache_lookup : ByteTime.Timed 1335140 (fun p : KeyOracleCacheLookup.Request => 8*p.2.length+6)
    KeyOracleCacheLookup.input KeyOracleCacheLookup.output :=
  KeyOracleCacheLookup.lookup

open Exec.IVC.LaneCost in
/-- Each raw read returns 672 reply bytes and the state for the next call. A miss consumes one
fresh block if available. On exhaustion the machine returns the default and retains the state. -/
theorem cache_read : ByteTime.Timed 1832658 KeyOracleCacheRead.transitions KeyOracleCacheRead.input
    KeyOracleCacheRead.output :=
  KeyOracleCacheRead.machine_read

open Exec.IVC.LaneCost Exec.IVC.AdaptiveFoldGame KeyOracleByteCache Protocols.IVC BytePipeline in
/-- One machine implements every raw cache call along an adaptive finite-tape run. The trace
counts executed calls and their actual transitions, and returns the VCVio result and final state. -/
theorem cache_calls :
    ∃ m : Routine, controlSize m.machine ≤ 1832658 ∧
      ∀ {α : Type} (rs : Records) (fresh : List Stream) (B : OracleComp Words α),
        ∃ v last unused n t, KeyOracleCacheRead.Calls m rs fresh B v last unused n t ∧
          (simulateQ KeyOracleTape.finiteReply B).run (cache rs,fresh) = (v,cache last,unused) ∧
          t ≤ n*(12*(rs.length+fresh.length)+34) :=
  KeyOracleCacheRead.adaptive

open Exec.IVC.LaneCost in
/-- At any 85-byte address, given the seed, the raw answer at that address, and the full matrix,
the machine returns the programmed word-oracle reply followed by the original matrix. -/
theorem arbitrary_programmed_reply : computesWithin 2315401085 KeyOracleDispatch.input
    KeyOracleDispatch.output KeyOracleDispatch.transitions :=
  KeyOracleDispatch.all_addresses

open Exec.IVC.LaneCost Exec.IVC.AdaptiveFoldGame.ModuleSISExperiment KeyOracleProgramming
  Protocols.IVC Turing in
/-- One machine handles every query of an adaptive solver. The sum counts actual reply-machine
transitions across calls, assuming each call receives the raw table answer on its input tape. -/
theorem adaptive_programmed_calls :
    ∃ m : TM2ComputableAux UInt8 UInt8, (∀ k, Finite (m.tm.Γ k)) ∧ controlSize m.tm ≤ 2315401085 ∧
      ∀ {α : Type} (seed : SetupSeed) (table : Table) (a : MatrixInput) (B : OracleComp Words α),
        let oracle := (⟨embed table seed (entries a)⟩ : QueryImpl Words Id)
        ∃ t ≤ ((runLog oracle B).map (fun r => KeyOracleDispatch.transitions ⟨seed,r.1,table,a⟩)).sum,
          KeyOracleDispatch.Answered m seed table a B (evalWithAnswerFn oracle B) t :=
  KeyOracleDispatch.adaptive_calls

open Exec.IVC.LaneCost Exec.IVC.AdaptiveFoldGame ModuleSISExperiment Protocols.IVC BytePipeline in
/-- Starting with the matrix and finite tape on their respective stacks, the same machine answers
every adaptive query. The bound sums cache, matrix and transfer transitions for the observed calls. -/
theorem finite_tape_reply_calls :
    ∃ c d : Routine, controlSize (KeyOracleLinkedReply.linked c d).machine ≤ 2317240879 ∧
      ∀ {α : Type} s key (B : OracleComp Words α) {q : ℕ} (coins : Fin q → Stream),
        ∃ last unused log t, KeyOracleLinkedReply.Calls c d s key [] (List.ofFn coins) B
          (KeyOracleTape.tapeRun s (entries key) B coins) last unused log t ∧
          t ≤ (log.map (KeyOracleLinkedReply.transitions s)).sum :=
  KeyOracleLinkedReply.finite_tape

open Exec.IVC.LaneCost in
/-- The reader takes the four-byte row and eight-byte column on its input tape. It prepends
the selected 512 bytes to the original column-first matrix and restores every matrix byte. -/
theorem matrix_entry_lookup : computesWithin 2290619680 KeyOracleMatrixReader.input KeyOracleMatrixReader.output
    (fun p => 2*KeyOracleMatrixTape.index p.2+5) :=
  KeyOracleMatrixReader.machine_lookup

open Exec.IVC.LaneCost in
/-- From a canonical query, 84 raw words, and the full uniform-experiment matrix, the machine
returns the programmed reply followed by the matrix for reuse on the next query. -/
theorem matrix_programmed_reply : computesWithin 2315367530 KeyOracleMatrixReply.input KeyOracleMatrixReply.output
    (fun p => 2*KeyOracleMatrixTape.index p.entry+693) :=
  KeyOracleMatrixReply.canonical_reply

open Exec.IVC.LaneCost KeyOracleRawMachine in
/-- Given 84 raw words followed by the 64 coefficients of the selected matrix entry, the byte
machine constructs the simulator's entire programmed reply within 679 transitions. -/
theorem programmed_reply_machine : computesWithin 24535168 KeyOracleReplyMachine.input
    (fun p => serialize (KeyOracleSimulator.replaceWords p.1 p.2)) (fun _ => 679) :=
  KeyOracleReplyMachine.programmed_machine

open Exec.IVC.LaneCost KeyOracleReplyGate KeyOracleRawMachine in
/-- The first pass prefixes the raw reply and coefficient tape with a byte indicating whether
at least 64 raw words satisfy the v1 field bound. -/
theorem programmed_reply_gate :
    computesWithin 179780 (fun p : Stream × Coefficients => serialize p.1 ++ (KeyOracleReply.coefficients p.2).flatten)
      (fun p => enabled p.1 :: (serialize p.1 ++ (KeyOracleReply.coefficients p.2).flatten)) (fun _ => 1) :=
  KeyOracleReplyGate.gate_machine

open Exec.IVC.LaneCost KeyOracleReply in
/-- The simulator accepts 84 serialized raw words followed by 64 serialized matrix
coefficients. The returned bytes agree with the programmed reply for every rejection mask. -/
theorem programmed_reply_bytes (s : Stream) (v : Coefficients) :
    byteReply (KeyOracleRawMachine.serialize s ++ (coefficients v).flatten) =
      KeyOracleRawMachine.serialize (KeyOracleSimulator.replaceWords s v) :=
  KeyOracleReply.byte_reply s v

open Exec.IVC.LaneCost KeyOracleAddress in
/-- Given a 32-byte public seed followed by an 85-byte raw query, the machine emits one
byte indicating whether the query encodes an entry at that seed. -/
theorem programmed_address_machine : computesWithin 32000 input decision (fun _ => 1) :=
  KeyOracleAddress.machine_decision

open Exec.IVC.LaneCost KeyOracleRawMachine Protocols.IVC Turing in
/-- Running the same SHAKE128 byte machine at each adaptive raw-word query returns the
deployed solver result. The transition sum charges the oracle routine on every call. -/
theorem deployed_adaptive_calls :
    ∃ m : TM2ComputableAux UInt8 UInt8, (∀ k, Finite (m.tm.Γ k)) ∧ controlSize m.tm ≤ 11656474 ∧
      ∀ {α : Type} (B : OracleComp Words α), ∃ t ≤ 121*(runLog ⟨shakeWords⟩ B).length,
        Answered m B (evalWithAnswerFn ⟨shakeWords⟩ B) t :=
  KeyOracleRawMachine.adaptive_calls

open Exec.IVC.LaneCost KeyOracleRawMachine in
/-- One byte TM2 evaluates deployed SHAKE128 on every 85-byte raw oracle address, including
addresses outside the selected seed's entries. The output serializes all 84 words. -/
theorem deployed_raw_call : computesWithin 11656474 address (fun x => serialize (shakeWords x)) (fun _ => 121) :=
  KeyOracleRawMachine.deployed_call

open Exec.IVC.LaneCost KeyOracleRawMachine in
/-- Given the ordered addresses of a deployed run, a byte TM2 reproduces all its raw replies
within 796 transitions per read plus two. The caller supplies the address tape. -/
theorem deployed_raw_trace {α : Type} :
    let trace := fun B : OracleComp Words α => runLog ⟨shakeWords⟩ B
    computesWithin 11659204 (fun B => (trace B).flatMap (fun r => address r.1))
      (fun B => (trace B).flatMap (fun r => serialize r.2)) (fun B => 796*(trace B).length+2) :=
  KeyOracleRawMachine.logged_responses

/-- Every adaptive entry request makes one DR-011 word-stream query. The log preserves order,
repeated addresses, and the raw answer used to decode each entry. -/
theorem query_log {α : Type} (seed : SetupSeed) (table : OracleInput → Stream)
    (game : OracleComp Entries α) :
    runLog ⟨table⟩ (simulateQ (expand seed) game) =
      (runLog ⟨sample (table ∘ oracleInput seed)⟩ game).map
        (fun q => ⟨oracleInput seed q.1, table (oracleInput seed q.1)⟩) :=
  KeyOracleGame.queries seed table game

/-- For every success event of an adaptive entry-query game, the lazy DR-011 word oracle and
the lazy uniform matrix-entry oracle differ by less than the sampler's padding bound 2⁻¹¹³². -/
theorem ideal {α : Type} (seed : SetupSeed) (game : OracleComp Entries α) (wins : α → Prop) :
    |lazyProbability (simulateQ (expand seed) game) wins - lazyProbability game wins| <
      paddingLoss :=
  KeyOracleGame.lazy_ideal seed game wins

open Protocols.IVC Exec.IVC.AdaptiveFoldGame KeyOracleSolution
open scoped Exec.IVC.UniformKernelBound

/-- The ideal DR-011 sampler charges less than 2⁻¹¹³² even when the submitted bytes depend on
earlier matrix entries and the challenger checks the decoded vector against that same matrix. -/
theorem msis_ideal (wire : Wire) (seed : SetupSeed) (solver : Solver) :
    |eventMass (wordWin wire seed solver) - eventMass (matrixWin wire seed solver)| < 1 / (2^1132 : ℚ) :=
  uniform_comparison wire seed solver

/-- A3 for a supplied machine profile. Each admitted attack needs an agreeing oracle program
in the class covered by uniform Module-SIS hardness. The word-gap hypothesis concerns the
solver's actual short-vector success averaged over the public seed and private tape. The
caller accounts for solver resources through membership in the supplied class. -/
theorem msis_budget (wire : Wire) (budget : MachineProfile) (allowed : (bits : ℕ → ℕ) → Family bits → Prop)
    (δ η : ℚ)
    (realize : ∀ bits (A : Run bits), budget.Admits bits A →
      ∃ solver : Family bits, allowed bits solver ∧ Agrees solver A ∧ WordGap wire solver δ)
    (hard : ∀ bits (solver : Family bits), allowed bits solver → uniformSuccess wire solver ≤ η) :
    OpenSecurity.msis_advantage wire budget (η + 1 / (2^1132 : ℚ) + δ) :=
  KeyOracleSolution.bounded wire budget allowed δ η realize hard

open KeyOracleProgramming in
/-- Reprogramming the DR-011 entries of a fresh uniform public seed preserves a pre-seed
program's result and raw query log except with probability at most its observed query count
divided by 2²⁵⁶. The bound holds for each fixed original table and arbitrary replacement streams. -/
theorem preseed_queries {α : Type} (table : Table) (before : OracleComp Words α) (fill : SetupSeed → Entry → Stream) :
    eventMass (fun s => evalWithAnswerFn ⟨table⟩ before ≠ evalWithAnswerFn ⟨program table s (fill s)⟩ before ∨
      runLog ⟨table⟩ before ≠ runLog ⟨program table s (fill s)⟩ before) ≤
      ((runLog ⟨table⟩ before).length : ℚ) / 2^256 :=
  transcript_loss table before fill

open Exec.IVC.AdaptiveFoldGame KeyOracleWordSolver KeyOracleSolution KeyOracleProgramming
  KeyOracleSimulator SeededKernelCoverage Protocols.IVC in
open scoped BigOperators Classical in
/-- A preseed computation supplies the solver's state using the same independent word table
as the simulator. The success loss charges its expected reads and the matrix sampler error. -/
theorem preseed_solver_success {α : Type} (wire : Wire) (before : OracleComp Words α)
    (post : SetupSeed → α → KeyOracleWordSolver.Solver) :
    (𝔼 s : SetupSeed, eventMass (fun t : Table =>
      rawWin wire s (post s (evalWithAnswerFn ⟨t⟩ before)) t)) ≤
    (𝔼 p : Table × KeyCoefficients, eventMass (fun s : SetupSeed =>
      uniformWin wire s (simulateQ (simulator s) (post s (evalWithAnswerFn ⟨p.1⟩ before))) p)) +
    (𝔼 p : Table × KeyCoefficients, ((runLog ⟨p.1⟩ before).length : ℚ) / 2^256) + 1 / 2^1132 :=
  KeyOracleWordSolver.preseed_success wire before post

/-- A fresh seed addresses one of the fixed raw cells with probability at most the displayed
fraction. The cells may include arbitrary noncanonical addresses. -/
theorem preset_seed_hit (F : Finset OracleInput) (P : ℕ) (size : F.card ≤ P) :
    eventMass (fun s : SetupSeed => ∃ e, oracleInput s e ∈ F) ≤ (P : ℚ) / 2^256 :=
  KeyOracleBitFixing.fixed_hit_le F P size

open KeyOracleBitFixing KeyOracleWordSolver KeyOracleProgramming in
open scoped BigOperators in
/-- A joint distribution selects advice and preset responses before the fresh seed, table and
matrix. Uniform hardness must cover each solver with its own hardwired pair. -/
theorem preset_solver_mixture {S : ℕ} {ι : Type} [Fintype ι] (wire : Wire)
    (online : (Fin S → Bool) → SetupSeed → KeyOracleWordSolver.Solver)
    (z : ι → Fin S → Bool) (L : ι → Presets) (weight : ι → ℚ)
    (nonneg : ∀ i, 0 ≤ weight i) (total : ∑ i, weight i = 1)
    (P : ℕ) (size : ∀ i, (L i).length ≤ P) (η : ℚ)
    (hard : ∀ i, (𝔼 s : SetupSeed,
      eventMass (uniformWin wire s (simulateQ (handler (L i) s) (online (z i) s)))) ≤ η) :
    (∑ i, weight i * (𝔼 s : SetupSeed, eventMass (fun t : Table =>
      rawWin wire s (online (z i) s) (patch (L i) t)))) ≤ η + 1/2^1132 + (P : ℚ)/2^256 :=
  KeyOracleBitFixing.mixture_success wire online z L weight nonneg total P size η hard

open Turing Exec.IVC.LaneCost Protocols.IVC KeyOracleByteCache KeyOracleBitFixing KeyOracleQueryMatrix in
/-- Load the hardwired advice and raw preset records immediately before the decoded uniform
matrix bits. The matrix adapter consumes the input tail as padding. -/
theorem preset_matrix_input (z : List Bool) (rs : Records) :
    let header := literal z rs
    let machine := PrefixOutput.machine adapter.tm header
    controlSize machine = z.length + 6056*rs.length + 3255 ∧
    ∀ (a : Params.ModuleSISGame.Input) (tail : List Bool),
      Nonempty (TM2OutputsInTime machine (machineInput (Params.ModuleSISWire.matrix a ++ tail) [])
        (some (header ++ seedBits (KeyOracleMatrixTape.bytes a))) (tail.length+78801534980)) :=
  KeyOracleBitFixing.loaded_matrix z rs

open KeyOracleProgramming in
/-- The programmed word table answers adaptive entry queries with the supplied matrix
whenever all its original seed streams contain enough accepted words. -/
theorem embedded_matrix {α : Type} (table : Table) (s : SetupSeed) (key : KeyCoefficients)
    (solver : OracleComp Entries α) (good : table ∘ oracleInput s ∉ matrixShort) :
    evalWithAnswerFn ⟨embed table s key⟩ (simulateQ (expand s) solver) = run key solver :=
  embedded_run table s key solver good

open KeyOracleProgramming in
/-- For fixed public seed, sampling an independent uniform matrix and programming the ideal
word oracle differs from deriving the matrix from that oracle by less than 2⁻¹¹³² for any
joint event observing the entire table and matrix. -/
theorem programmed_matrix_law (s : SetupSeed) (event : Table → KeyCoefficients → Prop) :
    |eventMass (fun p : Table × KeyCoefficients => event (embed p.1 s p.2) p.2) -
      eventMass (fun table : Table => event table (sample (table ∘ oracleInput s)))| < 1 / (2^1132 : ℚ) :=
  joint_law s event

open KeyOracleProgramming KeyOracleSimulator in
/-- The entry-by-entry simulator returns the same result as the programmed table for every
adaptive raw-word solver. Each request reads one original 84-word stream and reads one
matrix entry only for a valid DR-011 address at the selected seed. The cost counts oracle calls. -/
theorem programmed_solver_queries {α : Type} (s : SetupSeed) (table : Table) (key : KeyCoefficients)
    (solver : OracleComp Words α) :
    evalWithAnswerFn (answers table key) (simulateQ (simulator s) solver) =
      evalWithAnswerFn ⟨embed table s key⟩ solver ∧
    (runLog (answers table key) (simulateQ (simulator s) solver)).length ≤
      2 * (runLog ⟨embed table s key⟩ solver).length :=
  KeyOracleSimulator.costs s table key solver

open KeyOracleProgramming KeyOracleSimulator in
/-- The simulator makes one source call for every raw read and one more for each read
of a valid matrix-entry address at the selected seed, including repeated reads. -/
theorem programmed_solver_exact_calls {α : Type} (s : SetupSeed) (table : Table) (key : KeyCoefficients)
    (solver : OracleComp Words α) :
    let trace := runLog ⟨embed table s key⟩ solver
    (runLog (answers table key) (simulateQ (simulator s) solver)).length =
      trace.length + trace.countP (fun request => (decode s request.1).isSome) :=
  KeyOracleSimulator.query_count s table key solver

open KeyOracleWordSolver in
/-- A3 for a program that sees the public seed and reads full 84-word responses at arbitrary
fixed-width addresses. Its reduction queries a uniform matrix and an independent word table,
using at most twice the original query budget in total. The caller bounds the reduction’s other
resources, its success with these oracles, and the discrepancy for deployed SHAKE. -/
theorem msis_raw_word_budget (wire : Wire) (attack : MachineProfile) (q : ℕ)
    (allowed : (b : ℕ → ℕ) → Reduction b → Prop) (δ η : ℚ)
    (realize : ∀ b (A : Run b), attack.Admits b A → ∃ solver : KeyOracleWordSolver.Family b,
      represents solver A ∧ rawCalls solver q ∧ allowed b (KeyOracleWordSolver.reduce solver) ∧ shakeGap wire solver δ)
    (hard : ∀ b (B : Reduction b), allowed b B → sourceCalls B (2*q) → uniform wire B ≤ η) :
    OpenSecurity.msis_advantage wire attack (η + 1/(2^1132 : ℚ) + δ) :=
  KeyOracleWordSolver.budget wire attack q allowed δ η realize hard

open scoped BigOperators in
open KeyOracleWordSolver KeyOracleSimulator KeyOracleAuxiliary in
/-- Given the uniform matrix, the auxiliary word oracle can sample a stream on its first
request to an address and reuse it on later requests. Averaging this cached experiment over
the matrix gives exactly the success probability charged to the reduction. -/
theorem msis_cached_success (wire : Wire) (s : SetupSeed) (B : OracleComp Words (List Bool)) :
    (eventMass (uniformWin wire s (simulateQ (simulator s) B)) : ℝ) = 𝔼 key : KeyCoefficients,
      lazyProbability (simulateQ (cachedReply s key) B) (wins wire s (SeededKernelCoverage.ringMatrix key)) :=
  KeyOracleAuxiliary.cached wire s B

open scoped BigOperators in
open KeyOracleWordSolver KeyOracleSimulator KeyOracleTape in
/-- For a solver making at most q raw requests on every branch, q independent 84-word streams
suffice for the auxiliary oracle. Averaging over the uniform matrix gives the reduction’s exact success probability. -/
theorem msis_finite_tape (wire : Wire) (s : SetupSeed) (B : OracleComp Words (List Bool)) (q : ℕ)
    (bounded : IsTotalQueryBound B q) :
    (eventMass (uniformWin wire s (simulateQ (simulator s) B)) : ℝ) = 𝔼 key : KeyCoefficients,
      tapeProbability s key B q (wins wire s (SeededKernelCoverage.ringMatrix key)) :=
  KeyOracleTape.success wire s B q bounded

open scoped BigOperators in
open KeyOracleWordSolver KeyOracleSimulator KeyOracleTape KeyOracleProgramming in
/-- Bounding the requests on every consistent raw table suffices. Stopping the solver before
request q+1 preserves its exact success and uses at most q independent 84-word streams. -/
theorem msis_consistent_tape (wire : Wire) (s : SetupSeed) (B : KeyOracleWordSolver.Solver) (q : ℕ)
    (budget : ∀ t : Table, (runLog ⟨t⟩ B).length ≤ q) :
    (eventMass (uniformWin wire s (simulateQ (simulator s) B)) : ℝ) = 𝔼 key : KeyCoefficients,
      tapeProbability s key (limit q B) q (wins wire s (SeededKernelCoverage.ringMatrix key)) :=
  KeyOracleTape.consistent_success wire s B q budget

open scoped BigOperators in
open KeyOracleWordSolver KeyOracleProgramming KeyOracleTape SeededKernelCoverage in
/-- One independent 84-word stream per distinct raw address suffices for the uniform-matrix solver.
Repeated reads consume no additional tape. The success comparison charges the deployed SHAKE
gap and the DR-011 sampling loss. The tape bound concerns randomness alone. -/
theorem msis_distinct_tape (wire : Wire) {bits : ℕ → ℕ} (A : Run bits) (B : KeyOracleWordSolver.Family bits)
    (q : ℕ) (gap : ℚ) (same : represents B A) (shake : shakeGap wire B gap)
    (budget : ∀ s r (t : Table), ((runLog ⟨t⟩ (B s r)).map Sigma.fst).toFinset.card ≤ q) :
    (evidenceChance 32 A (solutionWins wire) : ℝ) ≤
      (𝔼 s : SetupSeed, 𝔼 r : Tapes bits s, 𝔼 key : KeyCoefficients,
        tapeProbability s key (B s r) q (wins wire s (ringMatrix key))) + 1/2^1132 + gap :=
  distinct_deployed wire A B q gap same shake budget

open Classical in
open scoped BigOperators in
open KeyOracleWordSolver KeyOracleTape SeededKernelCoverage in
/-- Compute the auxiliary tape length symbolically from the solver’s maximum distinct address
count across seeds, tapes, and consistent word tables. Each stream contains 5,376 fair bits. -/
theorem msis_derived_tape (wire : Wire) {bits : ℕ → ℕ} (A : Run bits) (B : KeyOracleWordSolver.Family bits)
    (gap : ℚ) (same : represents B A) (shake : shakeGap wire B gap) :
    (evidenceChance 32 A (solutionWins wire) : ℝ) ≤
      (𝔼 s : SetupSeed, 𝔼 r : Tapes bits s, 𝔼 key : KeyCoefficients,
        (𝔼 v : ModuleSISCoins.Bits (distinctReads B * 5376),
          if wins wire s (ringMatrix key) (tapeRun s key (B s r) (ModuleSISCoins.streams _ v)) then (1 : ℝ) else 0)) +
      1/2^1132 + gap :=
  derived_tape wire A B gap same shake

open KeyOracleWordSolver ModuleSISOracle in
/-- A solver realizing a deployed attacker yields an integer-witness oracle for a uniform
matrix in the coefficient relation of Paper 2, Definition 10.1. The success lower bound
charges its deployed SHAKE discrepancy and DR-011 sampler loss. -/
theorem msis_coefficient_oracle (wire : Wire) {bits : ℕ → ℕ} (A : Run bits) (B : KeyOracleWordSolver.Family bits)
    (q : ℕ) (gap : ℚ) (same : represents B A) (calls : rawCalls B q) (shake : shakeGap wire B gap) :
    (evidenceChance 32 A (solutionWins wire) : ℝ) - gap - (1 / 2^1132 : ℝ) ≤ oracleSuccess wire B q :=
  ModuleSISOracle.deployed_bound wire A B q gap same calls shake

open KeyOracleWordSolver in
/-- Success in Paper 2’s uniform-input experiment. Each call receives one column-first
coefficient matrix, samples a fresh public seed and tapes, and returns an optional integer
witness. The event checks that witness against the matrix supplied to the same call. -/
theorem msis_stateless_oracle (wire : Wire) {bits : ℕ → ℕ} (A : Run bits) (B : KeyOracleWordSolver.Family bits)
    (q : ℕ) (gap : ℚ) (same : represents B A) (calls : rawCalls B q) (shake : shakeGap wire B gap) :
    (evidenceChance 32 A (solutionWins wire) : ℝ) - gap - (1 / 2^1132 : ℝ) ≤ ModuleSISExperiment.success wire B q :=
  ModuleSISExperiment.deployed wire A B q gap same calls shake

open KeyOracleWordSolver in
/-- The lower bound for the oracle and uniform input law consumed by the pinned Paper 2 checker
(`formal/scripts/check_paper2.sh`, run against external `formal-math` commit `487d5598`).
The bound assumes an agreeing oracle solver (`represents B A`) and a bounded SHAKE128-to-ideal
gap (`shakeGap wire B gap`). At `δ = 2^-100` and dimension 1,088, Paper 2 gives an SIVP factor
in `(2^53, 2^54)` (per-dimension root near 1.034), which is looser than practical lattice
reduction and does not yield a concrete 100-bit worst-case SIVP bound. -/
theorem msis_paper2 (wire : Wire) {bits : ℕ → ℕ} (A : Run bits) (B : KeyOracleWordSolver.Family bits)
    (q : ℕ) (gap : ℚ) (same : represents B A) (calls : rawCalls B q) (shake : shakeGap wire B gap)
    (ν : PMF ModuleSISExperiment.MatrixInput) (uniform : Params.ModuleSISGame.Uniform ν) :
    (evidenceChance 32 A (solutionWins wire) : ℝ) - gap - (1 / 2^1132 : ℝ) ≤
      Params.ModuleSISGame.success ν (ModuleSISExperiment.optionalOracle (ModuleSISExperiment.oracle wire B q)) :=
  ModuleSISExperiment.paper2 wire A B q gap same calls shake ν uniform

open scoped BigOperators in
open Classical ModuleSISExperiment ModuleSISOracle ModuleSISCoins in
/-- For each input matrix and witness event, the oracle law is the exact average on one
fair bit tape. Its blocks supply the 256-bit seed, the solver coins and q 84-word streams. -/
theorem msis_oracle_bits (wire : Wire) {b : ℕ → ℕ} (B : KeyOracleWordSolver.Family b) (q : ℕ)
    (a : MatrixInput) (P : Witness → Prop) :
    (Pr{let z ← oracle wire B q a}[P z]).toReal =
      𝔼 r : ModuleSISCoins.Bits (256 + (b 256 + q*5376)),
        (if P (answer wire B q a (ModuleSISCoins.decode b q r)) then (1 : ℝ) else 0) :=
  ModuleSISCoins.bit_probability wire B q a P

open Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost ModuleSISCoins in
/-- Re-encoding the public seed, solver bits and raw replies of the decoded experiment
recovers its entire input tape in wire order. -/
theorem coin_tape_order (b : ℕ → ℕ) (q : ℕ) (bits : Bits (256+(b 256+q*5376))) :
    let c := ModuleSISCoins.decode b q bits
    seedBits (List.ofFn c.1) ++ (List.ofFn c.2.1 ++
      seedBits ((List.ofFn c.2.2).flatMap KeyOracleRawMachine.serialize)) = List.ofFn bits :=
  KeyOracleCoinBytes.decoded_bits b q bits

open Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC KeyOracleCoinLoader in
/-- The auxiliary fair bits initialize the empty cache and its ordered supply of raw replies.
The endpoint is the loader configuration with the framed bytes on its byte stack. -/
theorem auxiliary_cache_load {q : ℕ} (bits : ModuleSISCoins.Bits (q*5376)) :
    controlSize machine.tm = 3780 ∧
    BytePipeline.BlockMap.Runs machine.tm (Turing.initList machine.tm (machineInput (List.ofFn bits) []))
      (ready (List.ofFn (ModuleSISCoins.streams q bits))) (6050*q+4) :=
  KeyOracleCoinLoader.timed bits

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC BytePipeline KeyOracleMatrixLoader in
/-- The canonical input matrix is loaded onto the matrix routine's stack. At entry to the
continuation, the random tape is intact and the remaining byte stacks are empty. -/
theorem matrix_input_load {K J L M V W P S : Type} [DecidableEq K] [DecidableEq J]
    [Fintype K] [Fintype J] [Fintype P] [Fintype S] (a : Program K L V) (b : Program J M W)
    (next : Program (ByteReplyCall.Slot K J) P S) (key : ModuleSISExperiment.MatrixInput) (coins : List Bool) :
    controlSize (machine b next).tm = controlSize (entry b next).tm + 301 ∧
    BlockMap.Runs (machine b next).tm
      (initList (machine b next).tm (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) coins))
      (ready a b next key coins) 41070624770 :=
  KeyOracleMatrixLoader.timed a b next key coins

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC BytePipeline ModuleSISCoins in
/-- The matrix loader retains the decoded seed and solver bits on one stack and leaves exactly
the fresh reply bits on the input stack. The unrolled prefix transfer contributes four
control nodes per retained bit. -/
theorem setup_tape_split {K J L M V W : Type} [DecidableEq K] [DecidableEq J] [Fintype K] [Fintype J]
    (a : Program K L V) (b : Program J M W) (budget : ℕ → ℕ) (q : ℕ) (bits : Bits (256+(budget 256+q*5376)))
    (key : ModuleSISExperiment.MatrixInput) :
    let c := ModuleSISCoins.decode budget q bits
    let n := 256+budget 256
    controlSize (KeyOracleSetupTape.machine (K := K) b n).tm = 257*Fintype.card (ByteReplyCall.Slot K J)+4*n+307 ∧
    BlockMap.Runs (KeyOracleSetupTape.machine (K := K) b n).tm
      (initList (KeyOracleSetupTape.machine (K := K) b n).tm
        (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn bits)))
      (KeyOracleSetupTape.ready a b key (KeyOracleSetupTape.solverInput c) (KeyOracleSetupTape.replyBits c) n)
      41070624771 :=
  KeyOracleSetupTape.decoded a b budget q bits key

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC BytePipeline ModuleSISCoins in
/-- From the canonical matrix input and original fair tape, one machine halts with the
matrix, the seed and solver bits, and the framed finite supply of oracle replies. -/
theorem joint_setup {K J L M V W : Type} [DecidableEq K] [DecidableEq J] [Fintype K] [Fintype J]
    (a : Program K L V) (b : Program J M W) (budget : ℕ → ℕ) (q : ℕ) (bits : Bits (256+(budget 256+q*5376)))
    (key : ModuleSISExperiment.MatrixInput) :
    let c := ModuleSISCoins.decode budget q bits
    let n := 256+budget 256
    controlSize (KeyOracleJointSetup.machine (K := K) b n) = 257*Fintype.card (ByteReplyCall.Slot K J)+4*n+4092 ∧
    BlockMap.Runs (KeyOracleJointSetup.machine (K := K) b n)
      (initList (KeyOracleJointSetup.machine (K := K) b n)
        (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn bits)))
      (KeyOracleJointSetup.ready a b n key (KeyOracleSetupTape.solverInput c) (List.ofFn c.2.2))
      (41070624778+6050*q) :=
  KeyOracleJointSetup.decoded a b budget q bits key

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC BytePipeline ModuleSISCoins in
/-- The canonical matrix input and original fair tape initialize the framed cache, matrix,
solver bits and a separate reversed byte copy of the same public seed used by the oracle. -/
theorem seed_setup {K J L M V W : Type} [DecidableEq K] [DecidableEq J] [Fintype K] [Fintype J]
    (a : Program K L V) (b : Program J M W) (budget : ℕ → ℕ) (q : ℕ) (bits : Bits (256+(budget 256+q*5376)))
    (key : ModuleSISExperiment.MatrixInput) :
    let c := ModuleSISCoins.decode budget q bits
    let n := 256+budget 256
    controlSize (KeyOracleSeedSetup.machine (K := K) b n) = 257*Fintype.card (ByteReplyCall.Slot K J)+4*n+5439 ∧
    BlockMap.Runs (KeyOracleSeedSetup.machine (K := K) b n)
      (initList (KeyOracleSeedSetup.machine (K := K) b n)
        (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn bits)))
      (KeyOracleSeedSetup.ready a b n key (List.ofFn c.1) (List.ofFn c.2.1) (List.ofFn c.2.2))
      (41070624779+6050*q) :=
  KeyOracleSeedSetup.decoded a b budget q bits key

open Exec.IVC.AdaptiveFoldGame KeyOracleWordSolver in
/-- For every input, control and mean transition budget, a one-query solver agrees with the
admitted empty-output machine on deployed SHAKE and exceeds that budget on the programmed tape. -/
theorem solver_cost_separation (inputSize control time : ℕ) :
    (ConstantOutput.profile 0).Admits (fun _ => 0) (fun _ _ => []) ∧
    ∃ B : KeyOracleWordSolver.Family (fun _ => 0), represents B (fun _ _ => []) ∧ rawCalls B 1 ∧
      ∀ s r key, ¬ KeyOracleSolverCost.WithinBudget inputSize control time (fun w =>
        KeyOracleTape.tapeRun s key (KeyOracleTape.limit 1 (B s r)) (fun _ : Fin 1 => w)) :=
  KeyOracleSolverCost.separation inputSize control time

open Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC BytePipeline KeyOracleLinkedReply in
/-- A finite solver program starts with the saved seed and solver bits. Its report counts local
TM2 instructions and distinguishes return, malformed requests and exhaustion. The trace
bounds reply-machine work per call. Transferring control and data between machines is separate. -/
theorem solver_instruction_trace {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : Routine, controlSize (linked c d).machine ≤ 2317240879 ∧
      ∀ (budget : ℕ → ℕ) (q : ℕ) (bits : ModuleSISCoins.Bits (256+(budget 256+q*5376))) key fuel,
        let coins := ModuleSISCoins.decode budget q bits
        let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
        let result := KeyOracleTape.tapeRun coins.1 (ModuleSISExperiment.entries key) game coins.2.2
        ∃ last unused log t, Calls c d coins.1 key [] (List.ofFn coins.2.2) game result last unused log t ∧
          result.steps + log.length ≤ fuel ∧ t ≤ (log.map (transitions coins.1)).sum :=
  KeyOracleDriver.decoded p

section

open Protocols.IVC.BytePipeline
attribute [local instance] Routine.kDec Routine.kFin Routine.lFin Routine.vFin

open Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC BytePipeline KeyOracleLinkedReply in
/-- Each issued request starts with its 85 bytes in the port and the reversed seed on a saved
stack. The same machine validates the width, prefixes the seed, runs the stateful oracle and
halts with the reply in that port. Two routing transitions are charged per request. -/
theorem solver_request_service {D A S : Type} [DecidableEq D] [Fintype D] [Fintype A] [Fintype S]
    (solver : KeyOracleDriver.Program D A S) :
    ∃ c d : Routine, controlSize (KeyOracleRequest.requestProgram c d).tm ≤ 2317242415 ∧
      ∀ (budget : ℕ → ℕ) (q : ℕ) (bits : ModuleSISCoins.Bits (256+(budget 256+q*5376))) key fuel,
        let coins := ModuleSISCoins.decode budget q bits
        let game := KeyOracleDriver.run solver fuel (KeyOracleDriver.start solver (KeyOracleSetupTape.solverInput coins)) 0
        let result := KeyOracleTape.tapeRun coins.1 (ModuleSISExperiment.entries key) game coins.2.2
        ∃ last unused log t, KeyOracleRequest.ServiceTrace c d coins.1 key [] (List.ofFn coins.2.2) game result last unused log t ∧
          result.steps + log.length ≤ fuel ∧ t ≤ (log.map (transitions coins.1)).sum + 2*log.length :=
  KeyOracleRequest.driver solver

open Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC KeyOracleLinkedReply in
/-- At a yielding instruction the solver and programmed oracle share a single byte port.
The machine resumes at the solver's return label with its private stacks and register preserved. -/
theorem solver_request_resume {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : Routine, ∀ s key (req : KeyOracleCacheRead.Request) l v priv, p.op l = none →
      ∃ t ≤ transitions s req + 5, KeyOracleResume.Resumed p c d s key req (reply s key req)
        (KeyOracleCacheRead.result req).2.1 (KeyOracleCacheRead.result req).2.2 l v priv t :=
  KeyOracleResume.programmed p

open Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC KeyOracleLinkedReply in
/-- From initialized solver and oracle stacks, each returning tape run physically halts with
the reported bits and final cache. The transition bound uses the actual sequence of requests. -/
theorem solver_returned_run {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : Routine, ∀ (budget : ℕ → ℕ) (q : ℕ)
      (tape : ModuleSISCoins.Bits (256+(budget 256+q*5376))) key fuel,
      let coins := ModuleSISCoins.decode budget q tape
      let cfg := KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)
      let game := KeyOracleDriver.run p fuel cfg 0
      let result := KeyOracleTape.tapeRun coins.1 (ModuleSISExperiment.entries key) game coins.2.2
      ∀ bits, result.stop = .returned bits →
        ∃ last unused log t, KeyOracleExecution.Finishes p c d coins.1 key [] (List.ofFn coins.2.2) cfg last unused bits t ∧
          result.steps + log.length ≤ fuel ∧
          t ≤ result.steps + (log.map (transitions coins.1)).sum + 5*log.length + 1 ∧
          ∃ serviceTime, Calls c d coins.1 key [] (List.ofFn coins.2.2) game result last unused log serviceTime :=
  KeyOracleExecution.decoded p

open Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC KeyOracleLinkedReply ModuleSISCoins in
/-- A single machine starts on the canonical matrix input and original random tape. Whenever
the modeled solver returns, it halts with those bits and pays for setup and the actual requests. -/
theorem solver_canonical_run {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : Routine, ∀ (budget : ℕ → ℕ) (q : ℕ) (tape : Bits (256+(budget 256+q*5376))) key fuel,
      let coins := ModuleSISCoins.decode budget q tape
      let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
      let report := KeyOracleTape.tapeRun coins.1 (ModuleSISExperiment.entries key) game coins.2.2
      ∀ bits, report.stop = .returned bits → ∃ last unused log serviceTime t,
        Calls c d coins.1 key [] (List.ofFn coins.2.2) game report last unused log serviceTime ∧
        KeyOracleCanonical.Emits p c d (256+budget 256) (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)) bits t ∧
        report.steps + log.length ≤ fuel ∧
        t ≤ 41070624782 + 6050*q + report.steps + (log.map (transitions coins.1)).sum + 5*log.length :=
  KeyOracleCanonical.decoded p

open Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC KeyOracleLinkedReply ModuleSISCoins in
/-- The canonical returning-run guarantee and the finite-control bound hold for the same
routines, for every solver-tape length and every choice of input matrix and coins. -/
theorem solver_canonical_resources {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : Routine, (∀ n, controlSize (KeyOracleCanonical.machine p c d n) ≤ KeyOracleCanonical.controlBound p n) ∧
      ∀ (budget : ℕ → ℕ) (q : ℕ) (tape : Bits (256+(budget 256+q*5376))) key fuel,
      let coins := ModuleSISCoins.decode budget q tape
      let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
      let report := KeyOracleTape.tapeRun coins.1 (ModuleSISExperiment.entries key) game coins.2.2
      ∀ bits, report.stop = .returned bits → ∃ last unused log serviceTime t,
        Calls c d coins.1 key [] (List.ofFn coins.2.2) game report last unused log serviceTime ∧
        KeyOracleCanonical.Emits p c d (256+budget 256) (machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)) bits t ∧
        report.steps + log.length ≤ fuel ∧
        t ≤ 41070624782 + 6050*q + report.steps + (log.map (transitions coins.1)).sum + 5*log.length :=
  KeyOracleCanonical.decoded_costed p

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC KeyOracleLinkedReply ModuleSISCoins in
/-- The cleaned machine returns the modeled bits in Mathlib's canonical halt configuration.
The bounds charge its finite control and the transitions spent clearing auxiliary stacks. -/
theorem solver_clean_return {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : Routine, (∀ n, controlSize (KeyOracleCleanReturn.machine p c d n) ≤ 4*KeyOracleCanonical.controlBound p n + 5) ∧
      ∀ (budget : ℕ → ℕ) (q : ℕ) (tape : Bits (256+(budget 256+q*5376))) key fuel,
        let n := 256+budget 256
        let coins := ModuleSISCoins.decode budget q tape
        let input := machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)
        let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
        let report := KeyOracleTape.tapeRun coins.1 (ModuleSISExperiment.entries key) game coins.2.2
        ∀ bits, report.stop = .returned bits → ∃ last unused log serviceTime t,
          Calls c d coins.1 key [] (List.ofFn coins.2.2) game report last unused log serviceTime ∧
          Nonempty (TM2OutputsInTime (KeyOracleCleanReturn.machine p c d n) input (some bits) t) ∧
          report.steps + log.length ≤ fuel ∧
          t ≤ input.length + (41070624782 + 6050*q + report.steps +
            (log.map (transitions coins.1)).sum + 5*log.length) * (KeyOracleCanonical.controlBound p n+1) + 1 :=
  KeyOracleCleanReturn.decoded p

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC KeyOracleLinkedReply ModuleSISCoins in
/-- Every modeled outcome identifies a reachable physical configuration and its exact transition
count. An exhausted prefix leaves the solver running. Malformed and returned runs have distinct halt registers. -/
theorem solver_canonical_outcomes {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : Routine, (∀ n, controlSize (KeyOracleCanonical.machine p c d n) ≤ KeyOracleCanonical.controlBound p n) ∧
      ∀ (budget : ℕ → ℕ) (q : ℕ) (tape : Bits (256+(budget 256+q*5376))) key fuel,
        let n := 256+budget 256
        let coins := ModuleSISCoins.decode budget q tape
        let m := KeyOracleCanonical.machine p c d n
        let input := machineInput (seedBits (KeyOracleMatrixTape.bytes key)) (List.ofFn tape)
        let game := KeyOracleDriver.run p fuel (KeyOracleDriver.start p (KeyOracleSetupTape.solverInput coins)) 0
        let report := KeyOracleTape.tapeRun coins.1 (ModuleSISExperiment.entries key) game coins.2.2
        ∃ last unused log serviceTime final,
          Calls c d coins.1 key [] (List.ofFn coins.2.2) game report last unused log serviceTime ∧
          BlockMap.Runs m (initList m input) final
            (41070624780+6050*q+report.steps+serviceTime+5*log.length+KeyOracleCanonical.finalCharge report.stop) ∧
          KeyOracleCanonical.Observed p c d n final report.stop ∧ report.steps + log.length ≤ fuel ∧
          serviceTime ≤ (log.map (transitions coins.1)).sum :=
  KeyOracleCanonical.decoded_outcomes p

open Classical Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC ModuleSISExperiment ModuleSISCoins in
/-- For each matrix and modeled solver fuel, the number of fair tapes on which the physical
cutoff loses a valid Module-SIS report, times the cutoff plus one, is bounded by the total
physical work on successful reports. The same routines serve every cutoff. -/
theorem solver_transition_cutoff {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : Routine, (∀ n limit, controlSize (TransitionClock.machine (KeyOracleCanonical.machine p c d n) limit) ≤
      (limit+3)*(KeyOracleCanonical.controlBound p n+1)) ∧
      ∀ (budget : ℕ → ℕ) (q fuel : ℕ) (wire : Wire) (key : MatrixInput), ∃ work : Bits (256+(budget 256+q*5376)) → ℕ, (∀ tape, KeyOracleClock.ReportCost p c d budget q fuel wire key tape (work tape)) ∧
        ∀ limit, let lost := fun tape => KeyOracleClock.reportWins p budget q fuel wire key tape ∧ ¬KeyOracleClock.wins p c d budget q limit wire key tape
          (limit+1) * (∑ tape, if lost tape then 1 else 0) ≤
            ∑ tape, if KeyOracleClock.reportWins p budget q fuel wire key tape then work tape else 0 :=
  KeyOracleClock.loss p

open Classical Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC ModuleSISExperiment ModuleSISCoins KeyOracleOutput in
/-- One budgeted binary-output solver for each tape width and physical cutoff, with the loss
counted on the original fair tapes for each fixed matrix and modeled fuel. -/
theorem solver_budgeted_output {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : Routine,
      (∀ n limit width, (profile p n limit width).Admits (fun _ => width)
        (fun x r => output p c d n limit (machineInput x (List.ofFn r)))) ∧
      ∀ (budget : ℕ → ℕ) (q fuel : ℕ) (wire : Wire) (key : MatrixInput),
        ∃ work : Bits (256+(budget 256+q*5376)) → ℕ,
          (∀ tape, KeyOracleClock.ReportCost p c d budget q fuel wire key tape (work tape)) ∧
          ∀ limit, let lost := fun tape => KeyOracleClock.reportWins p budget q fuel wire key tape ∧
              ¬success p c d budget q limit wire key tape
            (limit+1) * (∑ tape, if lost tape then 1 else 0) ≤
              ∑ tape, if KeyOracleClock.reportWins p budget q fuel wire key tape then work tape else 0 :=
  KeyOracleOutput.budgeted_loss p

open scoped BigOperators in
open Classical Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC ModuleSISExperiment ModuleSISCoins in
/-- For canonical framed evidence, the optional integer answer depends only on the machine's
output. Paper 2's uniform-matrix success loses at most the charged cutoff tail. The machine
profile covers production of the binary report. -/
theorem solver_uniform_witness {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : Routine,
      (∀ n limit width, (KeyOracleOutput.profile p n limit width).Admits (fun _ => width)
        (fun x r => KeyOracleOutput.output p c d n limit (machineInput x (List.ofFn r)))) ∧
      ∀ (base : Wire) (app : Encoding Application) (budget : ℕ → ℕ) (q fuel : ℕ),
        let wire := FramedMSIS.wire base app
        let wins := KeyOracleClock.reportWins p budget q fuel wire
        ∃ work : MatrixInput → Bits (256+(budget 256+q*5376)) → ℕ,
          (∀ key tape, KeyOracleClock.ReportCost p c d budget q fuel wire key tape (work key tape)) ∧
          ∀ (limit : ℕ) (ν : PMF MatrixInput), Params.ModuleSISGame.Uniform ν →
            ((limit:ℝ)+1)*(𝔼 key, 𝔼 tape, if wins key tape then (1:ℝ) else 0) ≤
            ((limit:ℝ)+1)*Params.ModuleSISGame.success ν (KeyOracleWitness.paperOracle p c d app budget q limit) +
            (𝔼 key, 𝔼 tape, if wins key tape then (work key tape:ℝ) else 0) :=
  KeyOracleWitness.uniform_reduction p

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC in
/-- The projection machine strips the status and application header. Each successfully decoded
integer vector has the same coefficients in the projected words. -/
theorem solver_witness_projection (app : Encoding Application) :
    ∃ M : TM2ComputableAux (Option Bool) Bool, controlSize M.tm = 44 ∧ (∀ k, Finite (M.tm.Γ k)) ∧
      ∀ out, Nonempty (TM2OutputsInTime M.tm ((machineInput out []).map M.inputAlphabet.symm)
        (some ((KeyOracleVectorOutput.vector out).map M.outputAlphabet.symm)) (out.length+(KeyOracleVectorOutput.vector out).length+2)) ∧
        ∀ z, KeyOracleWitness.read app out = some z → KeyOracleVectorOutput.decode (KeyOracleVectorOutput.vector out) = some z :=
  KeyOracleVectorOutput.projection app

open Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Params.ModuleSISWire in
/-- For any decoded framed report, the converter writes the indexed integer witness and its
length equals the width computed from the actual coefficients. The smaller width cap includes
the coefficient bound's endpoint. -/
theorem solver_witness_serialization (app : Encoding Application) (out : List Bool) (z : ModuleSISOracle.Witness)
    (read : KeyOracleWitness.read app out = some z) :
    KeyOracleWitnessWriter.report out = some (witness z) ∧ (KeyOracleVectorOutput.vector out).length = 2^31 ∧
      (witness z).length = witnessWidth z ∧ witnessWidth z ≤ widthBound 63 ∧
      ((∀ i j, (z i j).natAbs ≤ 2^24) → witnessWidth z ≤ widthBound 25) :=
  KeyOracleWitnessWriter.writes app out z read

open Turing Exec.IVC.LaneCost Protocols.IVC BytePipeline.BlockMap Params.ModuleSISWire in
/-- Given a sign and padded magnitude digits, the two finite machines write Paper 2's
coefficient and index encodings and reach canonical halt in the stated transition counts. -/
theorem solver_scalar_writer :
    controlSize (KeyOracleMagnitude.machine true).tm = 58 ∧ controlSize (KeyOracleMagnitude.machine false).tm = 49 ∧
    (∀ a : Fin Params.v1Modulus, Runs (KeyOracleMagnitude.machine true).tm
      (initList (KeyOracleMagnitude.machine true).tm (machineInput (KeyOracleMagnitude.input (Exec.centre a) 63) []))
      (haltList (KeyOracleMagnitude.machine true).tm (integer (Exec.centre a))) 129) ∧
    ∀ (w : ℕ) (i : Fin (2^w)), Runs (KeyOracleMagnitude.machine false).tm
      (initList (KeyOracleMagnitude.machine false).tm (machineInput (KeyOracleMagnitude.input (i.val:ℤ) w) []))
      (haltList (KeyOracleMagnitude.machine false).tm (natural i.val)) (2*w+3) :=
  KeyOracleMagnitude.resources

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC in
/-- One machine converts eight canonical little-endian coefficient bytes, supplied as bits,
to the centered Paper 2 integer. The bound includes the transfer between the two machines. -/
theorem solver_coefficient_word :
    controlSize KeyOracleCenter.writer.tm = 445 ∧ ∀ a : Fin Params.v1Modulus,
      Nonempty (TM2OutputsInTime KeyOracleCenter.writer.tm
        ((machineInput (seedBits (Exec.wordBytes 8 a.val)) []).map KeyOracleCenter.writer.inputAlphabet.symm)
        (some ((Params.ModuleSISWire.integer (Exec.centre a)).map KeyOracleCenter.writer.outputAlphabet.symm)) 262) :=
  KeyOracleCenter.resources

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC BytePipeline.BlockMap in
/-- From the v1 polynomial wire, center all 64 coefficients and leave their padded signed
representations on the output stack, highest coefficient first. -/
theorem solver_polynomial_centering :
    controlSize KeyOracleCenter.stream.tm = 349 ∧ ∀ v : Exec.RqC Params.v1Modulus 64,
      Runs KeyOracleCenter.stream.tm (initList KeyOracleCenter.stream.tm (machineInput (seedBits (Exec.RqC.encode v)) []))
        (haltList KeyOracleCenter.stream.tm ((List.ofFn v.coeff).reverse.flatMap fun a =>
          KeyOracleMagnitude.input (Exec.centre a) 63)) 65 :=
  KeyOracleCenter.polynomial_resources

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC Params.ModuleSISWire in
/-- Starting from a canonical v1 polynomial, the machine emits Paper 2's complete indexed row
with centered integer coefficients. The time bound includes transfer between both passes. -/
theorem solver_polynomial_row :
    controlSize KeyOracleRow.writer.tm = 12843 ∧ ∀ v : Exec.RqC Params.v1Modulus 64,
      Nonempty (TM2OutputsInTime KeyOracleRow.writer.tm
        ((machineInput (seedBits (Exec.RqC.encode v)) []).map KeyOracleRow.writer.inputAlphabet.symm)
        (some ((indexed fun i => integer (Exec.centre (v.coeff i))).map KeyOracleRow.writer.outputAlphabet.symm)) 12423) :=
  KeyOracleRow.resources

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC Params.ModuleSISWire in
/-- For every column count, the finite machine writes the indexed Paper 2 witness from the
canonical v1 polynomial vector, including both levels of indices and list terminators. -/
theorem solver_vector_writer (m : ℕ) :
    controlSize (KeyOracleVectorWriter.writer m).tm ≤ 12850+(m+1)*(4*m.size+9) ∧
      ∀ v : Fin m → Exec.RqC Params.v1Modulus 64,
        Nonempty (TM2OutputsInTime (KeyOracleVectorWriter.writer m).tm
          ((machineInput (seedBits (Exec.RqC.encodeVec v)) []).map (KeyOracleVectorWriter.writer m).inputAlphabet.symm)
          (some ((witness fun i j => Exec.centre ((v i).coeff j)).map (KeyOracleVectorWriter.writer m).outputAlphabet.symm))
          (12420*m+6)) :=
  KeyOracleVectorWriter.resources m

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC Params.ModuleSISWire in
/-- Every successfully decoded v1 report yields the indexed Paper 2 answer on the physical
output tape, with the application header removal and both machine handoffs charged. -/
theorem solver_report_writer (app : Encoding Application) :
    ∃ M : TM2ComputableAux (Option Bool) Bool, controlSize M.tm ≤ 46674658 ∧ (∀ k, Finite (M.tm.Γ k)) ∧
      ∀ out z, KeyOracleWitness.read app out = some z →
        Nonempty (TM2OutputsInTime M.tm ((machineInput out []).map M.inputAlphabet.symm)
          (some ((witness z).map M.outputAlphabet.symm)) (out.length+12954107916)) :=
  KeyOracleVectorWriter.report app

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC Params.ModuleSISWire in
/-- A solver that produces canonical v1 reports can write the corresponding Paper 2 witness
on the same input and random tape. The report length determines the extra copying time. -/
theorem solver_encoded_answers (app : Encoding Application) (profile : MachineProfile) (bits : ℕ → ℕ)
    (run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool) (admits : profile.Admits bits run) :
    ∃ (M : TM2ComputableAux (Option Bool) Bool) (steps : (x : List Bool) → (Fin (bits x.length) → Bool) → ℕ),
      controlSize M.tm ≤ profile.control+46674701 ∧ (∀ k, Finite (M.tm.Γ k)) ∧
      (∀ x, ∑ r, steps x r ≤ profile.time.eval x.length * 2^bits x.length) ∧
      ∀ x r z, KeyOracleWitness.read app (run x r) = some z →
        Nonempty (TM2OutputsInTime M.tm ((machineInput x (List.ofFn r)).map M.inputAlphabet.symm)
          (some ((witness z).map M.outputAlphabet.symm)) (steps x r+3*(run x r).length+12954107920)) :=
  KeyOracleVectorWriter.solver app profile bits run admits

open Classical Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC ModuleSISExperiment ModuleSISCoins KeyOracleAnswerClock in
/-- For every matrix, the encoded solver has a finite resource profile on all random tapes.
The two cutoffs charge missed solutions in report production and witness encoding separately.
An output wins only if its bits encode a valid short kernel vector for that matrix. -/
theorem solver_total_encoded_loss {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : BytePipeline.Routine, ∀ (app : Encoding Application) (budget : ℕ → ℕ) (q inner outer : ℕ),
      let width := 256+(budget 256+q*5376)
      let source := KeyOracleOutput.profile p (256+budget 256) inner width
      ∃ encoded : List Bool → Bits width → List Bool, (profile source outer).Admits (fun _ => width) encoded ∧
        ∀ (base : Wire) (fuel : ℕ) (key : MatrixInput),
          let wire := FramedMSIS.wire base app
          let x := seedBits (KeyOracleMatrixTape.bytes key)
          let wins := KeyOracleClock.reportWins p budget q fuel wire key
          ∃ work : Bits width → ℕ,
            (∀ r, KeyOracleClock.ReportCost p c d budget q fuel wire key r (work r)) ∧
            (inner+1)*(outer+1)*(∑ r, if wins r ∧ ¬writesSolution key (encoded x r) then 1 else 0) ≤
              (outer+1)*(∑ r, if wins r then work r else 0) +
              (inner+1)*(meanBound source x.length width * 2^width) :=
  KeyOracleAnswerClock.transfer p

open scoped BigOperators in
open Classical Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC ModuleSISExperiment ModuleSISCoins KeyOracleAnswerClock in
/-- On uniform matrices and fresh fair tapes, the bounded machine's output bits define the
optional integer witness in the Paper 2 success experiment. Both cutoff losses are charged. -/
theorem solver_uniform_encoded_answers {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : BytePipeline.Routine, ∀ (app : Encoding Application) (budget : ℕ → ℕ) (q inner outer : ℕ),
      let width := 256+(budget 256+q*5376)
      let source := KeyOracleOutput.profile p (256+budget 256) inner width
      ∃ encoded : List Bool → Bits width → List Bool, (profile source outer).Admits (fun _ => width) encoded ∧
        ∀ (base : Wire) (fuel : ℕ),
          let wire := FramedMSIS.wire base app
          let wins := KeyOracleClock.reportWins p budget q fuel wire
          ∃ work : MatrixInput → Bits width → ℕ,
            (∀ key r, KeyOracleClock.ReportCost p c d budget q fuel wire key r (work key r)) ∧
            ∀ ν, Params.ModuleSISGame.Uniform ν →
              ((inner+1:ℕ):ℝ)*(outer+1)*(𝔼 key, 𝔼 r, if wins key r then (1:ℝ) else 0) ≤
                ((inner+1:ℕ):ℝ)*(outer+1)*Params.ModuleSISGame.success ν
                  (Params.ModuleSISWire.answerOracle (KeyOraclePaperAnswer.fairTape width)
                    (fun key => encoded (seedBits (KeyOracleMatrixTape.bytes key)))) +
                (outer+1)*(𝔼 key, 𝔼 r, if wins key r then (work key r:ℝ) else 0) +
                (inner+1)*meanBound source 36507222016 width :=
  KeyOraclePaperAnswer.reduction p

end

open Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC BytePipeline.BlockMap KeyOracleQueryCell in
/-- A canonical coefficient in a Paper 2 matrix query is appended to the reversed solver tape.
The caller supplies the indexed framing and retains the unread query suffix. -/
theorem solver_matrix_coefficient :
    controlSize machine.tm = 3191 ∧ ∀ (a : ZMod Params.v1Modulus) xs out,
      let steps := a.val.bits.length+2
      steps ≤ 66 ∧ Runs machine.tm (boundary (some machine.tm.main) ((Params.ModuleSISWire.residue a).map some ++ xs) out)
        (boundary none xs ((seedBits (Exec.wordBytes 8 a.val)).reverse ++ out)) steps :=
  KeyOracleQueryCell.resources

open Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC BytePipeline.BlockMap KeyOracleQueryMatrix in
/-- Read the complete canonical Paper 2 matrix prefix and accumulate the solver's input
bits in reverse, preserving the supplied suffix and previous output. -/
theorem solver_matrix_query :
    controlSize machine.tm = 3239 ∧ ∀ (a : Params.ModuleSISGame.Input) xs out,
      steps a ≤ 2^19*(19+2+(17*(5+2+(64*(6+2+66)+1))+1))+1 ∧
      Runs machine.tm (boundary (some machine.tm.main) ((Params.ModuleSISWire.matrix a).map some ++ xs) out)
        (boundary none xs ((seedBits (KeyOracleMatrixTape.bytes a)).reverse ++ out)) (steps a) :=
  KeyOracleQueryMatrix.resources

open Turing Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Protocols.IVC KeyOracleQueryMatrix in
/-- On a canonical Paper 2 matrix query followed by padding, return the forward solver tape
and clear the input. The bound charges one transition for every padding bit. -/
theorem solver_matrix_input :
    controlSize adapter.tm = 3253 ∧ ∀ (a : Params.ModuleSISGame.Input) (tail : List Bool),
      Nonempty (TM2OutputsInTime adapter.tm (machineInput (Params.ModuleSISWire.matrix a ++ tail) [])
        (some (seedBits (KeyOracleMatrixTape.bytes a))) (tail.length+78801534979)) :=
  KeyOracleQueryMatrix.adapter_resources

open Turing Protocols.IVC Exec.IVC.LaneCost KeyOracleReplyWord in
/-- Frame arbitrary solver output as a Paper 2 reply, charging for reading, padding,
and writing the word even when the output is incomplete or too long. -/
theorem solver_reply_word (w : ℕ) :
    controlSize (machine w).tm ≤ controlBound w ∧ ∀ xs : List Bool,
      Nonempty (TM2OutputsInTime (machine w).tm (machineInput xs []) (some (Params.ModuleSISWire.replyBits w xs))
        (2*xs.length+w+3)) :=
  KeyOracleReplyWord.resources w

open Turing Protocols.IVC Exec.IVC.LaneCost KeyOracleReplyWord in
/-- The solver and word writer share a machine. The cost includes transferring the
solver's output, with an alternative bound from its input length, time, and finite control. -/
theorem solver_framed_cost (p : TM2ComputableAux (Option Bool) Bool) (w : ℕ) :
    controlSize (afterSolver p w).tm ≤ controlSize p.tm + controlBound w + 43 ∧
    ∀ (input : List (Option Bool)) (xs : List Bool) (t : ℕ),
      TM2OutputsInTime p.tm (input.map p.inputAlphabet.symm) (some (xs.map p.outputAlphabet.symm)) t →
      let cost := t+4*xs.length+w+7
      cost ≤ t+4*(input.length+t*controlSize p.tm)+w+7 ∧
      Nonempty (TM2OutputsInTime (afterSolver p w).tm (input.map (afterSolver p w).inputAlphabet.symm)
        (some ((Params.ModuleSISWire.replyBits w xs).map (afterSolver p w).outputAlphabet.symm)) cost) :=
  KeyOracleReplyWord.solver_cost p w

open Turing Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Params.ModuleSISWire in
/-- The complete matrix oracle call preserves the supplied solver coins and charges
for parsing the query, both tape transfers, the solver run, and writing the W-bit answer. -/
theorem solver_paper_call (Q : TM2ComputableAux (Option Bool) Bool) (w : ℕ) :
    controlSize (KeyOraclePaperCall.framed Q w).tm ≤ controlSize Q.tm + KeyOracleReplyWord.controlBound w + 3342 ∧
    ∀ (a : Params.ModuleSISGame.Input) (tail coins xs : List Bool) (t : ℕ),
      TM2OutputsInTime Q.tm ((machineInput (seedBits (KeyOracleMatrixTape.bytes a)) coins).map Q.inputAlphabet.symm)
        (some (xs.map Q.outputAlphabet.symm)) t →
      Nonempty (TM2OutputsInTime (KeyOraclePaperCall.framed Q w).tm (machineInput (matrix a ++ tail) coins)
        (some (replyBits w xs)) (t+4*xs.length+w+tail.length+2*coins.length+78801534989)) :=
  KeyOraclePaperCall.resources Q w

open Turing Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Params.ModuleSISWire in
/-- For a fixed width, one machine serves every valid matrix query and padding length.
The sum of its time bounds over all fair coin tapes gives the per-query expected cost. -/
theorem solver_expected_paper_call (profile : MachineProfile) (tape w : ℕ)
    (encoded : List Bool → (Fin tape → Bool) → List Bool)
    (admits : profile.Admits (fun _ => tape) encoded) :
    ∃ M : TM2ComputableAux (Option Bool) Bool,
      (∀ k, Finite (M.tm.Γ k)) ∧ controlSize M.tm ≤ profile.control + KeyOracleReplyWord.controlBound w + 3342 ∧
      ∀ (a : Params.ModuleSISGame.Input) (tail : List Bool), ∃ work : (Fin tape → Bool) → ℕ,
        (∀ r, Nonempty (TM2OutputsInTime M.tm ((machineInput (matrix a ++ tail) (List.ofFn r)).map M.inputAlphabet.symm)
          (some ((replyBits w (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)).map M.outputAlphabet.symm)) (work r))) ∧
        ∑ r, work r ≤ KeyOraclePaperCall.meanBound profile tape w tail.length * 2^tape :=
  KeyOraclePaperCall.admitted profile tape w encoded admits

open Turing Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Params.ModuleSISWire in
/-- The Paper 2 oracle machine sends the unpadded matrix string and receives the framed string reply.
One physical solver serves all such queries of a given width. -/
theorem solver_string_call (profile : MachineProfile) (tape w : ℕ)
    (encoded : List Bool → (Fin tape → Bool) → List Bool)
    (admits : profile.Admits (fun _ => tape) encoded) :
    ∃ M : TM2ComputableAux (Option Bool) Bool,
      (∀ k, Finite (M.tm.Γ k)) ∧ controlSize M.tm ≤ profile.control + KeyOracleReplyWord.controlBound w + 3342 ∧
      ∀ a : Params.ModuleSISGame.Input, ∃ work : (Fin tape → Bool) → ℕ,
        (∀ r, Nonempty (TM2OutputsInTime M.tm ((machineInput (matrix a) (List.ofFn r)).map M.inputAlphabet.symm)
          (some ((replyString w (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)).map M.outputAlphabet.symm)) (work r))) ∧
        ∑ r, work r ≤ KeyOraclePaperCall.meanBound profile tape 0 0 * 2^tape :=
  KeyOraclePaperCall.string_admitted profile tape w encoded admits

open Turing Protocols.IVC Exec.IVC.LaneCost in
/-- One loader per solver coin width accepts every correctly sized flat random tape and public input. -/
theorem solver_tape_loader (bits : ℕ) :
    controlSize (KeyOracleTapeLoader.machine bits) = 2*bits+56 ∧
    ∀ (fuel : ℕ) (input raw : List Bool), raw.length = fuel*bits+fuel →
      let tapes := Params.ModuleSISWire.splitMachineCoins fuel bits raw
      BytePipeline.BlockMap.Runs (KeyOracleTapeLoader.machine bits)
        (initList (KeyOracleTapeLoader.machine bits) (machineInput input raw))
        (KeyOracleTapeLoader.ready bits input tapes.1 tapes.2) (2*input.length + 2*fuel + 4) :=
  KeyOracleTapeLoader.resources bits

open Turing Protocols.IVC Exec.IVC.LaneCost Params.ModuleSISWire in
/-- On a canonical reduction input, the loader restores the input and writes the unary width base. -/
theorem solver_width_base (u : ℕ) (payload : List Bool) :
    let input := reductionInput u payload
    BytePipeline.BlockMap.Runs KeyOracleWidthBase.machine (initList KeyOracleWidthBase.machine input)
      (KeyOracleWidthBase.ready input (widthBase u payload)) (input.length+u+(payload.length+63)/64+4) :=
  KeyOracleWidthBase.load u payload

open Turing Protocols.IVC Exec.IVC.LaneCost Params.ModuleSISWire in
/-- A single machine per program exponent preserves every canonical input and initializes its reply-width stack. -/
theorem solver_width_loader (e : ℕ) :
    controlSize (KeyOracleWidthLoader.machine e) = e+483 ∧ ∀ (u : ℕ) (payload : List Bool),
      let input := reductionInput u payload
      let b := widthBase u payload
      BytePipeline.BlockMap.Runs (KeyOracleWidthLoader.machine e) (initList (KeyOracleWidthLoader.machine e) input)
        (KeyOracleWidthLoader.ready e input b) (KeyOracleWidthLoader.time e u payload) ∧
      KeyOracleWidthLoader.time e u payload ≤ input.length + u + (payload.length+63)/64 + 9*(64*b^e) + 3*e + 7 :=
  KeyOracleWidthLoader.resources e

open Turing Protocols.IVC Exec.IVC.LaneCost Params.ModuleSISWire in
/-- Each ordinary transition reads all tape heads before writing. A prefix may end at an oracle call or verdict. -/
theorem outer_machine_steps {n : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule n Q) (io : Fin n) (start : Q) :
    controlSize (KeyOracleOuterStep.machine rule io start) ≤ KeyOracleOuterStep.controlBound n (Fintype.card Q) ∧
    ∀ (steps : ℕ) (s : Q ⊕ Bool) (p : Fin n → TapePair) (heads : Fin n → Option Bool) out,
      ordinaryPrefix rule steps (s,p) = some out →
      ∃ lastHeads, BytePipeline.BlockMap.Runs (KeyOracleOuterStep.machine rule io start)
        (KeyOracleOuterStep.configuration rule io start s p heads)
        (KeyOracleOuterStep.configuration rule io start out.1 out.2 lastHeads) (steps*(2*n+2)) :=
  KeyOracleOuterStep.resources rule io start

open Turing Protocols.IVC Exec.IVC.LaneCost Exec.IVC.AdaptiveFoldGame in
/-- An admitted solver yields one matrix-call machine for every reply width.
Each call starts and finishes with the same unary width on a separate stack. -/
theorem uniform_solver_call (profile : MachineProfile) (tape : ℕ)
    (encoded : List Bool → (Fin tape → Bool) → List Bool) (admits : profile.Admits (fun _ => tape) encoded) :
    ∃ P : TM2ComputableAux (Option Bool) Bool,
      (∀ k, Finite ((KeyOracleUniformCall.matrixMachine P).Γ k)) ∧
      controlSize (KeyOracleUniformCall.matrixMachine P) ≤ profile.control+3391 ∧
      ∀ a : Params.ModuleSISGame.Input, ∃ work : (Fin tape → Bool) → ℕ,
        (∀ w r, ∃ n ≤ work r, BytePipeline.BlockMap.Runs (KeyOracleUniformCall.matrixMachine P)
          (KeyOracleUniformCall.matrixStart P w a (List.ofFn r))
          (KeyOracleUniformCall.matrixReady P w (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)) n) ∧
        ∑ r, work r ≤ KeyOracleUniformCall.meanBound profile tape * 2^tape :=
  KeyOracleUniformCall.admitted profile tape encoded admits

open Turing Protocols.IVC Exec.IVC.LaneCost Exec.IVC.AdaptiveFoldGame Params.ModuleSISWire in
/-- A canonical matrix query consumes one solver coin block, leaving the unused pool in order. -/
theorem solver_invocation (profile : MachineProfile) (bits : ℕ) (encoded : List Bool → (Fin bits → Bool) → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ P : TM2ComputableAux (Option Bool) Bool,
      (∀ k, Finite ((KeyOracleInvocation.matrixMachine P bits).Γ k)) ∧
      controlSize (KeyOracleInvocation.matrixMachine P bits) ≤ profile.control+4*bits+3450 ∧
      ∀ a : Params.ModuleSISGame.Input, ∃ work : (Fin bits → Bool) → ℕ,
        (∀ (w : ℕ) (right : List (Option Bool)) (pool : List Bool), queryStackPrefix right = matrix a →
          bits ≤ pool.length → let r := solverCoinBlock bits pool
          ∃ n ≤ work r, BytePipeline.BlockMap.Runs (KeyOracleInvocation.matrixMachine P bits)
            (KeyOracleInvocation.matrixStart P bits w right pool)
            (KeyOracleInvocation.matrixReady P bits w right (pool.drop bits) (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)) n) ∧
        ∑ r, work r ≤ (KeyOracleUniformCall.meanBound profile bits + KeyOracleInvocation.overhead bits (matrix a).length)*2^bits :=
  KeyOracleInvocation.admitted profile bits encoded admits

open Turing Exec.IVC.LaneCost Params.ModuleSISWire in
/-- After a call, the framed answer occupies the sole additional stack relative to the next invocation. -/
theorem solver_invocation_memory (P : TM2ComputableAux (Option Bool) Bool) (bits w : ℕ)
    (right : List (Option Bool)) (tail xs : List Bool) :
    (KeyOracleInvocation.matrixReady P bits w right tail xs).stk =
      Function.update (KeyOracleInvocation.matrixStart P bits w (right.dropWhile Option.isSome).tail tail).stk
        (KeyOracleInvocation.matrixMachine P bits).k₁ (replyString w xs) :=
  KeyOracleInvocation.matrix_ready_memory P bits w right tail xs

open Exec.IVC.LaneCost Exec.IVC.AdaptiveFoldGame Params.ModuleSISWire in
/-- One finite machine simulates terminating adaptive runs with canonical matrix queries,
starting with initialized outer tapes, reply width, and a sufficient solver coin pool. -/
theorem adaptive_matrix_run {n : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule n Q) (io query : Fin n)
    (start resume : Q) (profile : MachineProfile) (bits : ℕ) (encoded : List Bool → (Fin bits → Bool) → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ P work, KeyOracleOuterRun.Realizes profile bits rule io query start resume encoded P work :=
  KeyOracleOuterRun.admitted rule io query start resume profile encoded admits

open Exec.IVC.LaneCost Exec.IVC.AdaptiveFoldGame Params.ModuleSISWire KeyOracleRunMean in
/-- Physical transition counts averaged over the entire uniform random tape, starting
with the input, outer coins, solver pool, and reply width installed. -/
theorem adaptive_matrix_mean {k : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule (k+3) Q) (start resume : Q)
    (profile : MachineProfile) (bits : ℕ) (encoded : List Bool → Block bits → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ P work, KeyOracleOuterRun.Realizes profile bits rule 0 2 start resume encoded P work ∧
      ∀ (fuel width : ℕ) (input : List Bool) (reply : List Bool → Block bits → List Bool),
      (∀ a r, reply (matrix a) r = replyString width (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)) →
      (∀ raw : List Bool, raw.length = fuel*bits+fuel →
        let z := playLoaded rule start resume reply fuel input raw
        (∃ out, z.1 = some out) ∧ ∀ e ∈ z.2, ∃ a, e.1 = matrix a) →
      ∃ steps : Block (fuel*bits+fuel) → ℕ,
        (∀ raw, ∃ out, (playLoaded rule start resume reply fuel input (List.ofFn raw)).1 = some out ∧
          RawRuns (bits := bits) rule start resume P fuel width input (List.ofFn raw) out (steps raw)) ∧
        ∑ raw, steps raw ≤ 2^(fuel*bits+fuel) * (fuel * stepBound (k+3) (invocationBase profile bits) width) :=
  KeyOracleRunMean.admitted rule start resume profile bits encoded admits

open Turing Protocols.IVC Exec.IVC.LaneCost Exec.IVC.AdaptiveFoldGame Params.ModuleSISWire
  KeyOracleRunMean KeyOracleOuterOutput BytePipeline.BlockMap in
/-- Starting from initialized tapes, the machine halts with the complete outer result
on its Boolean output stack. The mean counts transitions on every uniform raw tape. -/
theorem adaptive_matrix_output {k : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule (k+3) Q) (start resume : Q)
    (profile : MachineProfile) (bits : ℕ) (encoded : List Bool → Block bits → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ P : TM2ComputableAux (Option Bool) Bool,
      let tm := outputMachine (bits := bits) rule start resume P
      (∀ j, Finite (tm.Γ j)) ∧ controlSize tm ≤
        KeyOracleOuterStep.controlBound (k+3) (Fintype.card Q) + (profile.control + 4*bits + 3494) ∧
      ∀ (fuel width : ℕ) (input : List Bool) (reply : List Bool → Block bits → List Bool),
      (∀ a r, reply (matrix a) r = replyString width (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)) →
      (∀ raw : List Bool, raw.length = fuel*bits+fuel →
        let z := playLoaded rule start resume reply fuel input raw
        (∃ out, z.1 = some out) ∧ ∀ e ∈ z.2, ∃ a, e.1 = matrix a) →
      ∃ steps : Block (fuel*bits+fuel) → ℕ,
        (∀ raw, ∃ out, ∃ last : tm.Cfg, (playLoaded rule start resume reply fuel input (List.ofFn raw)).1 = some out ∧
          last.l = none ∧ last.stk tm.k₁ = out ∧ Runs tm
            (initialized (bits := bits) rule start resume P width fuel input (List.ofFn raw)) last (steps raw)) ∧
        ∑ raw, steps raw ≤ 2^(fuel*bits+fuel) *
          (fuel * stepBound (k+3) (invocationBase profile bits) width + 2*(input.length+2*fuel)+3) :=
  KeyOracleOuterOutput.admitted rule start resume profile bits encoded admits

open Turing Protocols.IVC Exec.IVC.LaneCost Exec.IVC.AdaptiveFoldGame Params.ModuleSISWire
  KeyOracleInputLoader BytePipeline.BlockMap in
/-- Starting on a single framed input and random tape, prepare the public input,
outer coins, solver pool and width with all scratch stacks empty. -/
theorem adaptive_matrix_loader (bits e : ℕ) :
    controlSize (KeyOracleInputLoader.machine bits e) = 2*bits+e+539 ∧
    ∀ (fuel u : ℕ) (payload raw : List Bool), raw.length = fuel*bits+fuel →
      let input := reductionInput u payload
      let coins := splitMachineCoins fuel bits raw
      let b := widthBase u payload
      let t := 2*input.length + 2*fuel + 4 + KeyOracleWidthLoader.time e u payload + b + 1
      Runs (KeyOracleInputLoader.machine bits e) (initList (KeyOracleInputLoader.machine bits e) (machineInput input raw)) (KeyOracleInputLoader.ready bits e input coins.1 coins.2 (64*b^e)) t ∧
      t ≤ 3*input.length + 2*fuel + u + (payload.length+63)/64 + 9*(64*b^e) + 3*e + b + 12 :=
  KeyOracleInputLoader.resources bits e

open Turing Protocols.IVC Exec.IVC.LaneCost Exec.IVC.AdaptiveFoldGame Params.ModuleSISWire
  KeyOracleRunMean KeyOracleReductionMachine in
/-- One finite machine, fixed before fuel and lattice input, realizes the Paper 2 raw-tape
output law on canonical paths and charges the loader, solver, export and final cleanup. -/
theorem paper2_reduction_machine {k : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule (k+3) Q) (start resume : Q)
    (profile : MachineProfile) (bits e : ℕ) (encoded : List Bool → Block bits → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ tm : TM2ComputableAux (Option Bool) Bool,
      (∀ j, Finite (tm.tm.Γ j)) ∧ controlSize tm.tm ≤ 4*controlBeforeCleanup (k+3) (Fintype.card Q) profile bits e + 5 ∧
      ∀ (fuel u : ℕ) (payload : List Bool),
        let solver := fun a => encoded (seedBits (KeyOracleMatrixTape.bytes a))
        MatrixPaths rule start resume solver e fuel u payload →
        ∃ steps : Block (fuel*bits+fuel) → ℕ,
          (∀ raw, ∃ out, (reductionRun rule start resume solver e fuel u payload (List.ofFn raw)).1 = some out ∧
            Nonempty (TM2OutputsInTime tm.tm
              ((machineInput (reductionInput u payload) (List.ofFn raw)).map tm.inputAlphabet.symm)
              (some (out.map tm.outputAlphabet.symm)) (steps raw))) ∧
          ∑ raw, steps raw ≤ 2^(fuel*bits+fuel) * KeyOracleReductionMachine.meanBound (k+3) (Fintype.card Q) fuel profile bits e u payload :=
  KeyOracleReductionMachine.reduction rule start resume profile bits e encoded admits

open Classical Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost
  ModuleSISExperiment ModuleSISCoins KeyOracleSeededReduction in
open scoped BigOperators in
/-- The seeded solver's residual success transfers to a machine-admitted Paper 2 solver under
the stated SHAKE gap, raw-call bound and two transition cutoffs. -/
theorem seeded_paper2_solver {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : BytePipeline.Routine, ∀ (app : Encoding Application) (budget : ℕ → ℕ) (q inner outer : ℕ),
      let width := 256+(budget 256+q*5376)
      let source := KeyOracleOutput.profile p (256+budget 256) inner width
      ∃ encoded : List Bool → Bits width → List Bool,
        (KeyOracleAnswerClock.profile source outer).Admits (fun _ => width) encoded ∧
        ∀ (base : Wire) (fuel : ℕ),
          let wire := FramedMSIS.wire base app
          let wins := KeyOracleClock.reportWins p budget q fuel wire
          let B := family p budget fuel
          ∃ work : MatrixInput → Bits width → ℕ,
            (∀ key r, KeyOracleClock.ReportCost p c d budget q fuel wire key r (work key r)) ∧
            ∀ (A : Run budget) (gap : ℚ), KeyOracleWordSolver.represents B A →
              KeyOracleWordSolver.rawCalls B q → KeyOracleWordSolver.shakeGap wire B gap →
              ∀ ν, Params.ModuleSISGame.Uniform ν →
                (evidenceChance 32 A (solutionWins wire) : ℝ) - gap - 1/2^1132 -
                  (𝔼 key, 𝔼 r, if wins key r then (work key r:ℝ) else 0) / (inner+1) -
                  (KeyOracleAnswerClock.meanBound source 36507222016 width : ℝ) / (outer+1) ≤
                  Params.ModuleSISGame.success ν (Params.ModuleSISWire.answerOracle
                    (KeyOraclePaperAnswer.fairTape width) (fun key => encoded (seedBits (KeyOracleMatrixTape.bytes key)))) :=
  KeyOracleSeededReduction.transfer p

open Turing Protocols.IVC Exec.IVC.LaneCost Exec.IVC.AdaptiveFoldGame Params.ModuleSISWire
  KeyOracleRunMean KeyOracleReductionMachine in
/-- Under the canonical matrix-path premise, one physical machine satisfies every deadline
bound and reaches the requested success using the deadline derived from the mean transition bound. -/
theorem paper2_machine_deadline {k : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule (k+3) Q) (start resume : Q)
    (profile : MachineProfile) (bits e : ℕ) (encoded : List Bool → Block bits → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ tm : TM2ComputableAux (Option Bool) Bool,
      (∀ j, Finite (tm.tm.Γ j)) ∧ controlSize tm.tm ≤ 4*controlBeforeCleanup (k+3) (Fintype.card Q) profile bits e + 5 ∧
      ∀ (fuel u : ℕ) (payload : List Bool),
        let solver := fun a => encoded (seedBits (KeyOracleMatrixTape.bytes a))
        MatrixPaths rule start resume solver e fuel u payload →
        ∃ steps : Block (fuel*bits+fuel) → ℕ,
          (∑ raw, steps raw ≤ 2^(fuel*bits+fuel) * meanBound (k+3) (Fintype.card Q) fuel profile bits e u payload) ∧
          ∀ good : List Bool → Prop,
            let wins := fun raw : Block (fuel*bits+fuel) =>
              ∃ out, (reductionRun rule start resume solver e fuel u payload (List.ofFn raw)).1 = some out ∧ good out
            let timely := fun (limit : ℕ) (raw : Block (fuel*bits+fuel)) => ∃ t ≤ limit,
              machineReturns tm (machineInput (reductionInput u payload) (List.ofFn raw)) good t
            let mean := meanBound (k+3) (Fintype.card Q) fuel profile bits e u payload
            (∀ limit, tapeSuccess wins - (mean:ℝ)/(limit+1) ≤ tapeSuccess (timely limit)) ∧
              ∀ (p target : ℝ), p ≤ tapeSuccess wins → target < p →
                target < tapeSuccess (timely ⌊(mean:ℝ)/(p-target)⌋₊) :=
  KeyOracleReductionMachine.physical_success rule start resume profile bits e encoded admits

open Classical Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost
  ModuleSISExperiment ModuleSISCoins KeyOracleSeededReduction in
open scoped BigOperators in
/-- For the driver evaluated against deployed SHAKE, fuel bounds all raw calls.
The uniform solver's residual success uses the stated SHAKE gap and both clock losses. -/
theorem deployed_driver_paper2 {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : BytePipeline.Routine, ∀ (app : Encoding Application) (budget : ℕ → ℕ) (fuel inner outer : ℕ),
      let width := 256+(budget 256+fuel*5376)
      let source := KeyOracleOutput.profile p (256+budget 256) inner width
      ∃ encoded : List Bool → Bits width → List Bool,
        (KeyOracleAnswerClock.profile source outer).Admits (fun _ => width) encoded ∧
        ∀ (base : Wire),
          let wire := FramedMSIS.wire base app
          let wins := KeyOracleClock.reportWins p budget fuel fuel wire
          let B := family p budget fuel
          ∃ work : MatrixInput → Bits width → ℕ,
            (∀ key r, KeyOracleClock.ReportCost p c d budget fuel fuel wire key r (work key r)) ∧
            ∀ gap : ℚ, KeyOracleWordSolver.shakeGap wire B gap →
              ∀ ν, Params.ModuleSISGame.Uniform ν →
                (evidenceChance 32 (seededRun p budget fuel) (solutionWins wire) : ℝ) - gap - 1/2^1132 -
                  (𝔼 key, 𝔼 r, if wins key r then (work key r:ℝ) else 0) / (inner+1) -
                  (KeyOracleAnswerClock.meanBound source 36507222016 width : ℝ) / (outer+1) ≤
                  Params.ModuleSISGame.success ν (Params.ModuleSISWire.answerOracle
                    (KeyOraclePaperAnswer.fairTape width) (fun key => encoded (seedBits (KeyOracleMatrixTape.bytes key)))) :=
  KeyOracleSeededReduction.deployed_transfer p

open Classical Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost
  ModuleSISExperiment ModuleSISCoins Params.ModuleSISWire KeyOracleSeededReduction KeyOracleBasisHardness in
open scoped BigOperators in
/-- For the pinned Paper 2 basis transfer, a worst-case hardness bound at the derived resources
and the driver's SHAKE gap bound the deployed seeded success, including both timeout losses. -/
theorem seeded_from_worst_case {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) :
    ∃ c d : BytePipeline.Routine, ∀ (app : Encoding Application) (budget : ℕ → ℕ) (fuel inner outer : ℕ) (base : Wire),
      let width := 256+(budget 256+fuel*5376)
      let source := KeyOracleOutput.profile p (256+budget 256) inner width
      let profile := KeyOracleAnswerClock.profile source outer
      let wire := FramedMSIS.wire base app
      let wins := KeyOracleClock.reportWins p budget fuel fuel wire
      ∃ work : MatrixInput → Bits width → ℕ,
        (∀ key r, KeyOracleClock.ReportCost p c d budget fuel fuel wire key r (work key r)) ∧
        ∀ (gap : ℚ), KeyOracleWordSolver.shakeGap wire (family p budget fuel) gap →
          ∀ {I Q : Type} {k : ℕ} [Fintype Q] (task : BasisTask I) (δ : ℚ) (rule : TapeRule (k+3) Q)
            (start resume : Q) (e : ℕ), BasisTransfer task δ rule start resume e →
            ∀ target : ℝ, target < basisSuccess →
              let u := 2^19 + ⌈1 / δ⌉₊
              WorstCaseHard task u (reductionControl k (Fintype.card Q) profile width e)
                (fun i => task.fuel i*width+task.fuel i)
                (fun i => reductionDeadline k (Fintype.card Q) (task.fuel i) profile width e u (task.payload i) target) target →
              (evidenceChance 32 (seededRun p budget fuel) (solutionWins wire) : ℝ) <
                δ + (gap:ℝ) + 1/2^1132 + (𝔼 key, 𝔼 r, if wins key r then (work key r:ℝ) else 0)/(inner+1) +
                  (KeyOracleAnswerClock.meanBound source 36507222016 width : ℝ)/(outer+1) :=
  KeyOracleBasisHardness.deployed p

attribute [local irreducible] Params.ModuleSISWire.basisSuccess in
open Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost Params.ModuleSISWire
  KeyOracleSeededReduction KeyOracleBasisHardness KeyOracleBoundedSolver in
/-- With both simulation clocks derived from the driver's fuel and input size, the seeded
success bound under worst-case lattice hardness charges only the SHAKE gap and sampler error above δ. -/
theorem seeded_derived_clocks {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : KeyOracleDriver.Program K L V) (app : Encoding Application) (budget : ℕ → ℕ) (fuel : ℕ) (base : Wire)
    (gap : ℚ) (shake : KeyOracleWordSolver.shakeGap (FramedMSIS.wire base app) (family p budget fuel) gap)
    {I Q : Type} {k : ℕ} [Fintype Q] (task : BasisTask I) (δ : ℚ) (rule : TapeRule (k+3) Q)
    (start resume : Q) (e : ℕ) (bridge : BasisTransfer task δ rule start resume e)
    (target : ℝ) (margin : target < basisSuccess) :
    let width := 256+(budget 256+fuel*5376)
    let profile := solverProfile p budget fuel
    let u := 2^19 + ⌈1 / δ⌉₊
    WorstCaseHard task u (reductionControl k (Fintype.card Q) profile width e)
      (fun i => task.fuel i*width+task.fuel i)
      (fun i => reductionDeadline k (Fintype.card Q) (task.fuel i) profile width e u (task.payload i) target) target →
    (evidenceChance 32 (seededRun p budget fuel) (solutionWins (FramedMSIS.wire base app)) : ℝ) <
      δ + (gap:ℝ) + paddingLoss :=
  KeyOracleBoundedSolver.worst_case p app budget fuel base gap shake task δ rule start resume e bridge target margin

open Protocols.IVC Exec.IVC.AdaptiveFoldGame in
/-- One original machine covers every deadline and every output event on uniform 32-byte seeds.
Its expected transition certificate gives both the deadline error and a finite exact cutoff. -/
theorem admitted_attacker_cutoff (profile : MachineProfile) (bits : ℕ → ℕ) (A : Run bits) (admits : profile.Admits bits A) :
    ∃ S : ExpectedTime profile.time bits A, controlSize S.machine.tm ≤ profile.control ∧
      (∀ fuel, (ClockedOutput.profile profile.control fuel profile.tape).Admits bits (AttackerCutoff.run S.machine fuel)) ∧
      (∀ event fuel, |evidenceChance 32 A event - evidenceChance 32 (AttackerCutoff.run (bits := bits) S.machine fuel) event| ≤
        ((profile.time.eval 256 : ℕ) : ℚ)/(fuel+1)) ∧
      ∀ (seed : Fin 32 → UInt8) r,
        let x := seedBits (List.ofFn seed)
        AttackerCutoff.run S.machine (profile.time.eval 256 * 2^bits 256) x r = A x r :=
  AttackerCutoff.coverage profile bits A admits

open Turing Protocols.IVC Exec.IVC.LaneCost.AttackerBytePlanes in
/-- Starting with encoded stacks, every finite prefix preserves the machine configuration
and the three driver ports. The width of the encoding bounds each translated statement. -/
theorem admitted_machine_instructions (m : FinTM2) (finite : ∀ k, Finite (m.Γ k)) (n : ℕ)
    (src : Option m.Cfg) (input : List (Option Bool)) (scratch result : List Bool) :
    let enc := encoding m finite
    let translate := fun c => config enc c input scratch result
    (flip Option.bind (TM2.step (fun l => compile enc (m.m l))))^[n] (src.map translate) =
        ((flip Option.bind (TM2.step m.m))^[n] src).map translate ∧
      ∀ l, TypedSubroutine.nodes (compile enc (m.m l)) ≤ (planeWidth m+2)*statementSize m (m.m l) :=
  machine_run m finite n src input scratch result

open Turing Protocols.IVC Exec.IVC.LaneCost.AttackerBytePlanes Exec.IVC.LaneCost.AttackerInput
  Exec.IVC.AdaptiveFoldGame.BitByteCall in
/-- The driver loader consumes the seed and tape from its result port in one transition.
The size includes the delimiter, every encoded input symbol and the jump to the original entry. -/
theorem attacker_input (M : TM2ComputableAux (Option Bool) Bool) (finite : ∀ k, Finite (M.tm.Γ k)) (seed coins : List Bool) :
    let code := instruction M finite seed.length coins.length
    TM2.stepAux code (M.tm.initialState,blank) (extend (fun _ => []) [] [] (seed++coins)) =
        config (encoding M.tm finite) (initList M.tm ((machineInput seed coins).map M.inputAlphabet.symm)) [] [] [] ∧
      TypedSubroutine.nodes code = (3+planeWidth M.tm)*(seed.length+coins.length) + planeWidth M.tm+3 :=
  initializes M finite seed coins

open Turing Exec.IVC.LaneCost.AttackerBytePlanes Exec.IVC.LaneCost.AttackerOutput
  Exec.IVC.AdaptiveFoldGame.BitByteCall in
/-- The two export instructions halt with the source machine's output on the result port
after two transitions per output bit and two transitions for the empty stacks. -/
theorem attacker_output (M : TM2ComputableAux (Option Bool) Bool) (finite : ∀ k, Finite (M.tm.Γ k)) {L : Type} (machine : L → Code M.tm.K L M.tm.σ (planeWidth M.tm))
    (scan emit : L)
    (reader : machine scan = collect (some (M.tm.k₁,index M finite)) (index M finite) (decode M finite) scan emit)
    (writer : machine emit = flush (index M finite) emit)
    (st : ∀ k, List (M.tm.Γ k)) (v : M.tm.σ) (old : Word (planeWidth M.tm)) :
    let slot := some (M.tm.k₁,index M finite)
    let s := bank (encoding M.tm finite) st
    let xs := st M.tm.k₁
    (flip Option.bind (TM2.step machine))^[2*xs.length+2] (some ⟨some scan,(v,old),extend s [] [] []⟩) =
      some ⟨none,(v,blank),extend (Function.update s slot []) [] [] (xs.map M.outputAlphabet)⟩ :=
  export_run M finite machine scan emit reader writer st v old

open Turing Protocols.IVC Exec.IVC.LaneCost in
attribute [local instance] FinTM2.kFin FinTM2.ΛFin FinTM2.σFin in
/-- From its public start state the driver returns exactly the completed source output.
Its transition charge includes loading the seed and coins and exporting every output bit. -/
theorem attacker_driver (M : TM2ComputableAux (Option Bool) Bool) (finite : ∀ k, Finite (M.tm.Γ k))
    (seed coins output : List Bool) (steps spare : ℕ)
    (path : BytePipeline.BlockMap.Runs M.tm
      (initList M.tm ((machineInput seed coins).map M.inputAlphabet.symm))
      (haltList M.tm (output.map M.outputAlphabet.symm)) steps) :
    let p := AttackerDriver.program M finite seed.length coins.length
    let total := 1+steps+(2*output.length+2)
    KeyOracleDriver.run p (total+spare) (KeyOracleDriver.start p (seed++coins)) 0 =
      pure ⟨.returned output,total⟩ :=
  AttackerDriver.execute M finite seed coins output steps spare path

open Turing Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost
  Exec.IVC.LaneCost.KeyOracleSeededReduction Exec.IVC.LaneCost.KeyOracleBasisHardness
  ModuleSISCoins ModuleSISExperiment Params.ModuleSISWire in
attribute [local instance] FinTM2.kFin FinTM2.ΛFin FinTM2.σFin in
attribute [local irreducible] KeyOracleBoundedSolver.solverProfile AttackerDriver.program basisSuccess KeyOracleSeededReduction.family KeyOracleSeededReduction.seededRun in
/-- Each admitted attacker has a finite driver with the same deployed success. The bound
requires the SHAKE comparison and worst-case hardness at the displayed reduction resources. -/
theorem admitted_seeded_bound {bits : ℕ → ℕ} (P : MachineProfile) (A : Run bits) (admitted : P.Admits bits A)
    (app : Encoding Application) (base : Wire) {I Q : Type} {k : ℕ} [Fintype Q]
    (task : BasisTask I) (δ : ℚ) (rule : TapeRule (k+3) Q) (start resume : Q) (e : ℕ)
    (bridge : BasisTransfer task δ rule start resume e) (target : ℝ) (margin : target < basisSuccess) :
    ∃ S : ExpectedTime P.time bits A, controlSize S.machine.tm ≤ P.control ∧
      let p := AttackerDriver.program S.machine S.finiteAlphabet 256 (bits 256)
      let f := AttackerDriver.fuel P.control (P.time.eval 256 * 2^bits 256)
      let w := 256+(bits 256+f*5376)
      let profile := KeyOracleBoundedSolver.solverProfile p bits f
      let u := 2^19 + ⌈1 / δ⌉₊
      ∀ gap : ℚ, KeyOracleWordSolver.shakeGap (FramedMSIS.wire base app) (family p bits f) gap →
        WorstCaseHard task u (reductionControl k (Fintype.card Q) profile w e)
          (fun i => task.fuel i*w+task.fuel i)
          (fun i => reductionDeadline k (Fintype.card Q) (task.fuel i) profile w e u (task.payload i) target) target →
        (evidenceChance 32 A (solutionWins (FramedMSIS.wire base app)) : ℝ) <
          δ+(gap:ℝ)+paddingLoss :=
  AttackerDriver.seeded_bound P A admitted app base task δ rule start resume e bridge target margin

open Turing Protocols.IVC Exec.IVC.LaneCost in
attribute [local instance] FinTM2.kFin FinTM2.ΛFin FinTM2.σFin in
/-- One bound on hardwired driver control for all source machines of size at most C,
including both ports used to export the output and the loader for n seed bits and b coins. -/
theorem attacker_driver_control (M : TM2ComputableAux (Option Bool) Bool) (finite : ∀ k, Finite (M.tm.Γ k))
    (n b : ℕ) {C : ℕ} (size : controlSize M.tm ≤ C) :
    KeyOracleResume.solverControl (AttackerDriver.program M finite n b) ≤
      AttackerDriver.driverSize (Nat.clog 2 (1+C)) C n b :=
  AttackerDriver.profile_control M finite n b size

open Turing Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost
  Exec.IVC.LaneCost.KeyOracleSeededReduction Exec.IVC.LaneCost.KeyOracleBasisHardness
  ModuleSISCoins ModuleSISExperiment Params.ModuleSISWire in
attribute [local instance] FinTM2.kFin FinTM2.ΛFin FinTM2.σFin in
attribute [local irreducible] KeyOracleBoundedSolver.solverProfile AttackerDriver.program basisSuccess family seededRun in
/-- The SHAKE comparison, worst-case lattice hardness and the error sum at the chosen
deadline imply the public Module-SIS advantage bound for the entire admitted profile. -/
theorem profile_msis_advantage (P : MachineProfile) (app : Encoding Application) (base : Wire)
    (deadline : ℕ) (gap ε : ℚ) {I Q : Type} {k : ℕ} [Fintype Q]
    (task : BasisTask I) (δ : ℚ) (rule : TapeRule (k+3) Q) (start resume : Q) (e : ℕ)
    (bridge : BasisTransfer task δ rule start resume e) (target : ℝ) (margin : target < basisSuccess)
    (assumptions : ∀ (bits : ℕ → ℕ) (A : Run bits) (S : ExpectedTime P.time bits A),
      (∀ n, bits n ≤ P.tape.eval n) → controlSize S.machine.tm ≤ P.control →
      let p := AttackerDriver.program S.machine S.finiteAlphabet 256 (bits 256)
      let f := AttackerDriver.fuel P.control deadline
      let w := 256+(bits 256+f*5376)
      let profile := KeyOracleBoundedSolver.solverProfile p bits f
      let u := 2^19 + ⌈1 / δ⌉₊
      KeyOracleWordSolver.shakeGap (FramedMSIS.wire base app) (family p bits f) gap ∧
        WorstCaseHard task u (reductionControl k (Fintype.card Q) profile w e)
          (fun i => task.fuel i*w+task.fuel i)
          (fun i => reductionDeadline k (Fintype.card Q) (task.fuel i) profile w e u (task.payload i) target) target)
    (total : (δ:ℝ)+gap+paddingLoss+(((P.time.eval 256 : ℕ) : ℚ)/(deadline+1):ℚ) ≤ ε) :
    OpenSecurity.msis_advantage (FramedMSIS.wire base app) P ε :=
  AttackerDriver.profile_advantage P app base deadline gap ε task δ rule start resume e bridge target margin assumptions total

open Classical Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost
  Exec.IdealDR011 Exec.IVC.FixedSetupKernel KeyOracleSolution in
open scoped Exec.IVC.UniformKernelBound in
/-- A fixed report that decodes to a short nonzero vector wins on exactly one in q^1088
uniform matrices. The zero matrix checks eligibility for this formula. -/
theorem fixed_report_uniform (wire : Wire) (s : SetupSeed) (raw : List Bool) :
    eventMass (fun A : KeyOracleSolution.Key => wins wire s A raw) =
      if wins wire s 0 raw then 1/(Q : ℚ)^1088 else 0 :=
  AttackerDriver.fixed_report_exact wire s raw

open Turing Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost
  Exec.IVC.LaneCost.KeyOracleSeededReduction Exec.IVC.FixedSetupKernel KeyOracleWordSolver in
attribute [local instance] FinTM2.kFin FinTM2.ΛFin FinTM2.σFin in
/-- For each compiled machine, its least SHAKE comparison gap and its deployed success
differ by at most the ideal fixed-report probability plus the sampler error. -/
theorem compiled_shake_gap (M : TM2ComputableAux (Option Bool) Bool) (finite : ∀ k, Finite (M.tm.Γ k))
    (n b D : ℕ) (bits : ℕ → ℕ) (wire : Wire) (gap : ℚ) :
    let p := AttackerDriver.program M finite n b
    let success := evidenceChance 32 (seededRun p bits D) (solutionWins wire)
    let comparison := shakeGap wire (family p bits D) gap
    (success ≤ gap → comparison) ∧ (comparison → success ≤ gap + (1/(Q : ℚ)^1088 + 1/(2^1132 : ℚ))) :=
  AttackerDriver.gap_bounds M finite n b D bits wire gap

open Turing Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost
  Exec.IVC.LaneCost.KeyOracleSeededReduction Exec.IVC.FixedSetupKernel KeyOracleWordSolver in
attribute [local instance] FinTM2.kFin FinTM2.ΛFin FinTM2.σFin in
/-- A uniform bound on the compiled drivers’ SHAKE gaps suffices for the seeded Module-SIS
profile bound, with explicit ideal-matrix, sampler and timeout losses. -/
theorem profile_from_compiled_shake_gap (P : MachineProfile) (wire : Wire) (deadline : ℕ) (gap : ℚ)
    (assumption : ∀ (bits : ℕ → ℕ) (A : Run bits) (S : ExpectedTime P.time bits A),
      (∀ n, bits n ≤ P.tape.eval n) → controlSize S.machine.tm ≤ P.control →
      let p := AttackerDriver.program S.machine S.finiteAlphabet 256 (bits 256)
      shakeGap wire (family p bits (AttackerDriver.fuel P.control deadline)) gap) :
    OpenSecurity.msis_advantage wire P
      (gap + (1/(Q : ℚ)^1088 + 1/(2^1132 : ℚ)) + ((P.time.eval 256 : ℕ) : ℚ)/(deadline+1)) :=
  AttackerDriver.profile_from_gap P wire deadline gap assumption

open Turing Protocols.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.LaneCost
  Exec.IVC.LaneCost.KeyOracleSeededReduction Exec.IVC.FixedSetupKernel KeyOracleWordSolver in
attribute [local instance] FinTM2.kFin FinTM2.ΛFin FinTM2.σFin in
/-- A direct deployed hardness bound for the admitted profile implies the compiled
comparison hypothesis, with the stated timeout allowance, for each admitted machine. -/
theorem compiled_gap_from_profile (P : MachineProfile) (wire : Wire) (deadline : ℕ) (ε : ℚ)
    (hard : OpenSecurity.msis_advantage wire P ε) (bits : ℕ → ℕ) (A : Run bits)
    (S : ExpectedTime P.time bits A) (tape : ∀ n, bits n ≤ P.tape.eval n) (size : controlSize S.machine.tm ≤ P.control) :
    let p := AttackerDriver.program S.machine S.finiteAlphabet 256 (bits 256)
    let D := AttackerDriver.fuel P.control deadline
    shakeGap wire (family p bits D) (ε + ((P.time.eval 256 : ℕ) : ℚ)/(deadline+1)) :=
  AttackerDriver.gap_from_profile P wire deadline ε hard bits A S tape size

end ProtogaLattice.Claims.KeyOracle
