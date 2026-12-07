import ProtogaLattice.Implementation.Compression.Akita.Terminal.Handoff.CubicOutput
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Handoff.SwitchBinding

/-! # File search, recovery and binding evidence -/

namespace ProtogaLattice.Claims.Deployed

universe v

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec ProtogaLattice.Exec.IVC

open ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane ProtogaLattice.Exec.IVC.Lane
  ProtogaLattice.Exec.Circuit

open ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.Lane.CompressSetup

attribute [local instance] fact_nonSquare_v1

variable {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

open CompressedArgument CompressedVerifiedFile CompressedTranscript

variable {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
  (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
  (four : S.lookups = 4)
  (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars = tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
  (two : (S.vf (CompressedPrefix.Statement.steps ∘ st)).columnVars = 2)
  (key : Key) (verifyOpening : VerifyOpening)

open AkitaTerminalSuffixOracle AkitaTerminalCheck AkitaTerminalReplay in
/-- The factored suffix verifier returns the deployed response for every input under the native reader. -/
theorem kind15_terminal_suffix_fixed_reader (entry : Entrance) (runs : List Run) (offset budget : ℕ) :
    responseWith fixedDraw entry runs offset budget = verify entry runs offset budget :=
  AkitaTerminalSuffixOracle.fixed_reader entry runs offset budget

open AkitaTerminalFileFork AkitaTerminalCheckpointSearch AkitaTerminalPoolOracle AkitaTerminalPoolGrinding AkitaTerminalForkFamily RoK AkitaTerminalPoolOrbit in
/-- A saved continuation accepts exactly when replay of the suffix prover and verifier accepts at the selected input. -/
theorem kind15_terminal_selected_continuation (b : Boundary) (a : OracleRun (List UInt8)) (world : World)
    (x : AkitaTerminalPoolOrbit.State) (site : SelectedCheckpoint.Site AkitaTerminalPoolOrbit.State Report)
    (found : AtSite AkitaTerminalPoolOracle.key (runFile b a) [] world x site) (w : GoodWorld site.before x) :
    AkitaTerminalForkTrials.accepted (checkpoint AkitaTerminalPoolOracle.key x site.next) w = true ↔
      ∃ r, (submit b a).run (PermQuery.answer w.val) = some (x,r) :=
  AkitaTerminalFileFork.same_input b a world x site found w

open AkitaTerminalCheckpointSearch AkitaTerminalFileSearch AkitaTerminalFileFork AkitaTerminalForkTrials AkitaTerminalObservedGroup AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalPool RoK RoK.PermutationVisits in
/-- Bound original acceptance and failure of the two-way oracle search to certify five coordinate alternatives at the supplied level-seven entrance. -/
theorem kind15_terminal_file_search_loss (b : Boundary) (a : OracleRun (List UInt8)) (base : Tuple) (n k : ℕ) (positive : 0 < k)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+114 ≤ 2^1088) :
    let calls := Q+38
    mass [] (fun p t => ((submit b a).run (PermQuery.answer p)).isSome = true ∧
      ¬Certified b a p ((extract b a base n t).run (PermQuery.answer p))) ≤
      (AkitaTerminalInverseCoverage.inverseLoss calls + (calls+38)*AkitaTerminalCheckpointCoverage.capLoss (calls+38) +
        (calls+38)*loss n k) * mass (S := State) [] (fun _ (_ : Tape n) => True) :=
  AkitaTerminalFileSearch.failure b a base n k positive Q bounded room

open AkitaTerminalFileSearch AkitaTerminalFileFork AkitaTerminalCheckpointSearch AkitaTerminalPoolGrinding AkitaTerminalObservedGroup in
/-- Worst-case forward and inverse oracle calls for checkpoint selection, pool replay and all five capped searches. -/
theorem kind15_terminal_file_search_queries (b : Boundary) (a : OracleRun (List UInt8)) (base : Tuple) (n Q : ℕ)
    (t : Tape n) (bounded : a.QueryBound Q) :
    let B := Q+38+38
    (extract b a base n t).QueryBound ((B+B)+(38+5*(n*(38+B)))) :=
  AkitaTerminalFileSearch.extract_budget b a base n Q t bounded

open AkitaTerminalFileSearch AkitaTerminalFileColumns AkitaTerminalFileFork AkitaTerminalCheckpointSearch AkitaTerminalPoolGrinding in
/-- The certified alternatives at a fixed predecessor give a tagged digest collision or an explicit ring vector
with the required eight matrix images for each of the five T columns. -/
theorem kind15_terminal_file_matrix_openings (b : Boundary) (a : OracleRun (List UInt8)) (p : World) (out : Option Answers)
    (cert : Certified b a p out) : Columns b a p out :=
  AkitaTerminalFileColumns.certified_columns b a p out cert

open AkitaTerminalAbsorption AkitaTerminalFileFork AkitaTerminalCheckpointSearch AkitaTerminalPoolGrinding AkitaTerminalPoolOrbit
  AkitaTerminalFileSearch AkitaTerminalObservedGroup AkitaTerminalCheck AkitaAbsorbedWords RoK CompressedArgument in
/-- Each parsed suffix writes 296 absorbed words across 17 complete Keccak inputs and ends at rate lane nine. -/
theorem kind15_terminal_absorption_size (u : Record) (b : Boundary) (a : OracleRun Bytes) (p : World) (x : State) (r : Response)
    (ok : Checked u b a p x r) : u.words.length=296 ∧ u.trace.inputs.length=17 ∧ u.trace.cursor.lane=9 :=
  AkitaTerminalAbsorption.checked_size u b a p x r ok

open AkitaTerminalAbsorption AkitaTerminalFileFork AkitaTerminalCheckpointSearch AkitaTerminalPoolGrinding AkitaTerminalPoolOrbit
  AkitaTerminalFileSearch AkitaTerminalObservedGroup AkitaTerminalCheck AkitaAbsorbedWords RoK CompressedArgument in
/-- Two accepted suffixes at the same terminal input agree on the E prefix, E digest and prepared position, or exhibit distinct native permutation inputs with equal 512-bit output capacities on their recorded traces. -/
theorem kind15_terminal_file_prefix_binding (b : Boundary) (a : OracleRun Bytes) (p q : World) (x : State) (r s : Response)
    (u v : Record) (left : Checked u b a p x r) (right : Checked v b a q x s) :
    Collides u.trace v.trace ∨ (u.prepared.position=v.prepared.position ∧ r.ePrefix=s.ePrefix ∧ r.eDigest=s.eDigest) :=
  AkitaTerminalAbsorption.same_input_data b a p q x r s u v left right

open AkitaTerminalFileOpenings AkitaTerminalFileFork AkitaTerminalCheckpointSearch AkitaTerminalPoolGrinding AkitaTerminalPoolOrbit
  AkitaTerminalFileSearch AkitaTerminalObservedGroup AkitaTerminalCheck AkitaAbsorbedWords RoK CompressedArgument in
/-- Bound acceptance without five certified matrix and evaluation openings or concrete collision evidence on the accepted suffixes. The verifier uses fixed Keccak for earlier absorption and queries the ideal permutation for the terminal group. -/
theorem kind15_terminal_file_opening_loss (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n k : ℕ) (positive : 0<k)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+114 ≤ 2^1088) :
    let A := Q+38
    PermutationVisits.mass [] (fun p t => ((submit b a).run (PermQuery.answer p)).isSome=true ∧
      ¬Openings b a p ((extract b a base n t).run (PermQuery.answer p))) ≤
      (permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q + (A+38)*AkitaTerminalCheckpointCoverage.capLoss (A+38) +
        (A+38)*loss n k) * PermutationVisits.mass (S := State) [] (fun _ (_ : Tape n) => True) :=
  AkitaTerminalFileOpenings.failure b a base n k positive Q bounded room

open AkitaTerminalFileEvidence AkitaTerminalFileFork AkitaTerminalCheckpointSearch
  AkitaTerminalPoolGrinding AkitaTerminalPoolOrbit AkitaTerminalObservedGroup CompressedArgument RoK RoK.PermutationVisits in
/-- A verified recovery contains the original and five alternative suffixes, their receipts and a checked vector or collision witness for each coordinate. Bound original acceptance together with failure to obtain that evidence. -/
theorem kind15_terminal_evidence_loss (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n k : ℕ) (positive : 0<k)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+114 ≤ 2^1088) :
    let A := Q+38
    PermutationVisits.mass [] (fun p t => ((submit b a).run (PermQuery.answer p)).isSome=true ∧
      ¬Verified b a p ((recover b a base n t).run (PermQuery.answer p))) ≤
      (permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q + (A+38)*AkitaTerminalCheckpointCoverage.capLoss (A+38) +
        (A+38)*loss n k) * PermutationVisits.mass (S := State) [] (fun _ (_ : Tape n) => True) :=
  AkitaTerminalFileEvidence.recovery_loss b a base n k positive Q bounded room

open AkitaTerminalFileEvidence AkitaTerminalFileFork AkitaTerminalCheckpointSearch
  AkitaTerminalPoolGrinding AkitaTerminalPoolOrbit AkitaTerminalObservedGroup CompressedArgument RoK RoK.PermutationVisits in
/-- Worst-case two-way oracle calls including replay of all six suffixes. Parsing, hashing and computing the five findings are local computations. -/
theorem kind15_terminal_evidence_queries (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n Q : ℕ) (t : Tape n) (bounded : a.QueryBound Q) :
    let A := Q+38
    let B := A+38
    (recover b a base n t).QueryBound (((B+B)+(38+5*(n*(38+B))))+(A+(38+5*(38+A)))) :=
  AkitaTerminalFileEvidence.recovery_budget b a base n Q t bounded

open AkitaTerminalFileLoss AkitaTerminalFileEvidence AkitaTerminalFileFork AkitaTerminalCheckpointSearch
  AkitaTerminalPoolGrinding AkitaTerminalPoolOrbit AkitaTerminalObservedGroup CompressedArgument RoK RoK.PermutationVisits in
/-- Charge the two declared bounds on actual collision reports by this recovery program. Bound acceptance without five genuine matrix and evaluation openings. -/
theorem kind15_terminal_five_opening_loss (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n k : ℕ) (positive : 0<k)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+114 ≤ 2^1088) (capacity digest : ℚ)
    (cap : mass [] (fun p t => Reported b a p ((recover b a base n t).run (PermQuery.answer p)) .capacity) ≤
      capacity * mass (S := State) [] (fun _ (_ : Tape n) => True))
    (hash : mass [] (fun p t => Reported b a p ((recover b a base n t).run (PermQuery.answer p)) .digest) ≤
      digest * mass (S := State) [] (fun _ (_ : Tape n) => True)) :
    let A := Q+38
    mass [] (fun p t => ((submit b a).run (PermQuery.answer p)).isSome=true ∧
      ¬Opened b a p ((recover b a base n t).run (PermQuery.answer p))) ≤
      (permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q + (A+38)*AkitaTerminalCheckpointCoverage.capLoss (A+38) +
        (A+38)*loss n k + capacity + digest) * mass (S := State) [] (fun _ (_ : Tape n) => True) :=
  AkitaTerminalFileLoss.opening_loss b a base n k positive Q bounded room capacity digest cap hash

open AkitaTerminalFileComparison AkitaTerminalFileEvidence AkitaTerminalFileFork AkitaTerminalCheckpointSearch
  AkitaTerminalPoolGrinding AkitaTerminalPoolOrbit AkitaTerminalObservedGroup AkitaTerminalCheck CompressedArgument RoK in
/-- Compare one coordinate of two actual, verified terminal recoveries at equal matrix budgets and matching carried T fields.
For unequal openings the program returns a tagged SHA3 collision or a nonzero eight-row kernel vector with maximum centered coefficient magnitude at most 13,893,632 and squared Euclidean norm at most 61,877,599,001,600, within the registered limit. -/
theorem kind15_terminal_recovered_comparison (b d : Boundary) (a h : OracleRun Bytes) (p q : World)
    (base other : Tuple) (n m : ℕ) (t : Tape n) (s : Tape m) (r v : Recovery) (k : Fin 5) (z w : Z)
    (left : (recover b a base n t).run (PermQuery.answer p)=some r) (right : (recover d h other m s).run (PermQuery.answer q)=some v)
    (first : Verified b a p (some r)) (second : Verified d h q (some v))
    (f : r.findings k=some (.opening z)) (g : v.findings k=some (.opening w))
    (budget : b.budget=d.budget) (carried : b.entry.predecessor.tPrefix=d.entry.predecessor.tPrefix)
    (tag : b.entry.predecessor.tDigest=d.entry.predecessor.tDigest) :
    ∃ A out, loadMatrix b.budget=some A ∧ compareFiles b d r.files v.files k=some out ∧ Consistent A z w out :=
  compare_recoveries b d a h p q base other n m t s r v k z w left right first second f g budget carried tag

open AkitaTerminalSwitchBinding AkitaTerminalWitness AkitaRecursiveSwitch AkitaTerminalCheck AkitaTerminalFileFork AkitaTerminalFileCapture AkitaTerminalFileComparison AkitaTerminalFileEvidence
  AkitaTerminalCheckpointSearch AkitaTerminalPoolGrinding CompressedArgument in
/-- For two successful level-six ring switches with the same 512-bit output capacity after tau1, compare a recovered terminal column using the T fields actually read by each switch. The extra failure outcome returns two traced inputs with equal Keccak output capacities. -/
theorem kind15_level_six_terminal_comparison (row other : ℕ × ℕ) (r s : AkitaRecursiveFold.Checkpoint) (u v : AkitaTerminalWitness.Checkpoint)
    (left : readAt row 6 r=some ⟨lastSwitch,u⟩) (right : readAt other 6 s=some ⟨lastSwitch,v⟩)
    (cap : AkitaAbsorbedWords.CapacityEq u.tau1.continuation.state v.tau1.continuation.state)
    (b d : Boundary) (budget : b.budget=d.budget) (a h : OracleRun Bytes) (p q : World)
    (fs gs : Files) (k : Fin 5) (z w : Z)
    (first : Recovered (carry b u) a p fs k z) (second : Recovered (carry d v) h q gs k w) :
    (∃ l t, findCapacity (AkitaTerminalSwitchBinding.replay r.continuation.state u) (AkitaTerminalSwitchBinding.replay s.continuation.state v)=some (l,t) ∧
      Witness (AkitaTerminalSwitchBinding.replay r.continuation.state u) (AkitaTerminalSwitchBinding.replay s.continuation.state v) l t) ∨
    ∃ A out, loadMatrix b.budget=some A ∧ compareFiles (carry b u) (carry d v) fs gs k=some out ∧ Consistent A z w out :=
  AkitaTerminalSwitchBinding.compared row other r s u v left right cap b d budget a h p q fs gs k z w first second

open AkitaTerminalHandoff AkitaTerminalReplay AkitaTerminalCheck CompressedArgument CompressedPrefix in
/-- Conditional on the supplied cubic input, expected-output evaluator and no intervening setup draw,
the terminal verifier uses the point, witness, cursor and remaining bytes from the cubic replay. -/
theorem kind15_terminal_cubic_handoff (row : ℕ × ℕ) (sw : AkitaTerminalWitness.Checkpoint)
    (initial : Array UInt64) (raw : Bytes) (claim : E) (expected : List E → E → Option E)
    (invalid : Bool) (plan : List Run) (offset budget : ℕ) (r : Response) :
    verifyFrom row sw initial raw claim expected invalid plan offset budget = some r ↔
      ∃ c, AkitaTerminalHandoff.read initial raw claim = some c ∧ expected c.point c.witness = some c.outputClaim ∧
      AkitaTerminalReplay.verify (AkitaTerminalHandoff.entry row sw c invalid) plan offset budget = some r :=
  AkitaTerminalHandoff.verifyFrom_iff ..

open AkitaTerminalPhysicalRange AkitaTerminalCheck AkitaTerminalReplay CompressedArgument in
/-- On the registered raw level-six route, replay the physical range proof and both batching
challenges from the ring-switch exit. The supplied relation and opening scalars, cubic output
evaluator and terminal grinding context remain hypotheses of the handoff. -/
theorem kind15_terminal_physical_range (row : ℕ × ℕ) (sw : AkitaTerminalWitness.Checkpoint)
    (relation opening : E) (expected : RangeOutput → List E → E → Option E) (invalid : Bool)
    (plan : List Run) (offset budget : ℕ) (r : Response) :
    AkitaTerminalPhysicalRange.verify row sw relation opening expected invalid plan offset budget = some r ↔
      ∃ out c, AkitaTerminalPhysicalRange.read row sw = some out ∧
        AkitaTerminalHandoff.read out.batch.state out.batch.remaining (out.claim relation opening) = some c ∧
        expected out c.point c.witness = some c.outputClaim ∧
        AkitaTerminalReplay.verify (AkitaTerminalHandoff.entry row sw c invalid) plan offset budget = some r :=
  AkitaTerminalPhysicalRange.verify_iff ..

open AkitaTerminalRawRelation CompressedArgument Compression.Lib in
/-- Two different tuples of commitment coefficients, opening coefficients and trace target, fixed
before independent uniform alpha and tau1 draws, have
the same combined relation and trace-opening claim with probability at most 67/q². -/
theorem kind15_terminal_raw_prefix_loss (p q : AkitaTerminalRawRelation.Prefix) (ne : p ≠ q) :
    density (univ.filter fun pair : E × (Fin 4 → E) =>
      p.relation pair.1 (List.ofFn pair.2) + p.openingClaim (List.ofFn pair.2) =
      q.relation pair.1 (List.ofFn pair.2) + q.openingClaim (List.ofFn pair.2)) ≤
      67 / (Params.v1Modulus : ℝ)^2 :=
  AkitaTerminalRawRelation.uniform_loss p q ne

open AkitaTerminalRawRelation AkitaTerminalCheck AkitaTerminalReplay CompressedArgument in
/-- On the path without intervening inherited setup draws, use the level-five commitment
and supplied cubic result to derive the level-six relation and trace-opening scalars before
terminal verification. The level-six expected-output evaluator and grinding context are supplied. -/
theorem kind15_terminal_raw_handoff (row : ℕ × ℕ) (signed : AkitaRecursiveFold.Checkpoint)
    (previous : AkitaStageTwoReplay.Checkpoint) (expected : AkitaTerminalPhysicalRange.RangeOutput → List E → E → Option E)
    (invalid : Bool) (plan : List Run) (offset budget : ℕ) (result : Response)
    (accepted : AkitaTerminalRawRelation.verify row signed previous expected invalid plan offset budget = some result) :
    ∃ prior p r sw, AkitaRecursiveSwitch.readAt row 5 signed = some ⟨priorShape,prior⟩ ∧
      AkitaTerminalRawRelation.prepare prior.payload.1 previous.point previous.witness previous.state previous.remaining = some p ∧
      AkitaRecursiveFold.readAt row 6 p.cursor p.remaining = some r ∧
      AkitaRecursiveSwitch.readAt row 6 r = some ⟨AkitaTerminalWitness.lastSwitch,sw⟩ ∧
      AkitaTerminalPhysicalRange.verify row sw (p.fields.relation sw.alpha sw.tau1.point)
        (p.fields.openingClaim sw.tau1.point) expected invalid plan offset budget = some result :=
  AkitaTerminalRawRelation.verified row signed previous expected invalid plan offset budget result accepted

/-- On the raw level-six route, derive the digit, trace and physical terms from the replay.
The caller supplies the preceding checkpoints, reduced matrix evaluation including setup, and grinding context. -/
theorem kind15_terminal_cubic_output (row : ℕ × ℕ) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (matrix : AkitaTerminalCubicOutput.MatrixWeight) (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ)
    (r : AkitaTerminalCheck.Response) (accepted : AkitaTerminalCubicOutput.verify row signed previous matrix invalid plan offset budget = some r) :
    ∃ prior p s sw range c weight,
      AkitaRecursiveSwitch.readAt row 5 signed = some ⟨AkitaTerminalRawRelation.priorShape,prior⟩ ∧
      AkitaTerminalRawRelation.prepare prior.payload.1 previous.point previous.witness previous.state previous.remaining = some p ∧
      AkitaRecursiveFold.readAt row 6 p.cursor p.remaining = some s ∧
      AkitaRecursiveSwitch.readAt row 6 s = some ⟨AkitaTerminalWitness.lastSwitch,sw⟩ ∧
      AkitaTerminalPhysicalRange.read row sw = some range ∧
      AkitaTerminalHandoff.read range.batch.state range.batch.remaining
        (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c ∧
      matrix (AkitaTerminalCubicOutput.matrixContext p s sw) c.point = some weight ∧ c.outputClaim = AkitaTerminalCubicOutput.output p sw range c.point c.witness weight ∧
      AkitaTerminalReplay.verify (AkitaTerminalHandoff.entry row sw c invalid) plan offset budget = some r :=
  AkitaTerminalCubicOutput.checked row signed previous matrix invalid plan offset budget r accepted

end ProtogaLattice.Claims.Deployed
