import ProtogaLattice.Proofs.Compression.Akita.Fresh.Coverage
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Nonce.Pair
import ProtogaLattice.Implementation.Compression.Akita.Root.Key30Instances
import ProtogaLattice.Proofs.Compression.Transfer.SeededCheckpoint
import ProtogaLattice.Proofs.Compression.Akita.Registered.Join
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Certificates.Validation
import ProtogaLattice.Proofs.Compression.Akita.Range.Completeness
import ProtogaLattice.Proofs.Compression.Akita.Extension.Discovery
import ProtogaLattice.Proofs.Compression.Akita.Openings.FileNorm
import ProtogaLattice.Implementation.Compression.Akita.Transcript.GrindingSchedule

/-! # Raw terminal cubic guarantees for the deployed kind-15 verifier -/

namespace ProtogaLattice.Claims.TerminalCubic

open ProtogaLattice.Exec.IVC.Lane
attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

/-- Given the level-five checkpoints and grinding context, the raw terminal cubic uses the fixed
setup pages for its reduced matrix evaluation and derives the remaining terms from the proof. -/
theorem fixed_matrix (row : ℕ × ℕ) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ)
    (r : AkitaTerminalCheck.Response) (accepted : AkitaTerminalCubicOutput.verify row signed previous (AkitaTerminalRawMatrix.fixed budget) invalid plan offset budget = some r) :
    ∃ prior p s sw range c weight A,
      AkitaRecursiveSwitch.readAt row 5 signed = some ⟨AkitaTerminalRawRelation.priorShape,prior⟩ ∧
      AkitaTerminalRawRelation.prepare prior.payload.1 previous.point previous.witness previous.state previous.remaining = some p ∧
      AkitaRecursiveFold.readAt row 6 p.cursor p.remaining = some s ∧
      AkitaRecursiveSwitch.readAt row 6 s = some ⟨AkitaTerminalWitness.lastSwitch,sw⟩ ∧
      AkitaTerminalPhysicalRange.read row sw = some range ∧
      AkitaTerminalHandoff.read range.batch.state range.batch.remaining
        (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c ∧
      AkitaTerminalCheck.loadMatrix budget = some A ∧
      AkitaTerminalRawMatrix.evaluate A (AkitaTerminalCubicOutput.matrixContext p s sw) c.point = some weight ∧ c.outputClaim = AkitaTerminalCubicOutput.output p sw range c.point c.witness weight ∧
      AkitaTerminalReplay.verify (AkitaTerminalHandoff.entry row sw c invalid) plan offset budget = some r :=
  AkitaTerminalRawMatrix.checked row signed previous invalid plan offset budget r accepted

open AkitaFifthCubic AkitaTerminalRawRelation in
/-- Given fourth-level checkpoints, replay and validate the fifth cubic before using its
point, witness and remaining bytes for the fixed-matrix terminal check. -/
theorem fifth_fold (row : Nat × Nat) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (result : AkitaTerminalCheck.Response)
    (accepted : AkitaFifthCubic.verify row signed previous invalid plan offset budget = some result) :
    ∃ cm p s sw range c A, commitment row signed = some cm ∧
      prepareAt 17 cm previous.point previous.witness previous.state previous.remaining = some p ∧
      AkitaRecursiveFold.readAt row 5 p.cursor p.remaining = some s ∧ switched row s = some sw ∧
      rangeAt row sw = some range ∧ AkitaTerminalHandoff.read range.batch.state range.batch.remaining
        (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c ∧
      AkitaTerminalCheck.loadMatrixPages 8 budget = some A ∧ validate A p s sw range c = true ∧
      AkitaTerminalCubicOutput.verify row s c (AkitaTerminalRawMatrix.fixed budget) invalid plan offset budget = some result :=
  AkitaFifthCubic.checked row signed previous invalid plan offset budget result accepted

open AkitaMiddleCubic CompressedArgument Compression CompressedVerifiedFile Exec Exec.Circuit in
/-- For registered rows (26,27) and (27,28), the Lean checker derives every recursive
checkpoint through terminal verification from the same file.
The caller supplies the fixed setup, statement, transcript key and terminal grinding context. -/
theorem middle_fold_file {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4) (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      CompressedTranscript.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st))) (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (bs : Bytes) (f : CompressedVerifiedFile.File st)
    (accepted : CompressedVerifiedFile.checked st h8 seed B spans S four span key (AkitaMiddleCubic.verify invalid plan offset budget) bs = some f) :
    ∃ signed sw r d matrix out result,
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough f.row sw = some (r,d) ∧ AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      AkitaRecursiveSecondCubic.FileReplay (afterSecond invalid plan offset budget) (fun _ _ _ => false)
        key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed sw r d matrix out ∧
      terminal f.row sw out.2.1 invalid plan offset budget = some result ∧
      (f.row = (26,27) ∨ f.row = (27,28)) ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) :=
  AkitaMiddleCubic.file st h8 seed B spans S four span key invalid plan offset budget bs f accepted

open AkitaV29MiddleCubic CompressedArgument Compression CompressedVerifiedFile Exec Exec.Circuit in
/-- For registered rows (28,29) and (29,29), the Lean checker derives every recursive
checkpoint through terminal verification from the same file.
The caller supplies the fixed setup, statement, transcript key and terminal grinding context. -/
theorem v29_fold_file {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4) (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      CompressedTranscript.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st))) (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (bs : Bytes) (f : CompressedVerifiedFile.File st)
    (accepted : CompressedVerifiedFile.checked st h8 seed B spans S four span key (AkitaV29MiddleCubic.verify invalid plan offset budget) bs = some f) :
    ∃ signed sw r d matrix out result,
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough f.row sw = some (r,d) ∧ AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      AkitaRecursiveSecondCubic.FileReplay (afterSecond invalid plan offset budget) (fun _ _ _ => false)
        key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed sw r d matrix out ∧
      terminal f.row sw out.2.1 invalid plan offset budget = some result ∧
      (f.row = (28,29) ∨ f.row = (29,29)) ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) :=
  AkitaV29MiddleCubic.file st h8 seed B spans S four span key invalid plan offset budget bs f accepted

open AkitaRegisteredCubic CompressedArgument Compression CompressedVerifiedFile Exec Exec.Circuit in
/-- For each of the six registered key30 schedules, the Lean checker derives every recursive
checkpoint through terminal verification from the same file.
The caller supplies the fixed setup, statement, transcript key and terminal grinding context. -/
theorem registered_fold_file {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4) (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      CompressedTranscript.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st))) (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (bs : Bytes) (f : CompressedVerifiedFile.File st)
    (accepted : CompressedVerifiedFile.checked st h8 seed B spans S four span key (AkitaRegisteredCubic.verify invalid plan offset budget) bs = some f) :
    ∃ signed sw r d matrix out result,
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough f.row sw = some (r,d) ∧ AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      AkitaRecursiveSecondCubic.FileReplay (afterSecond invalid plan offset budget) (fun key => afterSecond invalid plan offset budget key (30,30))
        key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed sw r d matrix out ∧
      terminal f.row sw out.2.1 invalid plan offset budget = some result ∧
      f.row ∈ CompressedSchedule.rows ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) :=
  AkitaRegisteredCubic.file st h8 seed B spans S four span key invalid plan offset budget bs f accepted

open AkitaGrindingSchedule in
/-- A complete grinding-operation trace accepted for a registered row has exactly the
ordered requests of the reconstructed plan whose digest matches the root descriptor. -/
theorem grinding_trace (row : Nat × Nat) (events : List Request) (accepted : checkTrace row events = true) :
    ∃ digests runs, AkitaRootDescriptor.catalog.lookup row = some digests ∧ build row = some runs ∧
      AkitaCommitmentDigest.sha3_256 (bytes runs) = (ProtogaLattice.Exec.wordBytes 32 digests.grindingPlan.toNat).reverse ∧
      events = runs.flatMap Run.requests :=
  checked_trace row events accepted

open AkitaGrindingSchedule AkitaRecursiveFold in
/-- At registered recursive levels 1–7, a successful signed fold parses canonical nonces and
meets the grinding difficulty computed from the decoded group sizes and challenge shell. -/
theorem signed_fold_work (row : Nat × Nat) (i : Nat) (start : AkitaOrdinaryChild.Cursor)
    (raw : CompressedArgument.Bytes) (out : Checkpoint) (accepted : readAt row (i+1) start raw = some out) :
    ∃ bits, foldPrice (out.draws.map Drawn.group) = some bits ∧
      AkitaRingSwitch.workPasses bits (afterWork start out.responseNonce out.workNonce) = true ∧
      raw = AkitaFoldResponseNonce.leb 3 out.responseNonce.val ++ (AkitaFoldResponseNonce.leb 3 out.workNonce ++ out.remaining) :=
  checked_fold_work row i start raw out accepted

open AkitaPhysicalNorm AkitaTerminalPhysicalRange CompressedArgument ProtogaLattice.Exec in
/-- For a registered direct physical profile, balanced digit roots at every coordinate and a
field sum of squares bound to the reported bytes give an integer squared norm within the accepted cap. -/
theorem physical_integer_norm (row : Nat × Nat) (level : Nat) (s : Shape)
    (profile : registered row level = some s) (leaf : Leaf) (quartets cap : Nat) (out : DirectRange)
    (accepted : readDirectRange quartets leaf cap = some out) (x : Fin s.count → Fin s.digits → E)
    (valid : ∀ i j, roots (s.basis/2) (x i j) = 0)
    (boundToReport : (wordValue (leaf.remaining.take 16) : E) = s.fieldNorm x) :
    ∃ z : Fin s.count → Fin s.digits → Int,
      (∀ i j, -((s.basis/2 : Nat) : Int) ≤ z i j ∧ z i j < (s.basis/2 : Nat) ∧ x i j = (z i j : E)) ∧
      s.squaredNorm z = wordValue (leaf.remaining.take 16) ∧ s.squaredNorm z ≤ cap :=
  accepted_integer_norm row level s profile leaf quartets cap out accepted x valid boundToReport

open AkitaPhysicalNorm AkitaPhysicalSumcheck AkitaTerminalPhysicalRange CompressedArgument
  ProtogaLattice.Exec ProtogaLattice.Compression.Game in
/-- For fixed tables with pointwise balanced digits, the report is the bounded integer norm or
the fused game accepts with probability at most (1 + 5n)/q². The game samples fresh uniform
challenges and checks openings of both the image and the zero-padded physical response. -/
theorem physical_norm_loss (row : Nat × Nat) (level : Nat) (shape : Shape)
    (profile : registered row level = some shape) (leaf : Leaf) (quartets cap : Nat) (out : DirectRange)
    (accepted : readDirectRange quartets leaf cap = some out)
    (digits : Fin shape.count → Fin shape.digits → E) (rangeValid : ∀ i j, roots (shape.basis/2) (digits i j) = 0)
    (image : Nat → E) (fits : shape.count ≤ 2^leaf.point.length) (strategy : Strategy Bool) :
    let reported := wordValue (leaf.remaining.take 16)
    let t := Tables.mk image (paddedResponse shape digits)
    (∃ z : Fin shape.count → Fin shape.digits → Int,
      (∀ i j, -((shape.basis/2 : Nat) : Int) ≤ z i j ∧ z i j < (shape.basis/2 : Nat) ∧ digits i j = (z i j : E)) ∧
      shape.squaredNorm z = reported ∧ shape.squaredNorm z ≤ cap) ∨
    prob strategy (game t leaf quartets (reported : E)) (· = true) ≤
      (1 + 5 * (leaf.point.length : ℝ)) / (Params.v1Modulus : ℝ)^2 :=
  integer_or_loss row level shape profile leaf quartets cap out accepted digits rangeValid image fits strategy

open AkitaPhysicalSumcheck AkitaTerminalPhysicalRange CompressedArgument ProtogaLattice.Exec
  ProtogaLattice.Compression.Lib in
/-- If both returned evaluations are bound to their tables, a report unequal to the table’s field norm requires
the parsed merge challenge to hit a linear root or a parsed fused round to hit a root of
the degree-five difference at its actual prefix. -/
theorem physical_norm_restoration (t : Tables) (leaf : Leaf) (quartets cap : Nat) (out : DirectRange)
    (accepted : readDirectRange quartets leaf cap = some out)
    (wrong : (wordValue (leaf.remaining.take 16) : E) ≠ t.norm leaf.point.length)
    (imageBound : out.image = mle out.point t.image)
    (responseBound : out.virtual = mle out.point t.response) :
    ∃ (bytes : List.Vector UInt8 16) (raw : Bytes) (merge : Draw) (trace : AkitaSumcheckWire.Trace fused),
      let reported := wordValue bytes.val
      let start := ((AkitaOrdinaryChild.Cursor.mk leaf.state 0).word reported.toUInt64).word 0
      let claim := leaf.input + merge.challenge * (reported : E)
      leaf.remaining = bytes.val ++ raw ∧ draw 1 start raw = some merge ∧
      AkitaSumcheckWire.readRounds fused leaf.point.length true
        (AkitaSumcheckWire.absorbElement merge.state 0 claim) merge.remaining = some trace ∧
      (merge.challenge ∈ batchRoots t leaf.point quartets leaf.gamma leaf.input (reported : E) ∨
        ∃ pre r post, trace.rounds = pre ++ r :: post ∧ r.challenge ∈ roundRoots t leaf quartets merge.challenge
          (pre.map (·.challenge)) (pre.foldl advance claim) r.body) :=
  checked_restoration t leaf quartets cap out accepted wrong imageBound responseBound

open AkitaPhysicalStageTwo AkitaPhysicalNorm AkitaTerminalPhysicalRange CompressedArgument
  ProtogaLattice.Exec ProtogaLattice.Compression.Game in
/-- An accepted physical report with balanced witness digits equals a bounded integer norm, or
the combined uniform fused and cubic game accepts with probability at most (2 + 8n)/q².
The prover supplies both opening values after the fused rounds. The cubic endpoint checks
the witness and weight evaluations against fixed tables. -/
theorem physical_two_stage_loss (row : Nat × Nat) (level : Nat) (shape : Shape) (g : AkitaRecursiveSwitch.Shape)
    (profile : registered row level = some shape) (switch : AkitaRecursiveSwitch.Shape.forLevel row level = some g)
    (leaf : Leaf) (arity : leaf.point.length = g.tau0Vars) (quartets cap : Nat) (out : DirectRange)
    (accepted : readDirectRange quartets leaf cap = some out)
    (t : AkitaStageTwoRelation.Tables E)
    (rangeValid : ∀ i d, roots (shape.basis/2) (digitsAt shape (registeredStride level) t.witness i d) = 0)
    (other : List E → E → E → E × E) (strategy : Strategy Bool) :
    let reported := wordValue (leaf.remaining.take 16)
    let stride := registeredStride level
    (∃ z : Fin shape.count → Fin shape.digits → Int,
      (∀ i d, -((shape.basis/2 : Nat) : Int) ≤ z i d ∧ z i d < (shape.basis/2 : Nat) ∧
        digitsAt shape stride t.witness i d = (z i d : E)) ∧ shape.squaredNorm z = reported ∧ shape.squaredNorm z ≤ cap) ∨
    prob strategy (twoStage t shape stride leaf quartets reported other) (· = true) ≤
      (2 + 8*(leaf.point.length : ℝ)) / (Params.v1Modulus : ℝ)^2 :=
  registered_integer_or_loss row level shape g profile switch leaf arity quartets cap out accepted t rangeValid other strategy

open AkitaPhysicalTerminal AkitaPhysicalStageTwo AkitaTerminalCubicOutput AkitaRecursiveStageOne
  AkitaTerminalPhysicalRange CompressedArgument ProtogaLattice.Exec ProtogaLattice.Compression.Lib in
/-- Starting at the level-five checkpoints, the fixed-matrix verifier selects the reported bytes
and replays both sumchecks. For witness and base-weight tables matching the computed evaluations
at the replayed cubic point, a false field norm forces a root hit in the parsed challenges. -/
theorem terminal_norm_restoration (row : Nat × Nat) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (result : AkitaTerminalCheck.Response)
    (accepted : verify row signed previous (AkitaTerminalRawMatrix.fixed budget) invalid plan offset budget = some result) :
    ∃ prior p s sw range c weight matrix product leaf cap,
      AkitaRecursiveSwitch.readAt row 5 signed = some ⟨AkitaTerminalRawRelation.priorShape,prior⟩ ∧
      AkitaTerminalRawRelation.prepare prior.payload.1 previous.point previous.witness previous.state previous.remaining = some p ∧
      AkitaRecursiveFold.readAt row 6 p.cursor p.remaining = some s ∧
      AkitaRecursiveSwitch.readAt row 6 s = some ⟨AkitaTerminalWitness.lastSwitch,sw⟩ ∧
      normCap row = some cap ∧ readProduct (equality sw.tau0.point) sw.tau1.continuation.state sw.tau1.remaining = some product ∧
      readQuartic product = some leaf ∧ readDirect leaf cap = some range ∧ leaf.point.length = 17 ∧
      AkitaTerminalHandoff.read range.batch.state range.batch.remaining
        (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c ∧
      AkitaTerminalCheck.loadMatrix budget = some matrix ∧
      AkitaTerminalRawMatrix.evaluate matrix (matrixContext p s sw) c.point = some weight ∧
      AkitaTerminalReplay.verify (AkitaTerminalHandoff.entry row sw c invalid) plan offset budget = some result ∧
      ∀ witness baseWeight : Nat → E,
        weight + traceWeight p sw c.point = mle c.point baseWeight →
        c.witness = mle c.point witness →
        (wordValue (leaf.remaining.take 16) : E) ≠ (physicalTables (rawTables witness baseWeight) terminalShape 64).norm 17 →
        Restored (rawTables witness baseWeight) leaf cap range c (p.fields.relation sw.alpha sw.tau1.point)
          (p.fields.openingClaim sw.tau1.point) :=
  fixed_report row signed previous invalid plan offset budget result accepted

open AkitaExtensionSampler ProtogaLattice.RoK ProtogaLattice.RoK.PermQuery Finset CompressedArgument in
/-- On an ideal permutation of 25-word states, bound hits at fresh forward queries over the
remaining completions of the recorded history. Target sets depend on the prior history and
the query input. Inverse and repeated queries still consume budget. -/
theorem extension_fresh_queries (bits targetCount : Nat) (fits : bits ≤ 64) {α : Type}
    (predict : List (State × State) → State → Finset E) (limit : ∀ h x, (predict h x).card ≤ targetCount)
    (a : OracleComp (PermQuery State) State α) (h : List (State × State)) (Q : Nat) (budget : a.QueryBound Q)
    (room : (dom h).card + Q ≤ 2^1600) :
    (#{σ : Equiv.Perm State | Agrees σ h ∧ PermEscapes (escape bits predict) a h σ} : ℚ) ≤
      ((Q : ℚ) * hitCount bits targetCount / ((2^1600-(dom h).card-Q+1 : Nat) : ℚ)) *
        #{σ : Equiv.Perm State | Agrees σ h} :=
  adaptive bits targetCount fits predict limit a h Q budget room

open AkitaExtensionSampler CompressedArgument in
/-- The low work bits and first two canonical limbs among lanes 1–4 select exactly the
counted states. Every challenge has the same number of four-word preimages. -/
theorem extension_output_count (s : Array UInt64) (bits : Nat) (fits : bits ≤ 64) (targets : Finset E) :
    (observe s ∈ outputs bits targets ↔ AkitaRingSwitch.workPasses bits s = true ∧
      ∃ x ∈ targets, AkitaSuccessor.alphaAt s = some x) ∧
    (outputs bits targets).card = hitCount bits targets.card :=
  output_count s bits fits targets

open AkitaExtensionPermutation AkitaTerminalPoolOrbit RoK RoK.PermQuery Finset in
/-- Among ideal permutations consistent with the supplied rate and capacity byte history, count
fresh forward hits. The caller predicts the work class (one-bit batching, fused or cubic) and
its roots before each reply. Repeated and inverse queries consume budget. -/
theorem terminal_fresh_queries {α : Type} (predict : History → State → Option Pick)
    (a : OracleComp (PermQuery State) State α) (h : History) (Q : Nat) (budget : a.QueryBound Q)
    (room : (dom h).card + Q ≤ 2^1600) :
    (#{σ : Equiv.Perm State | Agrees σ h ∧ PermEscapes (AkitaExtensionPermutation.escape predict) a h σ} : ℚ) ≤
      ((Q : ℚ) * AkitaExtensionSampler.hitCount 2 3 / ((2^1600-(dom h).card-Q+1 : Nat) : ℚ)) *
      #{σ : Equiv.Perm State | Agrees σ h} :=
  AkitaExtensionPermutation.adaptive predict a h Q budget room

open AkitaPhysicalRoundRoots AkitaPhysicalStageTwo AkitaTerminalCubicOutput AkitaPhysicalTerminal
  AkitaTerminalPhysicalRange CompressedArgument ProtogaLattice.Exec ProtogaLattice.Compression.Lib in
/-- Parsing the supplied leaf suffix and checking the cubic output links a false field norm to a
parsed permutation output in a target set of size at most one, five or three challenges. The caller’s
witness table must match the opened witness, and its base-weight table must match matrix plus trace
at the returned point. No distribution on the verifier draws is assumed. -/
theorem false_norm_targets (witness baseWeight : Nat → E) (p : AkitaTerminalRawRelation.Prepared)
    (sw : AkitaTerminalWitness.Checkpoint) (leaf : Leaf) (cap : Nat) (range : RangeOutput) (c : AkitaStageTwoReplay.Checkpoint)
    (accepted : readDirect leaf cap = some range) (arity : range.point.length = 17)
    (parsed : AkitaTerminalHandoff.read range.batch.state range.batch.remaining
      (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c)
    (wrong : (wordValue (leaf.remaining.take 16) : E) ≠
      (physicalTables (rawTables witness baseWeight) terminalShape 64).norm leaf.point.length)
    (matrix : E) (weightBound : matrix + traceWeight p sw c.point = mle c.point baseWeight)
    (witnessBound : c.witness = mle c.point witness) (checked : c.outputClaim = output p sw range c.point c.witness matrix) :
    NativeTargets (rawTables witness baseWeight) leaf cap range c (p.fields.relation sw.alpha sw.tau1.point)
      (p.fields.openingClaim sw.tau1.point) :=
  AkitaPhysicalRoundRoots.false_norm_targets witness baseWeight p sw leaf cap range c accepted arity parsed wrong matrix weightBound witnessBound checked

open AkitaExtensionDiscovery AkitaExtensionPermutation AkitaTerminalPoolOrbit RoK Finset in
/-- For a target assigned to each input before the run, count ideal-permutation completions
where a previously unknown pair is visited in either direction and its input has a ten-bit
nonce in some rate lane. Only the first visit discovers the pair. Repeated visits count toward Q. -/
theorem terminal_pair_discovery {α : Type} (predict : State → Option Pick) (a : OracleComp (PermQuery State) State α)
    (h : History) (Q : Nat) (budget : a.QueryBound Q) (room : (dom h).card + Q ≤ 2^1600) :
    (revealedCount predict a h : ℚ) ≤
      ((Q : ℚ) * AkitaExtensionDiscovery.count / ((2^1600-(dom h).card-Q+1 : Nat) : ℚ)) * #{p : Equiv.Perm State | Agrees p h} :=
  discovery_bound predict a h Q budget room

open AkitaFileNorm AkitaRegisteredCubic CompressedArgument ProtogaLattice.Exec.Circuit ProtogaLattice.Exec
  ProtogaLattice.Compression in
/-- From acceptance of a complete modeled file, follow the registered fold path to the terminal
16-byte report. With the witness bound at the cubic endpoint, the report is a bounded integer norm
or the actual range or norm transcript contains one of the specified failures. Each digit used in
the reconstructed integer norm lies in the balanced range. A checked opening forest with the same opening and carried commitment as the parsed entry either supplies that witness
evaluation or yields a tagged collision or short kernel vector. A reference forest with the same
carried prefix and digest fixes one five-block table across the matching openings. -/
theorem registered_file_norm {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4) (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      CompressedTranscript.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st))) (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (bs : Bytes) (f : CompressedVerifiedFile.File st)
    (accepted : CompressedVerifiedFile.checked st h8 seed B spans S four span key (AkitaRegisteredCubic.verify invalid plan offset budget) bs = some f) :
    ∃ signed sw r d matrix out result s4 c4 s5 c5,
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough f.row sw = some (r,d) ∧ AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      AkitaRecursiveSecondCubic.FileReplay (afterSecond invalid plan offset budget) (fun key => afterSecond invalid plan offset budget key (30,30))
        key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed sw r d matrix out ∧
      terminal f.row sw out.2.1 invalid plan offset budget = some result ∧
      Middle f.row sw out.2.1 budget s4 c4 ∧ AkitaFifthCubic.read f.row s4 c4 budget = some (s5,c5) ∧
      CheckedNorm f.row s5 c5 invalid plan offset budget result ∧
      f.row ∈ CompressedSchedule.rows ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) :=
  norm_file st h8 seed B spans S four span key invalid plan offset budget bs f accepted

open AkitaTerminalCubicOutput AkitaTerminalWeightTable CompressedArgument ProtogaLattice.Compression.Lib in
/-- The matrix and trace contribution at every point where matrix evaluation succeeds is the multilinear
evaluation of a single Boolean table fixed by the setup and the preceding checkpoints. -/
theorem terminal_weight_table (A : AkitaTerminalCheck.Matrix) (ctx : MatrixContext)
    (p : AkitaTerminalRawRelation.Prepared) (tau point : List E) (value : E)
    (accepted : AkitaTerminalRawMatrix.evaluate A ctx point = some value) :
    mle point (baseTable A ctx p tau) = value + traceWeightAt 8 p tau point :=
  endpoint A ctx p tau point value accepted

open AkitaTerminalSourceTable AkitaTerminalReplay AkitaTerminalCheck ProtogaLattice.Compression.Lib in
/-- For two checked opening trees matching the opening and carried commitment of this entry,
the five extracted source blocks determine the incoming witness evaluation, unless their
descendants exhibit a tagged digest collision or a short kernel vector for the loaded matrix. -/
theorem terminal_forest_witness {entry : Entrance} {budget : Nat} (forest : OpeningForest entry budget)
    (A : Matrix) (loaded : loadMatrix budget = some A) :
    forest.BindingFailure A ∨ entry.opening = mle entry.predecessor.openingPoint (witnessTable forest.source) :=
  forest.bound A loaded

open AkitaTerminalSourceTable AkitaTerminalDensity AkitaTerminalGroupDensity AkitaTerminalCheck
  AkitaTerminalReplay CompressedArgument Finset in
/-- Count distinct tuples of 17 scalar and five ring challenges admitting a checked reply for the
supplied scalar strategy and prefix function. A share above 33/|S| + 1/|C| of the uniform grid
supplies two opening trees for the matching entry. -/
theorem terminal_forest_coverage (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : Nat)
    (g : ScalarPath → GroupPrefix) (fits : 3 ≤ S.card) (live : C.Nonempty)
    (entry : Entrance) (same : Matches f entry)
    (mass : 33/(S.card : ℚ) + 1/(C.card : ℚ) <
      (acceptedCount S C f budget g : ℚ) / ((S.card : ℚ)^17 * (C.card : ℚ)^5)) :
    Nonempty (OpeningForest entry budget) :=
  forest_of_mass S C f budget g fits live entry same mass

open AkitaTerminalSourceTable AkitaTerminalColumns AkitaTerminalCheck in
/-- Direct addressing into the five extracted blocks returns the same packed extension-field
value as evaluating their terminal tensor at a Boolean address. The last three of eight
block indices contribute zero padding. -/
theorem terminal_packed_address (source : Fin 5 → Z) (i : Nat) :
    packedValue source (bits 16 i) = packedAt source i :=
  packed_at source i

open AkitaTerminalSourceTable AkitaTerminalCertificates AkitaTerminalReplay AkitaTerminalCheck
  AkitaTerminalSources ProtogaLattice.Compression.Lib in
/-- On the two supplied ternary opening trees of depth 16, a covering list of leaf families
admits a scan using at most 2,582,803,260 evidence predicates. It returns a verifiable
digest collision or short matrix kernel, or its empty result proves the opening equality.
This counts validity calls. Obtaining and listing the leaves, constructing candidates, and
evaluating each predicate have separate costs. -/
theorem terminal_forest_scan {entry : Entrance} {budget : Nat} (f : OpeningForest entry budget) (A : Matrix)
    (loaded : loadMatrix budget = some A) (regular : ∀ b i pre, (f.tree b i pre).card = 3) :
    ∃ leaves : List Family, (∀ l, f.leaves l ∈ leaves) ∧
      (search A (f.leaves f.base) leaves).QueryBound 2582803260 ∧
      ScanResult f A leaves :=
  regular_scan f A loaded regular

open AkitaTerminalGroupDensity AkitaTerminalDensity AkitaTerminalUniform AkitaTerminalCheck CompressedArgument in
/-- In a pool of checked replies at one scalar path and common prefix, compare the number of
distinct challenge tuples before and after dropping each group coordinate. A strict decrease
in all five counts supplies a checked sibling family. -/
theorem terminal_sparse_pool (C : Finset Ring) (f : Fixed) (budget : Nat) (g : ScalarPath → GroupPrefix)
    (p : ScalarPath) (B : Finset GroupPath) (checked : B ⊆ accepted C f budget g p)
    (pairs : ∀ k, (B.image (projectAway k)).card < B.card) :
    Eligible f budget C p.1 p.2 :=
  eligible_of_sparse_pool C f budget g p B checked pairs

open AkitaTerminalGroupDensity AkitaTerminalDensity AkitaTerminalUniform AkitaTerminalCheck CompressedArgument in
/-- A checked center and five checked single-coordinate replacements at the same scalar path
and common prefix suffice to build the terminal sibling family. -/
theorem terminal_six_replies (C : Finset Ring) (f : Fixed) (budget : Nat) (g : ScalarPath → GroupPrefix)
    (p : ScalarPath) (center : GroupPath) (next : Fin 5 → Ring) (fresh : ∀ k, center k ≠ next k)
    (base : center ∈ accepted C f budget g p)
    (neighbors : ∀ k, Function.update center k (next k) ∈ accepted C f budget g p) :
    Eligible f budget C p.1 p.2 :=
  eligible_of_neighbors C f budget g p center next fresh base neighbors

open AkitaTerminalReference AkitaTerminalSourceTable AkitaTerminalGroupDensity AkitaTerminalDensity
  AkitaTerminalUniform AkitaTerminalCheck CompressedArgument ProtogaLattice.Compression.Lib Finset in
/-- Fix five checked reference pairs. For an incorrect opening against their witness, the share of
uniform grid tuples with checked replies is bounded by the share of scalar paths on which every
eligible family supplies certificate evidence, plus 33/|S| + 1/|C|. Such paths have at least one
eligible family. Comparing one family with the reference takes at most 60 validity calls. -/
theorem terminal_reference_loss (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : Nat) (ref : Reference f budget)
    (A : Matrix) (loaded : loadMatrix budget = some A) (g : ScalarPath → GroupPrefix)
    (scalars : S.Nonempty) (rings : C.Nonempty)
    (wrong : f.value ≠ mle (f.head :: List.ofFn f.tail) (witnessTable ref.source)) :
    letI := Classical.decPred (Hit C ref A)
    (acceptedCount S C f budget g : ℚ) / ((S.card : ℚ)^17*(C.card : ℚ)^5) ≤
      (((S ×ˢ paths S).filter (Hit C ref A)).card : ℚ)/(S.card : ℚ)^17 + 33/S.card + 1/C.card :=
  excess S C f budget ref A loaded g scalars rings wrong

open AkitaTerminalInteger CompressedArgument Finset ProtogaLattice.Compression.Lib Classical in
/-- For a fixed witness, the probability that the range polynomial vanishes at a uniform
equality point despite an invalid table entry is at most n/q². The final check has 17 coordinates. -/
theorem missed_digit_density (witness : Nat → E) (n : Nat) :
    density (univ.filter fun tau : Fin n → E => InitialMiss witness (List.ofFn tau)) ≤
      n / (Params.v1Modulus : ℝ)^2 :=
  initial_miss_loss witness n

open ProtogaLattice.Compression.Game AkitaIntegerGame CompressedArgument in
/-- In the ideal game with fixed tables and fresh uniform challenges, the prover chooses the norm
after the product and quartic checks. The probability of accepting an incorrect canonical report
within the cap is at most 265/q² for the terminal 17-coordinate radix-64 path. -/
theorem terminal_integer_loss (t : AkitaStageTwoRelation.Tables E) (cap : Nat) (strategy : Strategy (Option Nat)) :
    prob strategy (AkitaIntegerGame.game t cap) (fun out => ¬ Good t.witness out) ≤ 265 / (Params.v1Modulus : ℝ)^2 :=
  uniform_loss t cap strategy

open AkitaPhysicalTerminal AkitaPhysicalStageTwo AkitaPhysicalNorm AkitaRangeCompleteness CompressedArgument
  ProtogaLattice.Compression.Game in
/-- For balanced witness entries, the ideal verifier can return the canonical integer report
with probability one when it matches the physical norm and fits the cap. -/
theorem terminal_integer_complete (t : AkitaStageTwoRelation.Tables E) (cap reported : Nat)
    (within : reported ≤ cap) (canonical : reported < Params.v1Modulus)
    (valid : ∀ j < 2^17, roots 32 (t.witness j) = 0)
    (norm : (reported : E) = (physicalTables t terminalShape 64).norm 17) :
    ∃ strategy : Strategy (Option Nat), prob strategy (AkitaIntegerGame.game t cap) (· = some reported) = 1 :=
  perfect t cap reported within canonical valid norm

open AkitaRangeCompleteness CompressedArgument ProtogaLattice.Compression.Game in
/-- With a one in witness slot zero and zero in every other slot, the ideal verifier returns
the nonzero norm one with probability one for an honest strategy at any cap of at least one. -/
theorem terminal_unit_norm (cap : Nat) (admitted : 1 ≤ cap) :
    let t : AkitaStageTwoRelation.Tables E := ⟨fun j => if j = 0 then 1 else 0,fun _ => 0,fun _ => 0⟩
    ∃ strategy : Strategy (Option Nat), prob strategy (AkitaIntegerGame.game t cap) (· = some 1) = 1 :=
  unit_norm cap admitted

open AkitaTerminalFileSearch AkitaTerminalFileFork AkitaTerminalCheckpointSearch AkitaTerminalPoolGrinding
  AkitaTerminalObservedGroup AkitaTerminalPoolOrbit RoK RoK.PermutationVisits in
/-- Both parsed work nonces occupy fixed Keccak lanes at the terminal boundary. This bounds the
inverse-query contribution to the five-coordinate search over an ideal permutation for a supplied entrance. -/
theorem kind15_terminal_nonce_pair_loss (b : Boundary) (a : OracleRun (List UInt8)) (base : Tuple) (n k : ℕ)
    (positive : 0 < k) (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+114 ≤ 2^1088) :
    let calls := Q+38
    mass [] (fun p t => ((submit b a).run (PermQuery.answer p)).isSome = true ∧
      ¬Certified b a p ((extract b a base n t).run (PermQuery.answer p))) ≤
      (permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q + (calls+38)*AkitaTerminalCheckpointCoverage.capLoss (calls+38) +
        (calls+38)*loss n k) * mass (S := State) [] (fun _ (_ : Tape n) => True) :=
  AkitaTerminalNoncePair.search_loss b a base n k positive Q bounded room

open AkitaTerminalCheckpointSearch AkitaTerminalCheckpointCoverage RoK in
/-- Lower bound on the terminal search and recovery coefficient for a prover with query budget Q. -/
theorem kind15_terminal_loss_floor (Q n k : ℕ) (room : Q ≤ 2^1600) :
    let calls := Q+38
    (Q : ℚ) / 2^106 ≤ permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q +
      (calls+38)*capLoss (calls+38) + (calls+38)*loss n k :=
  AkitaTerminalNoncePair.coefficient_floor Q n k room

open AkitaKey30Instances in
/-- The 75 unique Akita commitment-matrix Module-SIS instances across all six registered key30
schedules collapse to 24 pairwise-incomparable Pareto-dominating instances under `Instance.Below`,
including the terminal L2 matrix covering the Lean-proved comparison radius `61,877,599,001,600`. -/
theorem kind15_akita_msis_instances :
    allInstances.length = 75 ∧ paretoInstances.length = 24 ∧ allInstances.Nodup ∧
    (∀ I ∈ paretoInstances, I ∈ allInstances) ∧
    List.Pairwise (fun I J => ¬ I.Below J ∧ ¬ J.Below I) paretoInstances ∧
    Covered paretoInstances allInstances ∧
    (⟨64, 8, 256, true, 61877599001600⟩ : Instance).Below terminalPareto ∧
    terminalPareto ∈ paretoInstances :=
  key30_instances

open SeededCheckpointTransfer in
/-- Every MSIS outcome carries a witness for the fixed terminal matrix. Its parameters
are dominated under `Instance.Below` by one of the 24 measured frontier entries. -/
theorem kind15_akita_break_pareto (b : AkitaKey30Break) (h : b.IsMsis) :
    ∃ w : TerminalMsisWitness, b = .terminalMsis w ∧
      ∃ inst, b.msisInstance = some inst ∧
        ∃ P ∈ AkitaKey30Instances.paretoInstances, inst.Below P :=
  b.pareto_dominated h

open SeededCheckpointTransfer ProtogaLattice.Math ProtogaLattice.Relations
  ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Compression
  ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC in
/-- Discharges `LaneFinal.AkitaKnowledge` from a family of `CheckpointOpening` couplings
into `AkitaKey30Break`, separating accepted misses, Keccak digest collisions, Keccak
capacity collisions, and short nonzero kernel witnesses for the fixed terminal matrix. -/
theorem kind15_akita_knowledge_of_checkpoint
    {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t k : ℕ} [NeZero q] [Fact q.Prime] [Fact (Exec.NonSquare q r)]
    {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    {Real Cert : Type} {winsOf : Real → ℝ}
    (S : CompressSetup X) (event : Option (Option (Outcome X)) → Prop)
    (reject : ¬ event none) (queries : ℕ)
    (εMiss εDigest εCap εMsis : ℝ)
    (couple : Real → CheckpointOpening S.game queries Cert AkitaKey30Break)
    (realLaw : ∀ real, winsOf real =
      @chance _ (couple real).finite (fun ω => event ((couple real).actual ω)))
    (miss : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ εMiss)
    (digest : ∀ real, @chance _ (couple real).finite (DigestBreak (couple real)) ≤ εDigest)
    (cap : ∀ real, @chance _ (couple real).finite (CapacityBreak (couple real)) ≤ εCap)
    (msis : ∀ real, @chance _ (couple real).finite (MsisBreak (couple real)) ≤ εMsis) :
    AkitaKnowledge winsOf S event queries (εMiss + εDigest + εCap + εMsis) :=
  akita_knowledge_of_checkpoint S event reject queries εMiss εDigest εCap εMsis
    couple realLaw miss digest cap msis

open Classical SeededCheckpointTransfer Finset ProtogaLattice.Math ProtogaLattice.Relations
  ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Compression
  ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC in
/-- Compressed knowledge soundness given a checkpoint coupling with the real acceptance law and bounds on its miss, digest, capacity and Module-SIS events. -/
theorem kind15_v1_compressed_knowledge_of_checkpoint
    {ℓz k : ℕ} {h8 : 4 + 4 < 2 ^ ℓz}
    (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
    (spans : Fin k → List Exec.Span) (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (S : CompressSetup (v1Runs h8 seed B spans))
    (prem : S.Premises (1 / 2 ^ 120)) (c : Fin k)
    {Admitted : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types → Prop}
    {StageAdmitted :
      Stage (v1LaneIVC h8 seed (B c) (spans c)).types (Result (v1Runs h8 seed B spans)) → Prop}
    {Efficient : (A : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types) → NifsExtractor A → Prop}
    {ε : ℝ}
    (hA : Assumption1 (v1LaneIVC h8 seed (B c) (spans c)).scheme
      (v1LaneRelations h8 seed (B c) (spans c)) Admitted Efficient ε)
    (hcl : Closed (v1LaneIVC h8 seed (B c) (spans c)).scheme
      (v1LaneRelations h8 seed (B c) (spans c)) Admitted StageAdmitted Efficient)
    {Cert : Type} (Q : ℕ)
    (cp : CheckpointOpening S.game Q Cert AkitaKey30Break)
    (hs : StageAdmitted ((S.adversary cp.strategy Q c).stageSplit
      (v1LaneIVC h8 seed (B c) (spans c)).scheme
      (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)))
    (history εMiss εDigest εCap εMsis : ℝ)
    (realLaw : history = @chance _ cp.finite (fun ω => FalseHistory c (cp.actual ω)))
    (miss : @chance _ cp.finite cp.Miss ≤ εMiss)
    (digest : @chance _ cp.finite (DigestBreak cp) ≤ εDigest)
    (cap : @chance _ cp.finite (CapacityBreak cp) ≤ εCap)
    (msis : @chance _ cp.finite (MsisBreak cp) ≤ εMsis) :
    ∃ ch : Chain (v1LaneIVC h8 seed (B c) (spans c)).scheme
        (v1LaneRelations h8 seed (B c) (spans c))
        ((S.adversary cp.strategy Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
          (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) 63,
      ch.Efficient Efficient ∧
        history ≤ 63 * ε + Q * (1 / 2 ^ 120) + (εMiss + εDigest + εCap + εMsis) +
          ((univ.filter fun d : ch.last.Tape =>
            (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
              ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
            Fintype.card ch.last.Tape :=
  v1_compressed_knowledge_of_checkpoint seed B spans hB S prem c hA hcl Q cp hs
    history εMiss εDigest εCap εMsis realLaw miss digest cap msis

open SeededCheckpointTransfer ProtogaLattice.Protocols.IVC ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC.AdaptiveFoldGame in
/-- Discharges `SeededCompressedOpeningTransfer` across all `2^256` seeds from per-seed
`CheckpointOpening` couplings into `AkitaKey30Break` and non-trivial verifier acceptance. -/
theorem kind15_seeded_transfer_of_checkpoint
    {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : (seed : Fin 32 → UInt8) → CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : (seed : Fin 32 → UInt8) → List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (c : Fin k) (attackCost : MachineProfile) (queries : ℕ)
    {Cert : Type} (εMiss εDigest εCap εMsis : ℝ)
    (nontrivial : ∀ seed, ∃ raw runs, verify seed raw = some runs)
    (couple : ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
      ∃ cp : (seed : Fin 32 → UInt8) → CheckpointOpening (S seed).game queries Cert AkitaKey30Break,
        (∀ seed,
          chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans (verify seed) c
            (A (seedBits (List.ofFn seed)) r)) =
            @chance _ (cp seed).finite (fun ω => FalseHistory c ((cp seed).actual ω))) ∧
        (∑ seed : Fin 32 → UInt8, @chance _ (cp seed).finite (cp seed).Miss) /
            (Fintype.card (Fin 32 → UInt8) : ℝ) ≤ εMiss ∧
        (∑ seed : Fin 32 → UInt8, @chance _ (cp seed).finite (DigestBreak (cp seed))) /
            (Fintype.card (Fin 32 → UInt8) : ℝ) ≤ εDigest ∧
        (∑ seed : Fin 32 → UInt8, @chance _ (cp seed).finite (CapacityBreak (cp seed))) /
            (Fintype.card (Fin 32 → UInt8) : ℝ) ≤ εCap ∧
        (∑ seed : Fin 32 → UInt8, @chance _ (cp seed).finite (MsisBreak (cp seed))) /
            (Fintype.card (Fin 32 → UInt8) : ℝ) ≤ εMsis) :
    SeededCompressedOpeningTransfer h8 B spans S verify c attackCost queries
      (εMiss + εDigest + εCap + εMsis) :=
  seeded_transfer_of_checkpoint h8 B spans S verify c attackCost queries
    εMiss εDigest εCap εMsis nontrivial couple

open AkitaRegisteredJoin CompressedArgument CompressedTranscript CompressedVerifiedFile
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC.AdaptiveFoldGame in
/-- Every accepted bitstring of the pinned-seed six-row byte verifier `verifyRegisteredBits`
decodes to a `File st` with `f.runs = runs` and full 7-level `AkitaRegisteredCubic` replay on
one of the six `key30` rows in `CompressedSchedule.rows`. -/
theorem kind15_registered_runs_verified {e k : ℕ} (st : Fin k → CompressedPrefix.Statement)
    (h8 : 4 + 4 < 2 ^ e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
    (spans : Fin k → List Exec.Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
    (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ)
    (raw : List Bool) (runs : Runs (v1Runs h8 seed B spans))
    (accepted : verifyRegisteredBits st h8 seed B spans S four span key invalid plan offset budget raw = some runs) :
    seed = ScheduledFile.pinnedSeed ∧ ∃ bs f signed sw r d matrix out result,
      readOctets raw = some bs ∧
      CompressedVerifiedFile.checked st h8 seed B spans S four span key
        (AkitaRegisteredCubic.verify invalid plan offset budget) bs = some f ∧
      f.runs st h8 seed B spans = runs ∧
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough f.row sw = some (r, d) ∧
      AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      AkitaRecursiveSecondCubic.FileReplay
        (AkitaRegisteredCubic.afterSecond invalid plan offset budget)
        (fun k => AkitaRegisteredCubic.afterSecond invalid plan offset budget k (30, 30))
        key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key)
        f.arg.opening.2.val signed sw r d matrix out ∧
      AkitaRegisteredCubic.terminal f.row sw out.2.1 invalid plan offset budget = some result ∧
      f.row ∈ CompressedSchedule.rows ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity - 1) :=
  registered_runs_verified st h8 seed B spans S four span key invalid plan offset budget raw runs accepted

open AkitaRegisteredJoin SeededCheckpointTransfer in
/-- Terminal sibling comparison (`AkitaRegisteredRadius.verified`) either equates the two
extracted blocks or produces a concrete `AkitaKey30Break` (Keccak digest collision or
terminal L2 Module-SIS vector dominated by `AkitaKey30Instances.terminalPareto`). -/
theorem kind15_terminal_comparison_akita_break (f g : AkitaTerminalComparison.Siblings)
    (budget : ℕ) (k : Fin 5)
    (first : f.Checked budget k) (second : g.Checked budget k)
    (sameT : f.left.pre.tPrefix = g.left.pre.tPrefix)
    (tagT : f.left.pre.tDigest = g.left.pre.tDigest) :
    f.block k = g.block k ∨
      ∃ b : AkitaKey30Break,
        b.IsDigest ∨
        (b.IsMsis ∧
          b.msisInstance = some ⟨64, 8, 256, true, 61877599001600⟩ ∧
          (⟨64, 8, 256, true, 61877599001600⟩ : AkitaKey30Instances.Instance).Below
            AkitaKey30Instances.terminalPareto ∧
          AkitaKey30Instances.terminalPareto ∈ AkitaKey30Instances.paretoInstances) :=
  terminal_comparison_to_akita_break f g budget k first second sameT tagT

open AkitaRegisteredJoin SeededCheckpointTransfer CompressedArgument in
/-- Any verified terminal recovery (`AkitaTerminalFileEvidence.Verified`) produces, for
every coordinate `k : Fin 5`, either a valid terminal matrix/evaluation opening `z` or a
concrete `AkitaKey30Break` (`IsCapacity ∨ IsDigest`). -/
theorem kind15_terminal_recovery_akita_break
    (b : AkitaTerminalFileFork.Boundary) (a : AkitaTerminalCheckpointSearch.OracleRun Bytes)
    (p : AkitaTerminalPoolGrinding.World) (out : Option AkitaTerminalFileEvidence.Recovery)
    (ver : AkitaTerminalFileEvidence.Verified b a p out) :
    ∃ res A u, out = some res ∧ AkitaTerminalCheck.loadMatrix b.budget = some A ∧
      AkitaTerminalFileEvidence.parse b res.files.original = some u ∧
      ∀ k : Fin 5,
        (∃ z : AkitaTerminalCheck.Z,
          (∀ i, AkitaTerminalCheck.matVec A z i =
            AkitaTerminalFork.fullT b.entry.predecessor A res.files.original.receipt
              (AkitaTerminalCheck.ringZ u.zs) i k) ∧
          AkitaTerminalCheck.eTarget u.record.prepared z =
            AkitaTerminalCheck.fullE u.record.prepared res.files.original.receipt
              (AkitaTerminalCheck.ringZ u.zs) k) ∨
        (∃ brk : AkitaKey30Break, brk.IsCapacity ∨ brk.IsDigest) :=
  terminal_recovery_verified_to_openings_or_break b a p out ver

open AkitaRegisteredJoin SeededCheckpointTransfer CompressedTranscript
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC.AdaptiveFoldGame in
/-- At the deployed seed, a checkpoint coupling for each admitted attacker bounds the
false-history transfer by the sum of its four event bounds. The caller registers the key.
`CompressedTransferSupport.on_file` applies if an accepted file lacks a valid history:
with control ≥ file bit length + 14 and time(n) ≥ n+2 for every n, transfer requires an
ideal strategy with success plus total error ≥ 1. -/
theorem kind15_registered_fixed_transfer {e k : ℕ} (st : Fin k → CompressedPrefix.Statement)
    (h8 : 4 + 4 < 2 ^ e)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 ScheduledFile.pinnedSeed B spans))
    (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
    (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ)
    (c : Fin k) (attackCost : MachineProfile) (queries : ℕ)
    {Cert : Type} (εMiss εDigest εCap εMsis : ℝ)
    (couple : ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
      ∃ cp : CheckpointOpening S.game queries Cert AkitaKey30Break,
        chance (fun r => verifiedFalseHistory h8 ScheduledFile.pinnedSeed B spans
          (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span key invalid plan offset budget)
          c (A (seedBits ScheduledFile.pinnedSeed) r)) =
          @chance _ cp.finite (fun ω => FalseHistory c (cp.actual ω)) ∧
        @chance _ cp.finite cp.Miss ≤ εMiss ∧
        @chance _ cp.finite (DigestBreak cp) ≤ εDigest ∧
        @chance _ cp.finite (CapacityBreak cp) ≤ εCap ∧
        @chance _ cp.finite (MsisBreak cp) ≤ εMsis) :
    CompressedOpeningTransfer h8 ScheduledFile.pinnedSeedByte B spans S
      (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span key invalid plan offset budget)
      c attackCost queries (εMiss + εDigest + εCap + εMsis) :=
  registered_fixed_transfer st h8 B spans S four span key invalid plan offset budget c attackCost
    queries εMiss εDigest εCap εMsis couple

/-- Parameter coverage for the fifteen single-group key30 direct-fresh schedules. -/
theorem direct_fresh_instances : AkitaFreshInstances.allInstances.length = 138 ∧
    AkitaFreshInstances.frontier.length = 34 ∧
    (∀ i ∈ AkitaFreshInstances.frontier, i ∈ AkitaFreshInstances.allInstances) ∧
    List.Pairwise (fun i j : AkitaKey30Instances.Instance => ¬ i.Below j ∧ ¬ j.Below i)
      AkitaFreshInstances.frontier ∧
    AkitaKey30Instances.Covered AkitaFreshInstances.frontier AkitaFreshInstances.allInstances :=
  AkitaFreshInstances.coverage

end ProtogaLattice.Claims.TerminalCubic
