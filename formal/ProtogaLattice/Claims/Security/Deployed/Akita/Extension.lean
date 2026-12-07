import ProtogaLattice.Implementation.Compression.Akita.Digits.Binding
import ProtogaLattice.Implementation.Compression.Akita.Recursive.SecondStage.Cubic

/-! # Extension handoff and reduction -/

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

open AkitaRecursiveHandoff in
/-- For the five scalar-packing rows, the same ordinary-root replay checks the first child's
terminal equation with the supplied linear evaluation and passes the next signed response to the continuation. -/
theorem kind15_akita_second_response (linear : AkitaRecursiveCubic.Resolve) (next : Next) (key : CompressedTranscript.Key)
    (row : Nat × Nat) {r : AkitaRootVerifier.Root} (d : AkitaFoldChallengeVerifier.Decoded r)
    (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint) (v : E)
    (ok : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix (AkitaRecursiveOpening.afterBatch
      (AkitaRecursiveSwitch.afterResponse (AkitaRecursiveStageOne.afterSwitch (AkitaRecursiveStageTwo.afterStageOne
        (AkitaRecursiveCubic.afterInput (resolve linear next)))))) key row s t two) key row d s t two = some v) :
    ∃ three batch response sw one p mix c b l m signed, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some batch ∧ AkitaRecursiveFold.child row batch = some response ∧
      AkitaRecursiveSwitch.readAt row 1 response = some sw ∧ AkitaRecursiveStageOne.read row sw = some one ∧
      AkitaRecursiveRelation.prepare row batch sw.2 = some p ∧ AkitaRecursiveStageTwo.read p one = some mix ∧
      AkitaRecursiveCubic.read row mix = some c ∧ AkitaRecursiveCubic.binary row mix.binary.challenge one.point c.point = some b ∧
      linear key row batch response sw one p mix c = some l ∧
      c.outputClaim = AkitaStageTwoRelation.output mix.batch.challenge (Compression.Lib.eqEval one.point c.point) l b c.witness ∧
      prepare row sw.2 c = some m ∧ AkitaRecursiveFold.readAt row 2 m.cursor m.remaining = some signed ∧
      next key row m signed = true :=
  AkitaRecursiveHandoff.second_response linear next key row d s t two v ok

/-- A file accepted with the six-row opening verifier reaches a second signed response on
its own opening bytes. The selected row determines which continuation accepts that response. -/
theorem kind15_akita_dispatched_file (ordinary : AkitaRecursiveHandoff.Next) (extension : AkitaRecursiveExtension.Next)
    (bs : Bytes) (f : File st)
    (ok : CompressedVerifiedFile.checked st h8 seed B spans S four span key (AkitaRecursiveExtension.verify ordinary extension) bs = some f) :
    ∃ signed, AkitaRecursiveFile.Reached ordinary extension key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key)
      f.arg.opening.2.val signed :=
  AkitaRecursiveFile.file st h8 seed B spans S four span key ordinary extension bs f ok

/-- A file accepted by the six-row verifier with level-two switching passes the canonical
next-payload and challenge checks on its selected branch before reaching the supplied
ordinary or extension continuation. -/
theorem kind15_akita_second_switch_file (regular : AkitaRecursiveSecondSwitch.OrdinaryNext)
    (trace : AkitaRecursiveSecondSwitch.ExtensionNext) (bs : Bytes) (f : File st)
    (ok : CompressedVerifiedFile.checked st h8 seed B spans S four span key
      (AkitaRecursiveSecondSwitch.verify regular trace) bs = some f) :
    ∃ signed sw, AkitaRecursiveFile.Reached (AkitaRecursiveSecondSwitch.ordinary regular)
        (AkitaRecursiveSecondSwitch.extension trace) key f.row f.draws.sessionBytes
        (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed ∧
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧ AkitaRecursiveSwitch.Shape.forLevel f.row 2 = some sw.1 :=
  AkitaRecursiveSecondSwitch.file st h8 seed B spans S four span key regular trace bs f ok

/-- A file accepted with second-range replay passes the selected row's level-two range
sumchecks and the two work-checked draws before its continuation receives the remaining bytes. -/
theorem kind15_akita_second_range_file (regular : AkitaRecursiveSecondRange.OrdinaryNext)
    (trace : AkitaRecursiveSecondRange.ExtensionNext) (bs : Bytes) (f : File st)
    (ok : CompressedVerifiedFile.checked st h8 seed B spans S four span key
      (AkitaRecursiveSecondRange.verify regular trace) bs = some f) :
    ∃ signed sw range draws,
      AkitaRecursiveFile.Reached (AkitaRecursiveSecondSwitch.ordinary (AkitaRecursiveSecondRange.ordinary regular))
        (AkitaRecursiveSecondSwitch.extension (AkitaRecursiveSecondRange.extension trace))
        key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed ∧
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough f.row sw = some (range,draws) :=
  AkitaRecursiveSecondRange.file st h8 seed B spans S four span key regular trace bs f ok

/-- The selected level-two cubic is replayed and its terminal equation uses the
registered public matrix, compression maps and opening method. The supplied
continuation checks the proof after this cubic. -/
theorem kind15_akita_second_cubic_file (regular : AkitaRecursiveSecondCubic.PackedNext)
    (trace : AkitaRecursiveSecondCubic.TraceNext) (bs : Bytes) (f : File st)
    (ok : CompressedVerifiedFile.checked st h8 seed B spans S four span key
      (AkitaRecursiveSecondCubic.verify regular trace) bs = some f) :
    ∃ signed sw range draws matrix out,
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough f.row sw = some (range,draws) ∧
      AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      AkitaRecursiveSecondCubic.FileReplay regular trace key f.row f.draws.sessionBytes
        (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed sw range draws matrix out :=
  AkitaRecursiveSecondCubic.file st h8 seed B spans S four span key regular trace bs f ok

open AkitaRecursiveExtension in
/-- On row (30,30) the fixed first-child linear calculation and cubic endpoint lead to a
23-round extension reduction. The successor receives its reduced claim and factor with
the inherited commitment, canonical payload and second signed response. -/
theorem kind15_akita_extension_handoff (ordinary : AkitaRecursiveHandoff.Next) (next : Next)
    (key : CompressedTranscript.Key) (first : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (base : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint)
    (ok : AkitaRecursiveCubic.afterInput (dispatch ordinary next) key (30,30) first response sw one base mix = true) :
    ∃ c b l m signed, AkitaRecursiveCubic.read (30,30) mix = some c ∧
      AkitaRecursiveCubic.binary (30,30) mix.binary.challenge one.point c.point = some b ∧
      AkitaRecursiveLinear.fixed key (30,30) first response sw one base mix c = some l ∧
      c.outputClaim = AkitaStageTwoRelation.output mix.batch.challenge (Compression.Lib.eqEval one.point c.point) l b c.witness ∧
      AkitaRecursiveExtension.read c.point c.witness c.state c.remaining = some m.reduction ∧
      AkitaRecursiveHandoff.outer sw.1.successor sw.2.payload = some m.commitment ∧
      m.reduction.remaining = CompressedProfile.coefficients.encode m.openingPayload ++ m.remaining ∧
      m.cursor = AkitaOrdinaryChild.payloadState m.reduction.cursor m.openingPayload ∧
      AkitaRecursiveFold.readAt (30,30) 2 m.cursor m.remaining = some signed ∧ next key m signed = true :=
  AkitaRecursiveExtension.fixed_handoff ordinary next key first response sw one base mix ok

open AkitaRecursiveExtension in
/-- For reported and reference partials fixed before a uniform extension challenge, a false carried
opening with matching mixed input forces the challenge into a set of density at most 1/q².
The replay checks the final value against the quadratic recurrence and computes the transparent factor. -/
theorem kind15_akita_extension_reduction (x w a b : E) (tail : List E) (state : Array UInt64) (proof : Bytes)
    (p : AkitaRecursiveExtension.Prefix) (ok : AkitaRecursiveExtension.read (x::tail) w state proof = some p)
    (wrong : w ≠ interp x a b) :
    p.trace.rounds.length = 23 ∧ p.output = AkitaStageThree.finish (p.trace.rounds.map fun r => (r.body,r.challenge)) p.input ∧
    p.point = packed (p.trace.rounds.map (·.challenge)) ∧ p.weight = factor tail p.eta (p.trace.rounds.map (·.challenge)) ∧
    (p.input = mixed p.eta a b → p.eta ∈ masking p.left p.right a b) ∧
    density (masking p.left p.right a b) ≤ 1 / (Params.v1Modulus : ℝ)^2 :=
  AkitaRecursiveExtension.fixed_reduction x w a b tail state proof p ok wrong

/-- A fixed invalid digit table survives both stages with probability at most 233/q² in
the uniform experiment with true terminal witness and weight evaluations. The prover may choose
the range image, auxiliary scalar claims and both weight tables after the quartic rounds and before batching. -/
theorem kind15_uniform_digit_binding (row : ℕ × ℕ) (g : AkitaRingSwitch.Shape)
    (selected : AkitaRingSwitch.shape row = some g) (digits : ℕ → E)
    (invalid : ∃ j < 2^g.tau0Vars, ¬ AkitaDigitRange.Balanced (digits j)) (s : Strategy Bool) :
    prob s (AkitaDigitBinding.game g.tau0Vars digits) (· = true) ≤ 233 / (Params.v1Modulus : ℝ)^2 :=
  AkitaDigitBinding.registered_loss row g selected digits invalid s

end ProtogaLattice.Claims.Deployed
