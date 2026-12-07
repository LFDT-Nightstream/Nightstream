import ProtogaLattice.Implementation.Compression.Akita.Recursive.Linear

/-! # Child openings and their reduction -/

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

/-- The first recursive child receives the registered setup-prefix commitment and the
successor witness commitment, with their openings batched in the deployed order. -/
theorem kind15_akita_child_openings (next : AkitaOrdinarySetup.Next) (key : Key) (row : ℕ × ℕ) {r : AkitaRootVerifier.Root}
    (d : AkitaFoldChallengeVerifier.Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (value : E)
    (resolved : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix next key row s t two) key row d s t two = some value) :
    ∃ three child registry, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some child ∧ next key row child = true ∧
      AkitaStageThree.registryCodec.encode registry = key.setupPrefixes.2.val ∧
      child.groups.relationCommitments = (s.payload,three.selected.slot.commitment registry) ∧
      child.groups.messages = three.point ++ two.point ++ [three.prefixEval,two.witness] ∧
      child.target = child.weights.1*three.prefixEval + child.weights.2*two.witness ∧
      AkitaRelationMatrix.weight row d s.alpha t.tau1 two.point three.setupClaim = some value :=
  AkitaOrdinarySetup.child_openings next key row d s t two value resolved

open AkitaRootVerifier AkitaRootSponge in
/-- The replayed challenges batch the public relation scalar, the three original opening
requests and the transmitted range image. -/
theorem kind15_akita_stage_two_input (r : Root) (d : Draw) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (stage : AkitaStageOne.Checkpoint) (c : AkitaStageTwoInput.Checkpoint)
    (ok : AkitaStageTwoInput.read r d t (AkitaRingSwitchVerifier.publicClaim r s t) stage = some c) :
    c.inputClaim = c.batch.challenge * stage.rangeImage + AkitaRingSwitchVerifier.publicClaim r s t +
      Compression.Lib.eqAt t.tau1 (AkitaStageTwoInput.scalarRow r) *
        AkitaCoefficientPacking.batch d.weights (fun i => (r.statement.requests i).value) :=
  AkitaStageTwoInput.mixture r d s t stage c ok

open AkitaStageTwoSoundness AkitaStageTwoRelation in
/-- For two replayed stages and supplied terminal weights, a proposed witness table can hide a bad digit
at the initial point, a round or batching challenge, or disagree with the terminal openings. -/
theorem kind15_akita_digit_binding_trace {row : ℕ × ℕ} {root : AkitaRootVerifier.Root} {draw : AkitaRootSponge.Draw}
  {s : AkitaSuccessor.Checkpoint} {t : AkitaRingSwitch.Checkpoint} {one : AkitaStageOne.Checkpoint}
  {mix : AkitaStageTwoInput.Checkpoint} {two : AkitaStageTwoReplay.Checkpoint}
    (oneRead : AkitaStageOne.read row t = some one)
    (inputRead : AkitaStageTwoInput.read root draw t (AkitaRingSwitchVerifier.publicClaim root s t) one = some mix)
    (twoRead : AkitaStageTwoReplay.read row mix = some two) (table : Tables E)
    (linear binary : E) (pass : Validated one mix two linear binary) :
    let images := fun i => AkitaDigitRange.image (table.witness i)
    let taus := AkitaStageOne.equalityPoint t.tau0
    mle taus (fun i => AkitaDigitRange.leaf (images i)) = 0 ∨
      AkitaFactored.Repair (AkitaDigitRounds.terminal images) (AkitaDigitRounds.honest images taus)
        (AkitaStageOne.steps t.tau0 one.rounds) [] 0 ∨
      BatchOrRound table one mix two (AkitaRingSwitchVerifier.publicClaim root s t) (AkitaStageTwoInput.opening root draw t) ∨
      two.witness ≠ mle two.point table.witness ∨ linear ≠ mle two.point table.linear ∨ binary ≠ mle two.point table.binary :=
  AkitaStageTwoSoundness.two_stages oneRead inputRead twoRead table linear binary pass

open AkitaRecursiveOpening in
/-- Starting from the ordinary root, the first recursive child checks its response and
work nonces, then draws the registered signed challenge groups for the next fold. -/
theorem kind15_akita_child_response (next : Next) (key : Key) (row : ℕ × ℕ) {r : AkitaRootVerifier.Root}
    (d : AkitaFoldChallengeVerifier.Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (value : E)
    (resolved : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix (afterBatch next) key row s t two)
      key row d s t two = some value) :
    ∃ three batch response levels level, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some batch ∧ AkitaRecursiveFold.child row batch = some response ∧
      AkitaRecursiveFold.schedule row = some levels ∧ levels[0]? = some level ∧
      response.draws.map AkitaRecursiveFold.Drawn.group = level.groups ∧
      batch.remaining = AkitaFoldResponseNonce.leb 3 response.responseNonce.val ++
        (AkitaFoldResponseNonce.leb 3 response.workNonce ++ response.remaining) ∧
      AkitaRingSwitch.workPasses level.workBits (AkitaRecursiveFold.afterWork ⟨batch.state,0⟩
        response.responseNonce response.workNonce) = true ∧ next key row batch response = true :=
  AkitaRecursiveOpening.child_response next key row d s t two value resolved

open AkitaRecursiveSwitch in
/-- The first child's signed response leads to its successor payload, ring-switch scalar
and both evaluation points. The continuation receives the unread proof after the second point. -/
theorem kind15_akita_child_switch (next : Next) (key : Key) (row : ℕ × ℕ) {r : AkitaRootVerifier.Root}
    (d : AkitaFoldChallengeVerifier.Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (value : E)
    (resolved : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix (AkitaRecursiveOpening.afterBatch (afterResponse next))
      key row s t two) key row d s t two = some value) :
    ∃ three batch response out, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some batch ∧ AkitaRecursiveFold.child row batch = some response ∧
      readAt row 1 response = some out ∧ next key row batch response out = true :=
  AkitaRecursiveSwitch.child_switch next key row d s t two value resolved

open AkitaRecursiveStageTwo in
/-- The ordinary root resolver reaches the first recursive child’s cubic input after the signed response,
successor, ring switch, range check and both Stage 2 challenges. -/
theorem kind15_akita_child_cubic_input (next : Next) (key : CompressedTranscript.Key) (row : Nat × Nat) {r : AkitaRootVerifier.Root}
    (d : AkitaFoldChallengeVerifier.Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (v : E)
    (resolved : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix (AkitaRecursiveOpening.afterBatch
      (AkitaRecursiveSwitch.afterResponse (AkitaRecursiveStageOne.afterSwitch (afterStageOne next)))) key row s t two)
      key row d s t two = some v) :
    ∃ three batch response sw one p c, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some batch ∧ AkitaRecursiveFold.child row batch = some response ∧
      AkitaRecursiveSwitch.readAt row 1 response = some sw ∧ AkitaRecursiveStageOne.read row sw = some one ∧
      AkitaRecursiveRelation.prepare row batch sw.2 = some p ∧ read p one = some c ∧
      next key row batch response sw one p c = true :=
  AkitaRecursiveStageTwo.child_input next key row d s t two v resolved

open AkitaRecursiveStageTwo AkitaRecursiveRelation Compression.Lib Compression.Algebra in
/-- The child’s initial cubic claim uses the three commitment images, the weighted setup and witness
openings and the checked range image. The registered row fixes their evaluation weights. -/
theorem kind15_akita_child_initial_value (row : Nat × Nat) (s : AkitaSuccessor.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint)
    (three : AkitaStageThree.Checkpoint) (b : AkitaOrdinaryChild.Checkpoint) {g : AkitaRecursiveSwitch.Shape}
    (sw : AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint) (p : AkitaRecursiveRelation.Base) (c : AkitaRecursiveStageTwo.Checkpoint)
    (child : AkitaOrdinaryChild.read row s two three = some b) (base : prepare row b sw = some p)
    (input : read p one = some c) :
    ∃ first, rows.lookup row = some first ∧ c.inputClaim = c.batch.challenge * one.rangeImage +
      (eqAt sw.tau1.point first * value 32 sw.alpha (coefficient s.payload) +
       eqAt sw.tau1.point (first+1) * value 32 sw.alpha (coefficient three.selected.commitment) +
       eqAt sw.tau1.point (first+2) * value 32 sw.alpha (coefficient b.payload) +
       eqAt sw.tau1.point (first+3) * (b.weights.1*three.prefixEval + b.weights.2*two.witness)) :=
  AkitaRecursiveStageTwo.initial_value row s two three b sw one p c child base input

/-- With a uniform extension-field challenge, two distinct child-claim pairs fixed before the
draw have the same batch value with probability at most 1/q². -/
theorem kind15_akita_child_interstage_loss (left right a b : E) (different : (left,right) ≠ (a,b)) :
    Compression.Lib.density (Finset.univ.filter fun x : E => left+x*right = a+x*b) ≤ 1 / (Params.v1Modulus : ℝ)^2 :=
  AkitaRecursiveStageOne.interstage_uniform left right a b different

open AkitaRecursiveLinear Compression.Lib in
/-- The 512 fixed setup pages, the child opening batch, its signed response and its ring switch
determine the linear table before the first child's cubic challenges. -/
theorem kind15_akita_child_linear_table (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint)
    (v : E) (computed : fixed key row batch response sw one p mix c = some v) :
    ∃ table, preparedTable row batch response sw.2 = some table ∧ mle c.point table = v :=
  fixed_table key row batch response sw one p mix c v computed

open AkitaRecursiveLinear AkitaRecursiveCubic AkitaStageTwoRelation Compression.Lib in
/-- A false range image passing the first child's fixed-weight cubic endpoint requires a
bad batch challenge, a cubic-round discrepancy, or a mismatch with the witness opening. -/
theorem kind15_akita_child_checked_failure (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint)
    (s : AkitaBinaryWeight.Support) (linearWeight b : E) (witness : Nat → E)
    (hs : supports.lookup row = some s) (hm : AkitaRecursiveStageTwo.read p one = some mix)
    (hc : read row mix = some c) (hb : binary row mix.binary.challenge one.point c.point = some b)
    (computed : fixed key row batch response sw one p mix c = some linearWeight)
    (pass : checkOutput one mix c linearWeight b = true)
    (wrong : one.rangeImage ≠ mle one.point (fun i => AkitaDigitRange.image (witness i))) :
    ∃ weights, preparedTable row batch response sw.2 = some weights ∧
      let t : Tables E := ⟨witness,weights,table s mix.binary.challenge one.point⟩
      mix.batch.challenge ∈ batchRoots t one.point one.rangeImage p.relation p.opening ∨
        AkitaStageTwoRounds.Collision (rounds t one.point mix.batch.challenge) c.steps [] mix.inputClaim ∨
        c.witness ≠ mle c.point witness :=
  checked_failure key row batch response sw one p mix c s linearWeight b witness hs hm hc hb computed pass wrong

open AkitaRecursivePacking Compression.Lib in
/-- The child packing weight evaluates the setup and witness tables fixed by the two signed groups,
their public opening points and the prior ring-switch transcript. -/
theorem kind15_akita_child_packing (row : Nat × Nat) (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    {shape : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint shape)
    (c : AkitaRecursiveCubic.Checkpoint) (v : E) (computed : weight row batch response sw c = some v) :
    ∃ g first s w, layout row = some g ∧ AkitaRecursiveRelation.rows.lookup row = some first ∧
      response.draws = [s,w] ∧ g.setup.matches g s batch.groups.setup.point = true ∧
      g.witness.matches g w batch.groups.witness.point = true ∧
      let scalar := eqAt sw.tau1.point (first+3)
      v = mle c.point (fun i =>
        g.setup.physicalTable g shape.tau0Vars sw.alpha (scalar*batch.weights.1) sw.tau1.point batch.groups.setup.point s i +
        g.witness.physicalTable g shape.tau0Vars sw.alpha (scalar*batch.weights.2) sw.tau1.point batch.groups.witness.point w i) :=
  weight_mle row batch response sw c v computed

open AkitaRecursivePacking Compression.Lib in
/-- At a successful first-child linear evaluation the remaining resolver supplies only the
relation matrix. The pinned setup and replayed challenges determine the other two terms. -/
theorem kind15_akita_child_linear (relation : AkitaRecursiveCubic.Resolve) (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint) (v : E)
    (ok : AkitaRecursiveCompression.fixed (resolve relation) key row batch response sw one p mix c = some v) :
    ∃ matrix l r b, AkitaSetupPage.deployed 4096 = some matrix ∧ AkitaRecursiveCompression.layout row = some l ∧
      relation key row batch response sw one p mix c = some r ∧ weight row batch response sw.2 c = some b ∧
      v = r + b + mle c.point (AkitaRecursiveCompression.physicalTable l matrix sw.2.alpha sw.2.tau1.point) :=
  fixed_linear relation key row batch response sw one p mix c v ok

open AkitaRecursiveCompression in
/-- The first child's quotient-lift compression weight evaluates a table fixed by the setup
and the earlier ring switch. The remaining resolver supplies its matrix-relation and packing weights. -/
theorem kind15_akita_child_compression (remaining : Resolve) (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint) (v : E)
    (ok : fixed remaining key row batch response sw one p mix c = some v) :
    ∃ matrix l relation packing, AkitaSetupPage.deployed 4096 = some matrix ∧ layout row = some l ∧
      remaining key row batch response sw one p mix c = some (relation,packing) ∧
      v = relation + packing + Compression.Lib.mle c.point (physicalTable l matrix sw.2.alpha sw.2.tau1.point) :=
  fixed_evaluation remaining key row batch response sw one p mix c v ok

open AkitaRecursiveCubic in
/-- The first child checks its cubic rounds, final witness and terminal identity with the supplied
linear-weight resolver. The registered support and the actual points determine its binary weight. -/
theorem kind15_akita_child_cubic (resolve : Resolve) (key : CompressedTranscript.Key) (row : Nat × Nat) {r : AkitaRootVerifier.Root}
    (d : AkitaFoldChallengeVerifier.Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (v : E)
    (resolved : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix (AkitaRecursiveOpening.afterBatch
      (AkitaRecursiveSwitch.afterResponse (AkitaRecursiveStageOne.afterSwitch (AkitaRecursiveStageTwo.afterStageOne (afterInput resolve))))) key row s t two)
      key row d s t two = some v) :
    ∃ three batch response sw one p mix c b l, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some batch ∧ AkitaRecursiveFold.child row batch = some response ∧
      AkitaRecursiveSwitch.readAt row 1 response = some sw ∧ AkitaRecursiveStageOne.read row sw = some one ∧
      AkitaRecursiveRelation.prepare row batch sw.2 = some p ∧ AkitaRecursiveStageTwo.read p one = some mix ∧ read row mix = some c ∧
      binary row mix.binary.challenge one.point c.point = some b ∧ resolve key row batch response sw one p mix c = some l ∧
      c.outputClaim = AkitaStageTwoRelation.output mix.batch.challenge (Compression.Lib.eqEval one.point c.point) l b c.witness :=
  AkitaRecursiveCubic.child_cubic resolve key row d s t two v resolved

open AkitaRecursiveCubic AkitaStageTwoRelation Compression.Lib in
/-- A wrong range image that passes the cubic identity requires a bad batch challenge, a
round discrepancy or disagreement with the terminal witness or linear-weight evaluation. -/
theorem kind15_akita_child_cubic_failure (row : Nat × Nat) (one : AkitaRecursiveStageOne.Checkpoint) (p : AkitaRecursiveRelation.Base)
    (mix : AkitaRecursiveStageTwo.Checkpoint) (c : Checkpoint) (s : AkitaBinaryWeight.Support) (linear b : E)
    (witness weights : Nat → E) (hs : supports.lookup row = some s) (hm : AkitaRecursiveStageTwo.read p one = some mix)
    (hc : read row mix = some c) (hb : binary row mix.binary.challenge one.point c.point = some b)
    (pass : checkOutput one mix c linear b = true)
    (wrong : one.rangeImage ≠ mle one.point (fun i => AkitaDigitRange.image (witness i))) :
    let t : Tables E := ⟨witness,weights,table s mix.binary.challenge one.point⟩
    mix.batch.challenge ∈ batchRoots t one.point one.rangeImage p.relation p.opening ∨
      AkitaStageTwoRounds.Collision (rounds t one.point mix.batch.challenge) c.steps [] mix.inputClaim ∨
      c.witness ≠ mle c.point witness ∨ linear ≠ mle c.point weights :=
  AkitaRecursiveCubic.classify row one p mix c s linear b witness weights hs hm hc hb pass wrong

end ProtogaLattice.Claims.Deployed
