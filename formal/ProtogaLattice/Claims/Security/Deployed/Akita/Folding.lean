import ProtogaLattice.Spec.Compression.Akita.Digits.Game
import ProtogaLattice.Proofs.Compression.Akita.Relation.Binding
import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Validator

/-! # Opening and folding the fixed file -/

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

/-- The registered compression key and layout are inputs. On an accepted file the fixed
Poseidon2 transcript supplies all challenges. The two witness slices per run follow if the
joint opening gives the three requested evaluations and the replay avoids the bad sets. -/
theorem kind15_fixed_file (bs : Bytes) (f : File st)
    (ok : CompressedVerifiedFile.checked st h8 seed B spans S four span key verifyOpening bs = some f)
    (wf : WellFormed (S.argParams (CompressedPrefix.Statement.steps ∘ st))) (small : ∀ i, 2 ^ ((S.layout (CompressedPrefix.Statement.steps ∘ st)).witness i).vars < Params.v1Modulus)
    (fits : ∀ i, ((S.layout (CompressedPrefix.Statement.steps ∘ st)).witness i).vars - 6 ≤ (S.layout (CompressedPrefix.Statement.steps ∘ st)).keyBlockVars)
    (W V : Table)
    (soundOpening : verifyOpening key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val = true →
      ∀ i, let request := f.requests st h8 seed B spans S four span key i
           request.value = mle request.point (openingTable (P := (S.argParams (CompressedPrefix.Statement.steps ∘ st))) W V i))
    (outside : Outside h8 seed B spans S (f.runs st h8 seed B spans) f.arg (f.path st h8 seed B spans S four span) two W V) :
    S.Clear ⟨f.runs st h8 seed B spans,(f.path st h8 seed B spans S four span).freshOutput h8 seed B spans S (f.runs st h8 seed B spans) f.arg,
      (f.path st h8 seed B spans S four span).statement h8 seed B spans S (f.runs st h8 seed B spans) f.arg,W⟩ :=
  CompressedVerifiedFile.witnesses st h8 seed B spans S four span two key verifyOpening bs f ok wf small fits W V soundOpening outside

/-- For the parsed Akita root, a relation witness binding the packed partials, its scalar
batch equation at the supplied weights and avoidance of cancellation suffice for the three
opening evaluations. The remaining verifier receives the exact suffix. -/
theorem kind15_packed_file (remaining : AkitaRootVerifier.RemainingVerifier) (bs : Bytes) (f : File st)
    (ok : CompressedVerifiedFile.checked st h8 seed B spans S four span key (AkitaRootVerifier.verify remaining) bs = some f)
    (wf : WellFormed (S.argParams (CompressedPrefix.Statement.steps ∘ st))) (small : ∀ i, 2 ^ ((S.layout (CompressedPrefix.Statement.steps ∘ st)).witness i).vars < Params.v1Modulus)
    (fits : ∀ i, ((S.layout (CompressedPrefix.Statement.steps ∘ st)).witness i).vars - 6 ≤ (S.layout (CompressedPrefix.Statement.steps ∘ st)).keyBlockVars)
    (W V : Table)
    (weights : AkitaRootVerifier.Root → Fin 3 → E)
    (packed : ∀ r, AkitaRootVerifier.read f.row (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val = some r →
      remaining key f.row f.draws.sessionBytes r = true →
      let table := openingTable (P := S.argParams (CompressedPrefix.Statement.steps ∘ st)) W V
      ∃ words, AkitaPackedOpening.Partials r words table ∧ AkitaPackedOpening.Equation r (weights r) words ∧
        AkitaPackedOpening.Outside r (weights r) table)
    (outside : Outside h8 seed B spans S (f.runs st h8 seed B spans) f.arg (f.path st h8 seed B spans S four span) two W V) :
    S.Clear ⟨f.runs st h8 seed B spans,(f.path st h8 seed B spans S four span).freshOutput h8 seed B spans S (f.runs st h8 seed B spans) f.arg,
      (f.path st h8 seed B spans S four span).statement h8 seed B spans S (f.runs st h8 seed B spans) f.arg,W⟩ :=
  AkitaPackedOpening.file_witnesses st h8 seed B spans S four span two key remaining bs f ok wf small fits W V weights packed outside

/-- At the standard root the three commitment profiles and point widths must match the selected row.
The first proof message is 32 canonical field words, followed by the remaining proof bytes. -/
theorem kind15_akita_root (remaining : AkitaRootVerifier.RemainingVerifier) (key : Key) (row : ℕ × ℕ)
    (session : Bytes) (requests : Fin 3 → OpeningRequest) (proof : Bytes) :
    AkitaRootVerifier.verify remaining key row session requests proof = true ↔
      (requests 0).commitment = key.commitment.2.val ∧ ∃ r : AkitaRootVerifier.Root,
      CompressedProfile.catalog.lookup row = some r.profiles ∧ requests = r.statement.requests ∧
      proof = CompressedProfile.coefficients.encode r.payload ++ r.tail ∧ remaining key row session r = true :=
  AkitaRootVerifier.verify_iff remaining key row session requests proof

/-- For fixed claimed and actual evaluations with a discrepancy, a uniformly sampled triple of
extension-field weights hides it with probability at most 1/q². -/
theorem kind15_uniform_root_batch (claimed actual : Fin 3 → E) (wrong : ∃ i, claimed i ≠ actual i) :
    Compression.Lib.density (Finset.univ.filter fun γ : Fin 3 → E =>
      AkitaCoefficientPacking.batch γ claimed = AkitaCoefficientPacking.batch γ actual) ≤ 1 / (Params.v1Modulus : ℝ)^2 :=
  AkitaCoefficientPacking.uniform_false_batch claimed actual wrong

/-- On a standard row, the registered descriptor, canonical groups, shared payload and
proof nonce fix all three Akita evaluation weights and the suffix passed to the verifier. -/
theorem kind15_akita_weights (remaining : AkitaReplayedRoot.RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    AkitaRootVerifier.verify (AkitaReplayedRoot.checkDraw remaining) key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ r : AkitaRootVerifier.Root, ∃ d : AkitaRootSponge.Draw,
      AkitaRootVerifier.read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
      r.tail = AkitaRootSponge.nonceBytes d.nonce ++ d.remaining ∧ remaining key row session r d = true :=
  AkitaReplayedRoot.accepted remaining key row session req proof

open AkitaFoldChallengeVerifier AkitaRootVerifier AkitaRootSponge CompressedProfile in
/-- Acceptance gives all three typed sparse challenges in group order and passes the exact
proof suffix and continued Keccak state to the next verifier step. -/
theorem kind15_akita_fold_challenges (remaining : AkitaFoldChallengeVerifier.RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    verify (AkitaReplayedRoot.checkDraw (check remaining)) key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r),
        read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
        r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧
        remaining key row session r d c = true :=
  AkitaFoldChallengeVerifier.accepted remaining key row session req proof

open AkitaFoldChallengeVerifier AkitaRootVerifier AkitaRootSponge CompressedProfile in
/-- On each pinned row, the root payload and three canonical nonces determine the proof
cursor. All three sparse challenge groups come from the sponge after its ten-bit work check. -/
theorem kind15_akita_fold_cursor (row : ℕ × ℕ) (session : Bytes) (req : Fin 3 → OpeningRequest) (proof : Bytes)
    (r : Root) (d : Draw) (c : Decoded r) (parsed : read row req proof = some r)
    (drawn : AkitaReplayedRoot.draw row session r = some d) (decoded : decode r d = some c) :
    let l := AkitaFoldResponse.layout r.profiles.1 r.profiles.2
    (row,l) ∈ AkitaFoldResponse.layouts ∧
    proof = coefficients.encode r.payload ++ (nonceBytes d.nonce ++
      (AkitaFoldResponseNonce.leb 3 c.response.responseNonce.val ++
        (AkitaFoldResponseNonce.leb 3 c.response.workNonce.val ++ c.response.remaining))) ∧
    AkitaFoldResponse.passes c.response.state = true ∧
    (c.groups.messages 0).length = l.keyBytes ∧ (c.groups.messages 1).length = l.witnessBytes ∧
    (c.groups.messages 2).length = l.inverseBytes ∧ c.groups.continuation.offset.val = l.finalOffset :=
  AkitaFoldChallengeVerifier.checkpoint row session req proof r d c parsed drawn decoded

/-- Each 129-bit candidate produces a distinct signed sparse challenge with 31 positions
in the 128-dimensional subring. -/
theorem kind15_akita_sparse_challenge : Function.Injective AkitaSparseGroup.signedCandidate :=
  AkitaSparseGroup.signed_candidate_injective

open AkitaSuccessorVerifier AkitaRootVerifier AkitaRootSponge AkitaFoldChallengeVerifier in
/-- The continuation receives the public ring-relation right-hand side, the successor
outer commitment and the first ring-switch challenge derived from the continued sponge. -/
theorem kind15_akita_successor (remaining : AkitaSuccessorVerifier.RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    AkitaSuccessorVerifier.verify remaining key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r) (s : AkitaSuccessor.Checkpoint),
        AkitaRootVerifier.read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
        r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧
        AkitaSuccessor.read c = some s ∧ remaining key row session r d c s (publicRhs r) = true :=
  AkitaSuccessorVerifier.accepted remaining key row session req proof

open AkitaSuccessorVerifier AkitaRootVerifier AkitaRootSponge AkitaFoldChallengeVerifier in
/-- The three evaluations follow if the continuation yields binding physical partials
satisfying the root batch equation and the fixed root weights avoid cancellation. -/
theorem kind15_akita_successor_openings (remaining : AkitaSuccessorVerifier.RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) (ok : AkitaSuccessorVerifier.verify remaining key row session req proof = true)
    (table : Fin 3 → ℕ → E)
    (extract : ∀ r d c s, AkitaRootVerifier.read row req proof = some r →
      AkitaReplayedRoot.draw row session r = some d → decode r d = some c → AkitaSuccessor.read c = some s →
      remaining key row session r d c s (publicRhs r) = true → ∃ words, AkitaPackedOpening.Partials r words table ∧
        AkitaPackedOpening.Equation r d.weights words ∧ AkitaPackedOpening.Outside r d.weights table) :
    ∀ i, (req i).value = Compression.Lib.mle (req i).point (table i) :=
  AkitaSuccessorVerifier.evaluations remaining key row session req proof ok table extract

open AkitaRingSwitchVerifier AkitaRootVerifier AkitaRootSponge AkitaFoldChallengeVerifier AkitaRelationImages in
/-- The checked prefix fixes both ring-switch points and the public scalar supplied to
the remaining verifier. Its inputs include the registered row, original requests and proof. -/
theorem kind15_akita_ring_switch (remaining : AkitaRingSwitchVerifier.RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    AkitaRingSwitchVerifier.verify remaining key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r)
        (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint),
        AkitaRootVerifier.read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
        r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧
        AkitaSuccessor.read c = some s ∧ AkitaRingSwitch.read row s = some t ∧
        remaining key row session r d c s t (publicClaim r s t) = true :=
  AkitaRingSwitchVerifier.accepted remaining key row session req proof

open AkitaRingSwitchVerifier AkitaRootVerifier AkitaRootSponge AkitaFoldChallengeVerifier AkitaRelationImages in
/-- The root scalar weights each public row by the equality polynomial at tau1 and
its 32 coefficients by successive powers of alpha. -/
theorem kind15_akita_relation_scalar (r : Root) (s : AkitaSuccessor.Checkpoint) (c : AkitaRingSwitch.Checkpoint) :
    publicClaim r s c = ∑ j ∈ Finset.range (2^c.tau1.length), Compression.Lib.eqAt c.tau1 j *
      (∑ k ∈ Finset.range 32, AkitaRelationClaim.table (AkitaRelationClaim.start r.profiles.1 r.profiles.2)
        (images r) j k * s.alpha^k) :=
  AkitaRingSwitchVerifier.publicClaim_weighted r s c

open CompressedProfile AkitaRelationImages AkitaRelationClaim in
/-- Across the six registered rows, two distinct sets of four public images fixed before
independent uniform alpha and tau1 points yield the same scalar with probability at most 37/q². -/
theorem kind15_uniform_relation (row : ℕ × ℕ) (w v : Profile) (g : AkitaRingSwitch.Shape)
    (profiles : catalog.lookup row = some (w,v)) (shape : AkitaRingSwitch.shape row = some g)
    (xs ys : Images) (diff : xs ≠ ys) :
    density (Finset.univ.filter fun p : E × (Fin g.tau1Vars → E) =>
      evaluate (start w v) xs p.1 (List.ofFn p.2) = evaluate (start w v) ys p.1 (List.ofFn p.2)) ≤
      37 / (Params.v1Modulus : ℝ)^2 :=
  AkitaRelationBinding.registered_collision row w v g profiles shape xs ys diff

open AkitaRootVerifier AkitaRootSponge AkitaFoldChallengeVerifier AkitaRingSwitchVerifier in
/-- The accepted opening binds the root checks, all digit rounds, the terminal quartic and the suffix
passed to the remaining verifier. -/
theorem kind15_akita_stage_one (remaining : AkitaStageOneVerifier.RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    AkitaStageOneVerifier.verify remaining key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r)
        (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (stage : AkitaStageOne.Checkpoint),
        AkitaRootVerifier.read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
        r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧
        AkitaSuccessor.read c = some s ∧ AkitaRingSwitch.read row s = some t ∧ AkitaStageOne.read row t = some stage ∧
        remaining key row session r d c s t (publicClaim r s t) stage = true :=
  AkitaStageOneVerifier.accepted remaining key row session req proof

open AkitaDigitRange in
/-- The base-eight leaf vanishes exactly on the images of the balanced digits from −4 through 3. -/
theorem kind15_akita_balanced_digit {K : Type} [Field K] (x : K) : leaf (AkitaDigitRange.image x) = 0 ↔ Balanced x :=
  AkitaDigitRange.leaf_image x

open AkitaStageOne in
/-- For the actual verifier draws, acceptance yields a vanishing initial digit constraint,
a root of a round discrepancy, or a range image different from the proposed image table opening. -/
theorem kind15_akita_digit_trace (row : ℕ × ℕ) (t : AkitaRingSwitch.Checkpoint) (c : AkitaStageOne.Checkpoint)
    (accepted : AkitaStageOne.read row t = some c) (digits : ℕ → E) :
    let table := fun i => AkitaDigitRange.image (digits i)
    let taus := equalityPoint t.tau0
    mle taus (fun i => AkitaDigitRange.leaf (table i)) = 0 ∨
      AkitaFactored.Repair (AkitaDigitRounds.terminal table) (AkitaDigitRounds.honest table taus)
        (steps t.tau0 c.rounds) [] 0 ∨
      c.rangeImage ≠ mle c.point table :=
  AkitaStageOneSoundness.classify row t c accepted digits

open AkitaDigitRange AkitaDigitRounds in
/-- For a digit table fixed before the uniform equality point, a bad digit passes the
registered adaptive quartic check against the true terminal image with probability at most 145/q². -/
theorem kind15_uniform_digit_check (row : ℕ × ℕ) (g : AkitaRingSwitch.Shape) (selected : AkitaRingSwitch.shape row = some g)
    (digits : ℕ → E) (invalid : ∃ j < 2^g.tau0Vars, ¬ Balanced (digits j)) (s : Strategy (List E × E)) :
    prob s (AkitaDigitGame.game g.tau0Vars digits) (fun out => out.2 = terminal (AkitaDigitRange.image ∘ digits) out.1) ≤
      145 / (Params.v1Modulus : ℝ)^2 :=
  AkitaDigitGame.registered_loss row g selected digits invalid s

open AkitaRootVerifier AkitaRootSponge AkitaFoldChallengeVerifier AkitaRingSwitchVerifier AkitaStageTwoSoundness in
/-- Acceptance requires the resolver to return terminal weights and the cubic equation
to hold for those weights at the transmitted extension-field witness evaluation. -/
theorem kind15_akita_stage_two (resolve : AkitaStageTwoValidator.Resolve) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) :
    AkitaStageTwoValidator.verify resolve key row session req proof = true ↔
      (req 0).commitment = key.commitment.2.val ∧ ∃ (r : Root) (d : Draw) (c : Decoded r)
        (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (one : AkitaStageOne.Checkpoint)
        (mix : AkitaStageTwoInput.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint) (weights : E × E),
        AkitaRootVerifier.read row req proof = some r ∧ AkitaReplayedRoot.draw row session r = some d ∧
        r.tail = nonceBytes d.nonce ++ d.remaining ∧ decode r d = some c ∧ AkitaSuccessor.read c = some s ∧
        AkitaRingSwitch.read row s = some t ∧ AkitaStageOne.read row t = some one ∧
        AkitaStageTwoInput.read r d t (publicClaim r s t) one = some mix ∧
        AkitaStageTwoReplay.read row mix = some two ∧
        resolve key row session r d c s t (publicClaim r s t) one mix two = some weights ∧
        Validated one mix two weights.1 weights.2 :=
  AkitaStageTwoValidator.accepted resolve key row session req proof

end ProtogaLattice.Claims.Deployed
