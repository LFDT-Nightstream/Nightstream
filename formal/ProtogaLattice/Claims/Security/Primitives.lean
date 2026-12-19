import ProtogaLattice.Proofs.History.Recovery.FrameSeededWitness
import ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.ConstantColumn.Existence
import ProtogaLattice.Proofs.Security.StateHash.StateRecordHash
import ProtogaLattice.Proofs.Security.Seed.TableLimit
import ProtogaLattice.Proofs.History.Recovery.Keyed
import ProtogaLattice.Proofs.Security.StateHash.KeyedAccumulatorBreak
import ProtogaLattice.Proofs.Security.StateHash.SplitStateHash
import ProtogaLattice.Proofs.Security.ModuleSIS.Coefficients
import ProtogaLattice.Spec.Security.StateHash.KeyedStateHash
import ProtogaLattice.Proofs.IVC.Verifier.Key.Seeded.EntryComparison
import ProtogaLattice.Proofs.Security.Seed.ConditionedEvidence
import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.WordComparison
import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.Security.StateHash.Comparison
import ProtogaLattice.Proofs.Security.StateHash.Table
import ProtogaLattice.Proofs.Security.StateHash.SeedLaw
import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.PrefixLimit
import ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.Half
import ProtogaLattice.Spec.Security.Evidence.PrimitiveOutputCutoff
import ProtogaLattice.Proofs.Security.ModuleSIS.FixedSetupEvidenceLimit

/-!
# DR-018 A2 and A3 at the primitive boundary

The reductions keep the original setup and random tape. Each cost premise charges the
machine for decoding the attacker's evidence and emitting the primitive witness.
-/

namespace ProtogaLattice.Claims.PrimitiveSecurity

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Classical Relations.ConstantColumnSIS in
open scoped BigOperators in
/-- On a fixed support of 2,786 constant columns, a uniformly sampled scalar matrix has a
nonzero kernel witness inside the chain coefficient bound with probability above 1 − 1/131082. -/
theorem msis_constant_column_existence :
    1 - 1/131082 < (𝔼 A : Matrix (Fin 1088) (Fin 2786) (ZMod Params.v1Modulus),
      if HasWitness A then (1 : ℚ) else 0) :=
  chain_uniform_existence

open Math Relations in
open scoped Matrix in
/-- A nonzero kernel vector for the 1,088 scalar rows and 524,288 independent columns
of a uniform v1 key gives a Module-SIS witness at the same centered coefficient bound. -/
theorem msis_constant_columns (A : Matrix (Fin 17) (Fin (2^19)) (NegaQ Params.v1Modulus 64))
    (s : Fin (2^19) → ZMod Params.v1Modulus) (nz : s ≠ 0)
    (ker : ConstantColumnSIS.columns A *ᵥ s = 0) (small : ∀ i, cabs (s i) ≤ Params.v1.chainMSIS) :
    IsMSISSolution (negaNorm Params.v1Modulus 64) A Params.v1.chainMSIS (ConstantColumnSIS.constant ∘ s) :=
  ModuleSISCoefficients.constant_columns A s nz ker small

/-- A bounded-counter state collision yields two distinct messages of the deployed DR-008 width
(17 state words or 1,978 accumulator words) hashing to the same four words under that domain's
tag. The loss bound assumes the projection cost and a collision bound for the resulting machines. -/
theorem state_hash (wire : Wire) (enc : Encoding SpongePair)
    (attack primitive : MachineProfile) (δ : ℚ)
    (cost : ProjectedWithin (spongeOutput wire enc) attack primitive)
    (hard : BoundedSuccess (spongeWins enc) primitive δ) :
    OpenSecurity.state_hash_advantage wire attack δ :=
  stateHash_of_sponge wire enc attack primitive δ cost hard

/-- DR-008. From canonical little-endian field bytes, a deterministic byte machine computes
the four deployed digest words in at most 4,122 transitions for the state domain and
338,598 for the accumulator domain. The fixed tag is part of the machine's control. -/
theorem tagged_hash_time (d : HashDomain) :
    Exec.IVC.LaneCost.ByteTime.Timed Exec.IVC.LaneCost.StateHashMachine.hashControl
      (fun _ => Exec.IVC.LaneCost.StateHashMachine.steps d) (Exec.IVC.LaneCost.StateHashMachine.raw d)
      (fun x => Exec.Duplex.bytesOfElems (Exec.Duplex.hash Exec.Duplex.v1 d.tag (List.ofFn x) 4)) :=
  Exec.IVC.LaneCost.StateHashMachine.run d

open Exec.IVC.LaneCost.StateHashMachine (hashControl) in
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
/-- DR-018. From one canonical field record the byte machine emits the four words
of the lane scheme's state hash. The iteration in the record is reduced modulo q. -/
theorem state_record_hash_time (a : Application) (seed : List UInt8) :
    BytePipeline.Feasible (hashControl+4*104+520+hashControl+6)
      342724 (fun x : HashInput (a.lane seed).types => FramedStateHash.fields.encode (FramedStateHash.parts x).2)
      (fun x => Exec.Duplex.bytesOfElems (List.ofFn ((a.lane seed).scheme.hash x))) :=
  Exec.IVC.LaneCost.StateRecordHash.scheme a seed

/-- Given the cost of projecting evidence, A2 needs primitive collision bounds for pairs of 17-word state messages or pairs of
1,978-word accumulator messages, with the deployed tag for each domain. -/
theorem state_hash_domain_bound (wire : Wire) (enc : Encoding SpongePair) (attack primitive : MachineProfile) (δ : ℚ)
    (cost : ProjectedWithin (spongeOutput wire enc) attack primitive)
    (hard : BoundedSuccess (domainCollision enc) primitive δ) :
    OpenSecurity.state_hash_advantage wire attack δ :=
  stateHash_of_domainCollision wire enc attack primitive δ cost hard

/-- At a budget admitting constant records of the canonical width, the success bound for
all deterministic constant reports holds exactly when every key occurs on at most a δ share
of seeds. A key occurs if some fitting application derives it at that seed. -/
theorem keyed_hash_constant_reports (a : Application) (p : MachineProfile) (δ : ℚ)
    (room : 254862 ≤ p.control) (time : ∀ n, n+2 ≤ p.time.eval n) :
    (∀ raw, p.Admits (fun _ => 0) (fun _ _ => raw) →
      evidenceChance (bits := fun _ => 0) 32 (fun _ _ => raw) FramedStateHash.keyedStructuredCollision ≤ δ) ↔
      ∀ k, FramedHashKeyCoverage.share k ≤ δ :=
  FramedHashKeyCoverage.constant_iff a p δ room time

/-- At the projected finite-table budget, the keyed hardness assumption must cover every
individual key's occurrence probability across setup draws, including post-setup application choice. -/
theorem keyed_hash_joint_floor (depth : ℕ) (wire : Wire) (attack : MachineProfile) (a : Application) (δ : ℚ)
    (hard : let p := TerminalReduction.jointProfile depth wire attack
      BoundedSuccess FramedStateHash.keyedStructuredCollision (FoldProjectionMachine.profileWithTape p p.tape) δ) :
    ∀ k, FramedHashKeyCoverage.share k ≤ δ :=
  FramedHashKeyCoverage.joint_floor depth wire attack a δ hard

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
/-- Each key derived by a particular fitting application at one preselected setup occurs
on at least one of the 2^256 equally likely setup draws. -/
theorem keyed_hash_preselected (a : Application) (z : OutputSupport.Seed) :
    1/(2:ℚ)^256 ≤ FramedHashKeyCoverage.share ((a.scheme (List.ofFn z)).key) :=
  FramedHashKeyCoverage.preselected a z

/-- In `KeyedStateHash.domainCollision`, the accumulator branch accepts a colliding pair under the fixed tag.
A reporter that stores the pair and emits it within budget forces δ ≥ 1 in that game. -/
theorem keyed_accumulator_profile_limit (enc : Encoding SpongePair) :
    ∃ p : SpongePair, p.domain = .accumulator ∧ p.AtDomainWidth ∧ p.Wins ∧
      ∀ (profile : MachineProfile) (δ : ℚ), (enc.encode p).length + 14 ≤ profile.control →
      (∀ n, n+2 ≤ profile.time.eval n) →
      BoundedSuccess (KeyedStateHash.domainCollision enc) profile δ → 1 ≤ δ :=
  KeyedStateHash.accumulator_profile_limit enc

open FramedStateHash FoldProjectionMachine in
/-- On the canonical frame, dropping the application header costs at most twice the reporter's
control plus six and preserves its tape. The primitive challenger receives the two field records,
derives the two tagged Poseidon2 messages, checks their width and verifies the collision. -/
theorem framed_hash (base : Wire) (header : Encoding Header) (attack : MachineProfile) (δ : ℚ)
    (hard : BoundedSuccess structuredCollision (profileWithTape attack attack.tape) δ) :
    OpenSecurity.state_hash_advantage (FramedStateHash.wire base header) attack δ :=
  physical_reduction base header attack δ hard

open FramedStateHash FoldProjectionMachine in
/-- For setup-key-bound evidence, the first field record also carries the key of a fitting
application under the sampled seed, including when the inner accumulator hash collides. -/
theorem framed_keyed_hash (base : Wire) (header : Encoding Header) (attack : MachineProfile) (δ : ℚ)
    (hard : BoundedSuccess keyedStructuredCollision (profileWithTape attack attack.tape) δ) :
    KeyedStateHash.state_hash_advantage (FramedStateHash.wire base header) attack δ :=
  keyed_physical_reduction base header attack δ hard

open FramedStateHash FoldProjectionMachine in
/-- The unkeyed structured Poseidon2 premise at the finite-table joint reporter's projected
budget forces its upper bound δ to be at least one for every application header encoding. -/
theorem framed_hash_joint_floor (depth : Nat) (wire : Wire) (attack : MachineProfile) (a : Application) (δ : ℚ)
    (bound : let p := TerminalReduction.jointProfile depth wire attack
      BoundedSuccess structuredCollision (profileWithTape p p.tape) δ) : 1 ≤ δ :=
  projected_joint_floor depth wire attack a δ bound

open FramedStateHash FoldProjectionMachine in
/-- A post-setup adversary against the clear verifier has missing-history probability at most
δhash + δsis under the two primitive bounds at the displayed reporter budget. The hash game
checks that some fitting application derives the first record’s key from the sampled seed.
The Module-SIS game uses the seed-derived 17-row key at the chain norm. The verifier caps the accepted history at 64 steps. -/
theorem keyed_framed_history_recovery (depth : Nat) (base : Wire) (app : Encoding Application) (header : Encoding Header)
    (attack : MachineProfile) (δhash δsis : ℚ) :
    let wire := evidenceWire base app header
    let reporter := TerminalReduction.jointProfile (min depth 64) wire attack
    let primitive := profileWithTape reporter reporter.tape
    BoundedSuccess keyedStructuredCollision primitive δhash →
    BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS) primitive δsis →
    OpenSecurity.adaptive_ivc depth wire attack (TerminalReduction.extractProfile (min depth 64) wire attack) (δhash + δsis) :=
  keyed_framed_history depth base app header attack δhash δsis

open FramedStateHash FoldProjectionMachine in
/-- For any fitting application, the projected finite-table budget used for clear-history
recovery admits a full seed-indexed table for each primitive. Each advantage bound is at
least one, at every declared depth and for every attacker profile. -/
theorem framed_history_budget_limit (depth : Nat) (wire : Wire) (attack : MachineProfile)
    (a : Application) (δhash δsis : ℚ) :
    let p := TerminalReduction.jointProfile depth wire attack
    let q := profileWithTape p p.tape
    (BoundedSuccess keyedStructuredCollision q δhash → 1 ≤ δhash) ∧
    (BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS) q δsis → 1 ≤ δsis) :=
  SeedTableLimit.primitive_limits depth wire attack a δhash δsis

open FramedStateHash FoldProjectionMachine CompactKeyedHistory in
/-- If accepted claims with no valid reachable report from an admitted extractor have probability
at most ε over all seeds and tapes, the clear-history loss is at most ε + δhash + δsis. The two
primitive reporters replay that extractor on the same joint distribution of tapes. -/
theorem compact_keyed_history (depth : Nat) (base : Wire) (app : Encoding Application) (header : Encoding Header)
    (attack ext : MachineProfile) (ε δhash δsis : ℚ) :
    let wire := evidenceWire base app header
    let reporter := CompactReporter.Repack.profile ext 257 (attack.tape.eval 256)
    let primitive := profileWithTape reporter reporter.tape
    (∀ (a : Nat → Nat) (A : Run a), attack.Admits a A → ∃ (e : Nat → Nat) (E : Run e),
      ext.Admits e E ∧ advantage 32 (missingReport wire depth) A E ≤ ε) →
    BoundedSuccess keyedStructuredCollision primitive δhash →
    BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS) primitive δsis →
    OpenSecurity.adaptive_ivc depth wire attack ext (ε + δhash + δsis) :=
  recovery depth base app header attack ext ε δhash δsis

open FoldProjectionMachine in
/-- Finite control charged to each projected reporter when the attack has at most k tape bits
on the 256-bit setup input. The extractor's own control is included. -/
theorem compact_history_reporter_control (ext : MachineProfile) (k : Nat) :
    let reporter := CompactReporter.Repack.profile ext 257 k
    (profileWithTape reporter reporter.tape).control = 2*(ext.control + 2*k + 274)+6 :=
  CompactKeyedHistory.primitive_control ext k

open FramedStateHash FoldProjectionMachine in
/-- An evidence reduction with the stated reporter budgets gives witnesses-only history recovery.
The two hardness assumptions charge copying the canonical Poseidon2 field records and the seeded
rank-17 Module-SIS vector at their respective projected machine profiles. -/
theorem framed_history_recovery (depth : Nat) (base : Wire) (app : Encoding Application) (header : Encoding Header)
    (attack extract hashReport sisReport : MachineProfile) (ε δhash δsis : ℚ)
    (reduce : EvidenceReduction depth (evidenceWire base app header) attack extract hashReport sisReport ε)
    (hash : BoundedSuccess structuredCollision (profileWithTape hashReport hashReport.tape) δhash)
    (sis : BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS) (profileWithTape sisReport sisReport.tape) δsis) :
    OpenSecurity.adaptive_ivc depth (evidenceWire base app header) attack extract (depth * ε + δhash + δsis) :=
  framed_history depth base app header attack extract hashReport sisReport ε δhash δsis reduce hash sis

/-- On this canonical framed evidence wire, every successful output needs at least 254,849
bits. The bound charges the attacker's expected output capacity on a 256-bit seed. -/
theorem state_hash_output_budget (base : Wire) (header : Encoding FramedStateHash.Header) (p : MachineProfile) :
    OpenSecurity.state_hash_advantage (FramedStateHash.wire base header) p ((meanOutputBudget p 256 : ℚ) / 254849) :=
  FramedStateHash.output_budget base header p

/-- If the profile admits every hardwired string of the indicated length, the framed A2
advantage is one. The same evidence satisfies the event for every setup seed. -/
theorem state_hash_hardwiring_limit (base : Wire) (header : Encoding FramedStateHash.Header) (a : Application)
    (p : MachineProfile) (δ : ℚ) (constants : ∀ bs : List Bool,
      bs.length = FramedStateHash.evidenceWidth header a → p.Admits (fun _ => 0) (fun _ _ => bs))
    (bound : OpenSecurity.state_hash_advantage (FramedStateHash.wire base header) p δ) : 1 ≤ δ :=
  FramedStateHash.necessary_budget base header a p δ constants bound

/-- Every upper bound for framed A2 is at least one when the budget permits fourteen control
units plus one per evidence bit and input length plus two transitions. The tape can be empty. -/
theorem state_hash_profile_limit (base : Wire) (header : Encoding FramedStateHash.Header)
    (a : Application) (p : MachineProfile) (δ : ℚ) (space : FramedStateHash.evidenceWidth header a + 14 ≤ p.control)
    (time : ∀ n, n+2 ≤ p.time.eval n) (bound : OpenSecurity.state_hash_advantage (FramedStateHash.wire base header) p δ) : 1 ≤ δ :=
  FramedStateHash.full_advantage base header a p δ space time bound

/-- On the framed A2 wire the verdict on fixed bytes is identical for all setup seeds.
The adversary still sees the sampled seed and can use it to choose the bytes. -/
theorem framed_state_hash_seed (base : Wire) (header : Encoding FramedStateHash.Header)
    (seed : List UInt8) (raw : List Bool) :
    collisionWins (FramedStateHash.wire base header) seed raw ↔ collisionWins (FramedStateHash.wire base header) [] raw :=
  FramedStateHash.collisionWins_seed_iff base header seed raw

/-- For the constant-output implementation, room for a winning frame and fourteen
additional control units is necessary and sufficient for success on every setup. -/
theorem state_hash_constant_threshold (base : Wire) (header : Encoding FramedStateHash.Header) (p : MachineProfile)
    (time : ∀ n, n+2 ≤ p.time.eval n) :
    (∃ raw : List Bool, raw.length+14 ≤ p.control ∧ p.Admits (fun _ => 0) (fun _ _ => raw) ∧
      evidenceChance (bits := fun _ => 0) 32 (fun _ _ => raw) (collisionWins (FramedStateHash.wire base header)) = 1) ↔
      ∃ a, FramedStateHash.evidenceWidth header a + 14 ≤ p.control :=
  FramedStateHash.constant_reporter_iff base header p time

/-- The application can be discarded from every successful Module-SIS output. The hardness
hypothesis uses the DR-011 seeded key at the chain bound and the canonical vector encoding. -/
theorem msis (wire : Wire) (attack primitive : MachineProfile) (δ : ℚ)
    (cost : ProjectedWithin (vectorOutput wire) attack primitive)
    (hard : BoundedSuccess (keySolutionWins 17 (2 ^ 19) Params.v1.chainMSIS) primitive δ) :
    OpenSecurity.msis_advantage wire attack δ :=
  applicationMSIS_of_seededKey wire attack primitive δ cost hard

/-- For a framed application and a canonical ring vector, the A3 reduction has a checked machine
cost on every attacker output. Its remaining hypothesis is the seeded Module-SIS success bound. -/
theorem framed_msis (base : Wire) (app : Encoding Application) (attack : MachineProfile) (δ : ℚ)
    (hard : BoundedSuccess (keySolutionWins 17 (2 ^ 19) Params.v1.chainMSIS)
      (FoldProjectionMachine.profileWithTape attack attack.tape) δ) :
    OpenSecurity.msis_advantage (FramedMSIS.wire base app) attack δ :=
  FramedMSIS.bounded base app attack δ hard

/-- Adding one fixed application header preserves the seeded witness verdict on every output,
including a malformed vector. -/
theorem msis_fixed_frame (base : Wire) (app : Encoding Application) (a : Application) (seed : List UInt8) (out : List Bool) :
    solutionWins (FramedMSIS.wire base app) seed (FoldProjectionMachine.frame (app.encode a) out) ↔
      keySolutionWins 17 (2^19) Params.v1.chainMSIS seed out :=
  FramedMSIS.fixed_frame base app a seed out

/-- A framed hardness bound also covers direct seeded solvers. Wrapping a fixed application
adds one transition, two control units per header bit and three more control units. -/
theorem framed_msis_converse (base : Wire) (app : Encoding Application) (a : Application) (p : MachineProfile) (δ : ℚ)
    (hard : OpenSecurity.msis_advantage (FramedMSIS.wire base app)
      (PrefixOutput.profile p (2*(app.encode a).length+1)) δ) :
    BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS) p δ :=
  FramedMSIS.primitive_bound base app a p δ hard

theorem msis_framed_work (base : Wire) (app : Encoding Application) (a : Application)
    (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    SeededWork.minimum (solutionWins (FramedMSIS.wire base app)) fits target ≤
      SeededWork.minimum (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
        (fun w p => fits w (PrefixOutput.profile p (2*(app.encode a).length+1))) target :=
  FramedMSIS.framed_work base app a fits target

theorem msis_primitive_work (base : Wire) (app : Encoding Application)
    (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    SeededWork.minimum (keySolutionWins 17 (2^19) Params.v1.chainMSIS) fits target ≤
      SeededWork.minimum (solutionWins (FramedMSIS.wire base app))
        (fun w p => fits w (FoldProjectionMachine.profileWithTape p p.tape)) target :=
  FramedMSIS.primitive_work base app fits target

theorem msis_work_output_floor (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    (⨅ w : {w : ℕ // ∃ p, fits w p ∧ target * 2^31 ≤ (meanOutputBudget p 256 : ℚ)}, (w.val : ℕ∞)) ≤
      SeededWork.minimum (keySolutionWins 17 (2^19) Params.v1.chainMSIS) fits target :=
  seeded_work_floor fits target

/-- A successful framed v1 solver emits at least 2³¹ + 1 bits. Its expected output capacity
on a 256-bit seed bounds its success without a hardness assumption. -/
theorem msis_output_budget (base : Wire) (app : Encoding Application) (p : MachineProfile) :
    OpenSecurity.msis_advantage (FramedMSIS.wire base app) p
      ((meanOutputBudget p 256 : ℚ) / 2147483649) :=
  FramedMSIS.output_budget base app p

/-- A profile whose maximum output on every tape is below the framed collision evidence
length has zero success, independently of a primitive hardness estimate. -/
theorem state_hash_zero (base : Wire) (header : Encoding FramedStateHash.Header) (p : MachineProfile)
    (short : OutputSupport.cap p < 254849) :
    OpenSecurity.state_hash_advantage (FramedStateHash.wire base header) p 0 :=
  state_hash_cutoff base header p short

/-- On the framed A3 wire, a successful solver must emit a complete ring vector. -/
theorem msis_zero (base : Wire) (app : Encoding Application) (p : MachineProfile)
    (short : OutputSupport.cap p < 2147483649) :
    OpenSecurity.msis_advantage (FramedMSIS.wire base app) p 0 :=
  msis_cutoff base app p short

/-- A pre-setup table with room for one valid solution per seed has success one
on the specified application. Its budget includes the largest encoded evidence width. -/
theorem msis_table_limit (wire : Wire) (a : Application) (δ : ℚ)
    (hard : OpenSecurity.msis_advantage wire (TerminalTable.profile 257 (FixedSetupEvidenceLimit.evidenceWidth wire a) 0) δ) :
    1 ≤ δ :=
  FixedSetupEvidenceLimit.table_limit wire a δ hard

/-- If the history reporter can hold the per-seed solution table, its Module-SIS
advantage bound must be at least one. -/
theorem history_reporter_msis_limit (depth : ℕ) (wire : Wire) (attack : MachineProfile) (a : Application) (δ : ℚ)
    (fits : FixedSetupEvidenceLimit.evidenceWidth wire a ≤ TerminalReduction.bound depth wire attack)
    (hard : OpenSecurity.msis_advantage wire (TerminalReduction.jointProfile depth wire attack) δ) : 1 ≤ δ :=
  FixedSetupEvidenceLimit.joint_limit depth wire attack a δ fits hard

/-- LatticeFold+ §2.3, Definition 2.2 tests strict coefficient shortness. For any rank-17
v1 matrix, the equivalent strict bound is 2²⁴ + 1. -/
theorem msis_strict_kernel (A : Matrix (Fin 17) (Fin (2^19)) (Math.NegaQ Params.v1Modulus 64))
    (v : Fin (2^19) → Math.NegaQ Params.v1Modulus 64) :
    Relations.IsMSISSolution (Math.negaNorm Params.v1Modulus 64) A Params.v1.chainMSIS v ↔
      v ≠ 0 ∧ A.mulVec v = 0 ∧ ∀ i j,
        (Math.Nega.cf (ZMod Params.v1Modulus) 64 (v i) j).valMinAbs.natAbs < 2^24 + 1 :=
  ModuleSISCoefficients.strict_kernel A v

open ModuleSISCoefficients in
/-- A winning canonical rank-17 report for this seed lifts to a nonzero integer vector in the
negacyclic coefficient kernel with squared Euclidean norm at most 2⁷³. The matrix is indexed
by column then row as in Paper 2, Definition 10.1. The implication preserves the DR-011 key. -/
theorem msis_coefficient_report (seed : List UInt8) (out : List Bool)
    (wins : keySolutionWins 17 (2^19) Params.v1.chainMSIS seed out) :
    ∃ v : SeededKernelCoverage.Vector, (readOctets out).bind (Exec.RqC.decodeVec (2^19)) = some v ∧
      lift v ≠ 0 ∧
      (∀ k, ∑ i, polynomial (fun j => (lift v i j : ZMod Params.v1Modulus)) * polynomial (matrix seed i k) = 0) ∧
      (∑ i, ∑ j, lift v i j ^ 2 : ℤ) ≤ 2^73 :=
  report seed out wins

/-- Paper 2, Theorem 10.2 uses `cMod = 256` (formal-math 487d5598,
`proof/QLStatement/P02/Text/One.lean`). The v1 parameters satisfy its modulus hypothesis. -/
theorem msis_reduction_modulus : let n : ℝ := ((64 * 17 : ℕ) : ℝ)
    256 * Real.sqrt (2^73) * Real.sqrt (n * Real.logb 2 n) ≤ (Params.v1Modulus : ℝ) :=
  ModuleSISCoefficients.reduction_modulus

/-- Adaptive success is at most the fraction of real DR-011 seeds whose key has a
valid solution among the vectors decoded from strings within the profile’s output cap. -/
theorem msis_seed_coverage (wire : Wire) (p : MachineProfile) :
    OpenSecurity.msis_advantage wire p (SeededKernelCoverage.fraction (SeededKernelCoverage.candidates wire p)) :=
  SeededKernelCoverage.bounded wire p

open Exec.IVC.UniformKernelBound in
/-- For a family fixed before the unrestricted uniform matrix is sampled, a matrix with 17 rows
annihilates some member with probability at most the number of nonzero candidates divided by q¹⁷. -/
theorem msis_uniform_family {n : ℕ} (s : Finset (Vector n)) (nz : ∀ v ∈ s, v ≠ 0) :
    Compression.Lib.density (familyAnnihilators s) ≤ s.card / (Params.v1Modulus : ℝ)^17 :=
  family_density_le s nz

/-- Moving the family bound to seed-derived matrices costs the excess probability of
that same kernel event under the deployed key derivation. -/
theorem msis_seed_comparison (s : Finset SeededKernelCoverage.Vector) :
    (SeededKernelCoverage.fraction s : ℝ) ≤ (SeededKernelCoverage.eligible s).card / (Params.v1Modulus : ℝ)^17 +
      SeededKernelCoverage.excess s :=
  SeededKernelCoverage.comparison s

open Exec.IVC.UniformKernelBound in
/-- The two degree-32 factors of the v1 ring give a uniform-matrix bound of M/q⁵⁴⁴
for any family of M nonzero vectors fixed before setup. -/
theorem msis_uniform_ring_family {n : ℕ} (s : Finset (Vector n)) (nonzero : ∀ v ∈ s, v ≠ 0) :
    Compression.Lib.density (familyAnnihilators s) ≤ s.card / (Params.v1Modulus : ℝ)^544 :=
  Exec.IVC.UniformKernelHalf.family_density_le s nonzero

open Exec.IVC.UniformKernelBound in
/-- Every nonzero v1 vector within the chain norm bound has a unit coordinate. Exactly a
q⁻¹⁰⁸⁸ fraction of full uniform matrices annihilate that fixed vector. -/
theorem msis_uniform_short_vector {n : ℕ} (v : Vector n) (nonzero : v ≠ 0)
    (short : (Math.negaNorm Params.v1Modulus 64).vecNorm v ≤ Params.v1.chainMSIS) :
    Compression.Lib.density (annihilators v) = 1 / (Params.v1Modulus : ℝ)^1088 :=
  Exec.IVC.UniformKernelUnits.short_density_eq v nonzero short

/-- For a fixed family, the real coverage is bounded by its eligible candidate count
divided by q¹⁰⁸⁸ plus its excess coverage under DR-011. -/
theorem msis_short_seed_comparison (s : Finset SeededKernelCoverage.Vector) :
    (SeededKernelCoverage.fraction s : ℝ) ≤ (SeededKernelCoverage.eligible s).card / (Params.v1Modulus : ℝ)^1088 +
      SeededKernelCoverage.excess s :=
  SeededKernelCoverage.short_comparison s

open Exec.IVC Exec.IVC.UniformKernelBound Finset in
open scoped Exec.IVC.UniformKernelBound BigOperators in
/-- At any public seed, the first deployed matrix entry can be recomputed exactly.
An independent uniform matrix matches that same 64-coefficient ring element with probability q⁻⁶⁴. -/
theorem msis_public_seed_entry (seed : List UInt8) :
    (Matrix.map (Exec.deriveKey Params.v1Modulus 64 17 (2^19) seed) Exec.RqC.toRq) 0 0 =
        SeededKeyEntryComparison.entry seed ∧
      (𝔼 A : Key (2^19), if A 0 0 = SeededKeyEntryComparison.entry seed then (1 : ℝ) else 0) =
        1 / (Params.v1Modulus : ℝ)^64 :=
  SeededKeyEntryComparison.comparison seed

/-- A machine that can return one complete framed vector can cover a preselected
32-byte seed. Its code is fixed before the seed draw and it uses zero private bits. -/
theorem msis_single_seed_floor (base : Wire) (app : Encoding Application) (a : Application) (δ : ℚ)
    (hard : OpenSecurity.msis_advantage (FramedMSIS.wire base app)
      (ConstantOutput.profile (SeededKernelConstant.width app a)) δ) : 1 / (2:ℚ)^256 ≤ δ :=
  SeededKernelConstant.limit base app a δ hard

/-- Storing one short solution per n-byte prefix covers at least one complete seed per prefix.
Finite control pays for the table and its framed outputs. There are no private coins. -/
theorem msis_seed_prefix_floor (base : Wire) (app : Encoding Application) (a : Application)
    (n : ℕ) (within : n ≤ 32) (δ : ℚ)
    (hard : OpenSecurity.msis_advantage (FramedMSIS.wire base app)
      (SeededPrefixLimit.budget (SeededKernelConstant.width app a) n) δ) :
    (256 : ℚ)^n / 2^256 ≤ δ :=
  SeededPrefixLimit.bound base app a n within δ hard

open Exec.IVC.UniformKernelBound in
/-- Some fixed family of at most 2²⁵⁶ candidates covers every DR-011 seed. The same
eligible family covers at most 2²⁵⁶/q¹⁰⁸⁸ of full uniform matrices. -/
theorem msis_seed_family_separation :
    ∃ s : Finset SeededKernelCoverage.Vector, s.card ≤ 2^256 ∧ SeededKernelCoverage.fraction s = 1 ∧
      Compression.Lib.density (familyAnnihilators (SeededKernelCoverage.eligible s)) ≤
        (2:ℝ)^256 / (Params.v1Modulus : ℝ)^1088 :=
  SeededKernelCoverage.full_separation

/-- Q adaptive ideal-function queries followed by checking the two selected messages.
Repeated inputs reuse their cached digest. Each fresh digest has four uniform field words. -/
theorem state_hash_ideal_queries
    (A : RoK.OracleComp StateHashIdeal.Message StateHashIdeal.Digest (Option StateHashIdeal.Pair))
    (Q : ℕ) (bounded : A.QueryBound Q) (s : Compression.Game.Strategy Bool) :
    Compression.Game.prob s (StateHashIdeal.checked A) (· = true) ≤
      ((Q : ℝ)+2)*(Q+1)/(2*(Params.v1Modulus : ℝ)^4) :=
  StateHashIdeal.checked_bound A Q bounded s

/-- Sampling a full uniform function before the adversary runs gives the same success
probability as drawing and caching replies, including both checks on the final pair. -/
theorem state_hash_uniform_table (A : RoK.OracleComp StateHashIdeal.Message StateHashIdeal.Digest (Option StateHashIdeal.Pair))
    (s : Compression.Game.Strategy Bool) :
    Compression.Game.chance (StateHashTable.Wins A) = Compression.Game.prob s (StateHashIdeal.checked A) (· = true) :=
  StateHashTable.checked_law A s

/-- Some distinct 17-word messages agree under the deployed state tag. On the same fixed
pair the collision probability for a full uniform function table is exactly 1/q⁴. -/
theorem state_hash_fixed_pair (a : Application) :
    ∃ x y : StateHashComparison.StateMessage, x ≠ y ∧
      Exec.Duplex.hash Exec.Duplex.v1 HashDomain.state.tag (List.ofFn x) 4 =
        Exec.Duplex.hash Exec.Duplex.v1 HashDomain.state.tag (List.ofFn y) 4 ∧
      Compression.Game.chance (fun f : StateHashComparison.StateMessage → Fin 4 → Fin Params.v1Modulus => f x = f y) =
        1 / (Params.v1Modulus : ℝ)^4 :=
  StateHashComparison.fixed_pair a

/-- With independent uniform 64-bit words at every DR-011 entry, the probability that
some entry uses the default coefficient at least once is below 2⁻¹¹³². -/
theorem msis_ideal_sampler_padding :
    Exec.IdealDR011.uniformMass Exec.IdealDR011.matrixShort < 1 / (2^1132 : ℚ) :=
  Exec.IdealDR011.matrixShort_lt_two_neg1132

/-- Under a uniformly sampled oracle on fixed-width byte inputs, the streams for all DR-011
seed, row and column queries have the joint law of an independent table of 84-word streams. -/
theorem msis_ideal_oracle_queries
    (event : (Exec.IdealDR011.SetupSeed × Exec.IdealDR011.Entry → Exec.IdealDR011.Stream) → Prop) :
    Exec.IdealDR011.eventMass (fun oracle : Exec.IdealDR011.OracleInput → Exec.IdealDR011.Stream =>
      event (fun p : Exec.IdealDR011.SetupSeed × Exec.IdealDR011.Entry => oracle (Exec.IdealDR011.oracleInput p.1 p.2))) =
      Exec.IdealDR011.eventMass event :=
  Exec.IdealDR011.oracle_setup_mass event

/-- For each fixed public seed, replacing the ideal-oracle DR-011 key by uniform coefficients
changes the probability of any full-matrix event by less than the padding bound. -/
theorem msis_ideal_oracle_key (seed : Exec.IdealDR011.SetupSeed) (event : Exec.IdealDR011.KeyCoefficients → Prop) :
    |Exec.IdealDR011.eventMass (fun oracle : Exec.IdealDR011.OracleInput → Exec.IdealDR011.Stream =>
      event (Exec.IdealDR011.sample (oracle ∘ Exec.IdealDR011.oracleInput seed))) - Exec.IdealDR011.eventMass event| <
      1 / (2^1132 : ℚ) :=
  Exec.IdealDR011.oracle_sampler_error seed event

open SeededKernelCoverage in
/-- The deployed A3 bound charges the eligible family size, ideal sampling loss and the
excess probability of that same family under the actual seeded SHAKE derivation. -/
theorem msis_word_budget (wire : Wire) (p : MachineProfile) (δ target : ℚ)
    (discrepancy : WordDiscrepancy (candidates wire p) δ)
    (fits : uniformFamilyBound (candidates wire p) + (paddingCap : ℝ) + (δ : ℝ) ≤ (target : ℝ)) :
    OpenSecurity.msis_advantage wire p target :=
  bounded_of_word_discrepancy wire p δ target discrepancy fits

open SeededKernelCoverage in
/-- A family fixed for this attacker may be smaller than the family of all encodable vectors.
It must cover the successful outputs across all setup seeds and private tapes. -/
theorem msis_word_family (wire : Wire) (s : Finset SeededKernelCoverage.Vector) {bits : ℕ → ℕ}
    (A : Run bits)
    (covers : ∀ (z : OutputSupport.Seed) (r : Fin (bits (seedBits (List.ofFn z)).length) → Bool)
      (a : Application) (v : SeededKernelCoverage.Vector),
      (wire.solution (List.ofFn z)).decode (A (seedBits (List.ofFn z)) r) = some ⟨a,v⟩ →
      valid (List.ofFn z) v → v ∈ s)
    (δ target : ℚ) (discrepancy : WordDiscrepancy s δ)
    (fits : uniformFamilyBound s + (paddingCap : ℝ) + (δ : ℝ) ≤ (target : ℝ)) :
    evidenceChance 32 A (solutionWins wire) ≤ target :=
  success_of_word_discrepancy wire s A covers δ target discrepancy fits

/-- Once one complete framed vector fits, the profile-wide candidate family covers every
seed. This equality concerns the family used in the bound, prior to choosing any solver. -/
theorem msis_framed_candidate_coverage (base : Wire) (app : Encoding Application) (a : Application)
    (p : MachineProfile) (fits : SeededKernelConstant.width app a ≤ OutputSupport.cap p) :
    SeededKernelCoverage.fraction (SeededKernelCoverage.candidates (FramedMSIS.wire base app) p) = 1 :=
  SeededKernelConstant.framed_candidate_coverage base app a p fits

attribute [local irreducible] SeededKernelCoverage.allSeedUniformBound SeededKernelCoverage.paddingCap
  SeededKernelCoverage.seedFamily SeededKernelCoverage.WordDiscrepancy

open SeededKernelCoverage in
/-- For the family containing one selected short solution per seed, the one-sided
deployed-to-ideal discrepancy is at least the stated lower bound. -/
theorem msis_word_discrepancy_floor (δ : ℚ) (discrepancy : WordDiscrepancy (seedFamily Finset.univ) δ) :
    fraction (seedFamily Finset.univ) = 1 ∧ 1 - allSeedUniformBound - (paddingCap : ℝ) < (δ : ℝ) :=
  all_seed_word_limit δ discrepancy

/-- An averaged A2 or A3 bound controls the seed tail of this fixed admitted machine.
The set of seeds counted at the threshold depends on the machine. -/
theorem evidence_seed_conditioning (event : List UInt8 → List Bool → Prop) (p : MachineProfile)
    (δ τ : ℚ) (hard : BoundedSuccess event p δ) (positive : 0 < τ)
    (bits : ℕ → ℕ) (A : Run bits) (admitted : p.Admits bits A) :
    SeedConditionedEvidence.seedFraction A event τ ≤ δ / τ ∧
      ∀ z : OutputSupport.Seed, SeedConditionedEvidence.conditional A event z ≤ (2 : ℚ)^256 * δ :=
  SeedConditionedEvidence.budgeted_bounds event p δ τ hard positive bits A admitted

/-- For any preselected seed, a constant, zero-coin framed A3 reporter succeeds with probability
one over its tape at that seed. Its finite control stores the chosen evidence. -/
theorem msis_preselected_seed (base : Wire) (app : Encoding Application) (a : Application)
    (z : OutputSupport.Seed) :
    ∃ A : Run (fun _ => 0),
      (ConstantOutput.profile (SeededKernelConstant.width app a)).Admits (fun _ => 0) A ∧
      SeedConditionedEvidence.conditional A (solutionWins (FramedMSIS.wire base app)) z = 1 :=
  SeedConditionedEvidence.constant_for_seed base app a z


open KeyedAccumulatorBreak PhysicalBitProgram in
/-- Even without a `2^256` seed table, one fixed colliding `laneAccDigest` pair plus the
polytime DR-011 setup digest machine for a fixed fitting application achieves advantage 1
across all `2^256` seeds in `FramedStateHash.keyedStructuredCollision`, forcing `δhash ≥ 1`
in `compact_keyed_history` once the reporter profile admits that affine-time machine. -/
theorem keyed_structured_polytime_limit (a : Application) :
    ∃ cost : Cost, ∀ (p : MachineProfile) (δ : ℚ),
      cost.control ≤ p.control → (∀ n, cost.slope * n + cost.fixed ≤ p.time.eval n) →
      BoundedSuccess FramedStateHash.keyedStructuredCollision p δ → 1 ≤ δ :=
  structured_polytime_limit a

open KeyedAccumulatorBreak FramedStateHash PhysicalBitProgram in
/-- The same polytime accumulator-digest bypass achieves advantage 1 across all `2^256` seeds
in `KeyedStateHash.state_hash_advantage` on `FramedStateHash.wire base header`. -/
theorem keyed_hash_polytime_limit (base : Wire) (header : Encoding Header) (a : Application) :
    ∃ cost : Cost, ∀ (p : MachineProfile) (δ : ℚ),
      cost.control ≤ p.control → (∀ n, cost.slope * n + cost.fixed ≤ p.time.eval n) →
      KeyedStateHash.state_hash_advantage (FramedStateHash.wire base header) p δ → 1 ≤ δ :=
  keyed_wins_polytime_limit base header a

open KeyedAccumulatorBreak FramedStateHash in
/-- `keyedStructuredCollision` decomposes into the seed-keyed `.state` branch
(`words d.1 ≠ words d.2`) and the unkeyed `.accumulator` branch (`words d.1 = words d.2`). -/
theorem keyed_structured_branch_split (seed : List UInt8) (out : List Bool) :
    keyedStructuredCollision seed out ↔
      keyedStateBranchCollision seed out ∨ unkeyedAccumulatorBranch seed out :=
  keyedStructuredCollision_iff_branches seed out

open FramedStateHash KeyedAccumulatorBreak SplitStateHash in
/-- The affine-time colliding-accumulator bypass wins `keyedStructuredCollision` with probability 1
across all `2^256` seeds while achieving probability 0 on the seed-keyed `.state` branch
`keyedStateBranchCollision`. -/
theorem keyed_break_zero_on_state_branch (a : Application) :
    ∃ (cost : PhysicalBitProgram.Cost) (f : List Bool → List Bool),
      PhysicalBitProgram.At cost PhysicalBitProgram.raw PhysicalBitProgram.raw f ∧
      evidenceChance (bits := fun _ => 0) 32 (fun x _ => f x) keyedStructuredCollision = 1 ∧
      evidenceChance (bits := fun _ => 0) 32 (fun x _ => f x) keyedStateBranchCollision = 0 :=
  SplitStateHash.keyed_break_zero_on_state_branch a

open FramedStateHash FoldProjectionMachine CompactKeyedHistory KeyedAccumulatorBreak SplitStateHash in
/-- Clear-history recovery assumes bounds on missing reports and reached accumulator collisions
for one admitted extractor per attacker. The keyed state and seeded Module-SIS games use
the projected reporter budget. -/
theorem compact_split_keyed_history (depth : Nat) (base : Wire) (app : Encoding Application)
    (header : Encoding Header) (attack ext : MachineProfile) (ε δstate δacc δsis : ℚ) :
    let wire := evidenceWire base app header
    let reporter := CompactReporter.Repack.profile ext 257 (attack.tape.eval 256)
    let primitive := profileWithTape reporter reporter.tape
    (∀ (a : Nat → Nat) (A : Run a), attack.Admits a A → ∃ (e : Nat → Nat) (E : Run e),
      ext.Admits e E ∧ advantage 32 (missingReport wire depth) A E ≤ ε ∧
        advantage 32 (reachedAccumulatorCollision wire depth) A E ≤ δacc) →
    BoundedSuccess keyedStateBranchCollision primitive δstate →
    BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS) primitive δsis →
    OpenSecurity.adaptive_ivc depth wire attack ext (ε + δstate + δacc + δsis) :=
  compact_split_recovery depth base app header attack ext ε δstate δacc δsis

end ProtogaLattice.Claims.PrimitiveSecurity
