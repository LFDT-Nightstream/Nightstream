import ProtogaLattice.Proofs.Compression.Akita.Terminal.Fork.GroupDensity

/-! # Terminal suffixes, opening and extraction -/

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

open AkitaTerminalCheck AkitaTerminalReplay in
/-- Starting at a supplied level-seven predecessor and transcript cursor, the terminal reader
reaches EOF, checks both commitment digests, the response norm and the final source evaluation. -/
theorem kind15_akita_terminal_suffix (entry : AkitaTerminalReplay.Entrance)
    (runs : List AkitaTerminalReplay.Run) (runOffset budget : Nat) (r : AkitaTerminalCheck.Response)
    (ok : AkitaTerminalReplay.verify entry runs runOffset budget = some r) :
    AkitaTerminalReplay.finish entry runs runOffset = true ∧ r.remaining = [] ∧
      ∃ p A zs, eor entry = some p ∧ readResponse entry.predecessor.row p = some r ∧
        loadMatrix budget = some A ∧ payload r.zPayload = some zs ∧
        normSq zs ≤ 2417093711 ∧
        AkitaTerminalCheck.digest (bytes (eLast p r (ringZ zs))) = r.eDigest ∧
        AkitaTerminalCheck.digest ((List.ofFn (tLast entry.predecessor A r (ringZ zs))).flatMap bytes) =
          entry.predecessor.tDigest ∧
        traceEval p r (ringZ zs) = p.target :=
  AkitaTerminalReplay.verified_terminal entry runs runOffset budget r ok

open AkitaTerminalCheck AkitaTerminalReplay AkitaTerminalBinding in
/-- For two accepted terminal responses with the same carried T prefix, digest and signed challenges,
different decoded coefficients give either a collision in the final T digest or a short,
nonzero kernel vector for the registered eight-row terminal matrix. -/
theorem kind15_akita_terminal_binding (e e' : AkitaTerminalReplay.Entrance) (plan plan' : List AkitaTerminalReplay.Run)
    (offset offset' budget : Nat) (r r' : AkitaTerminalCheck.Response)
    (left : AkitaTerminalReplay.verify e plan offset budget = some r)
    (right : AkitaTerminalReplay.verify e' plan' offset' budget = some r')
    (samePrefix : e.predecessor.tPrefix = e'.predecessor.tPrefix)
    (tag : e.predecessor.tDigest = e'.predecessor.tDigest) (fixed : r.challenges = r'.challenges) :
    ∃ A xs ys, loadMatrix budget = some A ∧ payload r.zPayload = some xs ∧ payload r'.zPayload = some ys ∧
      (xs = ys ∨
      (tBytes e.predecessor A r (ringZ xs) ≠ tBytes e'.predecessor A r' (ringZ ys) ∧
        AkitaTerminalCheck.digest (tBytes e.predecessor A r (ringZ xs)) =
          AkitaTerminalCheck.digest (tBytes e'.predecessor A r' (ringZ ys))) ∨
      let d := List.zipWith (·-·) xs ys
      d.length = zCoordinateCount ∧ normSq d ≤ 4 * normLimit ∧ ringZ d ≠ 0 ∧
        ∀ i, matVec A (ringZ d) i = 0) :=
  AkitaTerminalBinding.verified_binding e e' plan plan' offset offset' budget r r' left right samePrefix tag fixed

open AkitaTerminalCheck AkitaTerminalReplay AkitaTerminalFork AkitaTerminalBinding in
/-- Akita Proposition 10.29 source equation for one checked coordinate fork. The native sampler guarantees a unit difference. -/
theorem kind15_akita_terminal_fork (e e' : AkitaTerminalReplay.Entrance) (plan plan' : List AkitaTerminalReplay.Run) (offset offset' budget : Nat)
    (p p' : Prepared) (r r' : AkitaTerminalCheck.Response) (k : Fin 5)
    (left : AkitaTerminalReplay.verify e plan offset budget = some r) (right : AkitaTerminalReplay.verify e' plan' offset' budget = some r')
    (prepared : eor e = some p) (prepared' : eor e' = some p') (pos : p.position = p'.position)
    (sameT : e.predecessor.tPrefix = e'.predecessor.tPrefix) (tagT : e.predecessor.tDigest = e'.predecessor.tDigest)
    (sameE : r.ePrefix = r'.ePrefix) (tagE : r.eDigest = r'.eDigest)
    (siblings : ∀ i, i ≠ k → r.challenges i = r'.challenges i)
    (different : r.challenges k ≠ r'.challenges k) :
    ∃ A xs ys, loadMatrix budget = some A ∧ payload r.zPayload = some xs ∧ payload r'.zPayload = some ys ∧
      (collision (tBytes e.predecessor A r (ringZ xs)) (tBytes e'.predecessor A r' (ringZ ys)) ∨
      collision (bytes (eLast p r (ringZ xs))) (bytes (eLast p' r' (ringZ ys))) ∨
      let s := source (r.challenges k - r'.challenges k) (ringZ xs) (ringZ ys)
      (∀ i, matVec A s i = fullT e.predecessor A r (ringZ xs) i k) ∧
        eTarget p s = fullE p r (ringZ xs) k) :=
  AkitaTerminalFork.verified_fork e e' plan plan' offset offset' budget p p' r r' k left right prepared prepared' pos sameT tagT sameE tagE siblings different

open AkitaTerminalCheck AkitaTerminalComparison AkitaTerminalEnergy in
/-- Two checked coordinate forks of the same carried T block produce identical openings, a tagged
digest collision, or a nonzero terminal matrix kernel vector within both stated radii. -/
theorem kind15_akita_terminal_comparison (f g : Siblings) (budget : Nat) (k : Fin 5)
    (first : f.Checked budget k) (second : g.Checked budget k)
    (sameT : f.left.pre.tPrefix = g.left.pre.tPrefix) (tagT : f.left.pre.tDigest = g.left.pre.tDigest) :
    ∃ A, loadMatrix budget = some A ∧
      (f.digestCollision A ∨ g.digestCollision A ∨ AkitaTerminalFork.collision (f.left.t A) (g.left.t A) ∨
        f.block k = g.block k ∨
        f.cleared g k ≠ 0 ∧ (∀ i, matVec A (f.cleared g k) i = 0) ∧
          AkitaTerminalComparison.model.vecNorm (f.cleared g k) ≤ 13893632 ∧ vectorEnergy (f.cleared g k) ≤ 64*53^2*normLimit) :=
  AkitaTerminalEnergy.verified_radii f g budget k first second sameT tagT

open AkitaTerminalCheck AkitaTerminalComparison AkitaTerminalEnergy in
/-- Disagreements between two checked terminal coordinate forks reduce to tagged digest collisions
or a nonzero matrix kernel vector inside the registered squared Euclidean radius. -/
theorem kind15_akita_terminal_registered_radius (f g : Siblings) (budget : Nat) (k : Fin 5)
    (first : f.Checked budget k) (second : g.Checked budget k)
    (sameT : f.left.pre.tPrefix = g.left.pre.tPrefix) (tagT : f.left.pre.tDigest = g.left.pre.tDigest) :
    ∃ A, loadMatrix budget = some A ∧
      (f.digestCollision A ∨ g.digestCollision A ∨ AkitaTerminalFork.collision (f.left.t A) (g.left.t A) ∨
        f.block k = g.block k ∨
        f.cleared g k ≠ 0 ∧ (∀ i, matVec A (f.cleared g k) i = 0) ∧
          vectorEnergy (f.cleared g k) ≤ 61877599001600 ∧ 61877599001600 ≤ AkitaRegisteredRadius.collisionLimit) :=
  AkitaRegisteredRadius.verified f g budget k first second sameT tagT

open AkitaTerminalCheck AkitaTerminalFork AkitaTerminalSources in
/-- Five accepted coordinate forks with common carried data yield simultaneous terminal source
openings whose evaluations satisfy the checked trace, or a collision in their tagged digests. -/
theorem kind15_akita_terminal_source_blocks (f : AkitaTerminalSources.Family) (budget : Nat) (ok : ∀ k, (f k).Checked budget k) (shared : AkitaTerminalSources.Shared f) :
    ∃ A, loadMatrix budget = some A ∧ (familyCollision f A ∨
      (∀ k i, matVec A ((f k).block k) i = fullT (anchor f).pre A (anchor f).reply (anchor f).z i k) ∧
      (∀ k, eTarget (anchor f).prepared ((f k).block k) = fullE (anchor f).prepared (anchor f).reply (anchor f).z k) ∧
      sourceTrace (anchor f).prepared (fun k => (f k).block k) = (anchor f).prepared.target) :=
  AkitaTerminalSources.common_openings f budget ok shared

open AkitaTerminalCheck AkitaTerminalSources AkitaTensorSources in
/-- Across checked tensor leaves with the same predecessor commitment, one set of terminal
source blocks satisfies each leaf’s own trace and evaluations unless the family yields a
tagged digest collision or a kernel vector within the registered terminal radius. -/
theorem kind15_akita_tensor_source_binding {ι : Type*} (base : ι) (leaves : ι → AkitaTerminalSources.Family) (budget : Nat)
    (checked : ∀ l k, (leaves l k).Checked budget k) (shared : ∀ l, AkitaTerminalSources.Shared (leaves l))
    (fixedT : ∀ l, (anchor (leaves l)).pre.tPrefix = (anchor (leaves base)).pre.tPrefix)
    (tagT : ∀ l, (anchor (leaves l)).pre.tDigest = (anchor (leaves base)).pre.tDigest) :
    ∃ A, loadMatrix budget = some A ∧ (
      (∃ l, familyCollision (leaves l) A) ∨
      (∃ l k, AkitaTerminalFork.collision ((leaves l k).left.t A) ((leaves base k).left.t A)) ∨
      (∃ l k, kernelAt A ((leaves l k).cleared (leaves base k) k)) ∨
      ∀ l, opensAt (leaves l) A (fun k => (leaves base k).block k)) :=
  AkitaTensorSources.consistent base leaves budget checked shared fixedT tagT

open AkitaTerminalReplay AkitaTerminalCheck AkitaTerminalPacking in
/-- The terminal EOR replay reads the partial openings, nonce and sixteen sumcheck rounds.
Its packed source trace evaluates the five source blocks at those decoded challenges. -/
theorem kind15_akita_terminal_scalar_evaluation (entry : Entrance) (p : Prepared) (ok : eor entry = some p) :
    ∃ x tail, ∃ (r : ScalarReplay), entry.predecessor.openingPoint = x :: tail ∧ tail.length = 16 ∧
      r.ReadFrom entry ∧ AkitaRecursiveExtension.interp x (r.parts 0) (r.parts 1) = entry.opening ∧
      r.point.length = 16 ∧ p.target = AkitaStageThree.finish
        (r.trace.rounds.map fun t => (t.body,t.challenge)) r.input ∧
      ∀ blocks, AkitaTerminalSources.sourceTrace p blocks =
        AkitaRecursiveExtension.factor tail r.eta r.point * blockEvaluation r.point blocks :=
  AkitaTerminalPacking.replay_evaluation entry p ok

open AkitaTerminalInterpolation AkitaTerminalSources AkitaTensorSources AkitaScalarTree AkitaTerminalCheck
  CompressedArgument RoK in
/-- Three scalar children per sumcheck round and five checked coordinate forks at each leaf
give the cube sum of the EOR factor times the terminal source polynomial, a tagged digest collision, or a short
terminal matrix kernel vector. The supplied tree fixes the body at each shared prefix. -/
theorem kind15_akita_terminal_scalar_tree (T : ChallengeTree E 16) (s : Strategy 16) (leaves : Path T → Family)
    (base : Path T) (tail : Fin 16 → E) (eta input : E) (budget : Nat)
    (branches : Branches T s leaves tail eta input)
    (checked : ∀ l k, (leaves l k).Checked budget k) (shared : ∀ l, Shared (leaves l))
    (fixedT : ∀ l, (anchor (leaves l)).pre.tPrefix = (anchor (leaves base)).pre.tPrefix)
    (tagT : ∀ l, (anchor (leaves l)).pre.tDigest = (anchor (leaves base)).pre.tDigest) :
    ∃ A, loadMatrix budget = some A ∧ (
      (∃ l, familyCollision (leaves l) A) ∨
      (∃ l k, AkitaTerminalFork.collision ((leaves l k).left.t A) ((leaves base k).left.t A)) ∨
      (∃ l k, kernelAt A ((leaves l k).cleared (leaves base k) k)) ∨
      input = cubeSum (integrand tail eta (fun k => (leaves base k).block k))) :=
  AkitaTerminalInterpolation.verified T s leaves base tail eta input budget branches checked shared fixedT tagT

open AkitaTerminalColumns AkitaTerminalSources AkitaTensorSources AkitaScalarTree AkitaTerminalCheck
  CompressedArgument RoK in
/-- With two distinct row challenges, checked scalar trees and a common carried commitment,
the base-field table of the five source blocks evaluates to both submitted partials and the
incoming value, unless the descendants yield a tagged digest collision or a short terminal kernel vector. -/
theorem kind15_akita_terminal_incoming_opening (T : Bool → ChallengeTree E 16) (s : Bool → Strategy 16) (leaves : Forest T → Family)
    (base : Forest T) (tail : Fin 16 → E) (eta : Bool → E) (x a b value : E) (budget : Nat)
    (fork : Fork T s leaves tail eta x a b value)
    (checked : ∀ l k, (leaves l k).Checked budget k) (shared : ∀ l, Shared (leaves l))
    (fixedT : ∀ l, (anchor (leaves l)).pre.tPrefix = (anchor (leaves base)).pre.tPrefix)
    (tagT : ∀ l, (anchor (leaves l)).pre.tDigest = (anchor (leaves base)).pre.tDigest) :
    ∃ A, loadMatrix budget = some A ∧ (
      (∃ l, familyCollision (leaves l) A) ∨
      (∃ l k, AkitaTerminalFork.collision ((leaves l k).left.t A) ((leaves base k).left.t A)) ∨
      (∃ l k, kernelAt A ((leaves l k).cleared (leaves base k) k)) ∨
      Authenticates (fun k => (leaves base k).block k) tail x a b value) :=
  AkitaTerminalColumns.verified T s leaves base tail eta x a b value budget fork checked shared fixedT tagT

open AkitaTerminalUniform AkitaTerminalColumns AkitaScalarTree AkitaTerminalCheck AkitaRecursiveExtension
  CompressedArgument in
/-- For a fixed false incoming opening and partials, at most 33 / |S| of the independent uniform
row and scalar challenge tuples have a checked response whose evaluations match the fixed source. -/
theorem kind15_uniform_terminal_opening (S : Finset E) (nonempty : S.Nonempty) (source : Fin 5 → Z) (tail : Fin 16 → E)
    (x a b : E) (s : E → Strategy 16) (budget : Nat)
    (wrong : interp x a b ≠ interp x (column tail source false) (column tail source true)) :
    letI := Classical.decPred (fun p : E × (Fin 16 → E) => CheckedAt source tail x a b s budget p.1 p.2)
    (((S ×ˢ paths S).filter fun p => CheckedAt source tail x a b s budget p.1 p.2).card : ℚ) /
      (S.card : ℚ)^17 ≤ 33 / S.card :=
  AkitaTerminalUniform.checked_fraction S nonempty source tail x a b s budget wrong

open AkitaTerminalGroupDensity AkitaTerminalDensity AkitaTerminalCheck CompressedArgument in
/-- For fixed incoming commitment data and a group prefix chosen before its five challenges,
the stated density of matching checked replies yields a mixed terminal tree. Its descendants
authenticate the incoming opening or yield digest or matrix evidence from those replies in S and C. -/
theorem kind15_uniform_terminal_extraction (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : ℕ)
    (g : ScalarPath → GroupPrefix) (fits : 3 ≤ S.card) (live : C.Nonempty)
    (mass : 33/(S.card : ℚ) + 1/(C.card : ℚ) <
      (acceptedCount S C f budget g : ℚ) / ((S.card : ℚ)^17 * (C.card : ℚ)^5)) :
    Extracted f budget S C :=
  AkitaTerminalGroupDensity.uniform_threshold S C f budget g fits live mass

end ProtogaLattice.Claims.Deployed
