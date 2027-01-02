import ProtogaLattice.Spec.IVC.Scheme.DirectClose
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotRProverExplicit
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotRTags

/-!
# Variant R: the direct close, its two final verifiers and its honest prover

Decision record: `paper/decisions/DR-044-direct-close.md`. Specification only.

The direct close replaces the final proof of variant R (`VariantR.Final` with both lattice slot
witnesses and the last fold's proof) and nothing else of the scheme: the state, the state hash,
the fold verifier and the step circuits are those of `Spec.IVC.Scheme.TwoSlotR`. The final proof
holds the last running instance, each kind's pending steps and the last step with their
assignments, and each kind's hash accumulator with a spot opening.

* `directCloseLabel`, `directCloseIndex`, `directCloseRoot`, `directCloseDeciders`,
  `directClosePositions`: **the capacity that each kind's spot-check decider starts from**, the
  deciders over the parameter words, and the 134 positions of v1.
* `VariantR.DirectClose`, `VariantR.DirectCloseClaim`, `VariantR.DirectCloseIdealClaim`: the
  final proof and the claims of the direct close of variant R.
* `VariantR.DirectClose.Short`: each kind has at most `cap` pending steps.
* `VariantR.DirectCloseAccepts`: **the clear final verifier of the direct close.**
* `VariantR.DirectCloseIdealAccepts`: **the ideal final verifier of the direct close**, which
  is also given each kind's exported certificates in full.
* `VariantR.directExtractionOf`: the extractor of the ideal scheme, a function of the trace and
  the claim alone.
* `VariantR.directClose`, `VariantR.proveDirectWith`, `VariantR.directExportsWith`: **the honest
  prover**, on the run of `VariantR.runWith`.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation

/-- The label of the hash of a kind's spot-check decider of the direct close. -/
def directCloseLabel : CircuitKind → String
  | .light => "certificate/direct-close/light"
  | .refresh => "certificate/direct-close/refresh"

/-- The index of the hash of a kind's spot-check decider: `6` and `7`, after the five of a
certificate (`CertRole.index`). No hash has the index `0`, the third element of
`Duplex.rootOf`. -/
def directCloseIndex : CircuitKind → ℕ
  | .light => 6
  | .refresh => 7

/-- **The capacity that a kind's spot-check decider starts from** over the parameter words, in
the form of `certRoot`: DR-008's tag of the hash under the certificates' domain in the first
two elements, the hash's index in the third, and `0` in the fourth. -/
def directCloseRoot (q : ℕ) [NeZero q] (params : List ℕ) (kind : CircuitKind) :
    Fin 4 → ZMod q :=
  fun j =>
    if j.val = 0 then
      toZ (Duplex.tag (q := q) certDomainLabel params
        [Duplex.absorbPattern (directCloseLabel kind) 0]).1
    else if j.val = 1 then
      toZ (Duplex.tag (q := q) certDomainLabel params
        [Duplex.absorbPattern (directCloseLabel kind) 0]).2
    else if j.val = 2 then (directCloseIndex kind : ZMod q)
    else 0

/-- **The spot-check deciders of the direct close** over the parameter words, with `positions`
opened positions a kind. -/
def directCloseDeciders (q : ℕ) [NeZero q] (params : List ℕ) (positions : ℕ) :
    CircuitKind → SpotDecider (ZMod q) 4 :=
  fun kind => ⟨directCloseRoot q params kind, positions⟩

/-- **The positions that a spot-check decider of the direct close opens at v1**: the least
number for which the closed form of the bound in `tests.V1R.DirectCloseNumbers` is below
`2^-54`. The step-error terms of that bound set the level, not the spot term. -/
def directClosePositions : ℕ := 134

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  (Ds : CircuitKind → SpotDecider (ZMod q) cp)

/-- **The final proof of the direct close of variant R**, apart from the running instance: each
kind's pending public inputs with their assignments, the last step's public input with its
assignment, and each kind's hash accumulator with its spot opening, if any. -/
abbrev DirectClose : Type :=
  Protocols.IVC.DirectClose R.shape (SpotOpenings R.steps Ds)

/-- A claim of the direct close of variant R. -/
abbrev DirectCloseClaim : Type :=
  Protocols.IVC.DirectCloseClaim R.types R.shape (SpotOpenings R.steps Ds)

/-- A claim of the ideal direct close: a claim with each kind's exported certificates in full,
in order. -/
abbrev DirectCloseIdealClaim : Type :=
  R.DirectCloseClaim Ds × (∀ kind, List (R.Cert kind))

variable {R Ds}

omit [NeZero q] [Fact q.Prime] in
/-- **Each kind has at most `cap` pending steps.** Both final verifiers check it, as
`Final.Short` is checked: without it a claim with a long pending list makes the verifier hash
without bound. -/
def DirectClose.Short (f : R.DirectClose Ds) : Prop :=
  ∀ kind, (f.pending kind).length ≤ X.cap

variable (R Ds) [Fact (NonSquare q r)] [NeZero N] [DecidableEq K]

/-- **The clear final verifier of the direct close of variant R**, on the permutation `O` of the
spot-check deciders. A claim with no proof is of no step. A claim with a proof has a step and
fewer than `q`; the last step's public input carries the state hash of
`(vk, n, z_0, z_n, U_n)`; both depths of `U_n` are within the cap; each kind's pending public
inputs open its pending digest and number at most `cap`; a kind with an accumulator digest has
an accumulator with that digest; every pending step and the last step satisfy their kind's
step circuit at their public inputs; and the spot-check decider accepts each kind's accumulator
on `O`. It runs no fold verifier, reads no lattice witness and decides no lattice
accumulator. -/
def DirectCloseAccepts (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : R.DirectCloseClaim Ds) : Prop :=
  claim.Checks R.state (fun kind x w => (R.steps kind).step.system.Sat x w)
      (fun U => U.1.schedule.within X.cap) q ∧
    (directCheckM (fun _ => 0) (claim, fun _ => [])).run O = true ∧
    ∀ p, claim.proof = some p → DirectClose.Short (R := R) (Ds := Ds) p.close

/-- **The ideal final verifier of the direct close of variant R**, on the permutation `O`:
`Protocols.IVC.DirectCloseIdealAccepts` at the state of variant R with the depths within the
cap and the limit `q` on the step count, and at most `cap` pending steps a kind. It checks the
compiled verifier on each of at most `bound kind` supplied certificates of each kind, whose
statements open the kind's export digest in the last running instance, and one spot-check
decider a kind. It reads no layout of a step circuit. -/
def DirectCloseIdealAccepts (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (bound : CircuitKind → ℕ) (claim : R.DirectCloseIdealClaim Ds) : Prop :=
  Protocols.IVC.DirectCloseIdealAccepts R.state (fun U => U.1.schedule.within X.cap) O bound q
      claim ∧
    ∀ p, claim.1.proof = some p → DirectClose.Short (R := R) (Ds := Ds) p.close

/-- **The extractor of the ideal direct close of variant R as a function of the trace and the
claim alone**: `Protocols.IVC.directExtractionOf` on the layouts `lay`. -/
def directExtractionOf (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp))
    (claim : R.DirectCloseIdealClaim Ds) : IdealExtraction R.types R.shape :=
  Protocols.IVC.directExtractionOf (R.ideal lay) C₀ ec tr claim

/-! ## The honest prover -/

omit [DecidableEq K] in
/-- **The honest direct close** at the last state `ps` of a run, on the permutation `O`: each
kind's pending step instances from its book, the last step instance, and each kind's
accumulator from its book with the honest spot opening of its witness. -/
def directClose (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (ps : R.ProverState) :
    R.DirectClose Ds where
  pending kind := (ps.book kind).pending
  last := R.entryOf ps.running.1.schedule.previous ps.z
  acc kind := (ps.book kind).acc.map fun aW =>
    (aW.1, (R.steps kind).spotOpen (Ds kind) O aW.1 aW.2)

variable (H : TwoSlot.Prover X.shape) (G : R.Certifier)
  (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind) (D : ∀ k, R.Cert k)
  (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)

omit [DecidableEq K] in
/-- **The honest final proof of the direct close, as a function** of the run, the lattice
prover `H`, the certifier `G`, the layouts `lay` and `O`: none for no steps, and otherwise
`U_n` and `directClose` at the last state of `runWith`. -/
noncomputable def proveDirectWith (z0 : X.shape.State) :
    List X.shape.Witness → Option (DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds))
  | [] => none
  | ω :: ωs =>
    let ps := R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs
    some ⟨ps.running, R.directClose Ds O ps⟩

omit [DecidableEq K] in
/-- **The certificates that the honest prover hands the ideal direct close**: each kind's
certificates from the books at the last state of `runWith`, and none for no steps. -/
noncomputable def directExportsWith (z0 : X.shape.State) :
    List X.shape.Witness → ∀ kind, List (R.Cert kind)
  | [] => fun _ => []
  | ω :: ωs => fun kind =>
    ((R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs).book kind).exports

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
