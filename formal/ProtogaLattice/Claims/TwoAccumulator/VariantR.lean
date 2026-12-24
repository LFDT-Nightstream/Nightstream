import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotIdeal
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRComplete
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepIdealSound

/-! # Two-slot IVC with a certificate at each refresh, variant R: the ideal scheme's knowledge soundness, and what is proved of the deployed scheme -/

namespace ProtogaLattice.Claims.TwoAccumulator

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.Circuit.TwoSlotStep
open ProtogaLattice.RoK.PermQuery
open ProtogaLattice.Params.TwoSlot (limit digitRange expansion)

open Classical in
/-- DR-041, "Security argument", the statement for the ideal scheme of variant R. A bound on the
share of the permutations of the certificates' sponge on which the ideal final verifier accepts
and the extractor `idealExtractionOf` fails. It is not a bound on the chance of accepting a false
claim, and it is not a statement about the deployed scheme.

The scheme is variant R with the state that the deployed scheme has, over step circuits with
the layouts `lay`. The final verifier `IdealAccepts` is given each kind's exported certificates
in full, checks that their statements open the kind's export digest, and checks each of at most
`bound kind` of them and the tail certificate on the permutation, so it is not succinct. Two
permutations are in the model: the certificates' transcripts and trees call the permutation
that the bound counts, and the state hash and the pending, accumulator and export digests use
the instance's fixed sponge, which costs the adversary no query. The deployed scheme has one.

It takes both step circuits sound for layouts that read depths below `q`, with nothing asked of
the statement that a refresh circuit exports (`StepSound` at the check that is always true), a
compiled step of each kind on that kind's equation system and sound within `err kind`, a cap
below `q`, `q ≤ 2^64`, the four tree capacities in `roots`, digests within a positive rate, and
positive accumulator digests, widths and mid squeezes. Against an adversary of at most `Q`
forward and backward queries, the ideal final verifier accepts a claim for which
`idealExtractionOf` is not `IdealValid` on at most an `idealError` share of the permutations, at
`Q + idealCalls rt bound` queries and any number of steps. The verifier's own calls are in the
error. The error has each kind's step error once and the tree escapes, and no factor in the
number of certificates or steps. A valid extraction is the witnesses of a valid run from `z_0`
to `z_n`, or a collision of a fixed sponge on two different lists of elements: of the state
sponge or a lattice accumulator's digest sponge between inputs in range, or of the pending, a
kind's accumulator or the export sponge. The extractor is a function of the trace of the
adversary followed by the final verifier's calls, and of the claim. No claim bounds its running
time (`OpenCost.two_slot_ideal_extractor`) or the share on which it returns a collision
(`OpenSecurity.two_slot_ideal_sponge_collision`).

The hypothesis `sound` does not ask that the refresh circuit checks no certificate, so the
theorem holds over every circuit family that meets it. The ideal circuits meet it
(`variant_r_ideal_step_sound`) and have a complete scheme on every permutation. The deployed
circuits meet it too, but over them the scheme is not known to accept an honest run on any
permutation but Poseidon2, so the theorem over them says nothing about the deployed scheme. No
hypothesis is on the soundness of the lattice fold, on the commitment key or on Module-SIS, and
the outcome has no Module-SIS branch. -/
theorem variant_r_ideal_knowledge_sound {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    [Fact (NonSquare q r)] [NeZero N] [DecidableEq K]
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {roots : Finset (Fin cp → ZMod q)}
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal))}
    {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize) {Q : ℕ} (hA : A.QueryBound Q)
    (bound : CircuitKind → ℕ) :
    (#{σ : Perm (Block (ZMod q) rt cp) | R.IdealAccepts σ bound (A.run (answer σ)) ∧
        ¬ R.IdealValid (A.run (answer σ)) (R.idealExtractionOf lay C₀ ec
          ((logGame A (idealClaimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      idealError R.steps rt roots err bound (Q + idealCalls R.steps rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.ideal_knowledgeSound_trace R sound ranged hsys hcap hq hstep
    hfl hfn hal han hfr had har hr hw hmid hA bound

open Classical in
/-- The conditional form of `variant_r_ideal_knowledge_sound` with no collision outcome. Take its
hypotheses and an adversary for which the ideal final verifier accepts and `idealExtractionOf`
returns a collision of a fixed sponge (`IsCollision`) on at most an `ε` share of the
permutations. Then the ideal final verifier accepts a claim for which `idealExtractionOf` is not
the witnesses of a valid run from `z_0` to `z_n` on at most an `idealError + ε` share of the
permutations. The hypothesis is on this adversary followed by this extractor. No theorem derives
it from `OpenSecurity.two_slot_ideal_sponge_collision`, which is about a machine with a random
tape on a sampled seed and no permutation, and no claim bounds the extractor's running time. -/
theorem variant_r_ideal_history_sound {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    [Fact (NonSquare q r)] [NeZero N] [DecidableEq K]
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {roots : Finset (Fin cp → ZMod q)}
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal))}
    {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize) {Q : ℕ} (hA : A.QueryBound Q)
    (bound : CircuitKind → ℕ) {ε : ℝ}
    (hcol : (#{σ : Perm (Block (ZMod q) rt cp) | R.IdealAccepts σ bound (A.run (answer σ)) ∧
        R.IsCollision (R.idealExtractionOf lay C₀ ec
          ((logGame A (idealClaimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      ε * (Fintype.card (Block (ZMod q) rt cp)).factorial) :
    (#{σ : Perm (Block (ZMod q) rt cp) | R.IdealAccepts σ bound (A.run (answer σ)) ∧
        ¬ R.IsHistory (A.run (answer σ)) (R.idealExtractionOf lay C₀ ec
          ((logGame A (idealClaimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      (idealError R.steps rt roots err bound (Q + idealCalls R.steps rt bound) + ε) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.ideal_history_trace R sound ranged hsys hcap hq hstep hfl hfn
    hal han hfr had har hr hw hmid hA bound hcol

/-- DR-041, section 7, variant R. The final verifier that checks every exported certificate
accepts the honest prover with its certificates. It takes the hypotheses of `lane_complete` on
the lattice with, in place of its step circuits, both step circuits of variant R complete for
their layouts when a refresh circuit's statement is certified on `O`, compiled steps on the
kinds' systems whose codes extend one base code `C₀`, trees of at least `2^ν` leaves,
certificates of `cap + 1` step instances, and each kind's system of degree at most its compiled
step's. For every valid run of fewer than `q` steps, `IdealAccepts` holds on `O` of the honest
prover's claim with its certificates, at every bound that is at least each kind's number of
refresh folds among the run's `n − 1` folds (`refreshCount`).

The function `O` is free in the statement and `hlay` restricts it. The ideal circuits, which run
no compiled verifier, meet `hlay` on every function, so the ideal scheme is complete on every
permutation. The deployed circuits are proved to meet it at Poseidon2 only. The honest
certificates are chosen among the accepted ones that exist (`certifier`): the statement names no
prover algorithm. -/
theorem variant_r_ideal_complete {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
    {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} [Fact (NonSquare q r)] [NeZero N]
    [Fintype K] [DecidableEq K] (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lat : ∀ kind, X.Layout kind)
    (lay : ∀ kind, R.Layout kind)
    (hlay : ∀ kind, R.StepComplete kind (lay kind) (R.Certified O))
    (hsys : X.Compiles R.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (R.steps kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.scheme.ValidRun z0 ωs)
    (short : ωs.length < q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind (ωs.length - 1) ≤ bound kind) :
    R.IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
      R.proveIdeal (X.prover lat) (R.certifier O C₀) lay O z0 ωs⟩ :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.ideal_complete R hq h5 hM hb Ch hC hT hcap fits lat lay hlay
    hsys C₀ hcode hdeg hnF hnA hwidth z0 ωs valid short bound hbound

/-- DR-041, section 7, variant R. Completeness of the deployed final verifier on DR-008's
Poseidon2, the function `Duplex.poseidonZ q` on the sponge's states, which is a permutation at
v1's `q`. It takes the hypotheses of `variant_r_ideal_complete` with the step circuits complete
when a refresh circuit's statement is certified on Poseidon2, for a sponge of rate 12 and
capacity 4. For every valid run of fewer than `q` steps, `RAccepts` holds on Poseidon2 of the
honest prover's claim.

By its type the final proof holds no exported certificate and at most one tail certificate a
kind. No claim states the final proof's size: its list of pending public inputs has no bound by
type.

This is not a statement on a random permutation and it gives no probability. The honest
certificates are chosen among the accepted ones that exist (`certifier`): an accepted proof
exists, and no prover algorithm is named. The statement names no bound on the prover's calls of
the permutation. -/
theorem variant_r_complete {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
    {ν lam l₂ sp tq ρ : ℕ} [Fact (NonSquare q r)] [NeZero N] [Fintype K] [DecidableEq K]
    (D : X.VariantR K 4 ν lam l₂ sp tq ρ) (hq : q ≤ 2 ^ 64)
    (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (lat : ∀ kind, X.Layout kind) (lay : ∀ kind, D.Layout kind)
    (hlay : ∀ kind, D.StepComplete kind (lay kind) (D.Certified (Duplex.poseidonZ q)))
    (hsys : X.Compiles D.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (D.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (D.steps kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (D.steps kind).fresh.arity ^ (D.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (D.steps kind).acc.arity ^ (D.steps kind).accHeight)
    (hwidth : ∀ kind, (D.steps kind).fresh.width = X.cap + 1)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : D.scheme.ValidRun z0 ωs)
    (short : ωs.length < q) :
    D.RAccepts (Duplex.poseidonZ q) ⟨ωs.length, z0, ωs.foldl D.scheme.step z0,
      D.prove (X.prover lat) (D.certifier (Duplex.poseidonZ q) C₀) lay (Duplex.poseidonZ q) z0
        ωs⟩ :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.r_complete_poseidon D hq h5 hM hb Ch hC hT hcap fits lat lay
    hlay hsys C₀ hcode hdeg hnF hnA hwidth z0 ωs valid short

/-- The compiled verifiers and the deciders of the deployed final verifier of variant R
(`claimCheckM`) call the permutation at most `finalCalls rt` times, on every claim of any number
of steps, at a positive rate, accumulator width and mid squeeze. `finalCalls` is one compiled
verifier and one decider a kind, a term of the compiled steps' sizes alone. This is an upper
bound on those calls and not on all the calls of `RAccepts`.

The final verifier also hashes on the instance's fixed sponge: the state hash, the last fold's
verifier, and the openings of the pending and accumulator digests. In the deployed scheme these
are calls of the same Poseidon2. They are not in this count and no claim bounds them: the
pending list that the verifier hashes has no bound by type. No claim bounds the verifier's
other work, and the final proof still carries each kind's decider witness. -/
theorem variant_r_final_calls {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
    {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.claimCheckM (rt := rt) claim).QueryBound (R.finalCalls rt) :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.claimCheckM_queryBound R hr hw hmid claim

/-- What the certificate-checking final verifier accepts of a deployed claim. For every function
`O` on the sponge's states, `IdealAccepts` holds on `O` of a deployed claim with certificates
`E` exactly when the deployed final verifier `RAccepts` accepts the claim on `O` and, for a
claim with a proof, each kind has at most its bound of certificates, the compiled verifier of
its kind accepts each on `O`, and their statements open the kind's export digest in the last
running instance.

The certificates `E` are given. A deployed final proof does not hold them, the deployed final
verifier reads no export digest's opening, and no claim derives them from an accepted deployed
claim. So a deployed claim that is accepted with no such certificates is outside this statement
and outside `variant_r_ideal_knowledge_sound`. -/
theorem variant_r_certified_accepts_iff {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    [Fact (NonSquare q r)] [NeZero N] (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (bound : CircuitKind → ℕ) (E : ∀ kind, List (R.Cert kind))
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    R.IdealAccepts O bound (R.withExports E claim) ↔
      R.RAccepts O claim ∧ ∀ p, claim.proof = some p →
        (∀ kind, (E kind).length ≤ bound kind) ∧
          (∀ kind, ∀ C ∈ E kind, R.Verified O kind C) ∧
          ∀ kind, chainDigest (R.expHash kind) ((E kind).map R.stmt) =
            p.running.2.exp.get kind :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.idealAccepts_withExports_iff R O bound E claim

/-- Each kind's deployed step circuit of variant R is sound for its layout (`StepSound` with
`Certified` on Poseidon2), over v1's field with a state of 4 elements. Every assignment that
satisfies a kind's CCS reads as an input and output that the circuit binds, and past the base
step the statement that a refresh circuit exports has a certificate that the compiled verifier
accepts on DR-008's Poseidon2 permutation. It takes DR-008's sponge, a compiled step `Z` that
the verifier's block fits, equation systems with the dummy claim of `Z`'s system, and rows that
fit with the block's.

The one compiled step `Z` and its one set of tags serve both kinds: the certificate of a kind
is `Z` read on that kind's system, and the verifier's block reads the system through the dummy
claim alone, so a certificate that the block accepts for one kind it accepts for the other. The
certificate is in the circuit's witness and in no digest. -/
theorem variant_r_step_sound {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Params.v1Modulus r)]
    [Fact (TowerNonSquare Params.v1Modulus r)]
    (X : LaneTwoSlotIVC Params.v1Modulus r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)
    {ν lam l₂ sp tq ρ : ℕ} (G : ∀ kind, FoldGadget (stepShape X h8) kind)
    (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
    (Z : CompiledStep (ZMod Params.v1Modulus) (Fq4 Params.v1Modulus r) 4 (ℓ₀ + ℓ₁) (4 + 4)
      (2 ^ ℓz) ν lam l₂ sp tq ρ)
    (S : CircuitKind → EquationSystem (ZMod Params.v1Modulus) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz))
    (hold : 0 < l₂) (A : AccArities Z) (η₀ : Fq4 Params.v1Modulus r) (hν : ν ≤ 64)
    (hX : X.sponge = Duplex.v1) (H : AccFits Z η₀)
    (hS : ∀ kind, (dummyClaim (S kind) :
        HashAccumulation.Claim (Fq4 Params.v1Modulus r) (ℓ₀ + ℓ₁) (4 + 4) ν) =
      dummyClaim Z.step.system)
    (cols : CircuitKind →
      Input (rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
        (rSides Z (rConsts X (CompiledStep.accLen Z)) A η₀ hold hν) lays words Z S hold).types →
      Output (rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
        (rSides Z (rConsts X (CompiledStep.accLen Z)) A η₀ hold hν) lays words Z S hold).types →
      ℕ → Fin Params.v1Modulus)
    (kind : CircuitKind)
    (hR : 4 + 4 + (rRows (G kind) (rConsts X (CompiledStep.accLen Z))
        (rSides Z (rConsts X (CompiledStep.accLen Z)) A η₀ hold hν kind)).length +
      X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
    (rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
        (rSides Z (rConsts X (CompiledStep.accLen Z)) A η₀ hold hν) lays words Z S
        hold).StepSound kind
      (rStepLayout X h8 G (rConsts X (CompiledStep.accLen Z))
        (rSides Z (rConsts X (CompiledStep.accLen Z)) A η₀ hold hν) lays words Z S hold cols
        kind)
      ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
        (rSides Z (rConsts X (CompiledStep.accLen Z)) A η₀ hold hν) lays words Z S
        hold).Certified (Duplex.poseidonZ Params.v1Modulus)) :=
  Exec.Circuit.TwoSlotStep.rstep_sound X h8 G lays words Z S hold A η₀ hν hX H hS cols kind hR

/-- Each kind's ideal step circuit of variant R is sound for its layout, with nothing asked of
the statement that a refresh circuit exports (`StepSound` at the check that is always true),
over v1's field with a state of 4 elements. It takes DR-008's sponge and rows that fit with the
block's. The ideal refresh circuit is the deployed one without the verifier block: it hashes an
opening of the exported statement and runs no compiled verifier, so no hypothesis is on a
compiled step. It is another circuit than the deployed one, with another equation system. -/
theorem variant_r_ideal_step_sound {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ}
    [Fact (NonSquare Params.v1Modulus r)] [Fact (TowerNonSquare Params.v1Modulus r)]
    (X : LaneTwoSlotIVC Params.v1Modulus r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)
    {ν lam l₂ sp tq ρ : ℕ} (G : ∀ kind, FoldGadget (stepShape X h8) kind)
    (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
    (Z : CompiledStep (ZMod Params.v1Modulus) (Fq4 Params.v1Modulus r) 4 (ℓ₀ + ℓ₁) (4 + 4)
      (2 ^ ℓz) ν lam l₂ sp tq ρ)
    (S : CircuitKind → EquationSystem (ZMod Params.v1Modulus) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz))
    (hold : 0 < l₂) (hX : X.sponge = Duplex.v1)
    (cols : CircuitKind →
      Input (rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
        (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
          (4 + 4) ν) lays words Z S hold).types →
      Output (rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
        (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
          (4 + 4) ν) lays words Z S hold).types →
      ℕ → Fin Params.v1Modulus)
    (kind : CircuitKind)
    (hR : 4 + 4 + (rRows (G kind) (rConsts X (CompiledStep.accLen Z))
        (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
          (4 + 4) ν kind)).length + X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
    (rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
        (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
          (4 + 4) ν) lays words Z S hold).StepSound kind
      (rStepLayout X h8 G (rConsts X (CompiledStep.accLen Z))
        (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
          (4 + 4) ν) lays words Z S hold cols kind)
      fun _ _ => True :=
  Exec.Circuit.TwoSlotStep.idealStep_sound X h8 G lays words Z S hold hX cols kind hR

end ProtogaLattice.Claims.TwoAccumulator
