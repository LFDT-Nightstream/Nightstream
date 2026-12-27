import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotIdeal
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRComplete
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRSize
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRProverQueries
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRKeyCalls
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepIdealSound

/-! # Two-slot IVC with a certificate at each refresh, variant R: the ideal scheme's knowledge soundness, and what is proved of the deployed scheme -/

namespace ProtogaLattice.Claims.TwoAccumulator

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.Circuit.TwoSlotStep
open ProtogaLattice.RoK.PermQuery ProtogaLattice.RoK.OracleComp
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
number of certificates or steps. A valid extraction is the witnesses of a run on the schedule from
`z_0` to `z_n`, or a collision of a fixed sponge on two different lists of elements: of the state
sponge or a lattice accumulator's digest sponge between inputs in range, or of the pending, a kind's
accumulator or the export sponge. The extractor is a function of the trace of the adversary followed
by the final verifier's calls, and of the claim. No claim bounds its running time
(`OpenCost.two_slot_ideal_extractor`) or the share on which it returns a collision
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
the witnesses of a run on the schedule from `z_0` to `z_n` on at most an `idealError + ε` share of
the permutations. The hypothesis is on this adversary followed by this extractor. No theorem derives
it from `OpenSecurity.two_slot_ideal_sponge_collision`, which is about a machine with a random tape
on a sampled seed and no permutation, and no claim bounds the extractor's running time. -/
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

open Classical in
/-- DR-046: `variant_r_ideal_history_sound` for the application. A refresh step of variant R runs
no application, so a claim of `n` steps is a claim about fewer application steps. Under the
hypotheses of `variant_r_ideal_history_sound`, the ideal final verifier accepts a claim of `n`
steps for which `idealExtractionOf` does not hold a valid run of the application from `z_0` to
`z_n` of exactly `n − restCount X.cap base n` steps (`IsApplicationRun`) on at most an
`idealError + ε` share of the permutations. `restCount X.cap base n` is the number of refresh
steps that `Schedule.advance` places among the first `n` steps, a function of `n` and the cap
alone. -/
theorem variant_r_ideal_application_sound {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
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
        ¬ R.IsApplicationRun (A.run (answer σ)) (R.idealExtractionOf lay C₀ ec
          ((logGame A (idealClaimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      (idealError R.steps rt roots err bound (Q + idealCalls R.steps rt bound) + ε) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.ideal_application_trace R sound ranged hsys hcap hq hstep hfl
    hfn hal han hfr had har hr hw hmid hA bound hcol

/-- DR-041, section 7, variant R. The final verifier that checks every exported certificate
accepts the honest prover with its certificates. It takes the hypotheses of `lane_complete` on
the lattice with, in place of its step circuits, both step circuits of variant R complete for
their layouts when a refresh circuit's statement is certified on `O`, compiled steps on the
kinds' systems whose codes extend one base code `C₀`, trees of at least `2^ν` leaves,
certificates of `cap + 1` step instances, and each kind's system of degree at most its compiled
step's. For every run on the schedule of fewer than `q` steps, `IdealAccepts` holds on `O` of the
honest prover's claim with its certificates, at every bound that is at least each kind's number of
refresh folds among the run's `n − 1` folds (`refreshCount`).

The function `O` is free in the statement and `hlay` restricts it. The ideal circuits, which run
no compiled verifier, meet `hlay` on every function, so the ideal scheme is complete on every
permutation. The deployed circuits are proved to meet it at Poseidon2 only. In this statement
the honest certificates are chosen among the accepted ones that exist (`certifier`).
`variant_r_ideal_complete_explicit` is the statement for the prover as a function. -/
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
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind (ωs.length - 1) ≤ bound kind) :
    R.IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
      R.proveIdeal (X.prover lat) (R.certifier O C₀) lay O z0 ωs⟩ :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.ideal_complete R hq h5 hM hb Ch hC hT hcap fits lat lay hlay
    hsys C₀ hcode hdeg hnF hnA hwidth z0 ωs valid short bound hbound

/-- DR-046: `variant_r_ideal_complete` for a run of the application. The honest prover puts a
rest at every refresh step that the schedule places (`withRests`), so a valid run of the
application of `m` steps is proved as a claim of more steps. Under the hypotheses of
`variant_r_ideal_complete` with a positive cap, for every valid run `ωs` of the application
whose run with rests has fewer than `q` steps, `IdealAccepts` holds on `O` of the honest
prover's claim from `z_0` to the application's last state, and the claim's steps less the
schedule's refresh steps are the application's `m` steps. -/
theorem variant_r_ideal_complete_application {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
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
    (hpos : 0 < X.cap) (z0 : X.shape.State) (ωs : List X.shape.Witness)
    (valid : X.scheme.ValidRun z0 ωs) (short : (X.withRests z0 ωs).length < q)
    (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind ((X.withRests z0 ωs).length - 1) ≤ bound kind) :
    R.IdealAccepts O bound ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
        R.proveIdeal (X.prover lat) (R.certifier O C₀) lay O z0 (X.withRests z0 ωs)⟩ ∧
      (X.withRests z0 ωs).length - restCount X.cap base (X.withRests z0 ωs).length =
        ωs.length :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.ideal_complete_application R hq h5 hM hb Ch hC hT hcap fits
    lat lay hlay hsys C₀ hcode hdeg hnF hnA hwidth hpos z0 ωs valid short bound hbound

/-- DR-041, section 7, variant R. Completeness of the deployed final verifier on DR-008's
Poseidon2, the function `Duplex.poseidonZ q` on the sponge's states, which is a permutation at
v1's `q`. It takes the hypotheses of `variant_r_ideal_complete` with the step circuits complete
when a refresh circuit's statement is certified on Poseidon2, for a sponge of rate 12 and
capacity 4. For every run on the schedule of fewer than `q` steps, `RAccepts` holds on Poseidon2 of
the honest prover's claim.

By its type the final proof holds no exported certificate and at most one tail certificate a
kind. `RAccepts` asks that each kind's pending list is within the cap (`Final.Short`), and
`variant_r_proof_size` bounds the elements of an accepted final proof.

This is not a statement on a random permutation and it gives no probability. In this statement
the honest certificates are chosen among the accepted ones that exist (`certifier`).
`variant_r_complete_explicit` is the statement for the prover as a function. Neither names a
bound on the prover's calls of the permutation; `variant_r_honest_queries` bounds the calls
within which the prover's output is computed. -/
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
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : D.ScheduledRun base z0 ωs)
    (short : ωs.length < q) :
    D.RAccepts (Duplex.poseidonZ q) ⟨ωs.length, z0, ωs.foldl D.scheme.step z0,
      D.prove (X.prover lat) (D.certifier (Duplex.poseidonZ q) C₀) lay (Duplex.poseidonZ q) z0
        ωs⟩ :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.r_complete_poseidon D hq h5 hM hb Ch hC hT hcap fits lat lay
    hlay hsys C₀ hcode hdeg hnF hnA hwidth z0 ωs valid short

/-- DR-046: `variant_r_complete` for a run of the application. The honest prover puts a rest at
every refresh step that the schedule places (`withRests`). Under the hypotheses of
`variant_r_complete` with a positive cap, for every valid run `ωs` of the application whose run
with rests has fewer than `q` steps, `RAccepts` holds on Poseidon2 of the honest prover's claim
from `z_0` to the application's last state, and the claim's steps less the schedule's refresh
steps are the application's steps. This is not a statement on a random permutation and it
gives no probability. -/
theorem variant_r_complete_application {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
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
    (hpos : 0 < X.cap) (z0 : X.shape.State) (ωs : List X.shape.Witness)
    (valid : X.scheme.ValidRun z0 ωs) (short : (X.withRests z0 ωs).length < q) :
    D.RAccepts (Duplex.poseidonZ q) ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
        D.prove (X.prover lat) (D.certifier (Duplex.poseidonZ q) C₀) lay (Duplex.poseidonZ q) z0
          (X.withRests z0 ωs)⟩ ∧
      (X.withRests z0 ωs).length - restCount X.cap base (X.withRests z0 ωs).length =
        ωs.length :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.r_complete_poseidon_application D hq h5 hM hb Ch hC hT hcap
    fits lat lay hlay hsys C₀ hcode hdeg hnF hnA hwidth hpos z0 ωs valid short

/-- DR-041, section 7, variant R. Completeness of the deployed final verifier on DR-008's
Poseidon2 for the honest prover as a function. It takes the hypotheses of `variant_r_complete`
with three changes. The step circuits are complete for layouts that are given certificates that
the compiled verifier accepts on Poseidon2 (`StepCompleteWith`). The compiled verifier accepts
each default certificate of `D` on Poseidon2. The round nodes `0, …, roundDegree` of each kind's
step are distinct in `K`. For every run on the schedule of fewer than `q` steps, `RAccepts` holds on
Poseidon2 of the claim with the final proof `proveWith` of the certifier `honestCertifier`.

Every part of that proof is a function of the run, the lattice prover's layouts `lat`, the
layouts `lay`, the defaults `D` and the permutation: each certificate is the output of
`CompiledStep.prove`, and a refresh circuit is handed the certificate whose statement it exports.
The statement picks no certificate among those that exist. The layouts `lay` and the defaults
`D` are arguments, and the instance supplies them with 9 children and with 10
(`V1RCompleteExplicit`, `V1RCompleteExplicitTen`).

At the instance the audit `#audit_explicit` (`tests/Meta/ExplicitAudit.lean`) checks the
provers `rProveAt` and `rProveIdealAt`, at any number of children. Its scope is this. It walks
every constant that a prover's value names outside proofs and propositions, through this
package, Mathlib, the other pinned dependencies and the toolchain, down to constructors and
recursors. Types and proofs are not walked. It checks that none of those constants returns a
witness of an existence statement or an element of a type known only to be nonempty. That is
what it means that the prover's data holds no chosen witness: each value in the final proof is
built from the prover's arguments by constructors, recursors and arithmetic, and none is taken
from a proof that one exists. It does not mean that the prover runs. The provers do decide
propositions by the excluded middle, in one place: the polynomial arithmetic of Mathlib builds
finitely supported functions through `Finsupp.single`, `Finsupp.zipWith` and
`Finsupp.onFinsetSupport`, which decide classically whether two exponents are equal and whether
a coefficient is zero. The audit allows a classical decision inside those three definitions and
nowhere else, and the list is pinned for both provers. No definition of this package is
exempted. `tests/Meta/ExplicitAuditNegative.lean` pins that the audit refuses a witness taken
through `Set.Nonempty.some`, `Function.extend`, `LinearEquiv.ofBijective` or `Finite.equivFin`,
and the least element that `sInf` finds in a set of naturals.

The instance's code is `LinearCode.extendOnCube`, which is built from the
extension encoder alone and is the code `(C₀.extend K).onCube` of `hcode`
(`LinearCode.extendOnCube_eq`). The audit refuses `LinearCode.extend` itself, whose value holds
an inverse of the encoder that is not computed. The prover is a function and not a program: the
definitions are not marked computable, and no claim gives an executable prover or its running
time.

This is not a statement on a random permutation and it gives no probability. -/
theorem variant_r_complete_explicit {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
    {ν lam l₂ sp tq ρ : ℕ} [Fact (NonSquare q r)] [NeZero N] [Fintype K] [DecidableEq K]
    (P : X.VariantR K 4 ν lam l₂ sp tq ρ) (hq : q ≤ 2 ^ 64)
    (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (lat : ∀ kind, X.Layout kind) (lay : (∀ k, P.Cert k) → ∀ kind, P.Layout kind)
    (D : ∀ k, P.Cert k)
    (hlay : ∀ kind, P.StepCompleteWith kind (fun C => lay C kind)
      (P.Verified (Duplex.poseidonZ q)))
    (hD : ∀ k, P.Verified (Duplex.poseidonZ q) k (D k))
    (hsys : X.Compiles P.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (P.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (P.steps kind).step.degree)
    (hnodes : ∀ kind, Function.Injective
      fun j : Fin ((P.steps kind).step.roundDegree + 1) => (j.val : K))
    (hnF : ∀ kind, 2 ^ ν ≤ (P.steps kind).fresh.arity ^ (P.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (P.steps kind).acc.arity ^ (P.steps kind).accHeight)
    (hwidth : ∀ kind, (P.steps kind).fresh.width = X.cap + 1)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : P.ScheduledRun base z0 ωs)
    (short : ωs.length < q) :
    P.RAccepts (Duplex.poseidonZ q) ⟨ωs.length, z0, ωs.foldl P.scheme.step z0,
      P.proveWith (X.prover lat) (P.honestCertifier (Duplex.poseidonZ q) C₀) lay D
        (Duplex.poseidonZ q) z0 ωs⟩ :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.r_complete_poseidon_explicit P hq h5 hM hb Ch hC hT hcap
    fits lat lay D hlay hD hsys C₀ hcode hdeg hnodes hnF hnA hwidth z0 ωs valid short

/-- DR-041, section 7, variant R. The final verifier that checks every exported certificate
accepts the honest prover as a function, with its certificates. It takes the hypotheses of
`variant_r_complete_explicit` on any function `O` on the sponge's states, with a predicate
`Good` on certificates in place of the compiled verifier's acceptance: the step circuits are
complete for layouts that are given certificates that meet `Good`, and the defaults `D` and
every certificate that the compiled verifier accepts on `O` meet it. For every run on the schedule
of fewer than `q` steps, `IdealAccepts` holds on `O` of the claim with the final proof
`proveIdealWith` of the certifier `honestCertifier`, at every bound that is at least each kind's
number of refresh folds among the run's `n − 1` folds (`refreshCount`).

Step circuits that run no compiled verifier meet `hlay` with `Good` true of every certificate,
on every function `O`. The ideal circuits do so at the instance with 9 children and with 10
(`V1RIdealCompleteExplicit`, `V1RIdealCompleteExplicitTen`), so there the prover as a function
is accepted on every permutation. What `variant_r_complete_explicit` says of the proof's parts
and of the audit holds here, and the exported certificates are those that the run made, one for
each refresh fold (`ideal_exports_explicit`). -/
theorem variant_r_ideal_complete_explicit {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} [Fact (NonSquare q r)] [NeZero N]
    [Fintype K] [DecidableEq K] (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lat : ∀ kind, X.Layout kind)
    (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind) (D : ∀ k, R.Cert k)
    (Good : ∀ k, R.Cert k → Prop)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
    (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
    (hsys : X.Compiles R.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (R.steps kind).step.degree)
    (hnodes : ∀ kind, Function.Injective
      fun j : Fin ((R.steps kind).step.roundDegree + 1) => (j.val : K))
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind (ωs.length - 1) ≤ bound kind) :
    R.IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
      R.proveIdealWith (X.prover lat) (R.honestCertifier O C₀) lay D O z0 ωs⟩ :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.ideal_complete_explicit R hq h5 hM hb Ch hC hT hcap fits lat
    lay D Good hlay hgood hD hsys C₀ hcode hdeg hnodes hnF hnA hwidth z0 ωs valid short bound
    hbound

/-- DR-041, "Security argument", variant R: the honest prover as a computation of the ideal
scheme's permutation. Take a certifier `G O` that is a function of the function `O` on the
sponge's states, such that each kind's starting accumulator is computed within `e` calls and
each certificate of `G` within `b` calls (`Computes`: a computation of at most that many queries
returns the value on every `O`). Then the honest ideal final proof `proveIdealWith` of a run of
`n` steps is computed within `(n + 1) · (e + b)` calls: the bound charges one starting
accumulator and one certificate to each of the `n` steps, whether or not it is a refresh, and
once more to the final proof.

`Computes` says that such a computation exists. It is not written out. By `Computes.forward`
a function of a permutation that is computed within `n` calls is the run of a computation of at
most `n` queries that asks the permutation forwards only, which is of the type of adversary
that `variant_r_ideal_knowledge_sound` quantifies over. The bound is that of one way to compute
the prover's output. It is not the number of calls of an efficient prover.

No claim bounds from below the calls of a computation of a certificate, or the number of
certificates of an accepted claim within a number of calls. What is proved from below is about
commitments alone. A computation that returns, on every function on the sponge's states, the
commitments to `k` words of `n` rows whose rows all differ in their first `r` elements makes at
least `k · n` calls, for a tree whose leaf and node tags differ
(`SpongeTree.le_of_computes_commits`). The hypothesis on the rows is needed: the commitment to
the zero word is computed within one leaf hash and one node hash a level
(`SpongeTree.computes_commit_zero`). That lower bound is for a computation that is right on
every function and asks it forwards only. It is not a bound on the adversaries of
`variant_r_ideal_knowledge_sound`, which query a permutation in both directions and whose claim
has to be accepted on a share of the permutations only.

The certifier `honestCertifier` meets the hypothesis at `b = proveCalls`
(`computes_honestCertifier`). At the instance one certificate is within 96,231,021,892 calls
(`rProveCalls`). The instance's default certificates `rBaseCert`, one a kind at that kind's
tag, cost two more starting accumulators and certificates, so a run of 66 steps is within
(66 + 3) · (64,570,081 + 96,231,021,892) = 69 · 96,295,591,973 calls (`rComputes_proveIdeal`): with 9 children and with
10 the honest claim of a run of 66 steps is the
output of an adversary of at most 6,644,395,846,137 queries that the ideal final verifier
accepts on every permutation (`V1RIdealHonest`, `V1RIdealHonestExtracts`, `V1RIdealHonestTen`,
`V1RIdealHonestExtractsTen`). That run is the only run on the schedule of 66 steps from its initial
state, so for this adversary a valid outcome of the extractor is that run's own witnesses or a
collision of a fixed sponge, and the outcome is one of the two on all but a share below `2^-54` of
the permutations (`V1RIdealHonestRun`, `V1RIdealHonestRunTen`). The collision is not excluded for
this adversary. For a second adversary with the same claim, which also recomputes each fresh
commitment of the prover's certificates and makes at most 6,681,329,932,689 queries, the extractor
returns that run's own witnesses, with no collision branch, on all but a share below `2^-54` of the
permutations (`VariantR.ideal_honest_explicit`, `V1RIdealHonestExact`, `V1RIdealHonestExactTen`).

From below, a computation that returns the commitments to `k` words of `n` rows on every
function, with forward queries only, makes every call of every row's hash and one call for every
node above a row (`SpongeTree.le_of_computes_commits_all`). The hypotheses are: the rows differ
from each other and from the zero row in their first `r` elements; the tree's leaf capacity
differs from its node capacity; a digest is at least one element and at most `r`, and a node's
children fit one block, `arity · digest ≤ r`; the words fit the tree, `n ≤ arity^h`; and the
capacity and the digest have more values than `k` trees have contents and leaf calls (`hcap`,
`hdig`). At the
instance the last holds for `k ≤ 2^200`, and the bound is `V1RCommitLowerAll`. Words that meet
the hypotheses exist, and at `3^16` rows `SpongeTree.commitM` meets the bound on them
(`V1RCommitLowerAllMet`, `V1RCommitTight`). -/
theorem variant_r_honest_queries {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
    {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    [Fact (NonSquare q r)] [NeZero N] {e b : ℕ}
    (G : (Block (ZMod q) rt cp → Block (ZMod q) rt cp) → R.Certifier)
    (hS : ∀ kind, Computes e fun O : Block (ZMod q) rt cp → Block (ZMod q) rt cp =>
      R.startAcc O kind)
    (hG : ∀ kind xs ws a W, Computes b fun O => (G O).certify kind xs ws a W)
    (H : TwoSlot.Prover X.shape) (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind)
    (D : ∀ k, R.Cert k) (z0 : X.shape.State) (ωs : List X.shape.Witness) :
    Computes ((ωs.length + 1) * (e + b)) fun O => R.proveIdealWith H (G O) lay D O z0 ωs :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.computes_proveIdealWith R G hS hG H lay D z0 ωs

/-- The compiled verifiers and the deciders of the deployed final verifier of variant R
(`claimCheckM`) call the permutation at most `finalCalls rt` times, on every claim of any number
of steps, at a positive rate, accumulator width and mid squeeze. `finalCalls` is one compiled
verifier and one decider a kind, a term of the compiled steps' sizes alone. This is an upper
bound on those calls and not on all the calls of `RAccepts`.

The final verifier also hashes on the instance's fixed sponge: the state hash, the last fold's
verifier, and the openings of the pending and accumulator digests. In the deployed scheme these
are calls of the same Poseidon2. They are not in this count. `variant_r_verifier_calls` bounds
all the calls of one final verification, these and the fixed sponge's together. No claim bounds
the verifier's work between calls, and the final proof still carries each kind's decider
witness (`variant_r_proof_size`). -/
theorem variant_r_final_calls {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
    {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.claimCheckM (rt := rt) claim).QueryBound (R.finalCalls rt) :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.claimCheckM_queryBound R hr hw hmid claim

/-- DR-041, section 7, variant R: the fixed-sponge calls of the deployed final verifier's
digests. `digestsM` is one computation whose queries are the calls of the fixed sponge's
permutation. It returns the state hash with both lattice accumulators' digests, each kind's
pending digest and the digest of each kind's hash accumulator. For every hash input and every
final proof whose pending lists are within the cap (`Final.Short`), which `RAccepts` asks, it
makes at most `digestCalls` calls, on every answer of the permutation. `digestCalls` is a term
of the instance's sizes alone: the state hash, a pending chain of at most `cap` public inputs
for each kind, and one accumulator's digest for each kind.

This bounds the digests' calls. It does not bound the calls of the last fold's verifier, the
other reader of the fixed sponge (`variant_r_accepts_iff_digests`). `variant_r_verifier_calls`
bounds both. At the instance the digests are at most 637 calls (`rDigestCalls`). -/
theorem variant_r_digest_calls {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
    {cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    (h : HashInput R.types) {f : R.Final} (hf : f.Short R) :
    (R.digestsM h f).QueryBound R.digestCalls :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.queryBound_digestsM R h hf

/-- DR-041, section 7, variant R: the deployed final verifier reads the fixed sponge through
`digestsM` and the last fold's verifier alone. For every function `O` on the sponge's states and
every claim with a proof `p`, `RAccepts` holds exactly when `AcceptsWith` holds at the digests
`D` that `digestsM` returns on the fixed sponge. `AcceptsWith` is a predicate of `D`: the claim
has a step, the fresh instance carries the state hash of `D`, the last fold's verifier accepts
into a running instance that passes the lattice final check, the certificate calls accept on
`O`, the final proof matches `D`, its pending lists are within the cap, and the claim has fewer
than `q` steps.

So the calls of one deployed final verification are those of the certificate checks
(`variant_r_final_calls`), of the digests (`variant_r_digest_calls`) and of the last fold's
verifier. `variant_r_verifier_calls` and `variant_r_accepts_iff_verifier` put the three in one
computation and bound its queries. The key's elements are a constant of the parameter set and
are not counted. -/
theorem variant_r_accepts_iff_digests {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    [Fact (NonSquare q r)] [NeZero N] (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    {claim : Claim R.types (Slots X.shape.AccWitness × R.Final)}
    {p : FinalProof R.types (Slots X.shape.AccWitness × R.Final)} (hp : claim.proof = some p) :
    R.RAccepts O claim ↔ R.AcceptsWith O claim p
      ((R.digestsM ⟨R.scheme.key, claim.steps, claim.z0, claim.zn, p.running⟩
        p.decider.2).run X.sponge.permute) :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.rAccepts_iff_with R O hp

/-- DR-041, section 7, variant R: the calls of the whole deployed final verifier. `verifierM` is
one computation whose queries are the calls of the fixed sponge's permutation and of the
certificates' permutation, and whose result is a proposition. On every claim, of any number of
steps, and on every answer to a query, it makes at most `spongeCalls + finalCalls rt` queries,
at a positive rate, accumulator width and mid squeeze. Both are terms of the instance's sizes
alone: `spongeCalls` is `digestCalls` and `foldCalls`, the larger of the light fold's and the
refresh fold's transcript over both kinds, and `finalCalls` is the certificate checks' count of
`variant_r_final_calls`. `variant_r_accepts_iff_verifier` says that this computation is the
deployed final verifier.

What the count covers. The last fold's verifier is in the computation: it decodes the proof into
its typed fields before any call, and a proof of another length than its kind's, or one that
does not decode, is rejected with no call of the fold's transcript. A final proof with a pending
list above the cap is rejected with no call. At the instance the bound is 129,153,736 calls with
9 children and 129,153,838 with 10 (`V1RVerifierCalls`, `V1RVerifierCallsTen`).

What it does not say. The bound counts calls and not the work between them, so it is not a
running time, and it does not state that the verifier is succinct. `verifierM` is not marked
computable. The two kinds of query are separate oracles here. In the deployed scheme one
Poseidon2 answers both.

What a verifier does beyond the counted calls, read from the definitions. It derives the
commitment key from the seed with SHAKE128, `κ · 2^ℓ₁` ring elements, 17 · 2^20 at the instance
(`deriveKey`). It runs the lattice decider `laneDecide` on each of the two slot witnesses in
full: the commitment equation `A w = cm`, the claim rows and the norm bound. It computes each
kind's parameter digest, a Poseidon2 hash of the seed, the kind's whole constraint system and
its layout words (`ppDigest`, read as the key `ppElems`): these are calls of the fixed sponge's
permutation outside this count, and the digest is a constant of the parameter set that a
verifier can compute once and keep. `variant_r_keyed_verifier_calls` counts them. It derives
the sponges' tags with
SHAKE256 (`Duplex.tag`). It runs the fold verifier's sum-check and recombination checks
(`laneHolds`, `laneRefreshHolds`). It does the algebra of the compiled verifier and of the two
hash deciders between their calls. And it compares the fresh instance's output with the state
hash and checks that the step count is below `q`. -/
theorem variant_r_verifier_calls {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
    {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    [Fact (NonSquare q r)] [NeZero N] (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.verifierM (rt := rt) claim).QueryBound (R.spongeCalls + R.finalCalls rt) :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.queryBound_verifierM R hr hw hmid claim

/-- DR-041, section 7, variant R: the counted computation `verifierM` is the deployed final
verifier. It takes DR-008's sponge as the fixed sponge, `q ≤ 2^64` and lengths below `2^32`. On
every function `O` on the certificates' sponge's states and every claim, `RAccepts` holds on `O`
exactly when the proposition that `verifierM` returns holds, with the fixed sponge's permutation
answering the calls of the fixed sponge and `O` the calls of the certificates' permutation.

The result is a proposition and not a Boolean: the lattice final check and the match of the
final proof with the digests read neither permutation and are asked as propositions, with no
program that decides them. `variant_r_verifier_calls` bounds the computation's queries. -/
theorem variant_r_accepts_iff_verifier {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    [Fact (NonSquare q r)] [NeZero N] (hX : X.sponge = Duplex.v1) (hq : q ≤ 2 ^ 64)
    (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : X.K + 1 < 2 ^ 32)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    R.RAccepts O claim ↔ (R.verifierM claim).run (Sum.map X.sponge.permute O) :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.rAccepts_iff_verifierM R hX hq hℓ hℓ₂ hK O claim

/-- DR-041, section 7, variant R: the calls of the deployed final verifier that computes its
key. `keyedVerifierM` computes each kind's key digest on the fixed sponge (`keyM`) and runs the
final verifier under the computed key. On every claim, of any number of steps, and on every
answer to a query, it makes at most `keyCalls + (spongeCalls + finalCalls rt)` queries, at a
positive rate, accumulator width and mid squeeze. `keyCalls` is one hash of `keyLen` elements a
kind at rate 12: 8 for the seed, 2 for the rank and the key's length, the words of the kind's
constraint system (`ccsWords`) and its layout words.

`keyCalls` is not a term of the instance's sizes alone. The words of a constraint system count
its matrices' nonzero cells, three words a cell, so the term grows with the step circuits and
with the application's block. A step circuit's words are at most 170 and three for each term of
the kind's rows and of the block's, with one term for each constant of a row's four forms
(`length_ccsWords_rStepIVC_le`, `V1RKeyedVerifierTerms`). No theorem here counts those terms,
so the term has no number at the instance (`V1RKeyedVerifierCalls`).

What is still outside the count: the commitment key's derivation with SHAKE128, the lattice
deciders on both witnesses, the tags' derivation with SHAKE256, the fold verifier's sum-check
and recombination checks, the algebra between calls and the final comparisons
(`variant_r_verifier_calls`). -/
theorem variant_r_keyed_verifier_calls {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    [Fact (NonSquare q r)] [NeZero N] (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.keyedVerifierM (rt := rt) claim).QueryBound
      (X.keyCalls + (R.spongeCalls + R.finalCalls rt)) :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.queryBound_keyedVerifierM R hr hw hmid claim

/-- DR-041, section 7, variant R: the verifier that computes its key is the deployed final
verifier. It takes DR-008's sponge as the fixed sponge, `q ≤ 2^64` and lengths below `2^32`. On
every function `O` on the certificates' sponge's states and every claim, `RAccepts` holds on `O`
exactly when the proposition that `keyedVerifierM` returns holds, with the fixed sponge's
permutation answering the calls of the fixed sponge, the key's among them, and `O` the calls of
the certificates' permutation. -/
theorem variant_r_accepts_iff_keyed_verifier {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    [Fact (NonSquare q r)] [NeZero N] (hX : X.sponge = Duplex.v1) (hq : q ≤ 2 ^ 64)
    (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : X.K + 1 < 2 ^ 32)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    R.RAccepts O claim ↔ (R.keyedVerifierM claim).run (Sum.map X.sponge.permute O) :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.rAccepts_iff_keyedVerifierM R hX hq hℓ hℓ₂ hK O claim

/-- DR-041, section 7, variant R: the size of an accepted deployed final proof. For every
function `O` on the sponge's states and every claim that `RAccepts` accepts on `O`, of any
number of steps, the claim's proof holds at most `proofBound` elements of `ℤ_q` (`proofElems`).
`proofBound` is a term of the instance's sizes alone: the lattice part, 38 elements for the side
state and the exported statement, and `finalElems` for the certificate part, which is for each
kind `cap` pending public inputs, one tail certificate with paths of the trees' heights, and
one accumulator with its witness.

What `proofElems` counts. An accumulator and its witness are counted by injective encodings
(`CompiledStep.encAcc`, `encWord`). A certificate is counted field by field of its type with no
encoding behind the count: an element of `K` as its coordinates, a digest as its length, a path
step as its sibling digests and not its index. The lattice part is counted by the lengths of
the two-slot scheme's own encodings in 8-byte words, and the fold proof by its bytes, whose
length the fold verifier fixes. No encoding of the whole proof is given, so this is a count of
elements and not the length of a serialization.

The bound is for accepted claims: it uses that the verifier rejects a pending list longer than
the cap and a tail certificate whose paths do not have the trees' heights. At the instance the
certificate part is at most 285,338,912 elements and the whole proof at most 419,573,410 with 9
children and 419,574,638 with 10 (`rFinalElems`, `V1RProofSize`, `V1RProofSizeTen`). The proof
is not small. -/
theorem variant_r_proof_size {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
    {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    [Fact (NonSquare q r)] [NeZero N] {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {claim : Claim R.types (Slots X.shape.AccWitness × R.Final)} (h : R.RAccepts O claim)
    {p : FinalProof R.types (Slots X.shape.AccWitness × R.Final)} (hp : claim.proof = some p) :
    R.proofElems p ≤ R.proofBound :=
  Exec.IVC.LaneTwoSlotIVC.VariantR.proofElems_le_of_rAccepts R h hp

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

The one compiled step `Z` serves both kinds: the certificate of a kind is `Z` read on that
kind's system at that kind's transcript tag (`kindTag`), and the verifier's block reads the
system through the dummy claim alone. The block starts its transcript from the tag of the kind
that the circuit's bit names, so its rows give acceptance by that kind's compiled verifier. Both
kinds share `Z`'s tree capacities. The certificate is in the circuit's witness and in no
digest. -/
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
      (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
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
          (4 + 4) ν kind)).length + (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
    (rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
        (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
          (4 + 4) ν) lays words Z S hold).StepSound kind
      (rStepLayout X h8 G (rConsts X (CompiledStep.accLen Z))
        (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
          (4 + 4) ν) lays words Z S hold cols kind)
      fun _ _ => True :=
  Exec.Circuit.TwoSlotStep.idealStep_sound X h8 G lays words Z S hold hX cols kind hR

end ProtogaLattice.Claims.TwoAccumulator
