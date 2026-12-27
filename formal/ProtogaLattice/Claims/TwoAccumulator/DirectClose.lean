import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectClose
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCalls

/-! # Two-slot IVC, variant R: the direct close, a final proof with no tail certificate and no lattice witness -/

namespace ProtogaLattice.Claims.TwoAccumulator

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
open ProtogaLattice.RoK.PermQuery ProtogaLattice.RoK.OracleComp
open ProtogaLattice.Params.TwoSlot (limit digitRange expansion)

open Classical in
/-- DR-044, section 3, "The ideal model and the extractor", the statement for the ideal direct
close of variant R. A bound on the share of the permutations on which the ideal direct close
accepts and the extractor `directExtractionOf` fails. It is not a bound on the chance of
accepting a false claim, and it is not a statement about the deployed step circuits.

The scheme is variant R with its state, its fold verifier and its step circuits unchanged. The
final proof holds the last running instance and side state, each kind's pending steps and the
last step with their public inputs and full circuit assignments, and each kind's hash
accumulator with the message of its codeword and the Merkle paths of the positions that the
kind's spot-check decider opens. It holds no tail certificate, no accumulated word and no
lattice witness. The final verifier `DirectCloseIdealAccepts` checks that these open the state
hash and the pending and accumulator digests, that each uncertified step's circuit is satisfied
by its assignment at its public input, that the last public input's output half is the claimed
state's hash, the depth caps and `n < q`, and it decides each kind's accumulator at the opened
positions (`CompiledStep.spotDecideM`). It is also given each kind's exported certificates in
full, checks that their statements open the kind's export digest, and checks each of at most
`bound kind` of them on the permutation, so it is not succinct.

It takes the hypotheses of `variant_r_ideal_knowledge_sound`, each spot-check decider's
capacity in `roots`, a tree node's children within the rate, a positive number of opened
positions, and field elements numbered below the field's size. Against an adversary of at most
`Q` forward and backward queries, the verifier accepts a claim for which `directExtractionOf`
is not `IdealValid` on at most a `directError` share of the permutations, at
`Q + directCalls rt bound` queries and any number of steps. The error has each kind's step
error once, the tree escapes and each kind's spot-check error once, and no factor in the number
of certificates or steps. A valid extraction is the witnesses of a valid run from `z_0` to
`z_n`, or a collision of a fixed sponge on two different lists of elements. The extractor is a
function of the trace of the adversary followed by the final verifier's calls, and of the
claim. No claim bounds its running time or the share on which it returns a collision
(`OpenSecurity.two_slot_ideal_sponge_collision`).

The final verifier does not run the last lattice fold and decides no lattice accumulator. No
hypothesis is on the lattice accumulators of the last running instance, on the soundness of the
lattice fold, on the commitment key or on Module-SIS, and the outcome has no Module-SIS branch.
The step circuit of the next step runs a lattice fold's verifier, but an accumulator that is
never decided binds nothing: nothing that the final verifier accepts depends on the lattice
commitment, and the security rests on the hash certificates and Poseidon2 alone. DR-043's
compression argument is the optional full check of the two lattice accumulators. -/
theorem direct_close_ideal_knowledge_sound {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
    [DecidableEq K] {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {roots : Finset (Fin cp → ZMod q)}
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (R.DirectCloseIdealClaim Ds)}
    {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (htag : ∀ kind, (Ds kind).tag ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hn : ∀ kind, 0 < (Ds kind).queries)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {Q : ℕ} (hA : A.QueryBound Q) (bound : CircuitKind → ℕ) :
    (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        ¬ R.IdealValid (A.run (answer σ)).1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (directCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      directError R.steps Ds rt roots err bound (Q + directCalls R.steps Ds rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  R.directClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal han htag hfr
    had har haa hr hw hmid hn hval hlt hA bound

open Classical in
/-- The conditional form of `direct_close_ideal_knowledge_sound` with no collision outcome.
Take its hypotheses and an adversary for which the ideal direct close accepts and
`directExtractionOf` returns a collision of a fixed sponge (`IsCollision`) on at most an `ε`
share of the permutations. Then the ideal direct close accepts a claim for which
`directExtractionOf` is not the witnesses of a valid run from `z_0` to `z_n` on at most a
`directError + ε` share of the permutations. The hypothesis is on this adversary followed by
this extractor. No theorem derives it from `OpenSecurity.two_slot_ideal_sponge_collision`. -/
theorem direct_close_ideal_history_sound {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
    [DecidableEq K] {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {roots : Finset (Fin cp → ZMod q)}
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (R.DirectCloseIdealClaim Ds)}
    {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (htag : ∀ kind, (Ds kind).tag ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hn : ∀ kind, 0 < (Ds kind).queries)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {Q : ℕ} (hA : A.QueryBound Q) (bound : CircuitKind → ℕ) {ε : ℝ}
    (hcol : (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        R.IsCollision (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (directCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      ε * (Fintype.card (Block (ZMod q) rt cp)).factorial) :
    (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        ¬ R.IsHistory (A.run (answer σ)).1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (directCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      (directError R.steps Ds rt roots err bound (Q + directCalls R.steps Ds rt bound) + ε) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  R.directClose_history_trace sound ranged hsys hcap hq hstep hfl hfn hal han htag hfr had har
    haa hr hw hmid hn hval hlt hA bound hcol

open Classical in
/-- DR-046: `direct_close_ideal_history_sound` for the application. A refresh step runs no
application. Under the hypotheses of `direct_close_ideal_history_sound`, the ideal direct close
accepts a claim of `n` steps for which `directExtractionOf` does not hold a valid run of the
application from `z_0` to `z_n` of exactly `n − restCount X.cap base n` steps
(`IsApplicationRun`) on at most a `directError + ε` share of the permutations.
`restCount X.cap base n` is the number of refresh steps that `Schedule.advance` places among the
first `n` steps. -/
theorem direct_close_ideal_application_sound {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
    [DecidableEq K] {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {roots : Finset (Fin cp → ZMod q)}
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (R.DirectCloseIdealClaim Ds)}
    {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (htag : ∀ kind, (Ds kind).tag ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hn : ∀ kind, 0 < (Ds kind).queries)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {Q : ℕ} (hA : A.QueryBound Q) (bound : CircuitKind → ℕ) {ε : ℝ}
    (hcol : (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        R.IsCollision (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (directCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      ε * (Fintype.card (Block (ZMod q) rt cp)).factorial) :
    (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        ¬ R.IsApplicationRun (A.run (answer σ)).1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (directCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      (directError R.steps Ds rt roots err bound (Q + directCalls R.steps Ds rt bound) + ε) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  le_trans (R.card_not_application_le _ _ _)
    (direct_close_ideal_history_sound R sound ranged hsys hcap hq hstep hfl hfn hal han htag hfr
      had har haa hr hw hmid hn hval hlt hA bound hcol)

/-- DR-044, section 3: the ideal and the clear final verifier of the direct close read one
state and one final proof. The ideal direct close accepts a claim with certificates on `O`
exactly when the clear one accepts the claim on `O` and, for a claim with a proof, each kind
has at most its bound of certificates, the compiled verifier of its kind accepts each on `O`,
and the statements of each kind's certificates open its export digest in the last running
instance. The clear verifier reads no exported certificate, and no theorem turns an accepted
clear claim into those certificates: that is the open proposition
`OpenSecurity.two_slot_direct_close_transfer`. -/
theorem direct_close_ideal_accepts_iff {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (bound : CircuitKind → ℕ)
    (E : ∀ kind, List (R.Cert kind)) (claim : R.DirectCloseClaim Ds) :
    R.DirectCloseIdealAccepts Ds O bound (claim, E) ↔
      R.DirectCloseAccepts Ds O claim ∧ ∀ p, claim.proof = some p →
        (∀ kind, (E kind).length ≤ bound kind) ∧
          (∀ kind, ∀ C ∈ E kind, R.Verified O kind C) ∧
          ∀ kind, chainDigest (R.expHash kind) ((E kind).map R.stmt) =
            p.running.2.exp.get kind :=
  R.directCloseIdealAccepts_iff O bound E claim

/-- DR-044, section 4: completeness of the clear direct close for the honest prover as a
function. Under the hypotheses of `variant_r_complete_explicit`, for every valid run of fewer
than `q` steps, the clear final verifier of the direct close accepts on `O` the claim with the
final proof `proveDirectWith` of the certifier `honestCertifier`. Every part of that proof is a
function of the run, the layouts, the default certificates and `O`: the assignments are those
the step circuits' layouts write, and each spot opening is `CompiledStep.spotOpen` of the
accumulator's witness. At `O := Duplex.poseidonZ q` this is the deployed step circuits'
completeness (`VariantR.directClose_complete_poseidon`). -/
theorem direct_close_complete_explicit {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
    [DecidableEq K] {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M)
    (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (lat : ∀ kind, X.Layout kind) (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind)
    (D : ∀ k, R.Cert k)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) (R.Verified O))
    (hD : ∀ k, R.Verified O k (D k))
    (hsys : X.Compiles R.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (R.steps kind).step.degree)
    (hnodes : ∀ kind, Function.Injective
      fun j : Fin ((R.steps kind).step.roundDegree + 1) => (j.val : K))
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) :
    R.DirectCloseAccepts Ds O ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
      R.proveDirectWith Ds (X.prover lat) (R.honestCertifier O C₀) lay D O z0 ωs⟩ :=
  R.directClose_complete_explicit hq h5 hM hb Ch hC hT hcap fits lat lay D hlay hD hsys C₀ hcode
    hdeg hnodes hnF hnA hwidth z0 ωs valid short

/-- DR-046: `direct_close_complete_explicit` for a run of the application. The honest prover
puts a rest at every refresh step that the schedule places (`withRests`). Under the hypotheses
of `direct_close_complete_explicit` with a positive cap, for every valid run `ωs` of the
application whose run with rests has fewer than `q` steps, the direct close accepts on `O` the
honest prover's claim from `z_0` to the application's last state, and the claim's steps less
the schedule's refresh steps are the application's steps. -/
theorem direct_close_complete_application {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
    [DecidableEq K] {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M)
    (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (lat : ∀ kind, X.Layout kind) (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind)
    (D : ∀ k, R.Cert k)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) (R.Verified O))
    (hD : ∀ k, R.Verified O k (D k))
    (hsys : X.Compiles R.steps) (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (R.steps kind).step.degree)
    (hnodes : ∀ kind, Function.Injective
      fun j : Fin ((R.steps kind).step.roundDegree + 1) => (j.val : K))
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hpos : 0 < X.cap) (z0 : X.shape.State) (ωs : List X.shape.Witness)
    (valid : X.scheme.ValidRun z0 ωs) (short : (X.withRests z0 ωs).length < q) :
    R.DirectCloseAccepts Ds O ⟨(X.withRests z0 ωs).length, z0, ωs.foldl X.F z0,
        R.proveDirectWith Ds (X.prover lat) (R.honestCertifier O C₀) lay D O z0
          (X.withRests z0 ωs)⟩ ∧
      (X.withRests z0 ωs).length - restCount X.cap base (X.withRests z0 ωs).length =
        ωs.length := by
  obtain ⟨hrun, -, hend⟩ := X.scheduledRun_withRests hpos valid
  refine ⟨?_, X.withRests_length hpos z0 ωs⟩
  have h := direct_close_complete_explicit R (Ds := Ds) hq h5 hM hb Ch hC hT hcap fits lat lay D hlay hD
    hsys C₀ hcode hdeg hnodes hnF hnA hwidth z0 (X.withRests z0 ωs) hrun short
  have e : (X.withRests z0 ωs).foldl R.scheme.step z0 = ωs.foldl X.F z0 := hend
  rw [← e]
  exact h

/-- DR-044, section 4: the ideal direct close accepts the honest prover as a function, with its
certificates. Under the hypotheses of `direct_close_complete_explicit` with any predicate
`Good` on certificates that the defaults `D` and every certificate that the compiled verifier
accepts on `O` meet, at every bound that is at least each kind's number of refresh folds among
the run's `n − 1` folds. Step circuits that run no compiled verifier meet `hlay` with `Good`
true of every certificate, and then `D` is any certificates and `O` any function. So the
hypotheses of `direct_close_ideal_knowledge_sound` are met on every permutation by an accepted
claim. -/
theorem direct_close_ideal_complete_explicit {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
    [DecidableEq K] {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M)
    (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap) (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K)
    (lat : ∀ kind, X.Layout kind) (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind)
    (D : ∀ k, R.Cert k) (Good : ∀ k, R.Cert k → Prop)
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
    R.DirectCloseIdealAccepts Ds O bound
      (⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
          R.proveDirectWith Ds (X.prover lat) (R.honestCertifier O C₀) lay D O z0 ωs⟩,
        R.directExportsWith (X.prover lat) (R.honestCertifier O C₀) lay D O z0 ωs) :=
  R.directClose_ideal_complete_explicit hq h5 hM hb Ch hC hT hcap fits lat lay D Good hlay hgood
    hD hsys C₀ hcode hdeg hnodes hnF hnA hwidth z0 ωs valid short bound hbound

/-- DR-044, section 5: the clear verifier of the direct close is one counted computation. The
clear final verifier accepts a claim on `O` exactly when `directCloseVerifierM` returns a true
proposition, with the instance's fixed sponge answering its calls of the fixed sponge and `O`
its calls of the spot-check deciders' permutation. No fold verifier runs, so nothing is asked
of the sponge. This is the predicate that a later compression argument takes as its
statement. -/
theorem direct_close_accepts_iff_verifier {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (claim : R.DirectCloseClaim Ds) :
    R.DirectCloseAccepts Ds O claim ↔
      (R.directCloseVerifierM claim).run (Sum.map X.sponge.permute O) :=
  R.directCloseAccepts_iff_verifierM O claim

/-- DR-044, section 5: the calls of one clear verification of the direct close. On every claim,
of any number of steps, and on every answer of either permutation, `directCloseVerifierM` makes
at most `directCloseCalls` permutation calls: the digests' calls of the fixed sponge
(`digestCalls`, the count of the final verifier with tail certificates) and one spot-check
decider a kind. The count leaves out the evaluation of the uncertified steps' circuits on their
assignments, the encoding of each message at the opened positions, the evaluation of each
accumulator's claim, and the key's digest. At v1's sizes with 134 positions it is 1,403,359
(`V1RDirectCloseVerifier`). -/
theorem direct_close_verifier_calls {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
    (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize) (claim : R.DirectCloseClaim Ds) :
    (R.directCloseVerifierM (rt := rt) claim).QueryBound (R.directCloseCalls Ds rt) :=
  R.queryBound_directCloseVerifierM hr hw hmid claim

/-- DR-044, section 5: the size of an accepted final proof of the direct close. Every final
proof that the clear direct close accepts, for a claim of any number of steps and on any
function `O`, holds at most `directProofBound` elements of `ℤ_q`: both lattice accumulators of
the running instance, the schedule and the side state, for each kind at most `cap` pending
steps with a public input and an assignment each and one accumulator with its message and one
path of the tree's height for each opened position, and the last step. At v1's sizes with 134
positions the bound is 287,366,797 (`V1RDirectCloseVerifier`). The count is field by field of
the proof's type, and no encoding of the whole proof is given. -/
theorem direct_close_proof_size {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
    [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
    {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {claim : R.DirectCloseClaim Ds}
    (h : R.DirectCloseAccepts Ds O claim)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    (hp : claim.proof = some p) : R.directProofElems p ≤ R.directProofBound Ds :=
  R.directProofElems_le_of_accepts h hp

end ProtogaLattice.Claims.TwoAccumulator
