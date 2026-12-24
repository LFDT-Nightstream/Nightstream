import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificateRange
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificateComplete

/-! # Two-slot IVC with a hash certificate log, variant L: long runs, the final check's calls and completeness -/

namespace ProtogaLattice.Claims.TwoAccumulator

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
open ProtogaLattice.RoK.PermQuery
open ProtogaLattice.Params.TwoSlot (limit digitRange expansion)

open Classical in
/-- DR-041, "Security argument", the statement for variant L. A bound on the share of the
permutations of the certificates' sponge on which the final verifier of the two-slot IVC with a
certificate log accepts and the extractor `certExtractionOf` fails. It is not a bound on the
chance of accepting a false claim: the state hash and the accumulator digest use a fixed sponge,
which costs the adversary no query, and a `SpongeCollision` of it counts as a valid extraction,
so a bound on forgeries needs also an efficient extractor and collision resistance of that fixed
sponge (`OpenCost.two_slot_certificate_extractor`, `OpenSecurity.two_slot_sponge_collision`),
which are unproved.

It takes both step circuits sound for layouts that read depths below `q`, a compiled step of
each kind on that kind's CCS and sound within `err kind`, a cap below `q`, `q ≤ 2^64`, one old
accumulator place or more, the four tree capacities in `roots`, digests within a positive rate,
and positive accumulator digests, widths and mid squeezes. Against an adversary of at most `Q`
forward and backward queries that outputs a claim with a log, the final verifier `CertAccepts`
accepts a claim for which `certExtractionOf` is not valid in range on at most a `certFirstError`
share of the permutations, at `Q + certCalls rt bound` queries and any number of steps. The
error is each kind's step error once, at `bound` times the compiled verifier's calls more
queries, plus the tree escapes: it does not add over the certificates. One adversary against the
step runs the log adversary, the final check and the compiled verifier on each certificate, and
outputs the first that fails. A valid extraction is the witnesses of a valid run from `z_0` to
`z_n`, or a `SpongeCollision` of the fixed state sponge or digest sponge between inputs in
range. The extractor is a function of the trace of the adversary followed by the final check,
and of the claim. Its definition makes no classical choice, the corrector `ec` is a parameter
that may, and no claim bounds its running time. The final verifier checks every certificate of
both chains, each of at most `bound` certificates. No hypothesis is on the soundness of the
lattice fold, on the commitment key or on Module-SIS, and the outcome has no Module-SIS
branch. -/
theorem certificate_knowledge_sound {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} [Fact (NonSquare q r)] [NeZero N] {K : Type}
    [Field K] [Algebra (ZMod q) K] [DecidableEq K] {rt cp ν lam l₂ sp tq ρ : ℕ}
    {Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {lay : ∀ kind, X.Layout kind} (sound : ∀ kind, X.StepSound kind (lay kind))
    (ranged : ∀ kind, X.StepRanged kind (lay kind)) (hsys : X.Compiles Zs) (hcap : X.cap < q)
    (hq : q ≤ 2 ^ 64) (hl : 0 < l₂) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec rt (err kind))
    {roots : Finset (Fin cp → ZMod q)}
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ rt) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))}
    {Q : ℕ} (hA : A.QueryBound Q) (bound : ℕ) :
    (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        ¬ X.InRangeValid (A.run (answer σ)) (X.certExtractionOf lay C₀ ec
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      certFirstError Zs rt roots err bound (Q + certCalls Zs rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  Exec.IVC.LaneTwoSlotIVC.certified_knowledgeSound_trace_firstFail sound ranged hsys hcap hq hl
    hstep hfl hfn hal han hfr had har hr hw hmid hA bound

open Classical in
/-- The conditional form of `certificate_knowledge_sound` with no collision outcome. Take its
hypotheses and an adversary for which the final verifier accepts and `certExtractionOf` returns a
`SpongeCollision` on at most an `ε` share of the permutations. Then the final verifier accepts a
claim for which `certExtractionOf` is not the witnesses of a valid run from `z_0` to `z_n` on at
most a `certFirstError + ε` share of the permutations. The hypothesis is on this adversary followed by
this extractor. No theorem derives it from `OpenSecurity.two_slot_sponge_collision`, which is
about a machine with a random tape and no permutation, and no claim bounds the extractor's
running time. -/
theorem certificate_history_sound {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} [Fact (NonSquare q r)] [NeZero N] {K : Type}
    [Field K] [Algebra (ZMod q) K] [DecidableEq K] {rt cp ν lam l₂ sp tq ρ : ℕ}
    {Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {lay : ∀ kind, X.Layout kind} (sound : ∀ kind, X.StepSound kind (lay kind))
    (ranged : ∀ kind, X.StepRanged kind (lay kind)) (hsys : X.Compiles Zs) (hcap : X.cap < q)
    (hq : q ≤ 2 ^ 64) (hl : 0 < l₂) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec rt (err kind))
    {roots : Finset (Fin cp → ZMod q)}
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ rt) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))}
    {Q : ℕ} (hA : A.QueryBound Q) (bound : ℕ) {ε : ℝ}
    (hcol : (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        X.IsCollision (X.certExtractionOf lay C₀ ec
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      ε * (Fintype.card (Block (ZMod q) rt cp)).factorial) :
    (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        ¬ X.IsHistory (A.run (answer σ)) (X.certExtractionOf lay C₀ ec
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      (certFirstError Zs rt roots err bound (Q + certCalls Zs rt bound) + ε) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  Exec.IVC.LaneTwoSlotIVC.certified_history_trace_firstFail sound ranged hsys hcap hq hl hstep
    hfl hfn hal han hfr had har hr hw hmid hA bound hcol

/-- The check of a claim's log calls the permutation at most `certCalls rt bound` times, on every
claim, at a positive rate, accumulator width and mid squeeze. `certCalls` is the sum over the two
kinds of `chainCalls`, which charges the compiled verifier's calls for each of `bound`
certificates and the decider's calls once. This is an upper bound on the calls. No claim bounds
the verifier's other work. -/
theorem certificate_check_calls {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
    {rt cp ν lam l₂ sp tq ρ : ℕ} {Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ} (hr : 0 < rt)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize) (bound : ℕ)
    (c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)) :
    (claimCheckM (rt := rt) bound c).QueryBound (certCalls Zs rt bound) :=
  Exec.IVC.LaneTwoSlotIVC.queryBound_claimCheckM hr hw hmid bound c

/-- Validity in range implies `Extraction.Valid` for every `Relations`: a `SpongeCollision` is
two different hash inputs with one state hash. So the share that `certificate_knowledge_sound`
bounds contains every accepted claim whose extraction is not `Extraction.Valid`. -/
theorem certificate_valid_of_in_range {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact q.Prime] {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} [Fact (NonSquare q r)]
    [NeZero N] (R : Relations X.types) {P : Type} {c : Claim X.types P}
    {e : Extraction X.types} (h : X.InRangeValid c e) : e.Valid X.scheme R c :=
  Exec.IVC.LaneTwoSlotIVC.InRangeValid.valid R h

/-- DR-041, section 1 and "Variant L". Completeness of the final verifier of variant L for the
honest prover. It takes the hypotheses of `lane_complete`, compiled steps on the kinds' systems
whose codes extend one base code `C₀`, trees of at least `2^ν` leaves, a positive width, and each
kind's system of degree at most its compiled step's. For every valid run of fewer than `q` steps
and every function `O` on the sponge's states, some log is the honest prover's for the run, each
kind's chain has `⌈n_kind / fresh.width⌉` certificates, and `CertAccepts` holds of the honest
prover's claim with that log on `O` at every bound that is at least `certBound`. The number of
certificates grows with the run, so one bound covers runs up to a length. -/
theorem certificate_log_complete {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
    [DecidableEq K] [Fintype K] {rt cp ν lam l₂ sp tq ρ : ℕ}
    {Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ}
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} [Fact (NonSquare q r)] [NeZero N]
    (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lay : ∀ kind, X.Layout kind)
    (hlay : ∀ kind, X.StepComplete kind (lay kind)) (hsys : X.Compiles Zs)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (Zs kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (Zs kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (Zs kind).fresh.arity ^ (Zs kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (Zs kind).acc.arity ^ (Zs kind).accHeight)
    (hwidth : ∀ kind, 0 < (Zs kind).fresh.width)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : X.scheme.ValidRun z0 ωs)
    (short : ωs.length < q) :
    ∃ log : X.CertLog Zs, log.Honest O C₀ (X.honestRun lay z0 ωs) ∧
      (∀ kind, (log.chains kind).certs.length =
        certCount (Zs kind).fresh.width (kindCount X.cap kind ωs.length)) ∧
      ∀ bound, X.certBound Zs ωs.length ≤ bound →
        X.CertAccepts Zs O bound ⟨ωs.length, z0, ωs.foldl X.scheme.step z0,
          ((X.prover lay).prove X.config z0 ωs).map fun p =>
            ⟨p.running, p.fresh, p.proof, p.decider, log⟩⟩ :=
  Exec.IVC.LaneTwoSlotIVC.certified_complete hq h5 hM hb Ch hC hT hcap fits lay hlay hsys C₀
    hcode hdeg hnF hnA hwidth z0 ωs valid short

end ProtogaLattice.Claims.TwoAccumulator
