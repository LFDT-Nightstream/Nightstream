import ProtogaLattice.Spec.IVC.Scheme.TwoSlotRDirectClose
import ProtogaLattice.Proofs.IVC.Scheme.DirectClose
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotIdeal
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRProverExplicit

/-!
# The direct close of variant R: knowledge soundness and completeness

Decision record: `paper/decisions/DR-044-direct-close.md`. Paper: ePrint 2023/1646, Section 6.3,
Theorem 6.5, for the extractor's walk.

`Proofs.IVC.Scheme.DirectClose` proves knowledge soundness of the ideal direct close of an
abstract ideal scheme. Here it is instantiated with variant R, as
`Proofs.IVC.Scheme.TwoSlotIdeal` instantiates the scheme with tail certificates, and the honest
prover of `Spec.IVC.Scheme.TwoSlotRDirectClose` is shown to be accepted by both final verifiers.

* `directCloseAccepts_iff`: the clear final verifier as checks without a computation.
* `directCloseIdealAccepts_iff`: **the ideal final verifier accepts a claim with certificates
  exactly when the clear one accepts the claim** and the certificates are within the bound,
  verify and open the export digests. The two verifiers read one state.
* `directClose_knowledgeSound_trace`: **knowledge soundness of the ideal direct close of
  variant R, with the extractor of the trace alone.**
* `directClose_history_trace`: under a bound on the collisions that the extractor returns, an
  accepted claim has a valid history.
* `honest_directAccepts`: the direct close of an honest state is accepted.
* `directCompleteWith_of_correct`, `directIdealCompleteWith_of_correct`: both final verifiers
  accept the honest prover, for a correct certifier.
* `directClose_complete_explicit`, `directClose_ideal_complete_explicit`,
  `directClose_complete_poseidon`: **completeness for the honest prover as a function**, on
  every function `O`, with the certificates for the ideal verifier, and on DR-008's Poseidon2.
* `directExportsWith_length`, `directClose_exports_explicit`: the honest prover hands the
  ideal verifier one certificate for each refresh fold.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree

open ProtogaLattice.RoK.PermQuery
open ProtogaLattice.Params.TwoSlot (limit digitRange expansion)

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]

/-! ## The two final verifiers -/

/-- **The clear final verifier of the direct close, as checks without a computation**: the
checks that read no permutation, and for a claim with a proof, the spot-check decider accepts
each kind's accumulator on `O` and each kind has at most `cap` pending steps. -/
theorem directCloseAccepts_iff (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : R.DirectCloseClaim Ds) :
    R.DirectCloseAccepts Ds O claim ↔
      claim.Checks R.state (fun kind x w => (R.steps kind).step.system.Sat x w)
          (fun U => U.1.schedule.within X.cap) q ∧
        ∀ p, claim.proof = some p →
          (∀ kind a W, p.close.acc kind = some (a, W) →
            ((R.steps kind).spotDecideM (Ds kind) a W).run O = true) ∧
          DirectClose.Short (R := R) (Ds := Ds) p.close := by
  obtain ⟨n, z0, zn, proof⟩ := claim
  rcases proof with _ | p
  · simp [DirectCloseAccepts, directCheckM, OracleComp.run_pure']
  · have hrun := run_directCheckM (Zs := R.steps) (Ds := Ds) (PD := Fin 4 → Fin q)
      (AD := Fin 4 → Fin q) (ED := Fin 4 → Fin q) (hl := R.old) (T := R.types) (r := rt) O
      (fun _ => 0) (claim := ((⟨n, z0, zn, some p⟩ : R.DirectCloseClaim Ds), fun _ => []))
      (p := p) rfl
    simp only [DirectCloseAccepts, hrun, run_directKindCheckM, List.length_nil, le_refl,
      implies_true, List.not_mem_nil, false_implies, true_and, Option.some.injEq, forall_eq']

/-- **A claim of the direct close with certificates is an accepted ideal claim exactly when**
the clear final verifier accepts the claim and, for a claim with a proof, each kind has at most
its bound of certificates, the compiled verifier of its kind accepts each on `O`, and the
statements of each kind's certificates open its export digest in the last running instance.
The two verifiers read one state and one final proof. -/
theorem directCloseIdealAccepts_iff (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (bound : CircuitKind → ℕ) (E : ∀ kind, List (R.Cert kind)) (claim : R.DirectCloseClaim Ds) :
    R.DirectCloseIdealAccepts Ds O bound (claim, E) ↔
      R.DirectCloseAccepts Ds O claim ∧ ∀ p, claim.proof = some p →
        (∀ kind, (E kind).length ≤ bound kind) ∧
          (∀ kind, ∀ C ∈ E kind, R.Verified O kind C) ∧
          ∀ kind, chainDigest (R.expHash kind) ((E kind).map R.stmt) =
            p.running.2.exp.get kind := by
  rw [R.directCloseAccepts_iff]
  obtain ⟨n, z0, zn, proof⟩ := claim
  rcases proof with _ | p
  · simp [DirectCloseIdealAccepts, Protocols.IVC.DirectCloseIdealAccepts, directCheckM,
      OracleComp.run_pure']
  · have hrun := run_directCheckM (Zs := R.steps) (Ds := Ds) (PD := Fin 4 → Fin q)
      (AD := Fin 4 → Fin q) (ED := Fin 4 → Fin q) (hl := R.old) (T := R.types) (r := rt) O
      bound (claim := ((⟨n, z0, zn, some p⟩ : R.DirectCloseClaim Ds), E)) (p := p) rfl
    simp only [DirectCloseIdealAccepts, Protocols.IVC.DirectCloseIdealAccepts, hrun,
      run_directKindCheckM, Option.some.injEq, forall_eq']
    constructor
    · rintro ⟨⟨hchecks, hexp, hlen, hall⟩, hshort⟩
      exact ⟨⟨hchecks, fun kind a W => (hall kind).2 a W, hshort⟩, hlen,
        fun kind C hC => ((R.steps kind).verify_run O _ _ _).mp ((hall kind).1 C hC), hexp⟩
    · rintro ⟨⟨hchecks, hspot, hshort⟩, hlen, hver, hexp⟩
      exact ⟨⟨hchecks, hexp, hlen, fun kind =>
        ⟨fun C hC => ((R.steps kind).verify_run O _ _ _).mpr (hver kind C hC),
          fun a W => hspot kind a W⟩⟩, hshort⟩

/-! ## Knowledge soundness -/

section Sound

variable [DecidableEq K] {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}
  {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (R.DirectCloseIdealClaim Ds)}

open Classical in
/-- **Knowledge soundness of the ideal direct close of variant R, with the extractor of the
trace alone.**

The scheme is variant R with its state, its fold verifier and its step circuits unchanged, over
step circuits with the layouts `lay`. Its final verifier `DirectCloseIdealAccepts` reads the
last running instance, the steps that no refresh step certified with their assignments, each
kind's accumulator with a spot opening, and each kind's exported certificates. It checks each
of at most `bound kind` certificates and one spot-check decider a kind on the permutation. It
reads no tail certificate, no accumulated word and no lattice witness.

Against an adversary of at most `Q` permutation queries, the number of permutations on which
the ideal direct close accepts the adversary's claim and the extractor, on the trace of the
adversary followed by the verifier's calls, returns neither the witnesses of a run on the schedule
from `z_0` to `z_n` nor a collision of a fixed sponge on two different lists of elements
(`IdealValid`), is at most `directError` at `Q + directCalls rt bound` queries times the number of
permutations. `directError` has each kind's step error once with its tree escapes and each kind's
spot-check error once, and no factor in the number of certificates or steps.

Hypotheses, each with what discharges it.
* `sound`, `ranged`, `hsys`, `hcap`, `hq`, `hstep`, `hfl`, `hfn`, `hal`, `han`, `hfr`, `had`,
  `har`, `hr`, `hw`, `hmid`: those of `ideal_knowledgeSound_trace`, discharged as there.
* `htag`: each spot-check decider's tag is among `roots`. It is a choice of the instance.
* `haa`: a tree node's children fit one absorption. `hn`: each decider opens a position.
  `hval`, `hlt`: the field's elements are numbered below its size. They are numbers of the
  instance.

Scope. Collisions are outcomes, never excluded. The verifier reads every exported certificate,
so its work grows with the run: this is the scheme of the proof, not the deployed one, and
`directCloseIdealAccepts_iff` needs the certificates as a hypothesis. Nothing is concluded of
the lattice accumulators of the last running instance: the theorem has no hypothesis on them
and the verifier decides none. The step circuit of the next step runs a lattice fold's
verifier, which binds nothing while no accumulator is decided, and the extractor reads steps,
not lattice witnesses. -/
theorem directClose_knowledgeSound_trace {lay : ∀ kind, R.Layout kind}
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
        (Fintype.card (Block (ZMod q) rt cp)).factorial := by
  refine le_trans (Nat.cast_le.mpr (card_le_card fun σ hσ => ?_))
    (Protocols.IVC.directClose_knowledgeSound_trace (R.ideal lay) R.SpongeCollision
      (fun U => ∀ slot, U.1.schedule.depths.get slot < q)
      (top := fun U => U.1.schedule.within X.cap) (limit := q) (R.ideal_binds sound hsys)
      (fun kind x w _ => R.ideal_ranged ranged kind x w)
      (fun U h slot => lt_of_le_of_lt (h slot) hcap)
      (fun j z0 zi U kind x w _ hj hU h hne hh =>
        R.ideal_col sound ranged hsys hcap hq j z0 zi U kind x w hj hU h hne hh)
      hstep hfl hfn hal han htag hfr had har haa hr hw hmid hn hval hlt hA bound)
  simp only [mem_filter, mem_univ, true_and] at hσ ⊢
  exact ⟨hσ.1.1, fun hv => hσ.2 (R.idealValid_of_valid hv)⟩

open Classical in
/-- **Under a bound on the collisions that the extractor returns, an accepted claim of the
ideal direct close has a valid history.** Take the hypotheses of
`directClose_knowledgeSound_trace`, and let `ε` bound the share of the permutations on which
the ideal direct close accepts the adversary's claim and the extractor returns a collision of a
fixed sponge (`IsCollision`). Then the share on which the verifier accepts and the extractor
does not return the witnesses of a run on the schedule from `z_0` to `z_n` is at most `directError`
at `Q + directCalls rt bound` queries plus `ε`.

`hcol` is a hypothesis on the adversary and the fixed sponges, not proved here: it is collision
resistance of the state, digest, pending, accumulator and export sponges on the inputs the
extractor names. -/
theorem directClose_history_trace {lay : ∀ kind, R.Layout kind}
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
        (Fintype.card (Block (ZMod q) rt cp)).factorial := by
  have h := R.directClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal han
    htag hfr had har haa hr hw hmid hn hval hlt hA bound
  rw [add_mul]
  refine le_trans ?_ (add_le_add h hcol)
  exact_mod_cast R.card_not_history_le _ _ _

open Classical in
/-- **`directClose_history_trace` for the application.** Under its hypotheses, the share on which
the ideal direct close accepts a claim of `n` steps and the extraction holds no valid run of the
application from `z_0` to `z_n` of exactly `n − restCount X.cap base n` steps
(`IsApplicationRun`) is at most `directError` at `Q + directCalls rt bound` queries plus `ε`. -/
theorem directClose_application_trace {lay : ∀ kind, R.Layout kind}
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
    (R.directClose_history_trace sound ranged hsys hcap hq hstep hfl hfn hal han htag hfr had har
      haa hr hw hmid hn hval hlt hA bound hcol)

end Sound

/-! ## Completeness -/

section Complete

variable {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)} {H : TwoSlot.Prover X.shape}
  {G : R.Certifier} {lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind} {D : ∀ k, R.Cert k}
  {Good : ∀ k, R.Cert k → Prop} {lat : ∀ kind, X.Layout kind} {z0 : X.shape.State}

/-- **The direct close of an honest state is accepted.** From the invariant after `n` steps
with `1 ≤ n < q`, the clear final verifier of the direct close accepts on `O` the claim that
`n` steps from `z_0` reach the state's `z_n`, with the state's running instance and
`directClose`: the books' pending steps and the last step satisfy their circuits and open the
digests, and the spot-check decider accepts the honest opening of each kind's accumulator. No
lattice fold and no certificate is made for it. -/
theorem honest_directAccepts (hsys : X.Compiles R.steps)
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight) {n : ℕ}
    {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 n) (hn : 0 < n) (short : n < q) :
    R.DirectCloseAccepts Ds O ⟨n, z0, ps.zi, some ⟨ps.running, R.directClose Ds O ps⟩⟩ := by
  have hout : outOf (R.entryOf ps.running.1.schedule.previous ps.z).1 =
      R.scheme.hash ⟨X.ppElems, n, z0, ps.zi, ps.running⟩ := by
    rw [← h.tracks.kind, ← h.tracks.fresh, ← R.out_pub, R.scheme_hash]
    exact h.out
  have hlast : (R.steps ps.running.1.schedule.previous).step.system.Sat
      (R.entryOf ps.running.1.schedule.previous ps.z).1
      (R.entryOf ps.running.1.schedule.previous ps.z).2 := by
    have hfresh := R.entry_sat hsys ps.fresh.kind h.one h.sat
    rwa [h.tracks.kind] at hfresh
  refine (R.directCloseAccepts_iff O _).mpr ⟨⟨short, hn, hout, h.tracks.within,
    ⟨h.tracks.pending, fun kind d hd => ?_⟩, fun kind e he => ?_⟩, fun p hp => ?_⟩
  · have hd' : ps.running.2.hacc.get kind = some d := hd
    rw [h.tracks.acc] at hd'
    obtain ⟨aW, hacc, rfl⟩ := Option.map_eq_some_iff.mp hd'
    exact ⟨aW.1, (R.steps kind).spotOpen (Ds kind) O aW.1 aW.2, by
      simp only [directClose, hacc, Option.map_some], rfl⟩
  · rcases List.mem_append.mp he with he | he
    · exact (h.books kind).pending e he
    · split_ifs at he with hk
      · obtain rfl := List.mem_singleton.mp he
        subst hk
        exact hlast
      · exact absurd he List.not_mem_nil
  · obtain rfl := Option.some.inj hp
    refine ⟨fun kind a W hacc => ?_, fun kind => ?_⟩
    · obtain ⟨aW, hbook, heq⟩ := Option.map_eq_some_iff.mp hacc
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj heq
      exact spotDecideM_complete (decideM_complete C₀ (hcode kind) (hnA kind)
        ((h.books kind).acc _ hbook))
    · show (ps.book kind).pending.length ≤ X.cap
      rw [h.tracks.count]
      exact h.tracks.within kind

/-- **The clear final verifier of the direct close accepts `proveDirectWith`**, for a correct
certifier and a lattice prover with complete folds: let both step circuits be complete for
layouts that are given certificates that meet `Good`, which the defaults `D` and every
certificate that the compiled verifier accepts on `O` meet. For every run on the schedule of fewer
than `q` steps the clear final verifier accepts on `O` the claim with the final proof
`proveDirectWith`. -/
theorem directCompleteWith_of_correct (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps)
    (hG : G.Correct R O C₀)
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
    (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
    (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) :
    R.DirectCloseAccepts Ds O ⟨ωs.length, z0, ωs.foldl R.scheme.step z0,
      R.proveDirectWith Ds H G lay D O z0 ωs⟩ := by
  cases ωs with
  | nil =>
    exact (R.directCloseAccepts_iff O _).mpr ⟨⟨short, rfl, rfl⟩, nofun⟩
  | cons ω ωs =>
    obtain ⟨honest, state⟩ := R.proveWith_honest hb hsys hG hwidth hlay hgood hD correct ω ωs
      valid short
    rw [← state]
    exact R.honest_directAccepts hsys hcode hnA honest
      (by simp only [List.length_cons]; omega) short

/-- **The ideal final verifier of the direct close accepts `proveDirectWith` with the
certificates `directExportsWith`**, under the hypotheses of `directCompleteWith_of_correct`, at
every bound that is at least each kind's number of refresh folds among the run's `n − 1`
folds. -/
theorem directIdealCompleteWith_of_correct (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps)
    (hG : G.Correct R O C₀)
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
    (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
    (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 ωs)
    (short : ωs.length < q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind (ωs.length - 1) ≤ bound kind) :
    R.DirectCloseIdealAccepts Ds O bound
      (⟨ωs.length, z0, ωs.foldl R.scheme.step z0, R.proveDirectWith Ds H G lay D O z0 ωs⟩,
        R.directExportsWith H G lay D O z0 ωs) := by
  have hacc := R.directCompleteWith_of_correct (Ds := Ds) hb hsys hG hcode hnA hwidth hlay hgood
    hD correct z0 ωs valid short
  cases ωs with
  | nil => exact (R.directCloseIdealAccepts_iff O bound _ _).mpr ⟨hacc, nofun⟩
  | cons ω ωs =>
    obtain ⟨honest, -⟩ := R.proveWith_honest hb hsys hG hwidth hlay hgood hD correct ω ωs valid
      short
    refine (R.directCloseIdealAccepts_iff O bound _ _).mpr ⟨hacc, fun p hp => ?_⟩
    obtain rfl := Option.some.inj hp
    refine ⟨fun kind => ?_, fun kind => (honest.books kind).exports, honest.tracks.exports⟩
    show ((R.runWith H G lay D O z0 1 (R.firstWith H lay D z0 ω) ωs).book kind).exports.length ≤
      bound kind
    rw [honest.count]
    exact hbound kind

/-- **`directExportsWith` holds one certificate for each refresh fold**, under the hypotheses
of `directCompleteWith_of_correct`: after a run on the schedule of `n ≥ 1` steps with `n < q`, each
kind's certificates are as many as the refresh folds of that kind among the run's `n − 1`
folds. -/
theorem directExportsWith_length (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps)
    (hG : G.Correct R O C₀)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
    (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
    (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)
    (z0 : X.shape.State) (ω : X.shape.Witness) (ωs : List X.shape.Witness)
    (valid : R.ScheduledRun base z0 (ω :: ωs)) (short : (ω :: ωs).length < q)
    (kind : CircuitKind) :
    (R.directExportsWith H G lay D O z0 (ω :: ωs) kind).length =
      refreshCount X.cap kind ((ω :: ωs).length - 1) :=
  (R.proveWith_honest hb hsys hG hwidth hlay hgood hD correct ω ωs valid short).1.count kind

/-- **Completeness of the clear direct close of variant R for the honest prover as a
function.** Under the hypotheses of `r_complete_explicit`, for every run on the schedule of fewer
than `q` steps, the clear final verifier of the direct close accepts on `O` the claim with the final
proof `proveDirectWith` of the certifier `honestCertifier`. Every part of that proof is a function
of the run, the layouts, `D` and `O`: the assignments are those the step circuits' layouts write,
and each spot opening is `CompiledStep.spotOpen` of the accumulator's witness. -/
theorem directClose_complete_explicit (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M)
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
  R.directCompleteWith_of_correct hb hsys
    (R.honestCertifier_correct hcode (fun kind => by rw [hsys kind]; exact hdeg kind) hnodes hnF
      hnA)
    hcode hnA hwidth hlay (fun _ _ h => h) hD
    (folds_correct X hq h5 hM hb Ch hC hT hcap fits lat) z0 ωs valid short

/-- **`directClose_complete_explicit` for a run of the application.** The honest prover puts a
rest at every refresh step that the schedule places (`withRests`). For a positive cap and every
valid run `ωs` of the application whose run with rests has fewer than `q` steps, the clear final
verifier of the direct close accepts on `O` the honest claim from `z_0` to the application's
last state, and the claim's steps less the schedule's refresh steps are the application's. -/
theorem directClose_complete_application (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M)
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
  have h := R.directClose_complete_explicit (Ds := Ds) hq h5 hM hb Ch hC hT hcap fits lat lay D
    hlay hD hsys C₀ hcode hdeg hnodes hnF hnA hwidth z0 (X.withRests z0 ωs) hrun short
  have e : (X.withRests z0 ωs).foldl R.scheme.step z0 = ωs.foldl X.F z0 := hend
  rw [← e]
  exact h

/-- **The ideal direct close accepts the honest prover as a function, with its certificates**:
under the hypotheses of `directClose_complete_explicit` with any predicate `Good` on
certificates that the defaults `D` and every certificate that the compiled verifier accepts on
`O` meet, at every bound that is at least each kind's number of refresh folds among the run's
`n − 1` folds. Step circuits that run no compiled verifier meet `hlay` with `Good` true of
every certificate, and then `D` is any certificates and `O` any function. -/
theorem directClose_ideal_complete_explicit (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M)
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
  R.directIdealCompleteWith_of_correct hb hsys
    (R.honestCertifier_correct hcode (fun kind => by rw [hsys kind]; exact hdeg kind) hnodes hnF
      hnA)
    hcode hnA hwidth hlay hgood hD
    (folds_correct X hq h5 hM hb Ch hC hT hcap fits lat) z0 ωs valid short bound hbound

/-- **`directExportsWith` of the honest certifier holds one certificate for each refresh
fold**: under the hypotheses of `directClose_ideal_complete_explicit`, after a run on the schedule
of `n ≥ 1` steps with `n < q`, each kind's certificates are as many as the refresh folds of that
kind among the run's `n − 1` folds. -/
theorem directClose_exports_explicit (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M)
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
    (z0 : X.shape.State) (ω : X.shape.Witness) (ωs : List X.shape.Witness)
    (valid : R.ScheduledRun base z0 (ω :: ωs)) (short : (ω :: ωs).length < q)
    (kind : CircuitKind) :
    (R.directExportsWith (X.prover lat) (R.honestCertifier O C₀) lay D O z0 (ω :: ωs)
      kind).length = refreshCount X.cap kind ((ω :: ωs).length - 1) :=
  R.directExportsWith_length hb hsys
    (R.honestCertifier_correct hcode (fun kind => by rw [hsys kind]; exact hdeg kind) hnodes hnF
      hnA)
    hwidth hlay hgood hD (folds_correct X hq h5 hM hb Ch hC hT hcap fits lat) z0 ω ωs valid
    short kind

/-- **Completeness of the clear direct close of variant R on DR-008's Poseidon2 for the honest
prover as a function**: `directClose_complete_explicit` at `O := Duplex.poseidonZ q`, the
function that the deployed refresh circuit computes, for a sponge of rate `12` and capacity
`4`. -/
theorem directClose_complete_poseidon (P : X.VariantR K 4 ν lam l₂ sp tq ρ)
    {Ds : CircuitKind → SpotDecider (ZMod q) 4} (hq : q ≤ 2 ^ 64)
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
    P.DirectCloseAccepts Ds (Duplex.poseidonZ q) ⟨ωs.length, z0, ωs.foldl P.scheme.step z0,
      P.proveDirectWith Ds (X.prover lat) (P.honestCertifier (Duplex.poseidonZ q) C₀) lay D
        (Duplex.poseidonZ q) z0 ωs⟩ :=
  P.directClose_complete_explicit hq h5 hM hb Ch hC hT hcap fits lat lay D hlay hD hsys C₀ hcode
    hdeg hnodes hnF hnA hwidth z0 ωs valid short

end Complete

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
