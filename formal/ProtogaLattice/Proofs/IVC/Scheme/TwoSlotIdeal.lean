import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRBridge

/-!
# Knowledge soundness of the ideal scheme of variant R

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". Paper: ePrint 2023/1646, Section 6.3, Theorem 6.5.

`Protocols.IVC.ideal_knowledgeSound_trace` is knowledge soundness of an abstract ideal scheme,
from what its step circuits bind. Here it is instantiated with variant R
(`Spec.IVC.Scheme.TwoSlotR`): the scheme `VariantR.ideal lay`, whose state the deployed scheme
shares, with the layouts `lay` of the ideal step circuits. The abstract hypotheses on what a
step binds, on the range of running instances and on collisions of the state hash are derived
from the spec's obligations on a step circuit, `StepSound` with nothing asked of the exported
statement and `StepRanged`, and every collision outcome is a collision of one fixed sponge on
two different lists of elements. The circuits that meet them and run no compiled verifier are
those of `Proofs.FPrime.TwoSlot.RStepIdealSound`.

* `Slots.get_replace`: reading a replaced pair of slots is updating the reading.
* `appends_state`, `refreshes_state`: what a step of variant R binds is what the abstract state
  asks.
* `assignment_sat`, `outOf_assignment`, `ideal_binds`: **a witness of a kind's equation system
  reads as `IdealScheme.Binds` says**, from the ideal circuit's `StepSound`.
* `ideal_ranged`, `ideal_top`, `ideal_col`: the running instances that the walk meets have
  depths below `q`, and a mismatch of the state hash between them is a `SpongeCollision`.
* `idealValid_of_valid`, `idealValid_iff`, `card_not_history_le`: a valid abstract extraction is
  a valid history or a collision of a fixed sponge.
* `isHistory_application`, `card_not_application_le`: **a history holds a valid run of the
  application of exactly the claim's steps less the schedule's refresh steps**.
* `ideal_knowledgeSound_trace`: **knowledge soundness of the ideal scheme of variant R, with
  the extractor of the trace alone.**
* `ideal_application_trace`: `ideal_history_trace` with a valid run of the application of
  exactly the claim's steps less the schedule's refresh steps as the conclusion.
* `ideal_history_trace`: under a bound on the collisions that the extractor returns, an
  accepted claim has a valid history.
-/

namespace ProtogaLattice.Protocols.TwoSlot

/-- Reading a pair of slots after one is replaced is the reading before, updated at that
slot. -/
theorem Slots.get_replace {α : Type} (s : Slots α) (which : CircuitKind) (value : α) :
    (s.replace which value).get = Function.update s.get which value := by
  funext other
  by_cases h : other = which
  · subst h
    rw [Slots.selected, Function.update_self]
  · rw [Slots.inactive _ _ _ _ h, Function.update_of_ne h]

end ProtogaLattice.Protocols.TwoSlot

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

/-! ## What a step circuit binds -/

/-- **A witness of a kind's equation system gives a satisfying assignment of that kind's
circuit**, when the compiled step is on the circuit's system. -/
theorem assignment_sat (hsys : X.Compiles R.steps) {kind : CircuitKind} {x : X.Pub}
    {w : Fin (2 ^ ℓz) → ZMod q} (h : (R.steps kind).step.system.Sat x w) :
    (X.cs kind).satC (R.assignment kind x w) = true := by
  rw [assignment, ← FqCCS.toSystem_sat_iff, ← hsys kind]
  simpa only [toZ_ofZ] using h

/-- The output state that the assignment of a public input holds is the public input's. -/
theorem outOf_assignment (kind : CircuitKind) (x : X.Pub) (w : Fin (2 ^ ℓz) → ZMod q) :
    (X.cs kind).outOf (R.assignment kind x w) = outOf x := by
  funext i
  rw [FqCCS.outOf, assignment, FqCCS.pubOf_assign _ X.two_w_lt]
  rfl

variable [Fact (NonSquare q r)] [NeZero N]

/-- A light step of variant R appends in the abstract state. -/
theorem appends_state {U U' : Running X.shape.Acc × RState q} {u : Fresh X.shape.Inst}
    (h : R.Appends U U' u) : R.state.Appends U U' u :=
  ⟨(congrArg Slots.get h.1).trans (Slots.get_replace ..), congrArg Slots.get h.2.1,
    congrArg Slots.get h.2.2⟩

/-- A refresh step of variant R refreshes in the abstract state, with the same exported
statement. -/
theorem refreshes_state {U U' : Running X.shape.Acc × RState q} {u : Fresh X.shape.Inst}
    {S : RStmt q} (h : R.Refreshes U U' u S) : R.state.Refreshes U U' u S := by
  have h1 : U'.2.pend.get = Function.update U.2.pend.get U.1.schedule.previous (R.pendHash none) :=
    (congrArg Slots.get h.2.1).trans (Slots.get_replace ..)
  have h2 : U'.2.hacc.get = Function.update U.2.hacc.get U.1.schedule.previous (some S.new) :=
    (congrArg Slots.get h.2.2.1).trans (Slots.get_replace ..)
  have h3 : U'.2.exp.get = Function.update U.2.exp.get U.1.schedule.previous
      (R.expHash U.1.schedule.previous (some (U.2.exp.get U.1.schedule.previous, S))) :=
    (congrArg Slots.get h.2.2.2).trans (Slots.get_replace ..)
  unfold IdealState.Refreshes
  dsimp only [state]
  exact ⟨h.1.1, h1, h.1.2, h2, h3⟩

/-- **A witness of a kind's equation system reads as `IdealScheme.Binds` says.** Let each
kind's ideal step circuit be sound for its layout (`StepSound` with no check of a certificate),
on the system its compiled step is for. Then for every public input `x` and witness `w` that
satisfy a kind's system, the layout's reading of their assignment satisfies the augmented
transition, carries the output state of `x`, has a witness valid for the kind, and past the
base step appends or refreshes with the statement in the reading and advances the schedule.
This is the abstract theorem's `hbind`. -/
theorem ideal_binds {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True) (hsys : X.Compiles R.steps)
    (kind : CircuitKind) (x : X.Pub) (w : Fin (2 ^ ℓz) → ZMod q)
    (h : (R.steps kind).step.system.Sat x w) : (R.ideal lay).Binds kind x w := by
  cases kind with
  | light =>
    obtain ⟨⟨htr, hvalid, hpast⟩, hout, -⟩ := sound .light (R.assignment .light x w)
      (fun c hc => FqCCS.assign_zero _ _ _ hc) (R.assignment_sat hsys h)
    exact ⟨htr, (R.outOf_assignment .light x w).symm.trans hout,
      fun hi => R.appends_state (hpast hi), hvalid,
      fun hi => (R.transition_schedule htr).trans (ite_eq_right (Nat.pos_iff_ne_zero.mp hi))⟩
  | refresh =>
    obtain ⟨⟨htr, hvalid, hpast⟩, hout, -⟩ := sound .refresh (R.assignment .refresh x w)
      (fun c hc => FqCCS.assign_zero _ _ _ hc) (R.assignment_sat hsys h)
    exact ⟨htr, (R.outOf_assignment .refresh x w).symm.trans hout,
      fun hi => R.refreshes_state (hpast hi), hvalid,
      fun hi => (R.transition_schedule htr).trans (ite_eq_right (Nat.pos_iff_ne_zero.mp hi))⟩

/-! ## The range of the running instances -/

/-- Every reading's input running instance has both depths below `q`. This is the abstract
theorem's `good`. -/
theorem ideal_ranged {lay : ∀ kind, R.Layout kind}
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (kind : CircuitKind) (x : X.Pub)
    (w : Fin (2 ^ ℓz) → ZMod q) (slot : CircuitKind) :
    ((R.ideal lay).read kind x w).1.running.1.schedule.depths.get slot < q :=
  ranged kind _ slot

/-- The last running instance of a claim that the verifier of Construction 2 accepts with the
two-slot final check has both depths below `q`, for a cap below `q`. This is the abstract
theorem's `top`. -/
theorem ideal_top (hcap : X.cap < q) {P : Type}
    {claim : Claim R.types (Slots X.shape.AccWitness × P)}
    {p : FinalProof R.types (Slots X.shape.AccWitness × P)}
    (accepted : R.scheme.Accepts (fun n U p => X.finalCheck n U.1 p.1) claim)
    (proof : claim.proof = some p) (slot : CircuitKind) :
    p.running.1.schedule.depths.get slot < q := by
  simp only [IVC.Scheme.Accepts, proof] at accepted
  obtain ⟨-, -, U', hver, hfin⟩ := accepted
  have hver' := ((R.verify_eq_some_iff _ _ _ _ _ _).mp hver).1
  exact lt_of_le_of_lt ((verify_within hver').mp hfin.1 slot) hcap

/-- **A mismatch of the state hash at a step below `q` is a collision in range.** Take a hash
input at a step from `1` to below `q` on a running instance with depths below `q`, and a
satisfying witness of a kind's system whose reading's output has another hash input with the
same state hash. Then the two inputs are a `SpongeCollision`. This is the abstract theorem's
`col` at the limit `q`. -/
theorem ideal_col {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) (j : ℕ) (z0 zi : X.shape.State)
    (U : Running X.shape.Acc × RState q) (kind : CircuitKind) (x : X.Pub)
    (w : Fin (2 ^ ℓz) → ZMod q) (hj : j < q) (hU : ∀ slot, U.1.schedule.depths.get slot < q)
    (h : (R.steps kind).step.system.Sat x w)
    (hne : (⟨R.scheme.key, j, z0, zi, U⟩ : HashInput R.types) ≠
      ((R.ideal lay).read kind x w).1.next ((R.ideal lay).read kind x w).2)
    (hh : R.scheme.hash ⟨R.scheme.key, j, z0, zi, U⟩ =
      R.scheme.hash (((R.ideal lay).read kind x w).1.next ((R.ideal lay).read kind x w).2)) :
    R.SpongeCollision ⟨R.scheme.key, j, z0, zi, U⟩
      (((R.ideal lay).read kind x w).1.next ((R.ideal lay).read kind x w).2) := by
  obtain ⟨⟨htr, -⟩, -, -, hit, -⟩ := sound kind (R.assignment kind x w)
    (fun c hc => FqCCS.assign_zero _ _ _ hc) (R.assignment_sat hsys h)
  refine R.spongeCollision_of_ne hq ⟨hj, hU⟩
    (R.inRange_next hcap htr hit (ranged kind _)) hne ?_
  rw [← R.scheme_hash]
  exact hh

/-! ## Every collision is a collision of a fixed sponge -/

/-- **A valid abstract extraction is a valid history or a collision of a fixed sponge.** The
abstract result with `SpongeCollision` for the state hash names two different inputs with one
hash for the pending hash, a kind's accumulator hash or the export hash. Each is a
`Duplex.HashCollision` of that hash's sponge on two different lists of elements. -/
theorem idealValid_of_valid {P : Type} {c : Claim R.types P}
    {e : IdealExtraction R.types R.shape} (h : e.Valid R.state R.SpongeCollision c) :
    R.IdealValid c e := by
  cases e with
  | history ws => exact h
  | state a b => exact h
  | pending a b => exact R.pendHash_collision h.1 h.2
  | accumulator kind a b => exact R.accHash_collision h.1 h.2
  | exported kind a b => exact R.expHash_collision h.1 h.2
  | stuck => exact h

/-- `IdealValid` has two cases: the witnesses of a valid run, or a collision of a fixed
sponge. -/
theorem idealValid_iff {P : Type} (c : Claim R.types P) (e : IdealExtraction R.types R.shape) :
    R.IdealValid c e ↔ R.IsHistory c e ∨ R.IsCollision e := by
  cases e with
  | history ws => simp [IdealValid, IsHistory, IsCollision]
  | state a b => simp [IdealValid, IsHistory, IsCollision]
  | pending a b => simp [IdealValid, IsHistory, IsCollision]
  | accumulator kind a b =>
    refine ⟨fun h => Or.inr (Or.inr (Or.inr (Or.inl ⟨kind, a, b, rfl, h⟩))), ?_⟩
    rintro (⟨_, he, -⟩ | ⟨_, _, he, -⟩ | ⟨_, _, he, -⟩ | ⟨_, _, _, he, h⟩ | ⟨_, _, _, he, -⟩)
    · cases he
    · cases he
    · cases he
    · cases he
      exact h
    · cases he
  | exported kind a b => simp [IdealValid, IsHistory, IsCollision]
  | stuck => simp [IdealValid, IsHistory, IsCollision]

open Classical in
/-- Among any finite family of accepted claims with extractions, those whose extraction is not a
valid history are at most those whose extraction is not `IdealValid` plus those whose extraction
is a collision. -/
theorem card_not_history_le {ι P : Type} [Fintype ι] (acc : ι → Prop)
    (c : ι → Claim R.types P) (e : ι → IdealExtraction R.types R.shape) :
    #{i | acc i ∧ ¬ R.IsHistory (c i) (e i)} ≤
      #{i | acc i ∧ ¬ R.IdealValid (c i) (e i)} + #{i | acc i ∧ R.IsCollision (e i)} := by
  refine le_trans (card_le_card fun i hi => ?_) (card_union_le _ _)
  simp only [mem_filter, mem_univ, true_and, mem_union] at hi ⊢
  by_cases hc : R.IsCollision (e i)
  · exact Or.inr ⟨hi.1, hc⟩
  · exact Or.inl ⟨hi.1, fun hv => ((R.idealValid_iff _ _).mp hv).elim hi.2 hc⟩

/-- **A history holds a valid run of the application of exactly the claim's steps less the
schedule's refresh steps**: the light steps of the extracted run on the schedule
(`LaneTwoSlotIVC.scheduledRun_application`). -/
theorem isHistory_application {P : Type} {c : Claim R.types P}
    {e : IdealExtraction R.types R.shape} (h : R.IsHistory c e) : R.IsApplicationRun c e := by
  obtain ⟨ws, he, hlen, hrun, hend⟩ := h
  obtain ⟨hcount, hvalid, hfold⟩ := X.scheduledRun_application hrun
  exact ⟨ws, he, hlen, hlen ▸ hcount, hvalid, hfold.trans hend⟩

open Classical in
/-- Among any finite family of accepted claims with extractions, those whose extraction holds no
valid run of the application of the claim's steps less the schedule's refresh steps are at most
those whose extraction is not a history. -/
theorem card_not_application_le {ι P : Type} [Fintype ι] (acc : ι → Prop)
    (c : ι → Claim R.types P) (e : ι → IdealExtraction R.types R.shape) :
    (#{i | acc i ∧ ¬ R.IsApplicationRun (c i) (e i)} : ℝ) ≤
      #{i | acc i ∧ ¬ R.IsHistory (c i) (e i)} := by
  refine Nat.cast_le.mpr (card_le_card fun i hi => ?_)
  simp only [mem_filter, mem_univ, true_and] at hi ⊢
  exact ⟨hi.1, fun hh => hi.2 (R.isHistory_application hh)⟩

/-! ## Knowledge soundness -/

variable [DecidableEq K] {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}
  {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal))}

open Classical in
/-- **Knowledge soundness of the ideal scheme of variant R, with the extractor of the trace
alone.**

The scheme is variant R with the state that the deployed scheme has, over step circuits with
the layouts `lay`. Its final verifier `IdealAccepts` is given each kind's certificates, checks
that their statements open the kind's export digest, and checks each of at most `bound kind` of
them and the tail certificate on the permutation.

Of the step circuits the theorem assumes `sound` and `ranged` and nothing else. `sound` asks
that a refresh circuit binds the statement it exports to the state. It does not ask that the
circuit checks no certificate, so the theorem does not by itself fix the ideal scheme of
ePrint 2023/1646: it holds over every circuit family that meets `sound`. The ideal circuits of
`Proofs.FPrime.TwoSlot.RStepIdealSound`, whose refresh circuit runs no compiled verifier, meet
it, and over them the scheme is complete on every permutation (`idealScheme_complete`). The
deployed circuits meet it too, and over them the scheme is not known to accept an honest run on
any permutation but Poseidon2, so the theorem over the deployed circuits is not about the ideal
scheme.

Against an adversary of at most `Q` permutation queries, the number of permutations on which
the ideal final verifier accepts the adversary's claim and the extractor, on the trace of the
adversary followed by the verifier's calls, returns neither the witnesses of a valid run from
`z_0` to `z_n` nor a collision of a fixed sponge on two different lists of elements
(`IdealValid`), is at most `idealError` at `Q + idealCalls rt bound` queries times the number
of permutations. `idealError` has each kind's step error once and its tree escapes, and no
factor in the number of certificates or steps.

Hypotheses, each with what discharges it.
* `hstep`: each kind's compiled step is sound within `err kind`. It is `compiled_sound` at the
  instance (the instance unit of variant R).
* `sound`, `ranged`: each kind's step circuit is sound for its layout, with nothing asked of
  the exported statement, and the layout reads depths below `q`. They are `StepSound` and
  `StepRanged` of `Spec.IVC.Scheme.TwoSlotR`. The ideal circuits have them by `idealStep_sound`
  and `idealStep_ranged` of `Proofs.FPrime.TwoSlot.RStepIdealSound`.
* `hsys`: each kind's compiled step is on the equation system of that kind's circuit. It holds
  by construction at the instance.
* `hcap`, `hq`: the cap is below `q` and `q ≤ 2^64`. They are numbers of the instance.
* `hfl`, `hfn`, `hal`, `han`, `hfr`, `had`, `har`, `hr`, `hw`, `hmid`: the trees' tags are among
  `roots`, and the digests, the rate and the widths have the sizes the sponge needs. They are
  numbers of the instance.

Scope. Collisions are outcomes, never excluded. The final verifier reads every certificate, so
its work grows with the run: this is the scheme of the proof, not the deployed one. Nothing here
is about the deployed scheme on a random permutation: its circuit checks certificates on a fixed
permutation, and `idealAccepts_of_rAccepts` needs the certificates as a hypothesis. -/
theorem ideal_knowledgeSound_trace {lay : ∀ kind, R.Layout kind}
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
        (Fintype.card (Block (ZMod q) rt cp)).factorial := by
  refine le_trans (Nat.cast_le.mpr (card_le_card fun σ hσ => ?_))
    (Protocols.IVC.ideal_knowledgeSound_trace (R.ideal lay) R.SpongeCollision
      (fun U => ∀ slot, U.1.schedule.depths.get slot < q)
      (decide := fun n U p => X.finalCheck n U.1 p) (limit := q) (R.ideal_binds sound hsys)
      (fun kind x w _ => R.ideal_ranged ranged kind x w)
      (fun _ _ accepted proof => R.ideal_top hcap accepted proof)
      (fun j z0 zi U kind x w _ hj hU h hne hh =>
        R.ideal_col sound ranged hsys hcap hq j z0 zi U kind x w hj hU h hne hh)
      hstep hfl hfn hal han hfr had har hr hw hmid hA bound)
  simp only [mem_filter, mem_univ, true_and] at hσ ⊢
  exact ⟨hσ.1.1, fun hv => hσ.2 (R.idealValid_of_valid hv)⟩

open Classical in
/-- **Under a bound on the collisions that the extractor returns, an accepted ideal claim has a
valid history.** Take the hypotheses of `ideal_knowledgeSound_trace`, and let `ε` bound the
share of the permutations on which the ideal final verifier accepts the adversary's claim and
the extractor returns a collision of a fixed sponge (`IsCollision`). Then the share on which the
verifier accepts and the extractor does not return the witnesses of a valid run from `z_0` to
`z_n` is at most `idealError` at `Q + idealCalls rt bound` queries plus `ε`.

`hcol` is a hypothesis on the adversary and the fixed sponges, not proved here: it is collision
resistance of the state, digest, pending, accumulator and export sponges on the inputs the
extractor names. -/
theorem ideal_history_trace {lay : ∀ kind, R.Layout kind}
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
        (Fintype.card (Block (ZMod q) rt cp)).factorial := by
  have h := R.ideal_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal han hfr
    had har hr hw hmid hA bound
  rw [add_mul]
  refine le_trans ?_ (add_le_add h hcol)
  exact_mod_cast R.card_not_history_le _ _ _

open Classical in
/-- **`ideal_history_trace` for the application.** Under its hypotheses, the share on which the
verifier accepts a claim of `n` steps and the extraction holds no valid run of the application
from `z_0` to `z_n` of exactly `n − restCount X.cap base n` steps (`IsApplicationRun`) is at most
`idealError` at `Q + idealCalls rt bound` queries plus `ε`. -/
theorem ideal_application_trace {lay : ∀ kind, R.Layout kind}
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
  le_trans (R.card_not_application_le _ _ _)
    (R.ideal_history_trace sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har hr hw hmid
      hA bound hcol)

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
