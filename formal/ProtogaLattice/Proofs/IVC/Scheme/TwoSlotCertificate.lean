import ProtogaLattice.Spec.IVC.Scheme.TwoSlotCertificate
import ProtogaLattice.Proofs.IVC.Scheme.Readings
import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.FirstFail
import ProtogaLattice.Proofs.Accumulation.Hash.CCS

/-!
# Long runs of the two-slot IVC from the soundness of the compiled accumulation step

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "Security argument", the
statement for variant L, and "The Lean target", unit 8. It replaces
`two_slot_additive_fold_knowledge` in `knowledgeSound_of_additive_fold`
(`Proofs.IVC.Scheme.TwoSlotLongRun`) by `CompiledStep.SoundWithin` of each kind's compiled step,
which is a hypothesis of the theorem here for any error and no other knowledge assumption.

Nothing here reads the lattice fold: no fold's extractor, no opening of an accumulator and no
Module-SIS solution. The theorem holds of `Scheme.Accepts` because that verifier checks the hash
that the last fresh instance carries.

* `CertLog.assignment_sat`, `CertLog.reading_sound_lt`, `CertLog.reading_sound`: where the chain's extractor returns
  satisfying witnesses for every certificate, a covered step's assignment satisfies its kind's
  CCS, so by `StepSound` its reading satisfies the augmented transition, carries the step's
  output state and has the step's input state as the hash of its prior, at an iteration `i` with
  `i + 1 < q`.
* `scheme_hash`, `certExtraction_valid`: so the extraction of an accepted claim is valid: the witnesses of a
  valid run from `z_0` to `z_n`, or two different inputs with one state hash.
* `claimChain`, `certCalls`, `queryBound_claimCheckM`, `run_checkM_of_claimCheckM`,
  `mem_trace_claimCheckM`: a claim's chain of each kind, and the calls and the result of the
  check of both.
* `chains_sat_of_not_chainBad`, `card_certAccepts_not_le`: off both chains' bad events the
  extractors' witnesses satisfy, so any event that holds of accepted claims with satisfying
  witnesses fails with acceptance on at most a `certError` share of the permutations.
* `certError`, `certified_knowledgeSound`: the summed form, a union bound over the
  certificates. Against an adversary of at most `Q` permutation queries, the share of the
  permutations on which the final verifier accepts a claim whose extraction is not valid is at
  most the sum over the two kinds of `chainError`: `bound` times the step's error and the tree
  escapes, at `Q` plus the final verifier's calls. No claim states it.
* `certFirstError`, `chains_sat_of_not_chainFirstBad`, `card_certAccepts_not_le_firstFail`,
  `certified_knowledgeSound_firstFail`: **the long-run theorem for variant L**, with one
  adversary a chain that outputs the first failing certificate
  (`Proofs.Accumulation.Hash.CertificateLog.FirstFail`). The bound is the sum over the two kinds
  of `chainFirstError`: the step's error once, at `verifyCalls` more queries a certificate, and
  the tree escapes. The claims state its form in range on the trace,
  `certified_knowledgeSound_trace_firstFail` (`Proofs.IVC.Scheme.TwoSlotCertificateRange`).
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {K : Type} [Field K] [Algebra (ZMod q) K] [DecidableEq K] {rt cp ν lam l₂ sp tq ρ : ℕ}
  {Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ}
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)}

/-- **A covered step's assignment satisfies its circuit.** If the extractor of the step's kind
returns, for every certificate of that kind's chain, witnesses that satisfy the system with the
certificate's public inputs, the assignment of a step that the log covers satisfies that kind's
CCS. -/
theorem CertLog.assignment_sat (hsys : X.Compiles Zs) {log : X.CertLog Zs} {e : X.StepEntry}
    (hcov : log.Covers e)
    (hsat : List.Forall₂
      (fun (C : (Zs e.kind).Certificate) ws => (Zs e.kind).step.system.FamilySat C.xs ws)
      (log.chains e.kind).certs ((log.chains e.kind).extract C₀ ec O tr)) :
    (X.cs e.kind).satC (log.assignment C₀ ec O tr e) = true := by
  obtain ⟨C, hC, h, hxs⟩ := hcov
  obtain ⟨hlen, hall⟩ := List.forall₂_iff_get.mp hsat
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp hC
  have hi' : e.cert < ((log.chains e.kind).extract C₀ ec O tr).length := hlen ▸ hi
  have hfam := hall e.cert hi hi' ⟨e.slot, h⟩
  simp only [List.get_eq_getElem] at hfam
  rw [hsys e.kind, hxs] at hfam
  rw [CertLog.assignment, ← FqCCS.toSystem_sat_iff]
  simpa only [toZ_ofZ, h, ↓reduceDIte, List.getD_eq_getElem _ _ hi'] using hfam

variable [Fact (NonSquare q r)] [NeZero N]

/-- The two-slot scheme hashes its input by `stateHash`. -/
theorem scheme_hash : X.scheme.hash = X.stateHash := by
  simp only [scheme, Config.scheme, config, configWithEquality]

/-- **The reading of a covered step is sound, with its iteration in range.** With sound step
circuits and the extractor's witnesses satisfying, the reading of a step that the log covers
satisfies the augmented transition, carries the step's output state, the state hash of its
prior is the step's input state, and its iteration `i` has `i + 1 < q`. -/
theorem CertLog.reading_sound_lt {lay : ∀ kind, X.Layout kind}
    (sound : ∀ kind, X.StepSound kind (lay kind)) (hsys : X.Compiles Zs) {log : X.CertLog Zs}
    {j : ℕ} {e : X.StepEntry} (he : log.steps[j - 1]? = some e) (hcov : log.Covers e)
    (hsat : List.Forall₂
      (fun (C : (Zs e.kind).Certificate) ws => (Zs e.kind).step.system.FamilySat C.xs ws)
      (log.chains e.kind).certs ((log.chains e.kind).extract C₀ ec O tr)) :
    X.scheme.Transition (log.reading lay C₀ ec O tr j).1 (log.reading lay C₀ ec O tr j).2 ∧
      (log.reading lay C₀ ec O tr j).2.x = outState e.pub ∧
      X.scheme.hash (log.reading lay C₀ ec O tr j).1.prior = inState e.pub ∧
      (log.reading lay C₀ ec O tr j).1.iteration + 1 < q := by
  rw [scheme_hash]
  have hget : log.steps.getD (j - 1) ⟨fun _ => 0, .light, 0, 0⟩ = e := by
    rw [List.getD_eq_getElem?_getD, he, Option.getD_some]
  obtain ⟨holds, hout, hin, hit⟩ := sound e.kind (log.assignment C₀ ec O tr e)
    (fun c hc => FqCCS.assign_zero _ _ _ hc) (CertLog.assignment_sat hsys hcov hsat)
  have hpub : (X.cs e.kind).pubOf (log.assignment C₀ ec O tr e) = e.pub :=
    FqCCS.pubOf_assign _ X.two_w_lt _ _
  rw [CertLog.reading, hget]
  refine ⟨holds, hout.symm.trans ?_, hin.symm.trans ?_, hit⟩
  · funext i
    rw [FqCCS.outOf, hpub, outState]
  · funext i
    rw [FqCCS.inOf, hpub, inState]

/-- **The reading of a covered step is sound.** With sound step circuits and the extractor's
witnesses satisfying, the reading of a step that the log covers satisfies the augmented
transition, carries the step's output state, and the state hash of its prior is the step's input
state. -/
theorem CertLog.reading_sound {lay : ∀ kind, X.Layout kind}
    (sound : ∀ kind, X.StepSound kind (lay kind)) (hsys : X.Compiles Zs) {log : X.CertLog Zs}
    {j : ℕ} {e : X.StepEntry} (he : log.steps[j - 1]? = some e) (hcov : log.Covers e)
    (hsat : List.Forall₂
      (fun (C : (Zs e.kind).Certificate) ws => (Zs e.kind).step.system.FamilySat C.xs ws)
      (log.chains e.kind).certs ((log.chains e.kind).extract C₀ ec O tr)) :
    X.scheme.Transition (log.reading lay C₀ ec O tr j).1 (log.reading lay C₀ ec O tr j).2 ∧
      (log.reading lay C₀ ec O tr j).2.x = outState e.pub ∧
      X.scheme.hash (log.reading lay C₀ ec O tr j).1.prior = inState e.pub :=
  have h := CertLog.reading_sound_lt (C₀ := C₀) (ec := ec) (O := O) (tr := tr) sound hsys he
    hcov hsat
  ⟨h.1, h.2.1, h.2.2.1⟩

/-- **The extraction of an accepted claim is valid**, on a permutation and a trace where the
extractor of each chain of the claim's log returns satisfying witnesses for every certificate.
With sound step circuits on the systems the certificates are for, the extraction of a claim that
the final verifier of variant L accepts is the witnesses of a valid run from `z_0` to `z_n`, or
two different inputs with one state hash. -/
theorem certExtraction_valid {lay : ∀ kind, X.Layout kind}
    (sound : ∀ kind, X.StepSound kind (lay kind)) (hsys : X.Compiles Zs)
    (R : Relations X.types) {bound : ℕ}
    {c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)}
    (hacc : X.CertAccepts Zs O bound c)
    (hsat : ∀ p, c.proof = some p → ∀ kind, List.Forall₂
      (fun (C : (Zs kind).Certificate) ws => (Zs kind).step.system.FamilySat C.xs ws)
      (p.decider.2.chains kind).certs ((p.decider.2.chains kind).extract C₀ ec O tr)) :
    (X.certExtraction lay C₀ ec O tr c).Valid X.scheme R c := by
  obtain ⟨accepted, -, binds, -⟩ := hacc
  unfold certExtraction
  cases proof : c.proof with
  | none =>
    simp only [IVC.Scheme.Accepts, proof] at accepted
    refine ⟨accepted.1.symm, ?_, accepted.2.symm⟩
    exact True.intro
  | some p =>
    have B := binds p proof
    simp only [IVC.Scheme.Accepts, proof] at accepted
    obtain ⟨positive, out, -⟩ := accepted
    have entry : ∀ j, 1 ≤ j → j ≤ c.steps → ∃ e, p.decider.2.steps[j - 1]? = some e :=
      fun j _ _ => ⟨_, List.getElem?_eq_getElem (by rw [B.count]; omega)⟩
    have read : ∀ j e, p.decider.2.steps[j - 1]? = some e →
        X.scheme.Transition (p.decider.2.reading lay C₀ ec O tr j).1
            (p.decider.2.reading lay C₀ ec O tr j).2 ∧
          (p.decider.2.reading lay C₀ ec O tr j).2.x = outState e.pub ∧
          X.scheme.hash (p.decider.2.reading lay C₀ ec O tr j).1.prior = inState e.pub :=
      fun j e he => CertLog.reading_sound sound hsys he
        (B.covered e (List.mem_of_getElem? he)) (hsat p proof e.kind)
    refine Scheme.walk_valid X.scheme R c (n := c.steps)
      (fun j one le => ?_) (fun j one lt => ?_) c.steps c.zn p.running [] le_rfl
      (fun _ => ?_) (fun zero => absurd zero (by omega)) (by simp) trivial rfl
    · obtain ⟨e, he⟩ := entry j one le
      exact (read j e he).1
    · obtain ⟨e, he⟩ := entry j one lt.le
      obtain ⟨e', he'⟩ := entry (j + 1) (by omega) lt
      have next : p.decider.2.steps[j - 1 + 1]? = some e' := by
        rwa [show j - 1 + 1 = j + 1 - 1 by omega]
      exact (read j e he).2.1.trans ((B.link (j - 1) e e' he next).trans (read (j + 1) e' he').2.2.symm)
    · obtain ⟨e, he⟩ := entry c.steps positive le_rfl
      exact (read c.steps e he).2.1.trans ((B.last e he).trans out)

/-! ## The final check's calls -/

/-- The chain of a kind in a claim's log, and for a claim with no proof the empty chain on the
zero accumulator, which no theorem reads. -/
def claimChain (kind : CircuitKind)
    (c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)) : (Zs kind).CertChain :=
  match c.proof with
  | none => ⟨⟨0, ⟨0, 0, 0, 0, 0⟩⟩, [], ⟨0, 0⟩⟩
  | some p => p.decider.2.chains kind

variable (Zs) in
/-- The calls of the check of both chains, each of at most `bound` certificates, at rate `rt`. -/
def certCalls (rt bound : ℕ) : ℕ :=
  (Zs .light).chainCalls rt bound + (Zs .refresh).chainCalls rt bound

omit [NeZero q] [DecidableEq K] [Fact (NonSquare q r)] [NeZero N] in
/-- **The check of a claim's log calls the permutation at most `certCalls rt bound` times**, on
every claim. -/
theorem queryBound_claimCheckM (hr : 0 < rt) (hw : ∀ kind, 0 < (Zs kind).acc.width)
    (hmid : ∀ kind, 0 < (Zs kind).midSize) (bound : ℕ)
    (c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)) :
    (claimCheckM (rt := rt) bound c).QueryBound (certCalls Zs rt bound) := by
  unfold claimCheckM
  cases c.proof with
  | none => exact .pure _ _
  | some p =>
    exact ((CertChain.queryBound_checkM hr (hw .light) (hmid .light) bound _).bind
      (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun a (_ : True) =>
        (CertChain.queryBound_checkM hr (hw .refresh) (hmid .refresh) bound _).bind
          (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b (_ : True) =>
            OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)

omit [NeZero q] [DecidableEq K] [Fact (NonSquare q r)] [NeZero N] in
/-- If the check of a claim's log accepts, the check of each chain of the log accepts. -/
theorem run_checkM_of_claimCheckM {bound : ℕ}
    {c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)} {p}
    (proof : c.proof = some p) (h : (claimCheckM bound c).run O = true) (kind : CircuitKind) :
    ((p.decider.2.chains kind).checkM bound).run O = true := by
  simp only [claimCheckM, proof, CertLog.checkM, OracleComp.run_bind, OracleComp.run,
    Bool.and_eq_true] at h
  cases kind
  exacts [h.1, h.2]

omit [NeZero q] [DecidableEq K] [Fact (NonSquare q r)] [NeZero N] in
/-- The calls of the check of a claim's log hold the calls of the check of each chain. -/
theorem mem_trace_claimCheckM {bound : ℕ}
    {c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)} {p}
    (proof : c.proof = some p) (kind : CircuitKind)
    {e : Block (ZMod q) rt cp × Block (ZMod q) rt cp}
    (he : e ∈ ((p.decider.2.chains kind).checkM bound).trace O) :
    e ∈ (claimCheckM bound c).trace O := by
  simp only [claimCheckM, proof, CertLog.checkM, OracleComp.trace_bind, List.mem_append]
  cases kind
  exacts [Or.inl he, Or.inr (Or.inl he)]

/-! ## The summed bound -/

variable (Zs) in
/-- **The error of the final verifier of variant L at `n` queries**: the error of the chain of
each kind, each of at most `bound` certificates, with that kind's step error. -/
noncomputable def certError (rt : ℕ) (roots : Finset (Fin cp → ZMod q))
    (err : CircuitKind → ℕ → ℝ) (bound n : ℕ) : ℝ :=
  (Zs .light).chainError rt roots (err .light) bound n +
    (Zs .refresh).chainError rt roots (err .refresh) bound n

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **Off both chains' bad events the extractors' witnesses satisfy.** On a permutation where
the final verifier of variant L accepts the adversary's claim and neither kind's chain has its
bad event, the extractor of each chain of the claim's log, on the trace of the adversary followed
by the final check, returns satisfying witnesses for every certificate. -/
theorem chains_sat_of_not_chainBad (hl : 0 < l₂) {roots : Finset (Fin cp → ZMod q)}
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (had : ∀ kind, 0 < (Zs kind).acc.digest) (har : ∀ kind, (Zs kind).acc.digest ≤ rt)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))}
    {bound : ℕ} {σ : Perm (Block (ZMod q) rt cp)}
    (hrun : (claimCheckM bound (A.run (answer σ))).run σ = true)
    (hgood : ∀ kind, ¬ (Zs kind).ChainBad C₀ ec roots A (claimCheckM bound) (claimChain kind)
      bound σ) {p} (proof : (A.run (answer σ)).proof = some p) (kind : CircuitKind) :
    List.Forall₂
      (fun (C : (Zs kind).Certificate) ws => (Zs kind).step.system.FamilySat C.xs ws)
      (p.decider.2.chains kind).certs
      ((p.decider.2.chains kind).extract C₀ ec σ
        ((logGame A (claimCheckM bound)).trace (answer σ))) := by
  have hchain : claimChain kind (A.run (answer σ)) = p.decider.2.chains kind := by
    simp only [claimChain, proof]
  have hsat := CertChain.extract_sat_of_not_chainBad hl C₀ ec (hfl kind) (hfn kind) (hal kind)
    (han kind) (had kind) (har kind) (claimChain kind) (A := A) (G := claimCheckM bound)
    (σ := σ) (bound := bound)
    (by rw [hchain]; exact run_checkM_of_claimCheckM proof hrun kind)
    (fun e he => by
      rw [hchain] at he
      exact mem_trace_logGame (answer σ) (mem_trace_claimCheckM proof kind he))
    (hgood kind)
  rwa [hchain] at hsat

open Classical in
/-- **The share of the permutations with an accepted claim and a bad chain.** Let each kind's
compiled step be sound within `err kind` and the adversary ask at most `Q` permutation queries.
For every event `Good` that holds wherever the final verifier of variant L accepts the
adversary's claim and each chain's extractor returns satisfying witnesses on the trace of the
adversary followed by the final check, the share of the permutations on which the verifier
accepts and `Good` fails is at most `certError` at `Q + certCalls rt bound` queries. -/
theorem card_certAccepts_not_le (hl : 0 < l₂) {err : CircuitKind → ℕ → ℝ}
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
    {Q : ℕ} (hA : A.QueryBound Q) (bound : ℕ) (Good : Perm (Block (ZMod q) rt cp) → Prop)
    (hGood : ∀ σ : Perm (Block (ZMod q) rt cp), X.CertAccepts Zs σ bound (A.run (answer σ)) →
      (∀ p, (A.run (answer σ)).proof = some p → ∀ kind, List.Forall₂
        (fun (C : (Zs kind).Certificate) ws => (Zs kind).step.system.FamilySat C.xs ws)
        (p.decider.2.chains kind).certs
        ((p.decider.2.chains kind).extract C₀ ec σ
          ((logGame A (claimCheckM bound)).trace (answer σ)))) → Good σ) :
    (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        ¬ Good σ} : ℝ) ≤
      certError Zs rt roots err bound (Q + certCalls Zs rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial := by
  have hG : ∀ o, (claimCheckM (X := X) (Zs := Zs) (rt := rt) bound o).QueryBound
      (certCalls Zs rt bound) := fun o => queryBound_claimCheckM hr hw hmid bound o
  have hlight := card_chainBad_le (hstep .light) roots (hfr .light) (har .light) hA hG
    (claimChain .light) bound
  have hrefresh := card_chainBad_le (hstep .refresh) roots (hfr .refresh) (har .refresh) hA hG
    (claimChain .refresh) bound
  have hsub : (univ.filter fun σ : Perm (Block (ZMod q) rt cp) =>
      X.CertAccepts Zs σ bound (A.run (answer σ)) ∧ ¬ Good σ) ⊆
      (univ.filter fun σ : Perm (Block (ZMod q) rt cp) =>
        (Zs .light).ChainBad C₀ ec roots A (claimCheckM bound) (claimChain .light) bound σ) ∪
      univ.filter fun σ : Perm (Block (ZMod q) rt cp) =>
        (Zs .refresh).ChainBad C₀ ec roots A (claimCheckM bound) (claimChain .refresh) bound σ := by
    intro σ hσ
    obtain ⟨hacc, hbad⟩ := (mem_filter.mp hσ).2
    by_contra hnot
    simp only [mem_union, mem_filter, mem_univ, true_and, not_or] at hnot
    refine hbad (hGood σ hacc fun p proof kind =>
      chains_sat_of_not_chainBad hl hfl hfn hal han had har hacc.2.1 (fun kind => ?_) proof kind)
    cases kind
    exacts [hnot.1, hnot.2]
  have hcast := (Nat.cast_le (α := ℝ)).mpr ((card_le_card hsub).trans (card_union_le _ _))
  push_cast at hcast
  rw [certError, add_mul]
  linarith

open Classical in
/-- **Long-run knowledge soundness of the two-slot IVC under variant L, from the soundness of the
compiled accumulation step.** Let both step circuits be sound for their layouts, let each kind's
compiled step be for that kind's CCS as an equation system and be sound within `err kind`, and
let the adversary ask at most `Q` permutation queries. Then the share of the permutations on
which the final verifier of variant L accepts the adversary's claim and the straight-line
extraction from the adversary's and the verifier's queries is not valid is at most `certError`
at `Q + certCalls rt bound` queries, at any number of steps: `bound` times each kind's step error
and the tree escapes at each digest. A valid extraction is the witnesses of a valid run from
`z_0` to `z_n`, or two different inputs with one state hash. The two inputs may differ by a
multiple of `q` in a counter alone: `certified_knowledgeSound_inRange`
(`Proofs.IVC.Scheme.TwoSlotCertificateRange`) excludes that. -/
theorem certified_knowledgeSound {lay : ∀ kind, X.Layout kind}
    (sound : ∀ kind, X.StepSound kind (lay kind)) (hsys : X.Compiles Zs)
    (R : Relations X.types) (hl : 0 < l₂) {err : CircuitKind → ℕ → ℝ}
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
        ¬ (X.certExtraction lay C₀ ec σ
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ))).Valid
            X.scheme R (A.run (answer σ))} : ℝ) ≤
      certError Zs rt roots err bound (Q + certCalls Zs rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  card_certAccepts_not_le hl hstep hfl hfn hal han hfr had har hr hw hmid hA bound _
    fun _ hacc hsat => certExtraction_valid sound hsys R hacc hsat

/-! ## The long-run theorem: one step error a chain -/

variable (Zs) in
/-- **The error of the final verifier of variant L at `n` queries, with one step error a
chain**: `chainFirstError` of the chain of each kind, each of at most `bound` certificates, with
that kind's step error. The step error is not multiplied by `bound`. -/
noncomputable def certFirstError (rt : ℕ) (roots : Finset (Fin cp → ZMod q))
    (err : CircuitKind → ℕ → ℝ) (bound n : ℕ) : ℝ :=
  (Zs .light).chainFirstError rt roots (err .light) bound n +
    (Zs .refresh).chainFirstError rt roots (err .refresh) bound n

omit [Fact (NonSquare q r)] [NeZero N] in
/-- `chains_sat_of_not_chainBad` off the bad events with one adversary a chain
(`CompiledStep.ChainFirstBad`). -/
theorem chains_sat_of_not_chainFirstBad (hl : 0 < l₂) {roots : Finset (Fin cp → ZMod q)}
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (had : ∀ kind, 0 < (Zs kind).acc.digest) (har : ∀ kind, (Zs kind).acc.digest ≤ rt)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))}
    {bound : ℕ} {σ : Perm (Block (ZMod q) rt cp)}
    (hrun : (claimCheckM bound (A.run (answer σ))).run σ = true)
    (hgood : ∀ kind, ¬ (Zs kind).ChainFirstBad C₀ ec roots A (claimCheckM bound)
      (claimChain kind) bound σ) {p} (proof : (A.run (answer σ)).proof = some p)
    (kind : CircuitKind) :
    List.Forall₂
      (fun (C : (Zs kind).Certificate) ws => (Zs kind).step.system.FamilySat C.xs ws)
      (p.decider.2.chains kind).certs
      ((p.decider.2.chains kind).extract C₀ ec σ
        ((logGame A (claimCheckM bound)).trace (answer σ))) := by
  have hchain : claimChain kind (A.run (answer σ)) = p.decider.2.chains kind := by
    simp only [claimChain, proof]
  have hsat := CertChain.extract_sat_of_not_chainFirstBad hl (hfl kind) (hfn kind) (hal kind)
    (han kind) (had kind) (har kind) (claimChain kind) (A := A) (G := claimCheckM bound)
    (σ := σ) (bound := bound)
    (by rw [hchain]; exact run_checkM_of_claimCheckM proof hrun kind)
    (fun e he => by
      rw [hchain] at he
      exact mem_trace_logGame (answer σ) (mem_trace_claimCheckM proof kind he))
    (hgood kind)
  rwa [hchain] at hsat

open Classical in
/-- **The share of the permutations with an accepted claim and a bad chain, with one step error
a chain.** It is `card_certAccepts_not_le` with `certFirstError` in place of `certError`: each
kind's step error is paid once, at `bound · verifyCalls rt` more queries, and not `bound`
times. -/
theorem card_certAccepts_not_le_firstFail (hl : 0 < l₂) {err : CircuitKind → ℕ → ℝ}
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
    {Q : ℕ} (hA : A.QueryBound Q) (bound : ℕ) (Good : Perm (Block (ZMod q) rt cp) → Prop)
    (hGood : ∀ σ : Perm (Block (ZMod q) rt cp), X.CertAccepts Zs σ bound (A.run (answer σ)) →
      (∀ p, (A.run (answer σ)).proof = some p → ∀ kind, List.Forall₂
        (fun (C : (Zs kind).Certificate) ws => (Zs kind).step.system.FamilySat C.xs ws)
        (p.decider.2.chains kind).certs
        ((p.decider.2.chains kind).extract C₀ ec σ
          ((logGame A (claimCheckM bound)).trace (answer σ)))) → Good σ) :
    (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        ¬ Good σ} : ℝ) ≤
      certFirstError Zs rt roots err bound (Q + certCalls Zs rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial := by
  have hG : ∀ o, (claimCheckM (X := X) (Zs := Zs) (rt := rt) bound o).QueryBound
      (certCalls Zs rt bound) := fun o => queryBound_claimCheckM hr hw hmid bound o
  have hlight := card_chainFirstBad_le (hstep .light) roots (hfr .light) (har .light) hr
    (hw .light) (hmid .light) hA hG (claimChain .light) bound
  have hrefresh := card_chainFirstBad_le (hstep .refresh) roots (hfr .refresh) (har .refresh) hr
    (hw .refresh) (hmid .refresh) hA hG (claimChain .refresh) bound
  have hsub : (univ.filter fun σ : Perm (Block (ZMod q) rt cp) =>
      X.CertAccepts Zs σ bound (A.run (answer σ)) ∧ ¬ Good σ) ⊆
      (univ.filter fun σ : Perm (Block (ZMod q) rt cp) =>
        (Zs .light).ChainFirstBad C₀ ec roots A (claimCheckM bound) (claimChain .light)
          bound σ) ∪
      univ.filter fun σ : Perm (Block (ZMod q) rt cp) =>
        (Zs .refresh).ChainFirstBad C₀ ec roots A (claimCheckM bound) (claimChain .refresh)
          bound σ := by
    intro σ hσ
    obtain ⟨hacc, hbad⟩ := (mem_filter.mp hσ).2
    by_contra hnot
    simp only [mem_union, mem_filter, mem_univ, true_and, not_or] at hnot
    refine hbad (hGood σ hacc fun p proof kind =>
      chains_sat_of_not_chainFirstBad hl hfl hfn hal han had har hacc.2.1 (fun kind => ?_)
        proof kind)
    cases kind
    exacts [hnot.1, hnot.2]
  have hcast := (Nat.cast_le (α := ℝ)).mpr ((card_le_card hsub).trans (card_union_le _ _))
  push_cast at hcast
  rw [certFirstError, add_mul]
  linarith

open Classical in
/-- **Long-run knowledge soundness of the two-slot IVC under variant L, with one step error a
chain.** It is `certified_knowledgeSound` with `certFirstError` in place of `certError`: the
share of the permutations on which the final verifier accepts the adversary's claim and the
extraction is not valid is at most each kind's step error once, at
`Q + certCalls rt bound + bound · verifyCalls rt` queries, and the tree escapes at each digest.
No term grows with the number of certificates but the query count
(`CompiledStep.card_exists_failsOn_le`, after ePrint 2023/1646, Theorem 1). -/
theorem certified_knowledgeSound_firstFail {lay : ∀ kind, X.Layout kind}
    (sound : ∀ kind, X.StepSound kind (lay kind)) (hsys : X.Compiles Zs)
    (R : Relations X.types) (hl : 0 < l₂) {err : CircuitKind → ℕ → ℝ}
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
        ¬ (X.certExtraction lay C₀ ec σ
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ))).Valid
            X.scheme R (A.run (answer σ))} : ℝ) ≤
      certFirstError Zs rt roots err bound (Q + certCalls Zs rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  card_certAccepts_not_le_firstFail hl hstep hfl hfn hal han hfr had har hr hw hmid hA bound _
    fun _ hacc hsat => certExtraction_valid sound hsys R hacc hsat

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
