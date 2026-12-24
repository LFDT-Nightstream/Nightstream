import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRCalls

/-!
# Variant R: an accepted deployed claim with its certificates is an accepted ideal claim

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument".

The deployed and the ideal scheme of variant R have one state (`VariantR.state`): the export
digests hold the statements of the refresh steps' certificates in both. So the two final
verifiers differ in the certificates alone, and the two step relations in one conjunct.

* `state_stmt`: a certificate's statement is the state's.
* `run_idealCheckM_withExports`, `opens_withExports_iff`, `withExports_proof`: the calls and the
  openings of the ideal final verifier on a deployed final proof with certificates.
* `idealAccepts_withExports_iff`, `idealAccepts_of_rAccepts`, `rAccepts_of_idealAccepts`: **a
  deployed claim with certificates is accepted by the ideal final verifier exactly when the
  deployed final verifier accepts the claim and the certificates are few, accepted by the
  compiled verifier and have statements that open the export digests.**
* `StepSound.mono`, `stepSound_ideal_of_deployed`: a step circuit that is sound for the
  deployed step relation meets the soundness hypothesis of the ideal theorem: the deployed
  relation is the ideal one and `Certified` of the exported statement. This does not make the
  deployed circuit an ideal circuit.

What this does not give. The certificates `E` are a hypothesis of `idealAccepts_of_rAccepts`: a
deployed final proof does not hold them, and nothing here derives them from an accepted deployed
claim. `stepSound_ideal_of_deployed` says that each deployed step had a certificate that the
compiled verifier accepts on the fixed permutation; turning those into the list `E` needs the
step witnesses, which the deployed final verifier does not read. So no statement here is about
the deployed scheme on a random permutation.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

omit [NeZero q] in
/-- The calls of the ideal final verifier on a deployed final proof with certificates accept
exactly when each kind has at most its bound of certificates, the compiled verifier of its kind
accepts each on `O`, and the deployed final verifier's calls accept. -/
theorem run_idealCheckM_withExports (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (bound : CircuitKind → ℕ) (f : R.Final) (E : ∀ kind, List (R.Cert kind)) :
    (idealCheckM bound (f.withExports R E)).run O = true ↔
      (∀ kind, (E kind).length ≤ bound kind) ∧
        (∀ kind, ∀ C ∈ E kind, R.Verified O kind C) ∧ (R.finalCheckM f).run O = true := by
  rw [run_idealCheckM, R.run_finalCheckM]
  refine and_congr Iff.rfl ⟨fun h => ⟨fun kind C hC => ?_, fun kind => ?_⟩,
    fun h kind => ?_⟩
  · exact ((R.steps kind).verify_run O _ _ _).mp
      (((run_kindCheckM O _ kind).mp (h kind)).1 C (List.mem_append_left _ hC))
  · obtain ⟨hall, hlast⟩ := (run_kindCheckM O _ kind).mp (h kind)
    exact ((R.steps kind).run_tailCheckM O _ _).mpr
      ⟨fun C hC => hall C (List.mem_append_right _ (by
        show C ∈ (f.tail kind).toList
        rw [hC]
        exact List.mem_singleton_self C)), hlast⟩
  · obtain ⟨htail, hlast⟩ := ((R.steps kind).run_tailCheckM O _ _).mp (h.2 kind)
    refine (run_kindCheckM O _ kind).mpr ⟨fun C hC => ?_, hlast⟩
    rcases List.mem_append.mp hC with hE | hT
    · exact ((R.steps kind).verify_run O _ _ _).mpr (h.1 kind C hE)
    · exact htail C (Option.mem_toList.mp hT)

variable [Fact (NonSquare q r)] [NeZero N]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- A certificate's statement is the one that the state of variant R gives it. -/
theorem state_stmt [Fact (NonSquare q r)] [NeZero N] (kind : CircuitKind) (C : R.Cert kind) :
    R.state.stmt kind C = R.stmt C :=
  rfl

/-- **The ideal final verifier's openings on a deployed final proof with certificates** are the
deployed final verifier's, and that the statements of each kind's certificates open its export
digest. -/
theorem opens_withExports_iff (f : R.Final) (E : ∀ kind, List (R.Cert kind))
    (U : Running X.shape.Acc × RState q) (u : Fresh X.shape.Inst) :
    (f.withExports R E).Opens R.state U u ↔
      f.Opens R U u ∧
        ∀ kind, chainDigest (R.expHash kind) ((E kind).map R.stmt) = U.2.exp.get kind :=
  ⟨fun h => ⟨⟨h.pending, h.tail, h.bare⟩, h.exports⟩,
    fun h => ⟨h.2, h.1.pending, h.1.tail, h.1.bare⟩⟩

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] in
/-- The final proof of a deployed claim with certificates: none, or the same instances and fold
proof with the certificates beside the deployed certificate part. -/
theorem withExports_proof (E : ∀ kind, List (R.Cert kind))
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.withExports E claim).proof = claim.proof.map fun p =>
      ⟨p.running, p.fresh, p.proof, (p.decider.1, p.decider.2.withExports R E)⟩ :=
  rfl

/-- **A deployed final proof with certificates is an accepted ideal final proof exactly when**
the deployed final verifier accepts the claim and, for a claim with a proof, each kind has at
most its bound of certificates, the compiled verifier of its kind accepts each on `O`, and the
statements of each kind's certificates open its export digest in the last running instance.
The two verifiers read one state: no switch separates a deployed claim from an ideal one. -/
theorem idealAccepts_withExports_iff (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (bound : CircuitKind → ℕ) (E : ∀ kind, List (R.Cert kind))
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    R.IdealAccepts O bound (R.withExports E claim) ↔
      R.RAccepts O claim ∧ ∀ p, claim.proof = some p →
        (∀ kind, (E kind).length ≤ bound kind) ∧
          (∀ kind, ∀ C ∈ E kind, R.Verified O kind C) ∧
          ∀ kind, chainDigest (R.expHash kind) ((E kind).map R.stmt) =
            p.running.2.exp.get kind := by
  obtain ⟨n, z0, zn, proof⟩ := claim
  rcases proof with _ | p
  · have hrun : (idealCheckM (Zs := R.steps) (PD := Fin 4 → Fin q) (AD := Fin 4 → Fin q)
        (ED := Fin 4 → Fin q) (hl := R.old) (r := rt) bound
        ⟨fun _ => [], fun _ => [], fun _ => none, fun _ => none⟩).run O = true :=
      (run_idealCheckM O bound _).mpr ⟨fun _ => Nat.zero_le _, fun kind =>
        (run_kindCheckM O _ kind).mpr ⟨fun C hC => absurd hC (by simp [IdealFinal.checked]),
          fun a W h => by cases h⟩⟩
    simp only [IdealAccepts, Protocols.IVC.IdealAccepts, RAccepts, withExports,
      IVC.Scheme.Accepts, idealClaimCheckM, idealFinal, claimCheckM, Option.map_none,
      OracleComp.run_pure', hrun, reduceCtorEq, false_implies, implies_true, true_and, and_true]
  · simp only [IdealAccepts, Protocols.IVC.IdealAccepts, RAccepts, withExports,
      IVC.Scheme.Accepts, idealClaimCheckM, idealFinal, claimCheckM, Option.map_some,
      Option.some.injEq, forall_eq', R.run_idealCheckM_withExports, R.opens_withExports_iff]
    constructor
    · rintro ⟨⟨hacc, ⟨hlen, hver, hfin⟩, ⟨hopen, hexp⟩, hq⟩, hshort⟩
      exact ⟨⟨hacc, hfin, ⟨hopen, hshort⟩, hq⟩, hlen, hver, hexp⟩
    · rintro ⟨⟨hacc, hfin, ⟨hopen, hshort⟩, hq⟩, hlen, hver, hexp⟩
      exact ⟨⟨hacc, ⟨hlen, hver, hfin⟩, ⟨hopen, hexp⟩, hq⟩, hshort⟩

/-- **Deployed acceptance with the certificates gives ideal acceptance.** Let the deployed final
verifier accept a claim on `O`, and let `E` be for each kind a list of at most `bound kind`
certificates that the compiled verifier of the kind accepts on `O` and whose statements open
the kind's export digest in the claim's last running instance. Then the ideal final verifier
accepts the claim with `E` on `O`.

`E` is a hypothesis. The deployed final proof does not hold the certificates, so this does not
derive ideal acceptance from a deployed final proof alone. -/
theorem idealAccepts_of_rAccepts {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {bound : CircuitKind → ℕ} {E : ∀ kind, List (R.Cert kind)}
    {claim : Claim R.types (Slots X.shape.AccWitness × R.Final)} (h : R.RAccepts O claim)
    (hlen : ∀ kind, (E kind).length ≤ bound kind)
    (hver : ∀ kind, ∀ C ∈ E kind, R.Verified O kind C)
    (hexp : ∀ p, claim.proof = some p → ∀ kind,
      chainDigest (R.expHash kind) ((E kind).map R.stmt) = p.running.2.exp.get kind) :
    R.IdealAccepts O bound (R.withExports E claim) :=
  (R.idealAccepts_withExports_iff O bound E claim).mpr
    ⟨h, fun p hp => ⟨hlen, hver, hexp p hp⟩⟩

/-- The ideal final verifier accepts no claim whose deployed part the deployed final verifier
rejects. -/
theorem rAccepts_of_idealAccepts {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {bound : CircuitKind → ℕ} {E : ∀ kind, List (R.Cert kind)}
    {claim : Claim R.types (Slots X.shape.AccWitness × R.Final)}
    (h : R.IdealAccepts O bound (R.withExports E claim)) : R.RAccepts O claim :=
  ((R.idealAccepts_withExports_iff O bound E claim).mp h).1

/-- A step circuit that is sound with a refresh circuit's check `Checked` is sound with any
check that `Checked` implies. -/
theorem StepSound.mono {kind : CircuitKind} {lay : R.Layout kind}
    {Checked Checked' : CircuitKind → RStmt q → Prop}
    (himp : ∀ k S, Checked k S → Checked' k S) (h : R.StepSound kind lay Checked) :
    R.StepSound kind lay Checked' := fun z hone hsat =>
  have ⟨hbinds, hout, hin, hit, hpast⟩ := h z hone hsat
  ⟨hbinds, hout, hin, hit, fun hi => ⟨(hpast hi).1, fun hk => himp _ _ ((hpast hi).2 hk)⟩⟩

/-- **A step circuit that is sound with `Certified O` is sound with nothing asked of the
exported statement**: `StepSound` weakened in its last conjunct. So the deployed circuits meet
the hypothesis `sound` of `ideal_knowledgeSound_trace`.

This is not the ideal step circuit. The circuit of the hypothesis still runs the compiled
verifier on the fixed permutation `O`: every satisfying assignment of its refresh circuit holds
a certificate accepted on `O`, while the ideal final verifier asks for one accepted on its own
permutation. So over these circuits the ideal scheme is not known to accept an honest run on any
permutation but `O`, and the ideal theorem over them says nothing about a random permutation.
The ideal circuits, which run no compiled verifier, are those of
`Proofs.FPrime.TwoSlot.RStepIdealSound`. -/
theorem stepSound_ideal_of_deployed {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {kind : CircuitKind} {lay : R.Layout kind} (h : R.StepSound kind lay (R.Certified O)) :
    R.StepSound kind lay fun _ _ => True :=
  StepSound.mono R (fun _ _ _ => trivial) h

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
