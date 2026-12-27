import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepRead
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRWalkExplicit
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRProverExplicit

/-!
# The step circuits of variant R are complete for layouts that are given the certificate

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
`Proofs.FPrime.TwoSlot.RStepComplete` and `RStepIdealComplete` write a refresh circuit's witness
columns from a certificate or an opening that is chosen for the exported statement. Here the
columns are a function of certificates that the prover hands the layout
(`VariantR.StepCompleteWith`).

* `certCols`: the columns of the given certificate of the refreshed kind, for the deployed
  refresh circuit.
* `rstep_complete_with`: **both kinds' deployed circuits are complete for the layouts of
  `certCols`**, given certificates that the compiled verifier accepts on Poseidon2.
* `certOpening`, `openStmt_certOpening`, `openCols`: what a certificate opens, that it has the
  certificate's statement, and its columns for the ideal refresh circuit.
* `openSides_fill`: both kinds' ideal updates fill their columns from `openCols`.
* `idealStep_complete_with`: **both kinds' ideal circuits are complete for the layouts of
  `openCols`**, given any certificates.
* `idealStep_reads_with`: **both kinds' ideal layouts read back what the layouts of `openCols`
  write** (`VariantR.StepReadsWith`).
* `idealScheme_complete_explicit`: **the honest prover as a function, of the ideal scheme over
  the ideal circuits, is accepted by the ideal final verifier on every function `O`.**
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
open ProtogaLattice.Params.TwoSlot (limit digitRange expansion)

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

section Cols

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold

/-- **The certificate columns of the deployed refresh circuit, from given certificates**: the
columns of the certificate `C k` of the kind `k` that the input's fold refreshes. The light
update has no column. -/
def certCols (C : ∀ k, 𝐑.Cert k) : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q :=
  fun _ inp _ => (certRaw Z).coord (certVals
    (Z := Z.withTag (kindTag Z.tag (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous)))
    (C inp.running.1.schedule.previous).1.offSystem
    (C inp.running.1.schedule.previous).2.1
    (C inp.running.1.schedule.previous).2.2.offSystem)

/-- **What a certificate opens**: its public inputs, its first old accumulator and its new
one. -/
def certOpening {kind : CircuitKind} (C : 𝐑.Cert kind) :
    Opening r Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁) (4 + 4) ν :=
  (C.1.offSystem.xs, C.1.offSystem.olds ⟨0, hold⟩, C.2.1)

/-- **The opening columns of the ideal refresh circuit, from given certificates**: the columns
of what the certificate `C k` of the refreshed kind `k` opens. The light update has no
column. -/
def openCols (C : ∀ k, 𝐑.Cert k) : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q :=
  fun _ inp _ => (openRaw Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁) (4 + 4) ν).coord
    (openVals (certOpening G Ms lays words Z S hold (C inp.running.1.schedule.previous)))

end Cols

section Deployed

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  (A : AccArities Z) (η₀ : Fq4 Q r) (hν : ν ≤ 64)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐌" => rSides Z (rConsts X (CompiledStep.accLen Z)) A η₀ hold hν
local notation "𝐑" =>
  rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
    (rSides Z (rConsts X (CompiledStep.accLen Z)) A η₀ hold hν) lays words Z S hold

set_option maxHeartbeats 1600000 in
/-- **Each kind's deployed step circuit of variant R is complete for layouts that are given
certificates** (`VariantR.StepCompleteWith` with `VariantR.Verified` on Poseidon2), the layout
of certificates `C` writing the columns `certCols C`: for DR-008's sponge, a cap below `q`, a
compiled step that the verifier's circuit fits, equation systems with the dummy claim of `Z`'s,
rows and columns that fit with the block's, and a lane layout that encodes the prover's
assignment of every step. No certificate is chosen: the refresh circuit's certificate columns
are those of the certificate that the prover hands the layout. -/
theorem rstep_complete_with (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q) (H : AccFits Z η₀)
    (hS : ∀ kind, (dummyClaim (S kind) : Claim (Fq4 Q r) (ℓ₀ + ℓ₁) (4 + 4) ν) =
      dummyClaim Z.step.system)
    (kind : CircuitKind)
    (hR : 4 + 4 + (rRows (G kind) 𝐓 (𝐌 kind)).length + (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + rEnd (G kind) 𝐓 (𝐌 kind) + (kindBlock X kind).k ≤ 2 ^ ℓz)
    (hE : ∀ (C : ∀ k, 𝐑.Cert k) inp out, 𝐑.Binds kind inp out → inp.iteration + 1 < Q →
      (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) →
      (rStepIVC X h8 G 𝐓 𝐌 lays words).LaneEncodes kind
        ((rStepLayout X h8 G 𝐓 𝐌 lays words Z S hold (certCols G 𝐌 lays words Z S hold C)
          kind).write inp out)) :
    𝐑.StepCompleteWith kind
      (fun C => rStepLayout X h8 G 𝐓 𝐌 lays words Z S hold (certCols G 𝐌 lays words Z S hold C)
        kind)
      (𝐑.Verified (Duplex.poseidonZ Q)) := by
  intro C inp₀ out₀ hb₀ hsucc hkind hgood hstmt
  refine rstep_complete_of G 𝐌 lays words Z S hold hX hcap (certCols G 𝐌 lays words Z S hold C)
    kind (Checked := fun k St => 𝐑.stmt (C k) = St) (fun inp out hb hchk => ?_) hR hC (hE C)
    inp₀ out₀ hb₀ hsucc hkind hstmt
  cases kind with
  | light => exact ⟨_, lightSide_fills _ _ _ _ _ _, fun _ => rfl⟩
  | refresh =>
    have hacc := (acceptsOn_offSystem (Z := Z.withTag (kindTag Z.tag
      (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous))) (hS _) (Duplex.poseidonZ Q)
      _ _ _).mpr (hgood inp.running.1.schedule.previous)
    have hSt : 0 < inp.iteration →
        certStmt 𝐓 hold (C inp.running.1.schedule.previous).1.offSystem
          (C inp.running.1.schedule.previous).2.1 = inp.proof.2 := fun hp =>
      (r_stmt G 𝐌 lays words Z S hold hX _ _).symm.trans (hchk rfl hp)
    have hchecks : 0 < inp.iteration → 𝐑.RefreshChecks inp.running inp.fresh inp.proof.2 :=
      fun hp => (hb.2.2 hp).1
    refine ⟨refreshMv 𝐓 (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous)
      (sideVals inp.running.2 inp.running.1.schedule.previous)
      (certStmt 𝐓 hold (C inp.running.1.schedule.previous).1.offSystem
        (C inp.running.1.schedule.previous).2.1),
      refreshSide_fills 𝐓 A H hold (c := (stepInSlot (G .refresh)).width + 13 + 13)
        (le_refl _) rfl hacc (fun j _ => rInputEnv_mid _ _ _ _ j) ?_ ?_, fun hp => ?_⟩
    · by_cases h0 : inp.iteration = 0
      · exact Or.inl (ite_eq_left h0)
      · refine Or.inr ?_
        exact (congrArg (fun s : RStmt Q => s.pend) (hSt (by omega))).trans (hchecks (by omega)).1
    · by_cases h0 : inp.iteration = 0
      · exact Or.inl (by rw [ite_eq_left h0, zero_mul])
      · cases hh : inp.running.2.hacc.get inp.running.1.schedule.previous with
        | none => exact Or.inl (by rw [sideFlag_sideVals_none hh, mul_zero])
        | some d =>
          refine Or.inr ?_
          exact (congrArg (fun s : RStmt Q => s.old) (hSt (by omega))).trans
            (((hchecks (by omega)).2 d hh).trans (sideHacc_sideVals_some hh).symm)
    · refine ⟨congrArg _ (hSt hp), fun _ => (hchecks hp).1, fun _ hf => ?_, trivial⟩
      cases hh : inp.running.2.hacc.get inp.running.1.schedule.previous with
      | none =>
        rw [sideFlag_sideVals_none hh] at hf
        exact absurd hf.symm one_ne_zero_Q
      | some d => rw [(hchecks hp).2 d hh, sideHacc_sideVals_some hh]

end Deployed

section Ideal

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐈" =>
  idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁) (4 + 4) ν
local notation "𝐗" =>
  rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z))
    (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
      (4 + 4) ν) lays words
local notation "𝐑" =>
  rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
    (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
      (4 + 4) ν) lays words Z S hold

/-- **What a certificate opens has the certificate's statement.** -/
theorem openStmt_certOpening (hX : X.sponge = Duplex.v1) (kind : CircuitKind) (C : 𝐑.Cert kind) :
    openStmt Z 𝐓 (certOpening G 𝐈 lays words Z S hold C) = 𝐑.stmt C :=
  (r_stmt G 𝐈 lays words Z S hold hX kind C).symm

/-- **Both kinds' ideal updates fill their columns** from the columns `openCols` of given
certificates, at every input and output that the circuit binds, when past the base step a
refresh circuit exports the statement of the given certificate of the kind it refreshes. -/
theorem openSides_fill (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (C : ∀ k, 𝐑.Cert k)
    (kind : CircuitKind) (inp : Input 𝐑.types) (out : Output 𝐑.types)
    (hb : 𝐑.Binds kind inp out)
    (hchk : kind = .refresh → 0 < inp.iteration →
      𝐑.stmt (C inp.running.1.schedule.previous) = inp.proof.2) :
    ∃ mv, (𝐈 kind).Fills ((𝐈 kind).forms ((stepInSlot (G kind)).width + 13 + 13))
        (rStart (G kind) (𝐈 kind))
        (rWriteEnv G 𝐈 lays words Z S hold (openCols G 𝐈 lays words Z S hold C) kind inp out)
        (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous)
        (if inp.iteration = 0 then 0 else 1)
        (sideVals inp.running.2 inp.running.1.schedule.previous)
        (𝐑.pendHash (some (inp.running.2.pend.get inp.running.1.schedule.previous,
          VariantR.pub inp.fresh))) mv ∧
      (0 < inp.iteration → MidFacts 𝐓 kind (fun _ _ => True)
        (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous) 1
        (sideVals inp.running.2 inp.running.1.schedule.previous)
        (𝐑.pendHash (some (inp.running.2.pend.get inp.running.1.schedule.previous,
          VariantR.pub inp.fresh))) mv inp.proof.2) := by
  cases kind with
  | light => exact ⟨_, lightSide_fills _ _ _ _ _ _, fun _ => rfl⟩
  | refresh =>
    have hSt : 0 < inp.iteration →
        openStmt Z 𝐓 (certOpening G 𝐈 lays words Z S hold
          (C inp.running.1.schedule.previous)) = inp.proof.2 := fun hp =>
      (openStmt_certOpening X h8 G lays words Z S hold hX _ _).trans (hchk rfl hp)
    have hchecks : 0 < inp.iteration → 𝐑.RefreshChecks inp.running inp.fresh inp.proof.2 :=
      fun hp => (hb.2.2 hp).1
    refine ⟨refreshMv 𝐓 (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous)
      (sideVals inp.running.2 inp.running.1.schedule.previous)
      (openStmt Z 𝐓 (certOpening G 𝐈 lays words Z S hold (C inp.running.1.schedule.previous))),
      idealRefreshSide_fills 𝐓 hc (c := (stepInSlot (G .refresh)).width + 13 + 13)
        (le_refl _) (fun j _ => rInputEnv_mid _ _ _ _ j) ?_ ?_, fun hp => ?_⟩
    · by_cases h0 : inp.iteration = 0
      · exact Or.inl (ite_eq_left h0)
      · refine Or.inr ?_
        exact (congrArg (fun s : RStmt Q => s.pend) (hSt (by omega))).trans (hchecks (by omega)).1
    · by_cases h0 : inp.iteration = 0
      · exact Or.inl (by rw [ite_eq_left h0, zero_mul])
      · cases hh : inp.running.2.hacc.get inp.running.1.schedule.previous with
        | none => exact Or.inl (by rw [sideFlag_sideVals_none hh, mul_zero])
        | some d =>
          refine Or.inr ?_
          exact (congrArg (fun s : RStmt Q => s.old) (hSt (by omega))).trans
            (((hchecks (by omega)).2 d hh).trans (sideHacc_sideVals_some hh).symm)
    · refine ⟨congrArg _ (hSt hp), fun _ => (hchecks hp).1, fun _ hf => ?_, trivial⟩
      cases hh : inp.running.2.hacc.get inp.running.1.schedule.previous with
      | none =>
        rw [sideFlag_sideVals_none hh] at hf
        exact absurd hf.symm one_ne_zero_Q
      | some d => rw [(hchecks hp).2 d hh, sideHacc_sideVals_some hh]

/-- **Each kind's ideal step circuit of variant R is complete for layouts that are given
certificates** (`VariantR.StepCompleteWith`, with nothing asked of the certificates), the layout
of certificates `C` writing the columns `openCols C`: for DR-008's sponge, a cap below `q`, a
compiled step with the tower's coordinates, rows and columns that fit with the block's, and a
lane layout that encodes the prover's assignment of every step. No opening is chosen: the
refresh circuit's columns hold what the handed certificate opens. -/
theorem idealStep_complete_with (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q)
    (hc : TowerCoords Z) (kind : CircuitKind)
    (hR : 4 + 4 + (rRows (G kind) 𝐓 (𝐈 kind)).length + (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + rEnd (G kind) 𝐓 (𝐈 kind) + (kindBlock X kind).k ≤ 2 ^ ℓz)
    (hE : ∀ (C : ∀ k, 𝐑.Cert k) inp out, 𝐑.Binds kind inp out → inp.iteration + 1 < Q →
      (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) →
      (𝐗).LaneEncodes kind
        ((rStepLayout X h8 G 𝐓 𝐈 lays words Z S hold (openCols G 𝐈 lays words Z S hold C)
          kind).write inp out)) :
    𝐑.StepCompleteWith kind
      (fun C => rStepLayout X h8 G 𝐓 𝐈 lays words Z S hold (openCols G 𝐈 lays words Z S hold C)
        kind)
      fun _ _ => True := by
  intro C inp₀ out₀ hb₀ hsucc hkind _ hstmt
  exact rstep_complete_of G 𝐈 lays words Z S hold hX hcap (openCols G 𝐈 lays words Z S hold C)
    kind (Checked := fun k St => 𝐑.stmt (C k) = St)
    (fun inp out hb hchk => openSides_fill X h8 G lays words Z S hold hX hc C kind inp out hb hchk)
    hR hC (hE C) inp₀ out₀ hb₀ hsucc hkind hstmt

/-- **Each kind's ideal layout of variant R reads back what the layout of given certificates
writes**, at an input and output that the circuit binds and serves with both depths below `q`,
when past the base step a refresh circuit exports the statement of the given certificate of the
kind it refreshes. The reading is that of every layout `rStepLayout`, whatever its columns. -/
theorem idealStep_reads_with (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q) (hc : TowerCoords Z)
    (kind : CircuitKind)
    (hR : 4 + 4 + (rRows (G kind) 𝐓 (𝐈 kind)).length + (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + rEnd (G kind) 𝐓 (𝐈 kind) + (kindBlock X kind).k ≤ 2 ^ ℓz)
    (cols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q) :
    𝐑.StepReadsWith kind
      (fun C => rStepLayout X h8 G 𝐓 𝐈 lays words Z S hold (openCols G 𝐈 lays words Z S hold C)
        kind)
      (rStepLayout X h8 G 𝐓 𝐈 lays words Z S hold cols kind) := by
  intro C inp out hb hsucc hkind hstmt hdep
  refine rstep_reads_of G 𝐈 lays words Z S hold hX hcap (openCols G 𝐈 lays words Z S hold C) kind
    (Checked := fun k St => 𝐑.stmt (C k) = St) (Given := fun _ _ => True) ?_
    (fun inp out hb hchk => openSides_fill X h8 G lays words Z S hold hX hc C kind inp out hb hchk)
    hR hC inp out hb hsucc hkind hstmt hdep ?_
  · cases kind with
    | light => exact lightSide_gives _ _
    | refresh => exact idealRefreshSide_gives _ _ _ _ _ _
  · intro hk hp
    subst hk
    have ht := idealRefreshSide_tells 𝐓 hc
      (c := (stepInSlot (G .refresh)).width + 13 + 13)
      (n := rStart (G .refresh) (𝐈 .refresh))
      (env := rWriteEnv G 𝐈 lays words Z S hold (openCols G 𝐈 lays words Z S hold C)
        .refresh inp out)
      (o := certOpening G 𝐈 lays words Z S hold (C inp.running.1.schedule.previous)) (le_refl _)
      (fun j _ => rInputEnv_mid _ _ _ _ j)
    rw [openStmt_certOpening X h8 G lays words Z S hold hX, hstmt rfl hp] at ht
    exact ht

end Ideal

section Scheme

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (hold : 0 < l₂)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐈" =>
  idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁) (4 + 4) ν
local notation "𝐗" =>
  rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z))
    (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
      (4 + 4) ν) lays words
local notation "𝐒" => idealSystems X h8 G lays words Z
local notation "𝐑" =>
  rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
    (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
      (4 + 4) ν) lays words Z (idealSystems X h8 G lays words Z) hold

/-- **Each kind's layout of the ideal scheme, given certificates**: the layout of the ideal
step circuit whose refresh columns hold what the certificate of the refreshed kind opens. -/
noncomputable def idealLayoutWith (C : ∀ k, 𝐑.Cert k) (kind : CircuitKind) : 𝐑.Layout kind :=
  rStepLayout X h8 G 𝐓 𝐈 lays words Z 𝐒 hold (openCols G 𝐈 lays words Z 𝐒 hold C) kind

/-- **The honest prover as a function, of the ideal scheme of variant R over the ideal step
circuits, is accepted by the ideal final verifier on every function `O` on the sponge's
states.** Take the hypotheses of `idealScheme_complete`, with the lane layouts encoding the
assignments of the layouts `idealLayoutWith`, and round nodes `0, …, roundDegree` that are
distinct in the tower. For every run on the schedule of fewer than `q` steps, every `O` and any
default certificates `D`, the ideal final verifier accepts on `O` the claim with the final proof
`proveIdealWith` of the certifier `honestCertifier`, at every bound that is at least each kind's
number of refresh folds. Every certificate is the output of `CompiledStep.prove`, and a refresh
circuit's opening is what the certificate of its fold opens (`certOpening`). Nothing is chosen among
the objects that exist. -/
theorem idealScheme_complete_explicit (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z)
    (hR : ∀ kind, 4 + 4 + (rRows (G kind) 𝐓 (𝐈 kind)).length + (kindBlock X kind).rows.length ≤
      2 ^ (ℓ₀ + ℓ₁))
    (hC : ∀ kind, 1 + 4 + 4 + rEnd (G kind) 𝐓 (𝐈 kind) + (kindBlock X kind).k ≤ 2 ^ ℓz)
    (hE : ∀ kind (C : ∀ k, 𝐑.Cert k) inp out, 𝐑.Binds kind inp out → inp.iteration + 1 < Q →
      (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) →
      (𝐗).LaneEncodes kind ((idealLayoutWith X h8 G lays words Z hold C kind).write inp out))
    (hM : 64 ≤ M) (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm Q 64))
    (hCh : ∀ x ∈ negaChallenges Q 64 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lat : ∀ kind, (𝐗).Layout kind)
    (C₀ : RoK.Code.LinearCode (ZMod Q) (2 ^ ℓz) (2 ^ ν))
    (hcode : Z.step.code = (C₀.extend (Fq4 Q r)).onCube) (hdeg : 7 ≤ Z.step.degree)
    (hnodes : Function.Injective fun j : Fin (Z.step.roundDegree + 1) => (j.val : Fq4 Q r))
    (hnF : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight) (hnA : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hwidth : Z.fresh.width = X.cap + 1) {rt : ℕ}
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4) (D : ∀ k, 𝐑.Cert k)
    (z0 : (𝐗).shape.State)
    (ωs : List (𝐗).shape.Witness) (valid : 𝐑.ScheduledRun base z0 ωs) (short : ωs.length < Q)
    (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind (ωs.length - 1) ≤ bound kind) :
    𝐑.IdealAccepts O bound ⟨ωs.length, z0, ωs.foldl 𝐑.scheme.step z0,
      𝐑.proveIdealWith ((𝐗).prover lat) (𝐑.honestCertifier O C₀)
        (idealLayoutWith X h8 G lays words Z hold) D O z0 ωs⟩ :=
  VariantR.ideal_complete_explicit 𝐑 (by norm_num [Params.v1Modulus])
    (by norm_num [Params.v1Modulus]) hM hb Ch hCh hT hcap fits lat
    (idealLayoutWith X h8 G lays words Z hold) D (fun _ _ => True)
    (fun kind => idealStep_complete_with X h8 G lays words Z 𝐒 hold hX
      (lt_of_le_of_lt hcap (by norm_num [Params.TwoSlot.cap, Params.v1Modulus])) hc kind
      (hR kind) (hC kind) (hE kind))
    (fun _ _ _ => trivial) (fun _ => trivial)
    (fun _ => rfl) C₀ (fun _ => hcode)
    (fun kind => (rStep_toSystem_degree_le X h8 G lays words 𝐓 𝐈 kind).trans hdeg)
    (fun _ => hnodes) (fun _ => hnF) (fun _ => hnA) (fun _ => hwidth) z0 ωs valid short bound
    hbound

end Scheme

end ProtogaLattice.Exec.Circuit.TwoSlotStep
