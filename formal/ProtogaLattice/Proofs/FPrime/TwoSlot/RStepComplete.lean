import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepFill
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepCert

/-!
# Completeness of the step circuits of variant R for their layouts

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). Each
kind's step circuit of variant R is complete for its layout in the sense of
`VariantR.StepComplete`, with `VariantR.Certified` on Poseidon2.

* `rWriteEnv`: the input columns that a kind's layout writes.
* `rstep_pre_of`: the circuit's precondition on those columns.
* `rstep_complete_of`: a kind's circuit over an update that fills its columns with
  `VariantR.next`'s side state is complete for its layout.
* `r_stmt`: the statement of a certificate of variant R is `certStmt` at the circuits'
  constants.
* `rCert`, `rCert_spec`, `rCols`: the certificate that the refresh circuit's prover writes, and
  its columns.
* `rstep_complete`: **both kinds' deployed circuits are complete for their layouts.**

The compiled verifier in the refresh circuit has no enabling input, so the prover writes an
accepted certificate at every step: past the base step one with the exported statement, which
`VariantR.Certified` gives, and at the base step the certificate `C₀` of the kind of the fresh
instance, which `rstep_complete` takes with its acceptance.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
open Poseidon2 (zAt)

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

section R

attribute [local instance] fact_five_lt_v1

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8

/-- The input columns that a kind's layout writes: the two-slot inputs with `h_i` of variant R,
the side state before the step, and `cols` on the columns of the kind's update. -/
def rWriteEnv (cols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q)
    (kind : CircuitKind) (inp : Input 𝐑.types) (out : Output 𝐑.types) : Env Q :=
  rInputEnv (G kind) ((stepInSlot (G kind)).coord (rInputVals (G kind) (𝐑.stateHash inp.prior)
    ⟨inp.key, inp.iteration, inp.z0, inp.zi, inp.running.1, inp.fresh, inp.witness,
      inp.proof.1⟩ ⟨out.zNext, out.runningNext.1, out.x⟩)) inp.running.2 (cols kind inp out)

set_option maxHeartbeats 1600000 in
/-- **The precondition of a kind's step circuit of variant R on the columns its layout writes**,
at every input and output that the circuit binds and serves, when the kind's update fills its
columns (`SideGadget.Fills`) with a side state that `MidFacts` relates to the exported statement
past the base step. -/
theorem rstep_pre_of (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q)
    (cols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q) (kind : CircuitKind)
    {Checked : CircuitKind → RStmt Q → Prop}
    (hFill : ∀ (inp : Input 𝐑.types) (out : Output 𝐑.types), 𝐑.Binds kind inp out →
      (kind = .refresh → 0 < inp.iteration →
        Checked inp.running.1.schedule.previous inp.proof.2) →
      ∃ mv, (Ms kind).Fills ((Ms kind).forms ((stepInSlot (G kind)).width + 13 + 13))
          (rStart (G kind) (Ms kind)) (rWriteEnv G Ms lays words Z S hold cols kind inp out)
          (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous)
          (if inp.iteration = 0 then 0 else 1)
          (sideVals inp.running.2 inp.running.1.schedule.previous)
          (𝐑.pendHash (some (inp.running.2.pend.get inp.running.1.schedule.previous,
            VariantR.pub inp.fresh))) mv ∧
        (0 < inp.iteration → MidFacts 𝐓 kind (fun _ _ => True)
          (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous) 1
          (sideVals inp.running.2 inp.running.1.schedule.previous)
          (𝐑.pendHash (some (inp.running.2.pend.get inp.running.1.schedule.previous,
            VariantR.pub inp.fresh))) mv inp.proof.2))
    (inp : Input 𝐑.types) (out : Output 𝐑.types) (hb : 𝐑.Binds kind inp out)
    (hsucc : inp.iteration + 1 < Q)
    (hkind : inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind)
    (hchk : kind = .refresh → 0 < inp.iteration →
      Checked inp.running.1.schedule.previous inp.proof.2) :
    (rStepOn (G kind) 𝐓 (Ms kind)).Pre (rStart (G kind) (Ms kind))
      (rWriteEnv G Ms lays words Z S hold cols kind inp out) := by
  obtain ⟨mv, hfills, hmf⟩ := hFill inp out hb hchk
  have htr := (Scheme.extend_transition 𝐁.schemeWithRest 𝐑.extension _ _).mp
    ((extend_transition_withRows { X with w := 4, two_w_lt := h8 } X.seed [] _ lays
      ⟨X.lay .light, X.lay .light⟩ words ⟨[], []⟩ 𝐑.extension _ _).mp hb.1)
  simp only [VariantR.extension] at htr
  obtain ⟨hvalid, hzN, hx, hcase⟩ := htr
  have wL := sideWf_sideVals inp.running.2 .light
  have wR := sideWf_sideVals inp.running.2 .refresh
  have hss := sideState_sideVals inp.running.2
  have hbit := kindElem_bit inp.running.1.schedule.previous
  obtain ⟨oL, hoL⟩ : ∃ oL : Fin 13 → Fin Q, ∀ j, oL j = sideInit 𝐓 .light j +
      (if inp.iteration = 0 then 0 else 1) *
        (mv j + LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous *
          (sideVals inp.running.2 .light j - mv j) - sideInit 𝐓 .light j) := ⟨_, fun _ => rfl⟩
  obtain ⟨oR, hoR⟩ : ∃ oR : Fin 13 → Fin Q, ∀ j, oR j = sideInit 𝐓 .refresh j +
      (if inp.iteration = 0 then 0 else 1) *
        (sideVals inp.running.2 .refresh j +
          LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous *
            (mv j - sideVals inp.running.2 .refresh j) - sideInit 𝐓 .refresh j) :=
    ⟨_, fun _ => rfl⟩
  have hhin : 𝐑.stateHash inp.prior = rHashVal 𝐁 𝐓.state
      (⟨inp.key, inp.iteration, inp.z0, inp.zi, inp.running.1⟩ : HashInput 𝐁.types)
      (sideElems (sideVals inp.running.2 .light) (sideVals inp.running.2 .refresh)) :=
    (r_stateHash G Ms lays words Z S hold hX inp.prior).trans
      (congrArg (rHashVal 𝐁 𝐓.state _)
        ((congrArg rElems hss.symm).trans (sideElems_eq wL wR).symm))
  have hside : sideElems oL oR = rElems out.runningNext.2 := by
    rcases hcase with ⟨h0, -, hrn⟩ | ⟨hpos, -, -, hrn2⟩
    · refine Eq.trans ?_ (congrArg rElems
        ((r_init G Ms lays words Z S hold hX).trans (Prod.ext_iff.mp hrn).2.symm))
      rw [← sideElems_eq (sideWf_init _ _) (sideWf_init _ _)]
      exact congrArg₂ sideElems
        (funext fun j => by rw [hoL, ite_eq_left h0, zero_mul, add_zero])
        (funext fun j => by rw [hoR, ite_eq_left h0, zero_mul, add_zero])
    · have h0 : inp.iteration ≠ 0 := by omega
      have mf := hmf hpos
      have hsel : (⟨sideVals inp.running.2 .light, sideVals inp.running.2 .refresh⟩ :
          Slots _).get (kindOf (LaneTwoSlotIVC.kindElem (q := Q)
            inp.running.1.schedule.previous)) =
          sideVals inp.running.2 inp.running.1.schedule.previous := by
        rw [kindOf_kindElem]
        exact sideVals_get _ _
      obtain ⟨wm, hnext⟩ := midFacts_next G Ms lays words Z S hold hX
        (Checked := fun _ _ => True)
        (pv := LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous) (ev := 1)
        (Lv := sideVals inp.running.2 .light) (Rr := sideVals inp.running.2 .refresh)
        (pav := 𝐑.pendHash (some (inp.running.2.pend.get inp.running.1.schedule.previous,
          VariantR.pub inp.fresh))) (mv := mv) (St := inp.proof.2)
        inp.running.1 inp.fresh hbit wL wR (by rw [hsel]; exact mf)
        (kindOf_kindElem _).symm (hkind.resolve_left h0) (by rw [hss, kindOf_kindElem])
      have hnext' := hnext.trans
        (congrArg (fun s => 𝐑.next inp.running.1 s inp.fresh inp.proof.2) hss)
      have hso := side_out hbit (L := sideVals inp.running.2 .light)
        (R := sideVals inp.running.2 .refresh) (mv := mv) (oL := oL) (oR := oR)
        (fun j => by rw [hoL, ite_eq_right h0, one_mul, add_sub_cancel])
        (fun j => by rw [hoR, ite_eq_right h0, one_mul, add_sub_cancel])
      obtain ⟨w₁, w₂⟩ := sideWf_replace wL wR wm
        (kindOf (LaneTwoSlotIVC.kindElem (q := Q) inp.running.1.schedule.previous))
      rw [hrn2, ← hnext', ← sideState_replace, ← sideElems_eq w₁ w₂]
      exact congrArg₂ sideElems (congrArg Slots.light hso) (congrArg Slots.refresh hso)
  have hxo : out.x = rHashVal 𝐁 𝐓.state
      (⟨inp.key, inp.iteration + 1, inp.z0, out.zNext, out.runningNext.1⟩ : HashInput 𝐁.types)
      (sideElems oL oR) :=
    hx.trans ((r_stateHash G Ms lays words Z S hold hX (inp.next out)).trans
      (congrArg (rHashVal 𝐁 𝐓.state _) hside.symm))
  have hpav : 𝐑.pendHash (some (inp.running.2.pend.get inp.running.1.schedule.previous,
      VariantR.pub inp.fresh)) = Duplex.digestOf (Duplex.hash Duplex.v1 𝐓.pend
      (1 :: (List.ofFn (sidePend (sideVals inp.running.2 inp.running.1.schedule.previous)) ++
        List.ofFn inp.fresh.inst.2)) 4) := by
    rw [r_pendSome G Ms lays words Z S hold hX, sidePend_sideVals]
    exact congrArg (fun f : Fin (4 + 4) → Fin Q => Duplex.digestOf (Duplex.hash Duplex.v1 𝐓.pend
      (1 :: (List.ofFn (inp.running.2.pend.get inp.running.1.schedule.previous) ++
        List.ofFn f)) 4)) (funext fun c => ofZ_toZ _)
  have hbase : inp.iteration = 0 → inp.zi = inp.z0 ∧
      out.runningNext.1 = ⟨base, ⟨laneInitAcc, laneInitAcc⟩⟩ := fun h0 => by
    rcases hcase with ⟨-, hz, hrn⟩ | ⟨hpos, -⟩
    · exact ⟨hz, (Prod.ext_iff.mp hrn).1.trans (scheme_default 𝐁)⟩
    · omega
  have hfoldT : inp.iteration ≠ 0 →
      (fun j : Fin 4 => inp.fresh.inst.2 (Fin.natAdd 4 j)) = 𝐑.stateHash inp.prior ∧
      inp.fresh.kind = inp.running.1.schedule.previous ∧
      proofKind inp.proof.1 = inp.running.1.schedule.kind X.cap ∧
      inp.running.1.schedule.activeDepth ≤ X.cap ∧
      ∃ o, 𝐁.folds.apply inp.key inp.fresh.kind inp.running.1.schedule.activeDepth
          inp.running.1.active inp.fresh.inst inp.proof.1 = some o ∧
        out.runningNext.1 = inp.running.1.next X.cap o := fun h0 => by
    rcases hcase with ⟨h0', -⟩ | ⟨-, hout, hver, -⟩
    · exact absurd h0' h0
    · exact ⟨(scheme_out 𝐁 inp.fresh).symm.trans hout, verify_some 𝐁 (i := inp.iteration - 1) hver⟩
  exact rStepOn_pre hX hcap (G kind) 𝐓 (Ms kind)
    (⟨inp.key, inp.iteration, inp.z0, inp.zi, inp.running.1, inp.fresh, inp.witness,
      inp.proof.1⟩ : Input 𝐁.types) (⟨out.zNext, out.runningNext.1, out.x⟩ : Output 𝐁.types)
    inp.running.2 (𝐑.stateHash inp.prior) hsucc hkind hbase hfoldT hhin hxo hoL hoR hpav
    (rWriteEnv G Ms lays words Z S hold cols kind inp out)
    (fun j hj => rInputEnv_base _ _ _ _ hj)
    (fun j => (Lin.eval_var _ _).trans (rInputEnv_light _ _ _ _ j))
    (fun j => (Lin.eval_var _ _).trans (rInputEnv_refresh _ _ _ _ j)) hfills

/-- **A kind's step circuit of variant R is complete for its layout**, with `Checked` what the
kind's update needs of the exported statement, for a cap below `q` and rows and columns that fit
with the block's: at every input and output that the circuit binds, the kind's update fills its
columns (`SideGadget.Fills`) with a side state that `MidFacts` relates to the exported statement
past the base step, and the kind's lane layout encodes the prover's assignment. -/
theorem rstep_complete_of (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q)
    (cols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q) (kind : CircuitKind)
    {Checked : CircuitKind → RStmt Q → Prop}
    (hFill : ∀ (inp : Input 𝐑.types) (out : Output 𝐑.types), 𝐑.Binds kind inp out →
      (kind = .refresh → 0 < inp.iteration →
        Checked inp.running.1.schedule.previous inp.proof.2) →
      ∃ mv, (Ms kind).Fills ((Ms kind).forms ((stepInSlot (G kind)).width + 13 + 13))
          (rStart (G kind) (Ms kind)) (rWriteEnv G Ms lays words Z S hold cols kind inp out)
          (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous)
          (if inp.iteration = 0 then 0 else 1)
          (sideVals inp.running.2 inp.running.1.schedule.previous)
          (𝐑.pendHash (some (inp.running.2.pend.get inp.running.1.schedule.previous,
            VariantR.pub inp.fresh))) mv ∧
        (0 < inp.iteration → MidFacts 𝐓 kind (fun _ _ => True)
          (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous) 1
          (sideVals inp.running.2 inp.running.1.schedule.previous)
          (𝐑.pendHash (some (inp.running.2.pend.get inp.running.1.schedule.previous,
            VariantR.pub inp.fresh))) mv inp.proof.2))
    (hR : 4 + 4 + (rRows (G kind) 𝐓 (Ms kind)).length + (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + rEnd (G kind) 𝐓 (Ms kind) + (kindBlock X kind).k ≤ 2 ^ ℓz)
    (hE : ∀ inp out, 𝐑.Binds kind inp out → inp.iteration + 1 < Q →
      (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) →
      (rStepIVC X h8 G 𝐓 Ms lays words).LaneEncodes kind
        ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).write inp out)) :
    𝐑.StepComplete kind (rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind) Checked := by
  intro inp out hb hsucc hkind hchk
  have hpre := rstep_pre_of G Ms lays words Z S hold hX hcap cols kind hFill inp out hb hsucc
    hkind hchk
  obtain ⟨-, hzN, -, -⟩ := (Scheme.extend_transition 𝐁.schemeWithRest 𝐑.extension _ _).mp
    ((extend_transition_withRows { X with w := 4, two_w_lt := h8 } X.seed [] _ lays
      ⟨X.lay .light, X.lay .light⟩ words ⟨[], []⟩ 𝐑.extension _ _).mp hb.1)
  unfold rWriteEnv at hpre
  obtain ⟨h1, hsat, hxs, hins⟩ := rFill_sat (G kind) 𝐓 (Ms kind) (𝐑.stateHash inp.prior)
    (⟨inp.key, inp.iteration, inp.z0, inp.zi, inp.running.1, inp.fresh, inp.witness,
      inp.proof.1⟩ : Input 𝐁.types) (⟨out.zNext, out.runningNext.1, out.x⟩ : Output 𝐁.types)
    inp.running.2 (cols kind inp out) hpre hb.2.1 hzN hR hC
  have hcs : (rStepIVC X h8 G 𝐓 Ms lays words).cs kind =
      linkedCCS (2 ^ (ℓ₀ + ℓ₁)) 4 (rBlock (G kind) 𝐓 (Ms kind)) (2 ^ ℓz) := by
    cases kind <;> rfl
  refine ⟨h1, ?_, funext fun j => hxs j, funext fun j => hins j, hE inp out hb hsucc hkind⟩
  rw [hcs]
  exact hsat

/-! ## The refresh circuit's certificate -/

theorem r_stmt (hX : X.sponge = Duplex.v1) (kind : CircuitKind) (C : 𝐑.Cert kind) :
    𝐑.stmt C = certStmt 𝐓 hold C.1.offSystem C.2.1 := by
  unfold VariantR.stmt VariantR.certInputs VariantR.certOld VariantR.certNew certStmt
  rw [r_chain G Ms lays words Z S hold hX, r_accHash G Ms lays words Z S hold hX,
    r_accHash G Ms lays words Z S hold hX, List.map_ofFn]
  rfl

open Classical in
/-- **The certificate that the refresh circuit's prover writes**, of the kind of the fresh
instance: past the base step one with the exported statement that the compiled verifier accepts
on Poseidon2, when there is one, and otherwise `C₀`. -/
noncomputable def rCert (C₀ : ∀ k, 𝐑.Cert k) (inp : Input 𝐑.types) :
    𝐑.Cert inp.running.1.schedule.previous :=
  if h : 0 < inp.iteration ∧
      𝐑.Certified (Duplex.poseidonZ Q) inp.running.1.schedule.previous inp.proof.2 then
    Classical.choose h.2
  else C₀ _

/-- The written certificate is accepted when `C₀` is, and past the base step it has the exported
statement when that statement is certified. -/
theorem rCert_spec (C₀ : ∀ k, 𝐑.Cert k)
    (hC₀ : ∀ k, 𝐑.Verified (Duplex.poseidonZ Q) k (C₀ k)) (inp : Input 𝐑.types) :
    𝐑.Verified (Duplex.poseidonZ Q) _ (rCert G Ms lays words Z S hold C₀ inp) ∧
      (0 < inp.iteration →
        𝐑.Certified (Duplex.poseidonZ Q) inp.running.1.schedule.previous inp.proof.2 →
        𝐑.stmt (rCert G Ms lays words Z S hold C₀ inp) = inp.proof.2) := by
  unfold rCert
  split_ifs with h
  · exact ⟨(Classical.choose_spec h.2).2, fun _ _ => (Classical.choose_spec h.2).1⟩
  · exact ⟨hC₀ _, fun hp hc => absurd ⟨hp, hc⟩ h⟩

/-- **The columns of the written certificate**, for the columns of a kind's update. The light
update has no column. -/
noncomputable def rCols (C₀ : ∀ k, 𝐑.Cert k) :
    CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q :=
  fun _ inp _ => (certRaw Z).coord (certVals
    (Z := Z.withTag (kindTag Z.tag (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous)))
    (rCert G Ms lays words Z S hold C₀ inp).1.offSystem
    (rCert G Ms lays words Z S hold C₀ inp).2.1
    (rCert G Ms lays words Z S hold C₀ inp).2.2.offSystem)

end R

theorem sideFlag_sideVals_none {e : RState Q} {k : CircuitKind} (h : e.hacc.get k = none) :
    sideFlag (sideVals e k) = 0 := by
  unfold sideVals
  rw [sideFlag_sideOf, h]
  rfl

theorem sideHacc_sideVals_some {e : RState Q} {k : CircuitKind} {d : Fin 4 → Fin Q}
    (h : e.hacc.get k = some d) : sideHacc (sideVals e k) = d := by
  unfold sideVals
  rw [sideHacc_sideOf, h]
  rfl

section Final

attribute [local instance] fact_five_lt_v1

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
/-- **Each kind's deployed step circuit of variant R is complete for its layout**
(`VariantR.StepComplete` with `VariantR.Certified` on Poseidon2), with the written certificate's
columns `rCols`: for DR-008's sponge, a cap below `q`, a compiled step that the verifier's
circuit fits, equation systems with the dummy claim of `Z`'s, a certificate `C₀` of each kind
that the compiled verifier accepts on Poseidon2, rows and columns that fit with the block's, and
a lane layout that encodes the prover's assignment of every step. -/
theorem rstep_complete (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q) (H : AccFits Z η₀)
    (hS : ∀ kind, (dummyClaim (S kind) : Claim (Fq4 Q r) (ℓ₀ + ℓ₁) (4 + 4) ν) =
      dummyClaim Z.step.system)
    (C₀ : ∀ k, 𝐑.Cert k) (hC₀ : ∀ k, 𝐑.Verified (Duplex.poseidonZ Q) k (C₀ k))
    (kind : CircuitKind)
    (hR : 4 + 4 + (rRows (G kind) 𝐓 (𝐌 kind)).length + (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + rEnd (G kind) 𝐓 (𝐌 kind) + (kindBlock X kind).k ≤ 2 ^ ℓz)
    (hE : ∀ inp out, 𝐑.Binds kind inp out → inp.iteration + 1 < Q →
      (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) →
      (rStepIVC X h8 G 𝐓 𝐌 lays words).LaneEncodes kind
        ((rStepLayout X h8 G 𝐓 𝐌 lays words Z S hold (rCols G 𝐌 lays words Z S hold C₀)
          kind).write inp out)) :
    𝐑.StepComplete kind
      (rStepLayout X h8 G 𝐓 𝐌 lays words Z S hold (rCols G 𝐌 lays words Z S hold C₀) kind)
      (𝐑.Certified (Duplex.poseidonZ Q)) := by
  refine rstep_complete_of G 𝐌 lays words Z S hold hX hcap _ kind (fun inp out hb hchk => ?_)
    hR hC hE
  cases kind with
  | light => exact ⟨_, lightSide_fills _ _ _ _ _ _, fun _ => rfl⟩
  | refresh =>
    obtain ⟨hver, hst⟩ := rCert_spec G 𝐌 lays words Z S hold C₀ hC₀ inp
    have hacc := (acceptsOn_offSystem (Z := Z.withTag (kindTag Z.tag
      (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous))) (hS _) (Duplex.poseidonZ Q)
      _ _ _).mpr hver
    have hSt : 0 < inp.iteration →
        certStmt 𝐓 hold (rCert G 𝐌 lays words Z S hold C₀ inp).1.offSystem
          (rCert G 𝐌 lays words Z S hold C₀ inp).2.1 = inp.proof.2 := fun hp =>
      (r_stmt G 𝐌 lays words Z S hold hX _ _).symm.trans (hst hp (hchk rfl hp))
    have hchecks : 0 < inp.iteration → 𝐑.RefreshChecks inp.running inp.fresh inp.proof.2 :=
      fun hp => (hb.2.2 hp).1
    refine ⟨refreshMv 𝐓 (LaneTwoSlotIVC.kindElem inp.running.1.schedule.previous)
      (sideVals inp.running.2 inp.running.1.schedule.previous)
      (certStmt 𝐓 hold (rCert G 𝐌 lays words Z S hold C₀ inp).1.offSystem
        (rCert G 𝐌 lays words Z S hold C₀ inp).2.1),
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

end Final

end ProtogaLattice.Exec.Circuit.TwoSlotStep
