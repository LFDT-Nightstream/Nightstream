import ProtogaLattice.Implementation.FPrime.TwoSlot.RLayout
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepGadgets
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.OnSystem
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRBridge

/-!
# Soundness of the step circuits of variant R for their layouts

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). Each
kind's step circuit of variant R (`Implementation.FPrime.TwoSlot.RLayout`) is sound for its
layout in the sense of `VariantR.StepSound`, and its layout reads both depths below `q`.

* `haccElems_haccVal`, `sideElems_eq`, `side_pick`, `side_out`, `sideState_replace`: a side
  state on 13 places a kind and the side state it reads as.
* `r_pendHash`, `r_accHash`, `r_expHash`, `r_stateHash`, `r_pnone`, `r_enone`, `r_init`,
  `r_chain`: the hashes of variant R over the circuits' IVC are DR-008's sponge at the circuits'
  constants.
* `MidFacts`, `SideGadget.Gives`, `midFacts_next`, `midFacts_checks`: what a kind's update of
  the selected side state gives on values, and that it is `VariantR.next` with
  `VariantR.RefreshChecks`.
* `lightSide_gives`, `refreshSide_gives`: the light and the refresh update give it, the refresh
  one with `VariantR.Certified` on Poseidon2.
* `rstep_sound_of`, `rstep_ranged_of`: a kind's circuit over any such update is sound for its
  layout, and its layout is ranged.
* `rSides`, `rstep_sound`, `rstep_ranged`: **both kinds' deployed circuits are sound for their
  layouts, and their layouts are ranged.** The ideal circuits, which run no compiled verifier,
  are in `Proofs.FPrime.TwoSlot.RStepIdealSound`.

The refresh circuit runs the compiled verifier of one step `Z` for both kinds of certificate,
and the variant's step of a kind is `Z` on that kind's equation system. The verifier reads the
system only through its dummy claim, so `rstep_sound` asks that each kind's system has the dummy
claim of `Z`'s.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
open Poseidon2 (zAt)

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

/-! ## A side state's values -/

theorem flagElem_true : Duplex.flagElem (q := Q) true = 1 :=
  Fin.ext (by rw [Duplex.flagElem, Fin.val_ofNat, val_one_Q]; rfl)

theorem flagElem_false : Duplex.flagElem (q := Q) false = 0 :=
  rfl

/-- The side state's 26 elements in the state hash's order. -/
def rElems (e : RState Q) : List (Fin Q) :=
  List.ofFn e.pend.light ++ List.ofFn e.pend.refresh ++ VariantR.haccElems e.hacc.light ++
    VariantR.haccElems e.hacc.refresh ++ List.ofFn e.exp.light ++ List.ofFn e.exp.refresh

theorem haccElems_haccVal {v : Fin 13 → Fin Q} (h : SideWf v) :
    VariantR.haccElems (haccVal v) = sideFlag v :: List.ofFn (sideHacc v) := by
  unfold haccVal
  by_cases h0 : sideFlag v = 0
  · have hz : sideHacc v = fun _ => 0 := funext fun j =>
      (h.2 j).resolve_left fun h1 => one_ne_zero_Q (h1.symm.trans h0)
    rw [ite_eq_left h0, hz, h0]
    rfl
  · rw [ite_eq_right h0, h.1.resolve_left h0]
    show Duplex.flagElem true :: _ = _
    rw [flagElem_true]

theorem sideElems_eq {L R : Fin 13 → Fin Q} (hL : SideWf L) (hR : SideWf R) :
    sideElems L R = rElems (sideState L R) := by
  unfold sideElems rElems sideState
  rw [haccElems_haccVal hL, haccElems_haccVal hR]

theorem side_pick {p : Fin Q} (hp : p = 0 ∨ p = 1) {L R sel : Fin 13 → Fin Q}
    (hsel : ∀ j, sel j = L j + p * (R j - L j)) : sel = (⟨L, R⟩ : Slots _).get (kindOf p) := by
  funext j
  rcases hp with rfl | rfl
  · rw [hsel, kindOf_zero, zero_mul, add_zero]
    rfl
  · rw [hsel, kindOf_one, one_mul, add_sub_cancel]
    rfl

theorem side_out {p : Fin Q} (hp : p = 0 ∨ p = 1) {L R mv oL oR : Fin 13 → Fin Q}
    (hoL : ∀ j, oL j = mv j + p * (L j - mv j)) (hoR : ∀ j, oR j = R j + p * (mv j - R j)) :
    (⟨oL, oR⟩ : Slots _) = (⟨L, R⟩ : Slots _).replace (kindOf p) mv := by
  rcases hp with rfl | rfl
  · rw [kindOf_zero, show oL = mv from funext fun j => by rw [hoL, zero_mul, add_zero],
      show oR = R from funext fun j => by rw [hoR, zero_mul, add_zero]]
    rfl
  · rw [kindOf_one, show oL = L from funext fun j => by rw [hoL, one_mul, add_sub_cancel],
      show oR = mv from funext fun j => by rw [hoR, one_mul, add_sub_cancel]]
    rfl

theorem sideState_replace (L R mv : Fin 13 → Fin Q) (k : CircuitKind) :
    sideState ((⟨L, R⟩ : Slots _).replace k mv).light ((⟨L, R⟩ : Slots _).replace k mv).refresh =
      ⟨(sideState L R).pend.replace k (sidePend mv), (sideState L R).hacc.replace k (haccVal mv),
        (sideState L R).exp.replace k (sideExp mv)⟩ := by
  cases k <;> rfl

theorem sideState_get (L R : Fin 13 → Fin Q) (k : CircuitKind) :
    (sideState L R).pend.get k = sidePend ((⟨L, R⟩ : Slots _).get k) ∧
      (sideState L R).hacc.get k = haccVal ((⟨L, R⟩ : Slots _).get k) ∧
      (sideState L R).exp.get k = sideExp ((⟨L, R⟩ : Slots _).get k) := by
  cases k <;> exact ⟨rfl, rfl, rfl⟩

theorem sideWf_get {L R : Fin 13 → Fin Q} (hL : SideWf L) (hR : SideWf R) (k : CircuitKind) :
    SideWf ((⟨L, R⟩ : Slots _).get k) := by
  cases k <;> assumption

theorem sideWf_replace {L R mv : Fin 13 → Fin Q} (hL : SideWf L) (hR : SideWf R)
    (hm : SideWf mv) (k : CircuitKind) :
    SideWf ((⟨L, R⟩ : Slots _).replace k mv).light ∧
      SideWf ((⟨L, R⟩ : Slots _).replace k mv).refresh := by
  cases k <;> [exact ⟨hm, hR⟩; exact ⟨hL, hm⟩]

theorem replace_get_self {α : Type} (s : Slots α) (k : CircuitKind) : s.replace k (s.get k) = s := by
  cases k <;> rfl

theorem sideWf_init (T : RConsts) (k : CircuitKind) : SideWf (sideInit T k) :=
  ⟨Or.inl (sideFlag_sideOf _ _ _ _), fun j =>
    Or.inr (congrFun (sideHacc_sideOf T.pnone 0 (fun _ => 0) (T.enone.get k)) j)⟩

theorem sideState_init (T : RConsts) :
    sideState (sideInit T .light) (sideInit T .refresh) =
      ⟨⟨T.pnone, T.pnone⟩, ⟨none, none⟩, ⟨T.enone.light, T.enone.refresh⟩⟩ := by
  unfold sideState sideInit haccVal
  rw [sidePend_sideOf, sidePend_sideOf, sideExp_sideOf, sideExp_sideOf, sideFlag_sideOf,
    sideFlag_sideOf, ite_eq_left rfl]
  rfl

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

theorem r_pendHash (hX : X.sponge = Duplex.v1) (o : Option ((Fin 4 → Fin Q) × Pub _)) :
    𝐑.pendHash o = Duplex.digestOf (Duplex.hash Duplex.v1 𝐓.pend (𝐑.pendInput o) 4) := by
  unfold VariantR.pendHash
  rw [show (rStepIVC X h8 G 𝐓 Ms lays words).sponge = Duplex.v1 from hX]
  rfl

theorem r_accHash (hX : X.sponge = Duplex.v1) (kind : CircuitKind) (a : 𝐑.Acc kind) :
    𝐑.accHash kind a =
      Duplex.digestOf (Duplex.hash Duplex.v1 𝐓.acc ((Z.encAcc a).map ofZ) 4) := by
  unfold VariantR.accHash
  rw [show (rStepIVC X h8 G 𝐓 Ms lays words).sponge = Duplex.v1 from hX]
  rfl

theorem r_expHash (hX : X.sponge = Duplex.v1) (kind : CircuitKind)
    (o : Option ((Fin 4 → Fin Q) × RStmt Q)) :
    𝐑.expHash kind o =
      Duplex.digestOf (Duplex.hash Duplex.v1 𝐓.exp (𝐑.expInput kind o) 4) := by
  unfold VariantR.expHash
  rw [show (rStepIVC X h8 G 𝐓 Ms lays words).sponge = Duplex.v1 from hX]
  rfl

theorem r_pnone (hX : X.sponge = Duplex.v1) : 𝐓.pnone = 𝐑.pendHash none := by
  rw [r_pendHash G Ms lays words Z S hold hX]
  unfold rConsts VariantR.pendInput
  dsimp only
  congr 3

theorem r_enone (hX : X.sponge = Duplex.v1) (k : CircuitKind) :
    𝐓.enone.get k = 𝐑.expHash k none := by
  rw [r_expHash G Ms lays words Z S hold hX]
  unfold rConsts VariantR.expInput
  cases k <;> dsimp only [Slots.get]

theorem r_stateHash (hX : X.sponge = Duplex.v1) (h : HashInput 𝐑.types) :
    𝐑.stateHash h = rHashVal 𝐁 𝐓.state h.base (rElems h.running.2) := by
  unfold VariantR.stateHash VariantR.stateElems rHashVal rElems
  rw [show (rStepIVC X h8 G 𝐓 Ms lays words).sponge = Duplex.v1 from hX]
  simp only [List.append_assoc]
  rfl

theorem r_init (hX : X.sponge = Duplex.v1) :
    sideState (sideInit 𝐓 .light) (sideInit 𝐓 .refresh) = 𝐑.init := by
  rw [sideState_init, r_pnone G Ms lays words Z S hold hX]
  show _ = (⟨⟨_, _⟩, ⟨none, none⟩, ⟨_, _⟩⟩ : RState Q)
  rw [← r_enone G Ms lays words Z S hold hX .light, ← r_enone G Ms lays words Z S hold hX .refresh]
  rfl


/-! ## What a kind's update gives -/

/-- **What a kind's update of the selected side state gives** on values: with `pv` the bit of the
kind of the fresh instance, `ev` the enabling, `selv` the selected side state, `pav` the pending
digest with the fresh instance's public input appended, `mv` the selected side state after the
fold and `St` the exported statement. The light update moves the pending digest to `pav`. The
refresh update leaves the empty pending digest, the accumulator digest `St.new` and the export
digest with `St` appended; when enabled, `St.pend` is `pav` and `St.old` is the accumulator digest
if there is one; and `St` is checked for the kind of the fresh instance. -/
def MidFacts (T : RConsts) (kind : CircuitKind) (Checked : CircuitKind → RStmt Q → Prop)
    (pv ev : Fin Q) (selv : Fin 13 → Fin Q) (pav : Fin 4 → Fin Q) (mv : Fin 13 → Fin Q)
    (St : RStmt Q) : Prop :=
  match kind with
  | .light => mv = sideOf pav (sideFlag selv) (sideHacc selv) (sideExp selv)
  | .refresh =>
    mv = sideOf T.pnone 1 St.new (Duplex.digestOf (Duplex.hash Duplex.v1 T.exp
        (1 :: pv :: (List.ofFn (sideExp selv) ++
          (List.ofFn St.pend ++ (List.ofFn St.old ++ List.ofFn St.new)))) 4)) ∧
      (ev = 1 → St.pend = pav) ∧ (ev = 1 → sideFlag selv = 1 → St.old = sideHacc selv) ∧
      Checked (kindOf pv) St

/-- The rows of a kind's update give `MidFacts` at every assignment where `p` is a bit. -/
def SideGadget.Gives (M : SideGadget) (T : RConsts) (kind : CircuitKind)
    (Checked : CircuitKind → RStmt Q → Prop) : Prop :=
  ∀ (F : M.Form) (p e : Lin Q) (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) (m : ℕ) (env : Env Q),
    (p.eval env = 0 ∨ p.eval env = 1) → (M.fc F p e sel pa).Spec m env →
      MidFacts T kind Checked (p.eval env) (e.eval env) (fun j => (sel j).eval env)
        (fun j => (pa j).eval env) (fun j => (((M.fc F p e sel pa).main.output m).1 j).eval env)
        (((M.fc F p e sel pa).main.output m).2.eval env)

theorem lightSide_gives (T : RConsts) (Checked : CircuitKind → RStmt Q → Prop) :
    lightSide.Gives T .light Checked := by
  intro F p e sel pa m env _ _
  show (fun j => ((sideOf pa (sideFlag sel) (sideHacc sel) (sideExp sel)) j).eval env) =
    sideOf _ _ _ _
  funext j
  unfold sideOf
  split_ifs <;> rfl

theorem haccVal_sideOf_one (pend n exp : Fin 4 → Fin Q) :
    haccVal (sideOf pend 1 n exp) = some n := by
  unfold haccVal
  rw [sideFlag_sideOf, sideHacc_sideOf, ite_eq_right one_ne_zero_Q]

/-- **A kind's update is the fold verifier's.** With well-formed side states, the pending digest
`pav` of the selected kind with the fresh instance's public input appended, and a schedule that
selects `kind`, `MidFacts` gives a well-formed side state whose replacement in the selected kind
is `VariantR.next`. -/
theorem midFacts_next (hX : X.sponge = Duplex.v1) {kind : CircuitKind}
    {Checked : CircuitKind → RStmt Q → Prop} {pv ev : Fin Q} {Lv Rr : Fin 13 → Fin Q}
    {pav : Fin 4 → Fin Q} {mv : Fin 13 → Fin Q} {St : RStmt Q}
    (U : Running 𝐁.shape.Acc) (u : Fresh 𝐁.shape.Inst) (hbit : pv = 0 ∨ pv = 1)
    (wL : SideWf Lv) (wR : SideWf Rr)
    (mf : MidFacts 𝐓 kind Checked pv ev ((⟨Lv, Rr⟩ : Slots _).get (kindOf pv)) pav mv St)
    (hprev : U.schedule.previous = kindOf pv) (hkind : U.schedule.kind X.cap = kind)
    (hpa : pav = 𝐑.pendHash (some ((sideState Lv Rr).pend.get (kindOf pv), VariantR.pub u))) :
    SideWf mv ∧
      (⟨(sideState Lv Rr).pend.replace (kindOf pv) (sidePend mv),
        (sideState Lv Rr).hacc.replace (kindOf pv) (haccVal mv),
        (sideState Lv Rr).exp.replace (kindOf pv) (sideExp mv)⟩ : RState Q) =
        𝐑.next U (sideState Lv Rr) u St := by
  obtain ⟨-, gh, ge⟩ := sideState_get Lv Rr (kindOf pv)
  have wsel := sideWf_get wL wR (kindOf pv)
  cases kind with
  | light =>
    have hm : mv = sideOf pav _ _ _ := mf
    subst hm
    have hh : haccVal (sideOf pav (sideFlag ((⟨Lv, Rr⟩ : Slots _).get (kindOf pv)))
        (sideHacc ((⟨Lv, Rr⟩ : Slots _).get (kindOf pv)))
        (sideExp ((⟨Lv, Rr⟩ : Slots _).get (kindOf pv)))) =
        haccVal ((⟨Lv, Rr⟩ : Slots _).get (kindOf pv)) := by
      unfold haccVal
      rw [sideFlag_sideOf, sideHacc_sideOf]
    refine ⟨⟨by rw [sideFlag_sideOf]; exact wsel.1,
      fun j => by rw [sideFlag_sideOf, sideHacc_sideOf]; exact wsel.2 j⟩,
      Eq.trans ?_ (VariantR.next_light 𝐑 hkind (sideState Lv Rr) u St).symm⟩
    rw [hprev, sidePend_sideOf, hh, sideExp_sideOf, ← ge, replace_get_self, ← hpa, ← gh,
      replace_get_self]
  | refresh =>
    obtain ⟨hm, -, -, -⟩ := mf
    subst hm
    have hexp : Duplex.digestOf (Duplex.hash Duplex.v1 𝐓.exp
        (1 :: pv :: (List.ofFn (sideExp ((⟨Lv, Rr⟩ : Slots _).get (kindOf pv))) ++
          (List.ofFn St.pend ++ (List.ofFn St.old ++ List.ofFn St.new)))) 4) =
        𝐑.expHash (kindOf pv) (some ((sideState Lv Rr).exp.get (kindOf pv), St)) := by
      rw [r_expHash G Ms lays words Z S hold hX, ge]
      unfold VariantR.expInput
      dsimp only
      rw [flagElem_true, kindElem_kindOf hbit]
    refine ⟨⟨Or.inr (sideFlag_sideOf _ _ _ _), fun _ => Or.inl (sideFlag_sideOf _ _ _ _)⟩,
      Eq.trans ?_ (VariantR.next_refresh 𝐑 hkind (sideState Lv Rr) u St).symm⟩
    rw [hprev, sidePend_sideOf, sideExp_sideOf, haccVal_sideOf_one, hexp,
      ← r_pnone G Ms lays words Z S hold hX]

/-- What a refresh circuit checks of its statement, from `MidFacts` when the update is
enabled. -/
theorem midFacts_checks {Checked : CircuitKind → RStmt Q → Prop}
    {pv ev : Fin Q} {Lv Rr : Fin 13 → Fin Q} {pav : Fin 4 → Fin Q} {mv : Fin 13 → Fin Q}
    {St : RStmt Q} (U : Running 𝐁.shape.Acc) (u : Fresh 𝐁.shape.Inst)
    (wL : SideWf Lv) (wR : SideWf Rr)
    (mf : MidFacts 𝐓 .refresh Checked pv ev ((⟨Lv, Rr⟩ : Slots _).get (kindOf pv)) pav mv St)
    (he : ev = 1) (hprev : U.schedule.previous = kindOf pv)
    (hpa : pav = 𝐑.pendHash (some ((sideState Lv Rr).pend.get (kindOf pv), VariantR.pub u))) :
    𝐑.RefreshChecks (U, sideState Lv Rr) u St ∧ Checked (kindOf pv) St := by
  obtain ⟨-, hp, ho, hc⟩ := mf
  obtain ⟨-, gh, -⟩ := sideState_get Lv Rr (kindOf pv)
  have wsel := sideWf_get wL wR (kindOf pv)
  refine ⟨⟨?_, fun d hd => ?_⟩, hc⟩
  · show St.pend = 𝐑.pendHash (some ((sideState Lv Rr).pend.get U.schedule.previous, _))
    rw [hprev, ← hpa]
    exact hp he
  · have hd' : (sideState Lv Rr).hacc.get (kindOf pv) = some d := by
      rw [← hprev]
      exact hd
    rw [gh] at hd'
    unfold haccVal at hd'
    by_cases h0 : sideFlag ((⟨Lv, Rr⟩ : Slots _).get (kindOf pv)) = 0
    · rw [ite_eq_left h0] at hd'
      exact absurd hd' (by simp)
    · rw [ite_eq_right h0] at hd'
      rw [ho he (wsel.1.resolve_left h0)]
      exact Option.some.inj hd'

/-! ## The step circuits are sound -/

omit [Fact (TowerNonSquare Q r)] in
/-- The circuits' own rows, their layouts and the seed change nothing of the augmented
transition of a scheme with a side state. -/
theorem extend_transition_withRows {E Qt : Type} (Y : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t)
    (s₁ s₀ : List UInt8) (rows : Slots (List (Row Q)))
    (lays lays' : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words words' : Slots (List ℕ))
    (x : Scheme.Extension (Y.withRows s₁ rows lays words).types E Qt)
    (inp : Input ((Y.withRows s₁ rows lays words).types.extend E Qt))
    (out : Output ((Y.withRows s₁ rows lays words).types.extend E Qt)) :
    ((Y.withRows s₁ rows lays words).schemeWithRest.extend x).Transition inp out ↔
      ((Y.withRows s₀ ⟨[], []⟩ lays' words').schemeWithRest.extend x).Transition inp out := by
  unfold Protocols.IVC.Scheme.Transition
  dsimp only [Scheme.extend, LaneTwoSlotIVC.schemeWithRest, LaneTwoSlotIVC.configWithRest,
    Config.scheme, Config.default]
  rw [folds_withRows Y s₁ s₀ rows lays lays' words words']
  dsimp only [LaneTwoSlotIVC.stepOrRest, LaneTwoSlotIVC.F, LaneTwoSlotIVC.withRows,
    LaneTwoSlotIVC.linkedCircuit, linkedCCS, compile]
  exact Iff.rfl

variable {kind : CircuitKind}

omit [Fact (TowerNonSquare Q r)] in
/-- On the block's local columns `1, …, zw`, the assembly reads the input `z_i`. -/
theorem r_block_zi (G : FoldGadget 𝐁 kind) (T : RConsts) (M : SideGadget) (E : Env Q) :
    (fun j : Fin X.zw => E (blockColumn X.zw (stepZiColumn X) (rEnd G T M) (1 + j.val))) =
      fun j => ((inputForms G).zi j).eval E := by
  funext j
  rw [zi_eval, blockColumn_state (by omega)]
  congr 1
  omega

omit [Fact (TowerNonSquare Q r)] in
/-- The witness's step is the input `z_{i+1}`. -/
theorem rWitnessOf_step (G : FoldGadget 𝐁 kind) (T : RConsts) (M : SideGadget)
    (z : Fin X.zw → Fin Q) (E : Env Q) :
    X.F z (rWitnessOf G T M E) = fun j => ((inputForms G).zNext j).eval E := by
  funext j
  show (if j.val < X.zw + (kindBlock X kind).k then
    E (blockColumn X.zw (stepZiColumn X) (rEnd G T M) (1 + X.zw + j.val)) else 0) = _
  rw [ite_eq_left (by have := j.isLt; omega), zNext_eval, blockColumn_state (by omega)]
  congr 1
  omega

omit [Fact (TowerNonSquare Q r)] in
/-- **A kind's block holds on the assembly's columns exactly when the witness off those columns
is valid for the kind**: the application's rows hold for the light kind, and for the refresh
kind the witness is the rest's. -/
theorem kindBlock_valid_iff (G : FoldGadget 𝐁 kind) (T : RConsts) (M : SideGadget)
    (z : Fin X.zw → Fin Q) (E : Env Q) :
    (kindBlock X kind).valid z (fun j =>
        E (blockColumn X.zw (stepZiColumn X) (rEnd G T M) (1 + X.zw + j.val))) ↔
      X.kindValid kind z (rWitnessOf G T M E) := by
  cases kind with
  | light =>
    have h : rWitnessOf (X := X) (h8 := h8) G T M E = fun j : Fin (X.zw + X.app.k) =>
        E (blockColumn X.zw (stepZiColumn X) (rEnd G T M) (1 + X.zw + j.val)) :=
      funext fun j => ite_eq_left j.isLt
    rw [h]
    exact Iff.rfl
  | refresh =>
    refine (Block.rest_valid_iff z _).trans ⟨fun h => funext fun j => ?_, fun h j => ?_⟩
    · show (if j.val < X.zw + 0 then _ else 0) = if hj : j.val < X.zw then z ⟨j.val, hj⟩ else 0
      by_cases hj : j.val < X.zw
      · rw [ite_eq_left (by omega), dite_eq_left hj]
        exact h ⟨j.val, hj⟩
      · rw [ite_eq_right (by omega), dite_eq_right hj]
    · have hj := congrFun h (Fin.castAdd X.app.k j)
      have hlt : (Fin.castAdd X.app.k j).val < X.zw := j.isLt
      change (if (Fin.castAdd X.app.k j).val < X.zw + 0 then _ else 0) =
        if hj : (Fin.castAdd X.app.k j).val < X.zw then z ⟨_, hj⟩ else 0 at hj
      rw [ite_eq_left (by omega), dite_eq_left hlt] at hj
      exact hj

omit [Fact (TowerNonSquare Q r)] in
/-- **The witness off a kind's columns is a valid witness it agrees with on the kind's block.**
Past the block's own columns the reading is `0`, as the rest's witness is. -/
theorem rWitnessOf_eq (G : FoldGadget 𝐁 kind) (T : RConsts) (M : SideGadget)
    {z : Fin X.zw → Fin Q} {ω : Fin X.ww → Fin Q} {E : Env Q} (hvalid : X.kindValid kind z ω)
    (hwit : ∀ j : Fin X.ww, j.val < X.zw + (kindBlock X kind).k → rWitnessOf G T M E j = ω j) :
    rWitnessOf G T M E = ω := by
  cases kind with
  | light => exact funext fun j => hwit j j.isLt
  | refresh =>
    have hω : ω = X.restWitness z := hvalid
    funext j
    by_cases hj : j.val < X.zw
    · exact hwit j (show j.val < X.zw + 0 by omega)
    · rw [hω]
      show (if j.val < X.zw + 0 then _ else 0) = if h : j.val < X.zw then z ⟨j.val, h⟩ else 0
      rw [ite_eq_right (by omega), dite_eq_right hj]

theorem sideAt_depends (c : ℕ) {m : ℕ} (h : c + 13 ≤ m) (j : Fin 13) :
    (sideAt c j).DependsBelow m :=
  Lin.dependsBelow_var (by have := j.isLt; omega)

omit [Fact (TowerNonSquare Q r)] in
/-- A kind's circuit on its columns: its assumptions hold, and its outputs depend only on its
columns. -/
theorem rStepOn_assume (G : FoldGadget 𝐁 kind) (T : RConsts) (M : SideGadget) :
    (rStepOn G T M).Assumptions (rStart G M) ∧
      ROutDepends 𝐁 ((rStepOn G T M).main.output (rStart G M)) (rEnd G T M) :=
  rStepFC_assume 𝐁 G ((inputForms_depends G).mono (by unfold rStart; omega))
    (sideAt_depends _ (by unfold rStart; omega)) (sideAt_depends _ (by unfold rStart; omega))
    (M.depends _)

/-- The fresh instance that a kind's columns hold. -/
def rFresh (G : FoldGadget 𝐁 kind) (E : Env Q) : Fresh 𝐁.shape.Inst :=
  ⟨kindOf ((inputForms G).prev.eval E),
    (fun i => ((inputForms G).cm i).eval E, fun j => ((inputForms G).xu j).eval E)⟩

/-- **A kind's step circuit of variant R is sound for its layout**, with `Checked` what the
kind's update shows of the statement it exports (`SideGadget.Gives`), when its rows and its
kind's block's fit in `2^{ℓ₀+ℓ₁}`. -/
theorem rstep_sound_of (hX : X.sponge = Duplex.v1)
    (cols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q) (kind : CircuitKind)
    {Checked : CircuitKind → RStmt Q → Prop} (hM : (Ms kind).Gives 𝐓 kind Checked)
    (hR : 4 + 4 + (rRows (G kind) 𝐓 (Ms kind)).length + (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
    𝐑.StepSound kind (rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind) Checked := by
  intro z hz1 hsat
  have hz : zAt z 0 = 1 := by
    have h0 : 0 < 2 ^ ℓz := by omega
    rw [zAt, dite_eq_left h0]
    exact hz1 _ rfl
  have hcs : (rStepIVC X h8 G 𝐓 Ms lays words).cs kind =
      linkedCCS (2 ^ (ℓ₀ + ℓ₁)) 4 (rBlock (G kind) 𝐓 (Ms kind)) (2 ^ ℓz) := by
    cases kind <;> rfl
  rw [hcs] at hsat
  obtain ⟨hlink, hrows⟩ := (satC_linkedCCS_iff z hz 4 _ (by
    simp only [rBlock, assemble, List.length_append, List.length_map]
    omega)).mp hsat
  rw [rBlock, assemble, rowsHold_append] at hrows
  have hspec := (rStepOn (G kind) 𝐓 (Ms kind)).sound _ (circuitEnv z)
    (rStepOn_assume (G kind) 𝐓 (Ms kind)).1 hrows.1
  have hval := (kindBlock_valid_iff (G kind) 𝐓 (Ms kind) _ (circuitEnv z)).mp
    (((kindBlock X kind).rowsHold_place_iff _ (circuitEnv z)).mp hrows.2)
  rw [r_block_zi (G kind)] at hval
  have fx := rStepFC_sound 𝐁 (G kind) hX 𝐓 (Ms kind) _ _ _ _ _ _ hspec
  dsimp only [rStepLayout]
  unfold rStepOn
  generalize (rStepFC 𝐁 (G kind) 𝐓 (Ms kind) (inputForms (G kind))
    (sideAt (stepInSlot (G kind)).width) (sideAt ((stepInSlot (G kind)).width + 13))
    ((Ms kind).forms ((stepInSlot (G kind)).width + 13 + 13))).main.output
      (rStart (G kind) (Ms kind)) = o at fx ⊢
  clear hspec hrows hsat
  generalize hE : circuitEnv z = E at *
  obtain ⟨hsucc, hbit, hdepth, hbase, hfold, wL, wR, -, hstart, hlinkx, hx, e, sel, pa, m', oL,
    oR, he, hsel, hpa, hmid, hS, hoL, hoR, hsIn, hsOut⟩ := fx
  have mf := hM _ _ _ _ _ _ _ hbit hmid
  have hselv := side_pick hbit hsel
  rw [hselv, ← show o.2.eval E = _ from congrArg (·.eval E) hS] at mf
  have hpa' : (fun j => (pa j).eval E) = 𝐑.pendHash (some
      ((sideState (fun j => (sideAt (stepInSlot (G kind)).width j).eval E)
        fun j => (sideAt ((stepInSlot (G kind)).width + 13) j).eval E).pend.get
          (kindOf ((inputForms (G kind)).prev.eval E)),
        VariantR.pub (rFresh (G kind) E))) := by
    rw [r_pendHash G Ms lays words Z S hold hX, hpa, (sideState_get _ _ _).1, ← hselv]
    unfold VariantR.pendInput
    dsimp only
    rw [flagElem_true]
    simp only [VariantR.pub, rFresh, ofZ_toZ]
    rfl
  have hprior : 𝐑.stateHash ⟨(inputForms (G kind)).keyVals E,
      ((inputForms (G kind)).iter.eval E).val, fun j => ((inputForms (G kind)).z0 j).eval E,
      fun j => ((inputForms (G kind)).zi j).eval E, ((inputForms (G kind)).running E,
        sideState (fun j => (sideAt (stepInSlot (G kind)).width j).eval E)
          fun j => (sideAt ((stepInSlot (G kind)).width + 13) j).eval E)⟩ =
      fun j => ((inputForms (G kind)).sIn j).eval E :=
    (r_stateHash G Ms lays words Z S hold hX _).trans
      ((congrArg (rHashVal 𝐁 𝐓.state ((inputForms (G kind)).prior E))
        (sideElems_eq wL wR).symm).trans hsIn.symm)
  have hkindE : (inputForms (G kind)).iter.eval E ≠ 0 →
      ((inputForms (G kind)).running E).schedule.kind X.cap = kind := fun hi0 => by
    have hd := ((G kind).depth_iff _).mp (hdepth hi0)
    unfold Schedule.kind
    rw [show ((inputForms (G kind)).running E).schedule.activeDepth =
      ((inputForms (G kind)).depth.eval E).val from arrange_get _ _ _]
    exact hd.2
  have hside : sideElems (fun j => (oL j).eval E) (fun j => (oR j).eval E) =
      rElems (if ((inputForms (G kind)).iter.eval E).val = 0 then 𝐑.init
        else 𝐑.next ((inputForms (G kind)).running E)
          (sideState (fun j => (sideAt (stepInSlot (G kind)).width j).eval E)
            fun j => (sideAt ((stepInSlot (G kind)).width + 13) j).eval E)
          (rFresh (G kind) E) (o.2.eval E)) := by
    by_cases hi0 : (inputForms (G kind)).iter.eval E = 0
    · rw [ite_eq_left hi0] at he
      rw [ite_eq_left (by rw [hi0]; rfl), ← r_init G Ms lays words Z S hold hX,
        ← sideElems_eq (sideWf_init _ _) (sideWf_init _ _)]
      exact congrArg₂ sideElems (funext fun j => by rw [hoL, he, zero_mul, add_zero])
        (funext fun j => by rw [hoR, he, zero_mul, add_zero])
    · rw [ite_eq_right hi0] at he
      obtain ⟨wm, hnext⟩ := midFacts_next G Ms lays words Z S hold hX
        ((inputForms (G kind)).running E) (rFresh (G kind) E) hbit wL wR
        mf rfl (hkindE hi0) hpa'
      have hso := side_out hbit (oL := fun j => (oL j).eval E)
        (oR := fun j => (oR j).eval E)
        (fun j => by rw [hoL, he, one_mul, add_sub_cancel])
        (fun j => by rw [hoR, he, one_mul, add_sub_cancel])
      obtain ⟨w₁, w₂⟩ := sideWf_replace wL wR wm
        (kindOf ((inputForms (G kind)).prev.eval E))
      have hv : ((inputForms (G kind)).iter.eval E).val ≠ 0 := fun h => hi0 (Fin.ext h)
      rw [ite_eq_right hv, ← hnext, ← sideState_replace, ← sideElems_eq w₁ w₂]
      exact congrArg₂ sideElems (congrArg Slots.light hso) (congrArg Slots.refresh hso)
  have hne : 0 < ((inputForms (G kind)).iter.eval E).val →
      (inputForms (G kind)).iter.eval E ≠ 0 := fun hpos h0 => by
    rw [h0] at hpos
    exact absurd hpos (Nat.lt_irrefl 0)
  have hchk : kind = .refresh → (inputForms (G kind)).iter.eval E ≠ 0 →
      𝐑.RefreshChecks ((inputForms (G kind)).running E,
          sideState (fun j => (sideAt (stepInSlot (G kind)).width j).eval E)
            fun j => (sideAt ((stepInSlot (G kind)).width + 13) j).eval E)
          (rFresh (G kind) E) (o.2.eval E) ∧
        Checked (kindOf ((inputForms (G kind)).prev.eval E)) (o.2.eval E) := by
    intro hk hi0
    subst hk
    rw [ite_eq_right hi0] at he
    exact midFacts_checks G Ms lays words Z S hold
      ((inputForms (G .refresh)).running E) (rFresh (G .refresh) E) wL wR mf he rfl hpa'
  refine ⟨VariantR.binds_of_transition 𝐑 ?_ hval (fun hpos => hkindE (hne hpos))
    (fun hk hpos => (hchk hk (hne hpos)).1), funext fun j => ?_, funext fun j => ?_, hsucc,
    fun hpos => ⟨hkindE (hne hpos), fun hk => (hchk hk (hne hpos)).2⟩⟩
  · refine (extend_transition_withRows { X with w := 4, two_w_lt := h8 } X.seed [] _ lays
      ⟨X.lay .light, X.lay .light⟩ words ⟨[], []⟩ 𝐑.extension _ _).mpr
      ((Scheme.extend_transition 𝐁.schemeWithRest 𝐑.extension _ _).mpr ?_)
    simp only [VariantR.extension]
    refine ⟨LaneTwoSlotIVC.kindValid_stepOrRest _ hval, ?_, ?_, ?_⟩
    · exact (rWitnessOf_step (G kind) 𝐓 (Ms kind)
        (fun j => ((inputForms (G kind)).zi j).eval E) E).symm
    · refine hx.symm.trans (hsOut.trans ?_)
      show _ = 𝐑.stateHash ⟨(inputForms (G kind)).keyVals E,
        ((inputForms (G kind)).iter.eval E).val + 1, fun j => ((inputForms (G kind)).z0 j).eval E,
        fun j => ((inputForms (G kind)).zNext j).eval E,
        ((inputForms (G kind)).runningNext E (laneAccEval r o.1.U E),
          if ((inputForms (G kind)).iter.eval E).val = 0 then 𝐑.init
          else 𝐑.next ((inputForms (G kind)).running E)
            (sideState (fun j => (sideAt (stepInSlot (G kind)).width j).eval E)
              fun j => (sideAt ((stepInSlot (G kind)).width + 13) j).eval E)
            (rFresh (G kind) E) (o.2.eval E))⟩
      refine Eq.trans ?_ (r_stateHash G Ms lays words Z S hold hX _).symm
      exact congrArg (rHashVal 𝐁 𝐓.state
        (StepIn.next (inputForms (G kind)) E (laneAccEval r o.1.U E))) hside
    · by_cases hi0 : (inputForms (G kind)).iter.eval E = 0
      · have hv0 : ((inputForms (G kind)).iter.eval E).val = 0 := by
          rw [hi0]
          rfl
        refine Or.inl ⟨hv0, funext (hstart hi0), Prod.ext ?_ (ite_eq_left hv0)⟩
        show (inputForms (G kind)).runningNext E _ = _
        unfold StepIn.runningNext
        rw [ite_eq_left hi0]
        exact (scheme_default 𝐁).symm
      · refine Or.inr ⟨Nat.pos_of_ne_zero fun h => hi0 (Fin.ext h),
          (scheme_out 𝐁 _).trans ((funext (hlinkx hi0)).trans hprior.symm), ?_,
          ite_eq_right fun h => hi0 (Fin.ext h)⟩
        refine ((inputForms (G kind)).verify_eq E (hdepth hi0)).trans ?_
        rw [hfold hi0]
        show _ = some ((inputForms (G kind)).runningNext E _)
        unfold StepIn.runningNext
        rw [ite_eq_right hi0]
        rfl
  · subst hE
    have hj : j.val < 4 := j.isLt
    refine Eq.trans ?_ (congrFun hx j)
    refine Eq.trans ?_ (sOut_eval (G kind) (circuitEnv z) j).symm
    show zAt z (4 + j.val + 1) = zAt z (4 + j.val + (1 + 4 + 4))
    rw [show 4 + j.val + 1 = 1 + (4 + j.val) by omega, hlink _ (by omega),
      Nat.add_comm (4 + j.val)]
  · subst hE
    have hj : j.val < 4 := j.isLt
    refine Eq.trans ?_ (congrFun hprior j).symm
    refine Eq.trans ?_ (sIn_eval (G kind) (circuitEnv z) j).symm
    show zAt z (j.val + 1) = zAt z (j.val + (1 + 4 + 4))
    rw [show j.val + 1 = 1 + j.val by omega, hlink _ (by omega), Nat.add_comm j.val]

/-- A kind's layout over any update of the side state reads both depths below `q`. -/
theorem rstep_ranged_of (cols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q)
    (kind : CircuitKind) :
    𝐑.StepRanged kind (rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind) := by
  intro z slot
  show (arrange (kindOf _) (Fin.val _) (Fin.val _)).get slot < Q
  generalize kindOf _ = k
  cases k <;> cases slot <;> exact Fin.isLt _

/-! ## The two kinds' updates -/


theorem r_pendSome (hX : X.sponge = Duplex.v1) (d : Fin 4 → Fin Q)
    (x : Pub (rStepIVC X h8 G 𝐓 Ms lays words)) :
    𝐑.pendHash (some (d, x)) = Duplex.digestOf (Duplex.hash Duplex.v1 𝐓.pend
      (1 :: (List.ofFn d ++ List.ofFn fun c => ofZ (x c))) 4) := by
  rw [r_pendHash G Ms lays words Z S hold hX]
  unfold VariantR.pendInput
  dsimp only
  rw [flagElem_true]

theorem r_chain (hX : X.sponge = Duplex.v1) (l : List (Pub (rStepIVC X h8 G 𝐓 Ms lays words))) :
    chainDigest 𝐑.pendHash l =
      chainVal 𝐓.pend 𝐓.pnone (l.map fun x => List.ofFn fun c => ofZ (x c)) := by
  rw [chainVal, List.foldl_map, r_pnone G Ms lays words Z S hold hX]
  exact congrArg (fun f => l.foldl f (𝐑.pendHash none))
    (funext fun d => funext fun x => r_pendSome G Ms lays words Z S hold hX d x)

/-- **The refresh kind's update gives `MidFacts` with a certified statement**: the certificate
on the circuit's columns, read on each kind's equation system, has the exported statement, and
the compiled verifier of the kind that the circuit's bit names accepts it on Poseidon2. Both
kinds' systems have the dummy claim of `Z`'s. -/
theorem refreshSide_gives (hX : X.sponge = Duplex.v1) (A : AccArities Z) {η₀ : Fq4 Q r}
    (H : AccFits Z η₀)
    (hS : ∀ kind, (dummyClaim (S kind) : Claim (Fq4 Q r) (ℓ₀ + ℓ₁) (4 + 4) ν) =
      dummyClaim Z.step.system) :
    (refreshSide 𝐓 A η₀ hold H.bits).Gives 𝐓 .refresh (𝐑.Certified (Duplex.poseidonZ Q)) := by
  intro F p e sel pa m env hbit hspec
  obtain ⟨hpend, hold', hnew, ⟨ex, hout, hex⟩, hchk1, hchk2, hacc⟩ :=
    refreshMidFC_sound 𝐓 A H hold F p e sel pa hspec
  have hacc' := hacc (kindTag Z.tag (LaneTwoSlotIVC.kindElem (kindOf (p.eval env))))
    (by rw [kindElem_kindOf hbit])
  show MidFacts _ _ _ _ _ _ _
    (fun j => (((refreshMidFC 𝐓 A η₀ hold F p e sel pa).main.output m).1 j).eval env)
    (((refreshMidFC 𝐓 A η₀ hold F p e sel pa).main.output m).2.eval env)
  generalize (refreshMidFC 𝐓 A η₀ hold F p e sel pa).main.output m = out at *
  refine ⟨?_, fun he => funext (hchk1 he), fun he hf => funext (hchk2 he hf), ?_⟩
  · rw [hout]
    funext j
    unfold sideOf
    split_ifs
    · exact Lin.eval_ofConst _ _
    · exact Lin.eval_ofConst _ _
    · rfl
    · exact congrFun hex _
  · refine ⟨(((F.onTag (kindTag Z.tag (LaneTwoSlotIVC.kindElem
          (kindOf (p.eval env))))).statement env).onSystem (S (kindOf (p.eval env))),
        F.newInst env,
        ((F.onTag (kindTag Z.tag (LaneTwoSlotIVC.kindElem (kindOf (p.eval env))))).proof
          env).onSystem (S (kindOf (p.eval env)))), ?_,
      (acceptsOn_onSystem (Z := Z.withTag (kindTag Z.tag (LaneTwoSlotIVC.kindElem
        (kindOf (p.eval env))))) (S (kindOf (p.eval env))) (hS _) _ _ _ _).mpr hacc'⟩
    unfold VariantR.stmt VariantR.certInputs VariantR.certOld VariantR.certNew
    rw [r_chain G Ms lays words Z S hold hX, r_accHash G Ms lays words Z S hold hX,
      r_accHash G Ms lays words Z S hold hX, List.map_ofFn]
    show (⟨_, _, _⟩ : RStmt Q) = ⟨_, _, _⟩
    rw [hpend, hold', hnew]
    exact congrArg (fun l => (⟨chainVal 𝐓.pend 𝐓.pnone l, _, _⟩ : RStmt Q))
      (congrArg List.ofFn (funext fun j => congrArg List.ofFn (funext fun c => ofZ_toZ _)))

/-- Both kinds' updates of the side state: the light one, and the refresh one on a certificate
of `Z`. -/
def rSides (T : RConsts) (A : AccArities Z) (η₀ : Fq4 Q r) (hold : 0 < l₂) (hν : ν ≤ 64) :
    CircuitKind → SideGadget
  | .light => lightSide
  | .refresh => refreshSide T A η₀ hold hν

end R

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

/-- **Each kind's deployed step circuit of variant R is sound for its layout**
(`VariantR.StepSound` with `VariantR.Certified` on Poseidon2), for DR-008's sponge, a compiled
step that the verifier's circuit fits, equation systems with the dummy claim of `Z`'s, and rows
that fit with the block's in `2^{ℓ₀+ℓ₁}`. -/
theorem rstep_sound (hX : X.sponge = Duplex.v1) (H : AccFits Z η₀)
    (hS : ∀ kind, (dummyClaim (S kind) : Claim (Fq4 Q r) (ℓ₀ + ℓ₁) (4 + 4) ν) =
      dummyClaim Z.step.system)
    (cols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q) (kind : CircuitKind)
    (hR : 4 + 4 + (rRows (G kind) 𝐓 (𝐌 kind)).length + (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
    𝐑.StepSound kind (rStepLayout X h8 G 𝐓 𝐌 lays words Z S hold cols kind)
      (𝐑.Certified (Duplex.poseidonZ Q)) := by
  cases kind with
  | light =>
    exact rstep_sound_of G 𝐌 lays words Z S hold hX cols .light (lightSide_gives _ _) hR
  | refresh =>
    exact rstep_sound_of G 𝐌 lays words Z S hold hX cols .refresh
      (refreshSide_gives G 𝐌 lays words Z S hold hX A H hS) hR

/-- **Each kind's layout reads both depths below `q`.** -/
theorem rstep_ranged (cols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q)
    (kind : CircuitKind) :
    𝐑.StepRanged kind (rStepLayout X h8 G 𝐓 𝐌 lays words Z S hold cols kind) :=
  rstep_ranged_of G 𝐌 lays words Z S hold cols kind

end Final

end ProtogaLattice.Exec.Circuit.TwoSlotStep
