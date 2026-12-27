import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepIdealComplete

/-!
# A layout of variant R reads back what it writes

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". A kind's layout of variant R (`rStepLayout`) writes an input and output of
the augmented function as an assignment and reads an assignment as an input and output. At every
input and output that the circuit binds and serves, the reading of the written assignment has
the hash input after the step, the state, the running instance, the witness and the fresh
instance's public input of what was written, and a refresh circuit's exported statement when the
kind's update tells it (`SideGadget.Tells`). The proof's lattice part is read as the bytes of its
parse, which the fold verifier accepts with the same result.

* `SideGadget.Tells`: the rows of a kind's update give the statement it exports.
* `running_arrange`: a running instance from its selected and its other slot.
* `rstep_reads_of`: **a kind's layout reads back what it writes.**
* `idealRefreshSide_tells`: the ideal refresh update tells the statement of the opening on its
  columns.
* `idealStep_reads`: **both kinds' ideal layouts read back what they write**, when a refresh
  circuit's exported statement has an opening.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
open Poseidon2 (zAt)

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-- **A kind's update tells the statement `St`** from `env` below `m`: at every assignment that
agrees with `env` below `m`, the update's rows give `St` as the exported statement. -/
def SideGadget.Tells (M : SideGadget) (F : M.Form) (m : ℕ) (env : Env Q) (St : RStmt Q) : Prop :=
  ∀ (p e : Lin Q) (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) (m' : ℕ) (E : Env Q),
    (∀ i < m, E i = env i) → (M.fc F p e sel pa).Spec m' E →
      ((M.fc F p e sel pa).main.output m').2.eval E = St

/-- A running instance is its schedule's `previous` with the selected and the other slot's
depth and accumulator. -/
theorem running_arrange {Acc : Type} (U : Running Acc) :
    (⟨⟨U.schedule.previous, arrange U.schedule.previous
        (U.schedule.depths.get U.schedule.previous)
        (U.schedule.depths.get (otherKind U.schedule.previous))⟩,
      arrange U.schedule.previous (U.slots.get U.schedule.previous)
        (U.slots.get (otherKind U.schedule.previous))⟩ : Running Acc) = U := by
  rw [arrange_slots, arrange_slots]

section R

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

set_option maxHeartbeats 1600000 in
/-- **A kind's layout of variant R reads back what it writes.** At an input and output that the
circuit binds and serves, with both depths below `q`, an update that fills its columns
(`SideGadget.Fills`) and whose rows give `MidFacts`, and rows and columns that fit with the
block's: the reading of the written assignment has the written hash input after the step, state
`z_i`, running instance with its side state, witness and public input of the fresh instance;
and past the base step a refresh circuit's reading exports the written statement, when the
update tells it (`SideGadget.Tells`). -/
theorem rstep_reads_of (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q)
    (cols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q) (kind : CircuitKind)
    {Checked Given : CircuitKind → RStmt Q → Prop} (hM : (Ms kind).Gives 𝐓 kind Given)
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
    (inp : Input 𝐑.types) (out : Output 𝐑.types) (hb : 𝐑.Binds kind inp out)
    (hsucc : inp.iteration + 1 < Q)
    (hkind : inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind)
    (hchk : kind = .refresh → 0 < inp.iteration →
      Checked inp.running.1.schedule.previous inp.proof.2)
    (hdep : ∀ slot, inp.running.1.schedule.depths.get slot < Q)
    (hTell : kind = .refresh → 0 < inp.iteration →
      (Ms kind).Tells ((Ms kind).forms ((stepInSlot (G kind)).width + 13 + 13))
        (rStart (G kind) (Ms kind)) (rWriteEnv G Ms lays words Z S hold cols kind inp out)
        inp.proof.2) :
    ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read
        ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).write inp out)).1.next
        ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read
          ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).write inp out)).2 =
        inp.next out ∧
      ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read
        ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).write inp out)).1.zi = inp.zi ∧
      ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read
        ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).write inp out)).1.running =
        inp.running ∧
      ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read
        ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).write inp out)).1.witness =
        inp.witness ∧
      VariantR.pub (X := rStepIVC X h8 G 𝐓 Ms lays words)
        ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read
          ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).write inp out)).1.fresh =
        VariantR.pub (X := rStepIVC X h8 G 𝐓 Ms lays words) inp.fresh ∧
      (kind = .refresh → 0 < inp.iteration →
        ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read
          ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).write inp out)).1.proof.2 =
          inp.proof.2) := by
  have hpre := rstep_pre_of G Ms lays words Z S hold hX hcap cols kind hFill inp out hb hsucc
    hkind hchk
  obtain ⟨-, hzN, -, hcase⟩ := (Scheme.extend_transition 𝐁.schemeWithRest 𝐑.extension _ _).mp
    ((extend_transition_withRows { X with w := 4, two_w_lt := h8 } X.seed [] _ lays
      ⟨X.lay .light, X.lay .light⟩ words ⟨[], []⟩ 𝐑.extension _ _).mp hb.1)
  simp only [VariantR.extension] at hcase
  unfold rWriteEnv at hpre
  obtain ⟨h1, hsat, -, -⟩ := rFill_sat (G kind) 𝐓 (Ms kind) (𝐑.stateHash inp.prior)
    (⟨inp.key, inp.iteration, inp.z0, inp.zi, inp.running.1, inp.fresh, inp.witness,
      inp.proof.1⟩ : Input 𝐁.types) (⟨out.zNext, out.runningNext.1, out.x⟩ : Output 𝐁.types)
    inp.running.2 (cols kind inp out) hpre hb.2.1 hzN hR hC
  have hcs : (rStepIVC X h8 G 𝐓 Ms lays words).cs kind =
      linkedCCS (2 ^ (ℓ₀ + ℓ₁)) 4 (rBlock (G kind) 𝐓 (Ms kind)) (2 ^ ℓz) := by
    cases kind <;> rfl
  have hsound := rstep_sound_of G Ms lays words Z S hold hX cols kind hM hR
    ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).write inp out) h1
    (by rw [hcs]; exact hsat)
  have hA := (rStepOn_assume (G kind) 𝐓 (Ms kind)).1
  obtain ⟨hag, -⟩ := (rStepOn (G kind) 𝐓 (Ms kind)).complete _ _ hA hpre
  have hle : rStart (G kind) (Ms kind) ≤ rEnd (G kind) 𝐓 (Ms kind) :=
    (rStepOn (G kind) 𝐓 (Ms kind)).le_next _
  have hws : (stepInSlot (G kind)).width + 13 + 13 ≤ rStart (G kind) (Ms kind) := by
    unfold rStart
    omega
  have hz0 := zAt_ccsOf_zero h8 (rFill (G kind) 𝐓 (Ms kind)
    ((stepInSlot (G kind)).coord (rInputVals (G kind) (𝐑.stateHash inp.prior)
      (⟨inp.key, inp.iteration, inp.z0, inp.zi, inp.running.1, inp.fresh, inp.witness,
        inp.proof.1⟩ : Input 𝐁.types)
      (⟨out.zNext, out.runningNext.1, out.x⟩ : Output 𝐁.types)))
    inp.running.2 (cols kind inp out) inp.witness)
  obtain ⟨-, hrows⟩ := (satC_linkedCCS_iff _ hz0 4 _ (by
    simp only [rBlock, assemble, List.length_append, List.length_map]
    omega)).mp hsat
  rw [rBlock, assemble, rowsHold_append] at hrows
  have hspec := (rStepOn (G kind) 𝐓 (Ms kind)).sound _ _ hA hrows.1
  have fx := rStepFC_sound 𝐁 (G kind) hX 𝐓 (Ms kind) _ _ _ _ _ _ hspec
  obtain ⟨en, sel, pa, m', oL, oR, -, -, -, hmid, hS, -⟩ := fx.side
  clear hspec hrows hsat fx
  generalize hzw : (rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).write inp out = z
    at *
  have hmidz : ((Ms kind).fc ((Ms kind).forms ((stepInSlot (G kind)).width + 13 + 13))
      (inputForms (G kind)).prev en sel pa).Spec m' (circuitEnv z) := by
    rw [← hzw]
    exact hmid
  have hcirc : ∀ c < rEnd (G kind) 𝐓 (Ms kind) + (kindBlock X kind).k, circuitEnv z c =
      rFill (G kind) 𝐓 (Ms kind)
        ((stepInSlot (G kind)).coord (rInputVals (G kind) (𝐑.stateHash inp.prior)
          (⟨inp.key, inp.iteration, inp.z0, inp.zi, inp.running.1, inp.fresh, inp.witness,
            inp.proof.1⟩ : Input 𝐁.types)
          (⟨out.zNext, out.runningNext.1, out.x⟩ : Output 𝐁.types)))
        inp.running.2 (cols kind inp out) inp.witness c := fun c hc => by
    rw [← hzw]
    exact zAt_ccsOf_shift _ (by omega)
  have hEnv : ∀ c < rStart (G kind) (Ms kind), circuitEnv z c =
      rInputEnv (G kind) ((stepInSlot (G kind)).coord (rInputVals (G kind)
        (𝐑.stateHash inp.prior)
        (⟨inp.key, inp.iteration, inp.z0, inp.zi, inp.running.1, inp.fresh, inp.witness,
          inp.proof.1⟩ : Input 𝐁.types)
        (⟨out.zNext, out.runningNext.1, out.x⟩ : Output 𝐁.types))) inp.running.2
        (cols kind inp out) c := fun c hc =>
    (hcirc c (by omega)).trans ((ite_eq_left (lt_of_lt_of_le hc hle)).trans (hag c (Or.inl hc)))
  obtain ⟨hkey, hiter, hz0e, hzi, hzNe, hprev, hdepth, hidle, hacc, hrest, hcm, hxu, hπ, -, -⟩ :=
    rInputForms_eval (G kind) (𝐑.stateHash inp.prior)
      (⟨inp.key, inp.iteration, inp.z0, inp.zi, inp.running.1, inp.fresh, inp.witness,
        inp.proof.1⟩ : Input 𝐁.types) (⟨out.zNext, out.runningNext.1, out.x⟩ : Output 𝐁.types)
      (circuitEnv z) fun j hj => (hEnv j (by omega)).trans (rInputEnv_base _ _ _ _ hj)
  dsimp only at hkey hiter hz0e hzi hzNe hprev hdepth hidle hacc hrest hcm hxu hπ
  have hwit : rWitnessOf (X := X) (h8 := h8) (G kind) 𝐓 (Ms kind) (circuitEnv z) =
      inp.witness := by
    refine rWitnessOf_eq (G kind) 𝐓 (Ms kind) hb.2.1 fun j hjk => ?_
    by_cases hj : j.val < X.zw
    · have hstep := congrFun (rWitnessOf_step (G kind) 𝐓 (Ms kind) inp.zi (circuitEnv z))
        ⟨j.val, hj⟩
      exact hstep.trans ((congrFun hzNe ⟨j.val, hj⟩).trans (congrFun hzN _))
    · show (if j.val < X.zw + (kindBlock X kind).k then
        circuitEnv z (blockColumn X.zw (stepZiColumn X) (rEnd (G kind) 𝐓 (Ms kind))
          (1 + X.zw + j.val)) else 0) = _
      rw [ite_eq_left hjk, blockColumn_own (by omega), hcirc _ (by omega)]
      unfold rFill
      rw [ite_eq_right (by omega), dite_eq_left (show rEnd (G kind) 𝐓 (Ms kind) +
        (1 + X.zw + j.val - (1 + X.zw + X.zw)) - rEnd (G kind) 𝐓 (Ms kind) <
          (kindBlock X kind).k by omega)]
      refine congrArg inp.witness (Fin.ext ?_)
      show X.zw + _ = j.val
      omega
  have hsideE : sideState (fun j => (sideAt (stepInSlot (G kind)).width j).eval (circuitEnv z))
      (fun j => (sideAt ((stepInSlot (G kind)).width + 13) j).eval (circuitEnv z)) =
      inp.running.2 := by
    rw [show (fun j => (sideAt (stepInSlot (G kind)).width j).eval (circuitEnv z)) =
        sideVals inp.running.2 .light from funext fun j =>
          (Lin.eval_var _ _).trans ((hEnv _ (by have := j.isLt; omega)).trans
            (rInputEnv_light _ _ _ _ j)),
      show (fun j => (sideAt ((stepInSlot (G kind)).width + 13) j).eval (circuitEnv z)) =
        sideVals inp.running.2 .refresh from funext fun j =>
          (Lin.eval_var _ _).trans ((hEnv _ (by have := j.isLt; omega)).trans
            (rInputEnv_refresh _ _ _ _ j))]
    exact sideState_sideVals _
  have hmod : ∀ {d : ℕ}, d < Q → (Fin.ofNat Q d).val = d := fun hd => Nat.mod_eq_of_lt hd
  have hrunE : (inputForms (G kind)).running (circuitEnv z) = inp.running.1 := by
    unfold StepIn.running
    have hd : (Fin.ofNat Q inp.running.1.schedule.activeDepth).val =
        inp.running.1.schedule.depths.get inp.running.1.schedule.previous := hmod (hdep _)
    rw [hprev, kindOf_kindElem, hdepth, hidle, hacc, hrest, hd,
      hmod (hdep (otherKind inp.running.1.schedule.previous))]
    exact running_arrange inp.running.1
  have e_key : ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read z).1.key =
      inp.key := hkey
  have e_iter : ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read z).1.iteration =
      inp.iteration := (congrArg Fin.val hiter).trans (hmod (by omega))
  have e_z0 : ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read z).1.z0 =
      inp.z0 := hz0e
  have e_zi : ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read z).1.zi =
      inp.zi := hzi
  have e_run : ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read z).1.running =
      inp.running := Prod.ext hrunE hsideE
  have e_inst : ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read z).1.fresh.inst =
      inp.fresh.inst := Prod.ext hcm hxu
  have e_fk : ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read z).1.fresh.kind =
      inp.running.1.schedule.previous := (congrArg kindOf hprev).trans (kindOf_kindElem _)
  have e_wit : ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read z).1.witness =
      inp.witness := hwit
  have e_pf : ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read z).1.proof.1 =
      (G kind).bytes ((G kind).parse inp.proof.1) := congrArg (G kind).bytes hπ
  have e_zN : ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read z).2.zNext =
      out.zNext := hzNe
  have e_st : kind = .refresh → 0 < inp.iteration →
      ((rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read z).1.proof.2 =
        inp.proof.2 := fun hk hp =>
    (congrArg (·.eval (circuitEnv z)) hS).trans (hTell hk hp _ en sel pa m' (circuitEnv z) hEnv hmidz)
  obtain ⟨-, -, -, hcase'⟩ := (Scheme.extend_transition 𝐁.schemeWithRest 𝐑.extension _ _).mp
    ((extend_transition_withRows { X with w := 4, two_w_lt := h8 } X.seed [] _ lays
      ⟨X.lay .light, X.lay .light⟩ words ⟨[], []⟩ 𝐑.extension _ _).mp hsound.1.1)
  simp only [VariantR.extension] at hcase'
  clear hsound hmid hmidz hS hTell hEnv hcirc hag hpre h1 hz0 hwit hsideE hrunE hkey hiter hz0e hzi
    hzNe hprev hdepth hidle hacc hrest hcm hxu hπ
  generalize (rStepLayout X h8 G 𝐓 Ms lays words Z S hold cols kind).read z = rd at *
  obtain ⟨⟨k, it, z0', zi', U, u, w, π⟩, ⟨zN, U', x⟩⟩ := rd
  dsimp only at e_key e_iter e_z0 e_zi e_run e_inst e_fk e_wit e_pf e_zN e_st hcase' ⊢
  subst e_key e_iter e_z0 e_zi e_run e_wit e_zN
  refine ⟨?_, rfl, rfl, rfl, ?_, e_st⟩
  · have hU : U' = out.runningNext := by
      rcases hcase with ⟨h0, -, hrn⟩ | ⟨hpos, -, hver, hrn2⟩
      · rcases hcase' with ⟨-, -, hrn'⟩ | ⟨hpos', -⟩
        · exact hrn'.trans hrn.symm
        · omega
      · rcases hcase' with ⟨h0', -⟩ | ⟨-, -, hver', hrn2'⟩
        · omega
        · have hk := hkind.resolve_left (by omega)
          obtain ⟨hfk, hpk, -, o, ho, hUo⟩ := verify_some 𝐁 (i := 0) hver
          obtain ⟨-, -, -, o', ho', hUo'⟩ := verify_some 𝐁 (i := 0) hver'
          have hu : u = inp.fresh := by
            obtain ⟨uk, ui⟩ := u
            dsimp only at e_inst e_fk
            subst e_inst e_fk
            exact congrArg (fun k => (⟨k, inp.fresh.inst⟩ : Fresh 𝐁.shape.Inst)) hfk.symm
          subst hu
          rw [e_pf] at ho'
          have hrun := (G kind).folds_run _ _ _ _ _ _ _ (hpk.trans hk) ho
          have hrun' := ((G kind).run_folds _ _ _ _ _ _ _).mpr ho'
          have hoo : o' = o := Option.some.inj (hrun'.symm.trans hrun)
          refine Prod.ext (hUo'.trans ((congrArg _ hoo).trans hUo.symm)) (hrn2'.trans ?_)
          rw [hrn2]
          cases kind with
          | light => rw [VariantR.next_light _ hk, VariantR.next_light _ hk]
          | refresh => rw [e_st rfl hpos]
    exact congrArg (fun V => (⟨_, _, _, _, V⟩ : HashInput 𝐑.types)) hU
  · exact congrArg (fun (i : _) (j : _) => toZ (i.2 j)) e_inst

end R

/-! ## The ideal step circuits -/

section Tells

variable {r : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {ν m' κ' k' lam l₂ sp tq ρ : ℕ}
  {Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m' κ' k' ν lam l₂ sp tq ρ}

/-- **The ideal refresh update tells the statement of the opening on its columns.** -/
theorem idealRefreshSide_tells (T : RConsts) (hc : TowerCoords Z) {c n : ℕ} {env : Env Q}
    (hcn : c + (openRaw Z.fresh.width Z.acc.digest m' κ' ν).width ≤ n)
    {o : Opening r Z.fresh.width Z.acc.digest m' κ' ν}
    (hcol : ∀ j < (openRaw Z.fresh.width Z.acc.digest m' κ' ν).width,
      env (c + j) = (openRaw Z.fresh.width Z.acc.digest m' κ' ν).coord (openVals o) j) :
    (idealRefreshSide T Z.fresh.width Z.acc.digest m' κ' ν).Tells
      (openOf Z.fresh.width Z.acc.digest m' κ' ν c) n env (openStmt Z T o) := by
  intro p e sel pa k E hE hspec
  obtain ⟨hxs', hrd, hnw⟩ := openOf_reads (o := o) (env := E) (c := c)
    fun j hj => (hE _ (by omega)).trans (hcol j hj)
  have hxs : (fun j => List.ofFn fun c' =>
      ((openOf Z.fresh.width Z.acc.digest m' κ' ν c).xs j c').eval E) =
      fun j => List.ofFn fun c' => ofZ (o.1 j c') :=
    funext fun j => congrArg List.ofFn (congrFun hxs' j)
  obtain ⟨hpend, hold', hnew, -⟩ :=
    refreshCoreFC_sound T (openOf Z.fresh.width Z.acc.digest m' κ' ν c).xs
      (openOf Z.fresh.width Z.acc.digest m' κ' ν c).old
      (openOf Z.fresh.width Z.acc.digest m' κ' ν c).new (FormalCircuit.pureFC ()) p e sel pa
      hspec
  rw [hxs] at hpend
  rw [accInst_map_eval hc, hrd] at hold'
  rw [accInst_map_eval hc, hnw] at hnew
  show (⟨_, _, _⟩ : RStmt Q) = ⟨_, _, _⟩
  exact congr (congr (congrArg ExportStmt.mk hpend) hold') hnew

end Tells

section Final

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
local notation "𝐑" =>
  rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
    (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
      (4 + 4) ν) lays words Z S hold
local notation "𝐋" =>
  rStepLayout X h8 G (rConsts X (CompiledStep.accLen Z))
    (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
      (4 + 4) ν) lays words Z S hold (idealCols X h8 G lays words Z S hold)

/-- **Each kind's ideal layout of variant R reads back what it writes**, at an input and output
that the circuit binds and serves with both depths below `q`, when a refresh circuit's exported
statement has an opening past the base step: the reading of the written assignment has the
written hash input after the step, state `z_i`, running instance, witness and public input of
the fresh instance, and past the base step a refresh circuit's reading exports the written
statement. -/
theorem idealStep_reads (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q) (hc : TowerCoords Z)
    (kind : CircuitKind)
    (hR : 4 + 4 + (rRows (G kind) 𝐓 (𝐈 kind)).length + (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + rEnd (G kind) 𝐓 (𝐈 kind) + (kindBlock X kind).k ≤ 2 ^ ℓz)
    (inp : Input 𝐑.types) (out : Output 𝐑.types) (hb : 𝐑.Binds kind inp out)
    (hsucc : inp.iteration + 1 < Q)
    (hkind : inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind)
    (hop : kind = .refresh → 0 < inp.iteration → StmtOpened Z 𝐓 inp.proof.2)
    (hdep : ∀ slot, inp.running.1.schedule.depths.get slot < Q) :
    ((𝐋 kind).read ((𝐋 kind).write inp out)).1.next
        ((𝐋 kind).read ((𝐋 kind).write inp out)).2 = inp.next out ∧
      ((𝐋 kind).read ((𝐋 kind).write inp out)).1.zi = inp.zi ∧
      ((𝐋 kind).read ((𝐋 kind).write inp out)).1.running = inp.running ∧
      ((𝐋 kind).read ((𝐋 kind).write inp out)).1.witness = inp.witness ∧
      VariantR.pub (X := rStepIVC X h8 G 𝐓 𝐈 lays words)
        ((𝐋 kind).read ((𝐋 kind).write inp out)).1.fresh =
        VariantR.pub (X := rStepIVC X h8 G 𝐓 𝐈 lays words) inp.fresh ∧
      (kind = .refresh → 0 < inp.iteration →
        ((𝐋 kind).read ((𝐋 kind).write inp out)).1.proof.2 = inp.proof.2) := by
  refine rstep_reads_of G 𝐈 lays words Z S hold hX hcap _ kind
    (Checked := fun _ St => StmtOpened Z 𝐓 St) (Given := fun _ _ => True) ?_
    (fun inp out hb hchk => idealSides_fill X h8 G lays words Z S hold hc kind inp out hb hchk)
    hR hC inp out hb hsucc hkind hop hdep ?_
  · cases kind with
    | light => exact lightSide_gives _ _
    | refresh => exact idealRefreshSide_gives _ _ _ _ _ _
  · intro hk hp
    subst hk
    have ht := idealRefreshSide_tells 𝐓 hc
      (c := (stepInSlot (G .refresh)).width + 13 + 13)
      (n := rStart (G .refresh) (𝐈 .refresh))
      (env := rWriteEnv G 𝐈 lays words Z S hold (idealCols X h8 G lays words Z S hold)
        .refresh inp out)
      (o := idealOpening Z 𝐓 inp.proof.2) (le_refl _) (fun j _ => rInputEnv_mid _ _ _ _ j)
    rw [idealOpening_spec Z (hop rfl hp)] at ht
    exact ht

end Final

end ProtogaLattice.Exec.Circuit.TwoSlotStep
