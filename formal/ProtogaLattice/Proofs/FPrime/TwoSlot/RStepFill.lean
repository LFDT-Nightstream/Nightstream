import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepPre
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepSound
import ProtogaLattice.Proofs.FPrime.TwoSlot.Complete

/-!
# The prover's assignment of a step circuit of variant R

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
prover's columns of a kind's circuit (`rFill`) satisfy the kind's CCS and hold the two public
states, from what the augmented transition says of the two-slot part, the side state before the
step on its 26 columns, and a kind's update that fills its own columns.

* `stateElems_arrange`, `stateElems_next`: the state hash's elements read each depth as a field
  element.
* `verify_some`: what an accepting fold verifier of the two-slot scheme says.
* `rInputForms_eval`, `rInputEnv_base`, `rInputEnv_light`, `rInputEnv_refresh`, `rInputEnv_mid`:
  the input columns read back.
* `sideWf_sideVals`, `sideState_sideVals`: a side state's 13 places a kind are well formed and
  read as the side state.
* `rStepOn_pre`: the precondition of a kind's circuit on its columns.
* `rFill_sat`: the prover's assignment has `1` in column `0`, satisfies the kind's CCS and holds
  both public states.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
open Poseidon2 (zAt)

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

section Scheme

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]
  (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem stateElems_depths (key : X.shape.Key) (i : ℕ) (z0 z : Fin X.zw → Fin Q)
    (prev : CircuitKind) (d d' : Slots ℕ) (slots : Slots X.shape.Acc)
    (hl : Fin.ofNat Q d.light = Fin.ofNat Q d'.light)
    (hr : Fin.ofNat Q d.refresh = Fin.ofNat Q d'.refresh) :
    X.stateElems ⟨key, i, z0, z, ⟨⟨prev, d⟩, slots⟩⟩ =
      X.stateElems ⟨key, i, z0, z, ⟨⟨prev, d'⟩, slots⟩⟩ := by
  unfold LaneTwoSlotIVC.stateElems
  simp only [hl, hr]

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- A running instance with the selected slot first and both depths reduced modulo `q` has the
running instance's elements of the state hash. -/
theorem stateElems_arrange (key : X.shape.Key) (i : ℕ) (z0 z : Fin X.zw → Fin Q)
    (U : Running X.shape.Acc) :
    X.stateElems ⟨key, i, z0, z, ⟨⟨U.schedule.previous, arrange U.schedule.previous
        (U.schedule.activeDepth % Q) (U.schedule.depths.get (otherKind U.schedule.previous) % Q)⟩,
        arrange U.schedule.previous U.active (U.slots.get (otherKind U.schedule.previous))⟩⟩ =
      X.stateElems ⟨key, i, z0, z, U⟩ := by
  obtain ⟨⟨p, ⟨dl, dr⟩⟩, ⟨al, ar⟩⟩ := U
  cases p
  · exact stateElems_depths X key i z0 z .light ⟨dl % Q, dr % Q⟩ ⟨dl, dr⟩ ⟨al, ar⟩ (ofNat_mod dl)
      (ofNat_mod dr)
  · exact stateElems_depths X key i z0 z .refresh ⟨dl % Q, dr % Q⟩ ⟨dl, dr⟩ ⟨al, ar⟩
      (ofNat_mod dl) (ofNat_mod dr)

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- After a fold, a running instance with the selected slot first and the other slot's depth
reduced modulo `q` has the running instance's elements of the state hash. -/
theorem stateElems_next (key : X.shape.Key) (i : ℕ) (z0 z : Fin X.zw → Fin Q)
    (U : Running X.shape.Acc) (cap : ℕ) (o : X.shape.Acc) :
    X.stateElems ⟨key, i, z0, z, (⟨⟨U.schedule.previous, arrange U.schedule.previous
        U.schedule.activeDepth (U.schedule.depths.get (otherKind U.schedule.previous) % Q)⟩,
        arrange U.schedule.previous U.active
          (U.slots.get (otherKind U.schedule.previous))⟩ : Running X.shape.Acc).next cap o⟩ =
      X.stateElems ⟨key, i, z0, z, U.next cap o⟩ := by
  obtain ⟨⟨p, ⟨dl, dr⟩⟩, ⟨al, ar⟩⟩ := U
  cases p
  · exact stateElems_depths X key i z0 z _ ⟨_, dr % Q⟩ ⟨_, dr⟩ ⟨o, ar⟩ rfl (ofNat_mod dr)
  · exact stateElems_depths X key i z0 z _ ⟨dl % Q, _⟩ ⟨dl, _⟩ ⟨al, o⟩ (ofNat_mod dl) rfl

/-- An accepting fold verifier of the two-slot scheme: the fresh instance has the kind that ran
last, the proof has the kind the schedule selects, the selected depth is within the cap, and the
scheme's fold on the selected slot accepts with the result the step leaves there. -/
theorem verify_some {key : X.shape.Key} {i : ℕ} {U U' : Running X.shape.Acc}
    {u : Fresh X.shape.Inst} {π : X.shape.LightProof ⊕ X.shape.RefreshProof}
    (h : X.scheme.verify key i U u π = some U') :
    u.kind = U.schedule.previous ∧ proofKind π = U.schedule.kind X.cap ∧
      U.schedule.activeDepth ≤ X.cap ∧
      ∃ o, X.folds.apply key u.kind U.schedule.activeDepth U.active u.inst π = some o ∧
        U' = U.next X.cap o := by
  rw [scheme_verify] at h
  unfold verify at h
  split_ifs at h with hc
  obtain ⟨o, ho, hn⟩ := Option.map_eq_some_iff.mp h
  exact ⟨hc.1, hc.2.1, hc.2.2, o, ho, hn.symm⟩

end Scheme

/-! ## A side state's 13 places -/

theorem sideWf_sideVals (e : RState Q) (k : CircuitKind) : SideWf (sideVals e k) := by
  unfold SideWf sideVals
  rw [sideFlag_sideOf, sideHacc_sideOf]
  cases e.hacc.get k with
  | none => exact ⟨Or.inl rfl, fun _ => Or.inr rfl⟩
  | some d => exact ⟨Or.inr rfl, fun _ => Or.inl rfl⟩

theorem sideState_sideVals (e : RState Q) :
    sideState (sideVals e .light) (sideVals e .refresh) = e := by
  obtain ⟨⟨pl, pr⟩, ⟨hl, hr⟩, ⟨el, er⟩⟩ := e
  have hv : ∀ (p : Fin 4 → Fin Q) (h : Option (Fin 4 → Fin Q)) (x : Fin 4 → Fin Q),
      haccVal (sideOf p (if h.isSome then 1 else 0) (h.getD fun _ => 0) x) = h := by
    intro p h x
    unfold haccVal
    rw [sideFlag_sideOf, sideHacc_sideOf]
    cases h with
    | none => rfl
    | some d =>
      show (if (1 : Fin Q) = 0 then none else some d) = some d
      rw [ite_eq_right one_ne_zero_Q]
  show (⟨⟨sidePend _, sidePend _⟩, ⟨haccVal _, haccVal _⟩, ⟨sideExp _, sideExp _⟩⟩ : RState Q) = _
  unfold sideVals
  rw [sidePend_sideOf, sidePend_sideOf, sideExp_sideOf, sideExp_sideOf, hv, hv]
  rfl

theorem sideVals_get (e : RState Q) (k : CircuitKind) :
    (⟨sideVals e .light, sideVals e .refresh⟩ : Slots _).get k = sideVals e k := by
  cases k <;> rfl

theorem sidePend_sideVals (e : RState Q) (k : CircuitKind) :
    sidePend (sideVals e k) = e.pend.get k :=
  sidePend_sideOf _ _ _ _

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz} {kind : CircuitKind}

local notation "𝐁" => stepShape X h8

/-! ## The input columns -/

/-- An assignment that holds `rInputVals` on the first columns reads them back, with `hin` as
the public input state. -/
theorem rInputForms_eval (G : FoldGadget 𝐁 kind) (hin : Fin 4 → Fin Q)
    (inp : Input 𝐁.types) (out : Output 𝐁.types) (env : Env Q)
    (h : ∀ j < (stepInSlot G).width, env j = (stepInSlot G).coord (rInputVals G hin inp out) j) :
    (inputForms G).keyVals env = inp.key ∧
      (inputForms G).iter.eval env = Fin.ofNat Q inp.iteration ∧
      (fun j => ((inputForms G).z0 j).eval env) = inp.z0 ∧
      (fun j => ((inputForms G).zi j).eval env) = inp.zi ∧
      (fun j => ((inputForms G).zNext j).eval env) = out.zNext ∧
      (inputForms G).prev.eval env =
        LaneTwoSlotIVC.kindElem (q := Q) inp.running.schedule.previous ∧
      (inputForms G).depth.eval env = Fin.ofNat Q inp.running.schedule.activeDepth ∧
      (inputForms G).idle.eval env =
        Fin.ofNat Q (inp.running.schedule.depths.get (otherKind inp.running.schedule.previous)) ∧
      laneAccEval r (inputForms G).acc env = inp.running.active ∧
      laneAccEval r (inputForms G).rest env =
        inp.running.slots.get (otherKind inp.running.schedule.previous) ∧
      (fun i => ((inputForms G).cm i).eval env) = inp.fresh.inst.1 ∧
      (fun j => ((inputForms G).xu j).eval env) = inp.fresh.inst.2 ∧
      G.slot.eval (inputForms G).π env = G.parse inp.proof ∧
      (fun j => ((inputForms G).sIn j).eval env) = hin ∧
      (fun j => ((inputForms G).sOut j).eval env) = out.x := by
  have hv := (stepInSlot G).eval_forms (rInputVals G hin inp out) 0 env fun j hj => by
    rw [zero_add]
    exact h j hj
  unfold rInputVals at hv
  have hkl : (fun j => ((inputForms G).keys.light j).eval env) = inp.key.light :=
    congrArg (·.2.2.1) hv
  have hkr : (fun j => ((inputForms G).keys.refresh j).eval env) = inp.key.refresh :=
    congrArg (·.2.2.2.1) hv
  refine ⟨?_, congrArg (·.2.2.2.2.1) hv, congrArg (·.2.2.2.2.2.1) hv,
    congrArg (·.2.2.2.2.2.2.1) hv, congrArg (·.2.2.2.2.2.2.2.1) hv,
    congrArg (·.2.2.2.2.2.2.2.2.1) hv, congrArg (·.2.2.2.2.2.2.2.2.2.1) hv,
    congrArg (·.2.2.2.2.2.2.2.2.2.2.1) hv, congrArg (·.2.2.2.2.2.2.2.2.2.2.2.1) hv,
    congrArg (·.2.2.2.2.2.2.2.2.2.2.2.2.1) hv, congrArg (·.2.2.2.2.2.2.2.2.2.2.2.2.2.1) hv,
    congrArg (·.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1) hv,
    congrArg (·.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2) hv, congrArg (·.1) hv, congrArg (·.2.1) hv⟩
  unfold StepIn.keyVals
  rw [hkl, hkr]

theorem rInputEnv_base (G : FoldGadget 𝐁 kind) (bc : ℕ → Fin Q) (e : RState Q) (mc : ℕ → Fin Q)
    {c : ℕ} (h : c < (stepInSlot G).width) : rInputEnv G bc e mc c = bc c :=
  ite_eq_left h

theorem rInputEnv_light (G : FoldGadget 𝐁 kind) (bc : ℕ → Fin Q) (e : RState Q)
    (mc : ℕ → Fin Q) (j : Fin 13) :
    rInputEnv G bc e mc ((stepInSlot G).width + j.val) = sideVals e .light j := by
  have hj := j.isLt
  unfold rInputEnv
  split_ifs <;>
    first | omega | exact congrArg (sideVals e .light) (Fin.ext (Nat.add_sub_cancel_left ..))

theorem rInputEnv_refresh (G : FoldGadget 𝐁 kind) (bc : ℕ → Fin Q) (e : RState Q)
    (mc : ℕ → Fin Q) (j : Fin 13) :
    rInputEnv G bc e mc ((stepInSlot G).width + 13 + j.val) = sideVals e .refresh j := by
  have hj := j.isLt
  unfold rInputEnv
  split_ifs <;>
    first | omega | exact congrArg (sideVals e .refresh) (Fin.ext (Nat.add_sub_cancel_left ..))

theorem rInputEnv_mid (G : FoldGadget 𝐁 kind) (bc : ℕ → Fin Q) (e : RState Q)
    (mc : ℕ → Fin Q) (j : ℕ) :
    rInputEnv G bc e mc ((stepInSlot G).width + 13 + 13 + j) = mc j := by
  unfold rInputEnv
  split_ifs <;> first | omega | exact congrArg mc (Nat.add_sub_cancel_left ..)

/-! ## The circuit's precondition on its columns -/

set_option maxHeartbeats 1600000 in
/-- **The precondition of a kind's circuit on its columns** holds on an assignment that holds
`rInputVals` with the public input state `hin` on the two-slot input columns and the side state
`e` on its 26 columns, for an input and output that the circuit serves with `i + 1 < q` and a
cap below `q`: a base step starts at `z_0` and leaves the initial accumulators, and a later step
folds a fresh instance with the output state `hin`; `hin` and `x` are DR-008's hashes with `e`
and with the side states `oL` and `oR`, which are the initial ones at the base step and
otherwise the kind's update `mv` in the selected kind; and the kind's update fills its
columns. -/
theorem rStepOn_pre (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q) (G : FoldGadget 𝐁 kind)
    (T : RConsts) (M : SideGadget) (inp : Input 𝐁.types) (out : Output 𝐁.types) (e : RState Q)
    (hin : Fin 4 → Fin Q) {mv oL oR : Fin 13 → Fin Q} {pav : Fin 4 → Fin Q}
    (hsucc : inp.iteration + 1 < Q)
    (hkind : inp.iteration = 0 ∨ inp.running.schedule.kind X.cap = kind)
    (hbase : inp.iteration = 0 →
      inp.zi = inp.z0 ∧ out.runningNext = ⟨base, ⟨laneInitAcc, laneInitAcc⟩⟩)
    (hfoldT : inp.iteration ≠ 0 →
      (fun j : Fin 4 => inp.fresh.inst.2 (Fin.natAdd 4 j)) = hin ∧
      inp.fresh.kind = inp.running.schedule.previous ∧
      proofKind inp.proof = inp.running.schedule.kind X.cap ∧
      inp.running.schedule.activeDepth ≤ X.cap ∧
      ∃ o, 𝐁.folds.apply inp.key inp.fresh.kind inp.running.schedule.activeDepth
          inp.running.active inp.fresh.inst inp.proof = some o ∧
        out.runningNext = inp.running.next X.cap o)
    (hhin : hin = rHashVal 𝐁 T.state inp.prior
      (sideElems (sideVals e .light) (sideVals e .refresh)))
    (hxo : out.x = rHashVal 𝐁 T.state (inp.next out) (sideElems oL oR))
    (hoL : ∀ j, oL j = sideInit T .light j + (if inp.iteration = 0 then 0 else 1) *
      (mv j + LaneTwoSlotIVC.kindElem inp.running.schedule.previous *
        (sideVals e .light j - mv j) - sideInit T .light j))
    (hoR : ∀ j, oR j = sideInit T .refresh j + (if inp.iteration = 0 then 0 else 1) *
      (sideVals e .refresh j + LaneTwoSlotIVC.kindElem inp.running.schedule.previous *
        (mv j - sideVals e .refresh j) - sideInit T .refresh j))
    (hpav : pav = Duplex.digestOf (Duplex.hash Duplex.v1 T.pend
      (1 :: (List.ofFn (sidePend (sideVals e inp.running.schedule.previous)) ++
        List.ofFn inp.fresh.inst.2)) 4))
    (env : Env Q)
    (h : ∀ j < (stepInSlot G).width, env j = (stepInSlot G).coord (rInputVals G hin inp out) j)
    (hsL : ∀ j, (sideAt (stepInSlot G).width j).eval env = sideVals e .light j)
    (hsR : ∀ j, (sideAt ((stepInSlot G).width + 13) j).eval env = sideVals e .refresh j)
    (hM : M.Fills (M.forms ((stepInSlot G).width + 13 + 13)) (rStart G M) env
      (LaneTwoSlotIVC.kindElem inp.running.schedule.previous)
      (if inp.iteration = 0 then 0 else 1) (sideVals e inp.running.schedule.previous) pav mv) :
    (rStepOn G T M).Pre (rStart G M) env := by
  have hdep := inputForms_depends G
  obtain ⟨hkey, hit, hz0, hzi, hzN, hprev, hdepth, hidle, hacc, hrest, hcm, hxu, hπ, hsIn, hsOut⟩ :=
    rInputForms_eval G hin inp out env h
  have hitv : ((inputForms G).iter.eval env).val = inp.iteration := by
    rw [hit, Fin.val_ofNat, Nat.mod_eq_of_lt (by omega)]
  have hit0 : (inputForms G).iter.eval env = 0 ↔ inp.iteration = 0 :=
    ⟨fun h => by rw [← hitv, h]; rfl, fun h => Fin.ext (by rw [hitv, h]; rfl)⟩
  have hite : (if (inputForms G).iter.eval env = 0 then (0 : Fin Q) else 1) =
      if inp.iteration = 0 then 0 else 1 := by
    by_cases h0 : inp.iteration = 0
    · rw [ite_eq_left h0, ite_eq_left (hit0.mpr h0)]
    · rw [ite_eq_right h0, ite_eq_right fun h => h0 (hit0.mp h)]
  have hLv : (fun j => (sideAt (stepInSlot G).width j).eval env) = sideVals e .light :=
    funext hsL
  have hRv : (fun j => (sideAt ((stepInSlot G).width + 13) j).eval env) = sideVals e .refresh :=
    funext hsR
  have hprior : 𝐁.stateElems ((inputForms G).prior env) = 𝐁.stateElems inp.prior := by
    unfold StepIn.prior StepIn.running
    rw [hkey, hitv, hz0, hzi, hprev, hdepth, hidle, hacc, hrest, kindOf_kindElem, Fin.val_ofNat,
      Fin.val_ofNat]
    exact stateElems_arrange 𝐁 inp.key inp.iteration inp.z0 inp.zi inp.running
  have hhinE : hin = rHashVal 𝐁 T.state ((inputForms G).prior env)
      (sideElems (fun j => (sideAt (stepInSlot G).width j).eval env)
        fun j => (sideAt ((stepInSlot G).width + 13) j).eval env) := by
    rw [hLv, hRv, hhin]
    unfold rHashVal
    rw [hprior]
  have hfold : inp.iteration ≠ 0 → G.Depth ((inputForms G).depth.eval env).val ∧
      ∃ o, (inputForms G).folded env = some o ∧
        𝐁.stateElems ((inputForms G).next env o) = 𝐁.stateElems (inp.next out) := by
    intro h0
    obtain ⟨-, hk, hpk, hle, o, ho, hn⟩ := hfoldT h0
    have hsel : inp.running.schedule.kind X.cap = kind := hkind.resolve_left h0
    have hdv : ((inputForms G).depth.eval env).val = inp.running.schedule.activeDepth := by
      rw [hdepth, Fin.val_ofNat]
      exact Nat.mod_eq_of_lt (lt_of_le_of_lt hle hcap)
    have hf := (G.run_folds _ _ _ _ _ _ _).mp (G.folds_run _ _ _ _ _ _ _ (hpk.trans hsel) ho)
    rw [hk] at hf
    refine ⟨by rw [hdv]; exact (G.depth_iff _).mpr ⟨hle, hsel⟩, o, ?_, ?_⟩
    · unfold StepIn.folded
      rw [hkey, hprev, kindOf_kindElem, hdv, hacc, hcm, hxu, hπ]
      exact hf
    · unfold StepIn.next StepIn.runningNext StepIn.running Protocols.IVC.Input.next
      rw [ite_eq_right (fun h => h0 (hit0.mp h)), hkey, hitv, hz0, hzN, hprev, hdv, hidle, hacc,
        hrest, kindOf_kindElem, Fin.val_ofNat, hn]
      exact stateElems_next 𝐁 inp.key (inp.iteration + 1) inp.z0 out.zNext inp.running X.cap o
  have hnextE : 𝐁.stateElems ((inputForms G).next env ((inputForms G).accNext env)) =
      𝐁.stateElems (inp.next out) := by
    by_cases h0 : inp.iteration = 0
    · refine congrArg 𝐁.stateElems ?_
      unfold StepIn.next StepIn.runningNext Protocols.IVC.Input.next
      rw [ite_eq_left (hit0.mpr h0), hkey, hitv, hz0, hzN, (hbase h0).2]
    · obtain ⟨-, o, ho, hn⟩ := hfold h0
      unfold StepIn.accNext
      rw [ite_eq_right (fun h => h0 (hit0.mp h)), ho]
      exact hn
  unfold rStepOn
  refine rStepFC_pre 𝐁 G hX (T := T) (inp := inputForms G) (sL := sideAt (stepInSlot G).width)
    (sR := sideAt ((stepInSlot G).width + 13)) (F := M.forms ((stepInSlot G).width + 13 + 13))
    (m := rStart G M) (hdep.mono (by unfold rStart; omega))
    (sideAt_depends _ (by unfold rStart; omega)) (sideAt_depends _ (by unfold rStart; omega))
    (M.depends _) env (selv := sideVals e inp.running.schedule.previous) (mv := mv) (pav := pav)
    ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · rw [hitv]
    exact hsucc
  · rw [hprev]
    exact kindElem_bit _
  · exact fun h j => (congrFun hzi j).trans
      ((congrFun (hbase (hit0.mp h)).1 j).trans (congrFun hz0 j).symm)
  · rw [hLv]
    exact sideWf_sideVals e .light
  · rw [hRv]
    exact sideWf_sideVals e .refresh
  · intro j
    rw [hsL j, hsR j, hprev]
    cases inp.running.schedule.previous
    · rw [kindElem_light, zero_mul, add_zero]
    · rw [kindElem_refresh, one_mul, add_sub_cancel]
  · rw [hxu]
    exact hpav
  · rw [hprev, hite]
    exact hM
  · intro h
    have h0 : inp.iteration ≠ 0 := fun h' => h (hit0.mpr h')
    obtain ⟨hD, o, ho, -⟩ := hfold h0
    refine ⟨hD, ⟨o, ho⟩, fun j => ?_⟩
    exact ((congrFun hxu _).trans (congrFun (hfoldT h0).1 j)).trans (congrFun hhinE j)
  · exact fun j => (congrFun hsIn j).trans (congrFun hhinE j)
  · intro j
    refine (congrFun hsOut j).trans ((congrFun hxo j).trans (congrFun ?_ j))
    unfold rHashVal
    rw [hnextE, hite, hprev, show (fun j => sideInit T .light j + (if inp.iteration = 0 then 0
        else 1) * (mv j + LaneTwoSlotIVC.kindElem inp.running.schedule.previous *
          ((sideAt (stepInSlot G).width j).eval env - mv j) - sideInit T .light j)) = oL from
        funext fun j => by rw [hsL j]; exact (hoL j).symm,
      show (fun j => sideInit T .refresh j + (if inp.iteration = 0 then 0 else 1) *
        ((sideAt ((stepInSlot G).width + 13) j).eval env +
          LaneTwoSlotIVC.kindElem inp.running.schedule.previous *
            (mv j - (sideAt ((stepInSlot G).width + 13) j).eval env) -
          sideInit T .refresh j)) = oR from funext fun j => by rw [hsR j]; exact (hoR j).symm]

/-! ## The prover's assignment -/

/-- **The prover's assignment of a kind's circuit**, from the circuit's precondition on the
input columns: it has `1` in column `0`, satisfies the linked CCS of the kind's rows and the
kind's block, and holds `x` and `hin` as its public states, for a witness valid for the kind
and rows and columns that fit. -/
theorem rFill_sat (G : FoldGadget 𝐁 kind) (T : RConsts) (M : SideGadget)
    (hin : Fin 4 → Fin Q) (inp : Input 𝐁.types) (out : Output 𝐁.types) (e : RState Q)
    (mc : ℕ → Fin Q)
    (hpre : (rStepOn G T M).Pre (rStart G M)
      (rInputEnv G ((stepInSlot G).coord (rInputVals G hin inp out)) e mc))
    (hvalid : X.kindValid kind inp.zi inp.witness) (hzN : out.zNext = X.F inp.zi inp.witness)
    (hR : 4 + 4 + (rRows G T M).length + (kindBlock X kind).rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + rEnd G T M + (kindBlock X kind).k ≤ 2 ^ ℓz) :
    (∀ c : Fin (2 ^ ℓz), c.val = 0 →
        ccsOf (ℓ₁ := ℓz) (rFill G T M ((stepInSlot G).coord (rInputVals G hin inp out)) e mc
          inp.witness) c = 1) ∧
      (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) 4 (rBlock G T M) (2 ^ ℓz)).satC
        (ccsOf (ℓ₁ := ℓz) (rFill G T M ((stepInSlot G).coord (rInputVals G hin inp out)) e mc
          inp.witness)) = true ∧
      (∀ j : Fin 4, zAt (ccsOf (ℓ₁ := ℓz) (rFill G T M
        ((stepInSlot G).coord (rInputVals G hin inp out)) e mc inp.witness)) (4 + j.val + 1) =
          out.x j) ∧
      ∀ j : Fin 4, zAt (ccsOf (ℓ₁ := ℓz) (rFill G T M
        ((stepInSlot G).coord (rInputVals G hin inp out)) e mc inp.witness)) (j.val + 1) =
          hin j := by
  have hA := (rStepOn_assume G T M).1
  obtain ⟨hag, hrows⟩ := (rStepOn G T M).complete _ _ hA hpre
  generalize hbc : (stepInSlot G).coord (rInputVals G hin inp out) = bc at *
  have hw8 : 4 + 4 ≤ (stepInSlot G).width := by
    show 4 + 4 ≤ 4 * 1 + (4 * 1 + _)
    omega
  have hws : (stepInSlot G).width ≤ rStart G M := by
    unfold rStart
    omega
  have hle : rStart G M ≤ rEnd G T M := (rStepOn G T M).le_next _
  have hIn : ∀ c < (stepInSlot G).width, rCircuitFill G T M bc e mc c =
      (stepInSlot G).coord (rInputVals G hin inp out) c := fun c hc => by
    rw [hbc]
    exact (hag c (Or.inl (by omega))).trans (rInputEnv_base G bc e mc hc)
  obtain ⟨-, -, -, hzi, hzNe, -, -, -, -, -, -, -, -, hsIn, hsOut⟩ :=
    rInputForms_eval G hin inp out (rCircuitFill G T M bc e mc) hIn
  have hdep := inputForms_depends G
  have hFill : ∀ c < rEnd G T M, rFill G T M bc e mc inp.witness c = rCircuitFill G T M bc e mc c :=
    fun c hc => ite_eq_left hc
  have hcirc : ∀ c < rEnd G T M + (kindBlock X kind).k,
      circuitEnv (ccsOf (ℓ₁ := ℓz) (rFill G T M bc e mc inp.witness)) c =
        rFill G T M bc e mc inp.witness c :=
    fun c hc => zAt_ccsOf_shift _ (by omega)
  have hagz : ∀ c < rEnd G T M, rCircuitFill G T M bc e mc c =
      circuitEnv (ccsOf (ℓ₁ := ℓz) (rFill G T M bc e mc inp.witness)) c :=
    fun c hc => ((hcirc c (by omega)).trans (hFill c hc)).symm
  have hz1 : ∀ j < 4 + 4, zAt (ccsOf (ℓ₁ := ℓz) (rFill G T M bc e mc inp.witness)) (1 + j) =
      rCircuitFill G T M bc e mc j :=
    fun j hj => (zAt_ccsOf_pub h8 _ hj).trans (hFill j (by omega))
  have hz0 := zAt_ccsOf_zero h8 (rFill G T M bc e mc inp.witness)
  have hrows' := ((rStepOn G T M).local_rows _ hA _ _ fun i hi => hagz i (by
    rw [rEnd, (rStepOn G T M).next_eq]
    exact hi)).mp hrows
  have hziC : (fun j => ((inputForms G).zi j).eval
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (rFill G T M bc e mc inp.witness)))) = inp.zi :=
    funext fun j => (hdep.2.2.2.1 j _ _ fun i hi => hagz i (by omega)).symm.trans (congrFun hzi j)
  have hzNC : ∀ j, ((inputForms G).zNext j).eval
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (rFill G T M bc e mc inp.witness))) = out.zNext j :=
    fun j => (hdep.2.2.2.2.1 j _ _ fun i hi => hagz i (by omega)).symm.trans (congrFun hzNe j)
  have hwit : ∀ j : Fin X.ww, j.val < X.zw + (kindBlock X kind).k →
      rWitnessOf (X := X) (h8 := h8) G T M
        (circuitEnv (ccsOf (ℓ₁ := ℓz) (rFill G T M bc e mc inp.witness))) j = inp.witness j := by
    intro j hjk
    by_cases hj : j.val < X.zw
    · have hstep := congrFun (rWitnessOf_step G T M inp.zi
        (circuitEnv (ccsOf (ℓ₁ := ℓz) (rFill G T M bc e mc inp.witness)))) ⟨j.val, hj⟩
      exact hstep.trans ((hzNC ⟨j.val, hj⟩).trans (congrFun hzN _))
    · show (if j.val < X.zw + (kindBlock X kind).k then
        circuitEnv _ (blockColumn X.zw (stepZiColumn X) (rEnd G T M) (1 + X.zw + j.val))
        else 0) = _
      rw [ite_eq_left hjk, blockColumn_own (by omega), hcirc _ (by omega)]
      unfold rFill
      rw [ite_eq_right (by omega), dite_eq_left (show rEnd G T M +
        (1 + X.zw + j.val - (1 + X.zw + X.zw)) - rEnd G T M < (kindBlock X kind).k by omega)]
      refine congrArg inp.witness (Fin.ext ?_)
      show X.zw + _ = j.val
      omega
  have hkv : X.kindValid kind inp.zi (rWitnessOf (X := X) (h8 := h8) G T M
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (rFill G T M bc e mc inp.witness)))) := by
    rw [rWitnessOf_eq G T M hvalid hwit]
    exact hvalid
  have hblock : RowsHold (circuitEnv (ccsOf (ℓ₁ := ℓz) (rFill G T M bc e mc inp.witness)))
      ((kindBlock X kind).rows.map (Row.place (kindBlock X kind).width
        (blockColumn X.zw (stepZiColumn X) (rEnd G T M)))) := by
    refine ((kindBlock X kind).rowsHold_place_iff _
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (rFill G T M bc e mc inp.witness)))).mpr ?_
    rw [r_block_zi G, hziC]
    exact (kindBlock_valid_iff G T M inp.zi _).mpr hkv
  refine ⟨fun c hc => by
      show (if c.val = 0 then 1 else _) = 1
      rw [ite_eq_left hc], ?_, fun j => ?_, fun j => ?_⟩
  · exact (satC_linkedCCS_iff _ hz0 4 _ (by
      simp only [rBlock, assemble, List.length_append, List.length_map]
      omega)).mpr ⟨fun j hj => by
        rw [zAt_ccsOf_pub h8 _ hj, show 1 + 4 + 4 + j = j + (1 + 4 + 4) by omega,
          zAt_ccsOf_shift _ (by omega)], by
        rw [rBlock, assemble, rowsHold_append]
        exact ⟨hrows', hblock⟩⟩
  · have hj : j.val < 4 := j.isLt
    rw [show 4 + j.val + 1 = 1 + (4 + j.val) by omega, hz1 _ (by omega)]
    exact (sOut_eval G _ j).symm.trans (congrFun hsOut j)
  · have hj : j.val < 4 := j.isLt
    rw [show j.val + 1 = 1 + j.val by omega, hz1 _ (by omega)]
    exact (sIn_eval G _ j).symm.trans (congrFun hsIn j)

end ProtogaLattice.Exec.Circuit.TwoSlotStep
