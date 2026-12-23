import ProtogaLattice.Implementation.FPrime.TwoSlot.Layout

/-!
# Completeness of the two-slot step circuits for their layouts

Decision record: `paper/decisions/DR-020-refresh.md`, section 5. Each kind's step circuit is
complete for its layout (`LaneTwoSlotIVC.StepComplete`), as the one-slot `F'` is
(`laneFprime_complete`), over any fold verifiers.

* `stateHash_depths`: the state hash reads each depth as a field element, so depths that agree
  modulo `q` hash alike. A base step leaves the running instance free, so its depths need not be
  below `q`, and the circuit holds them as field elements.
* `transition_base`, `transition_fold`, `transition_x`: what the augmented transition says of a
  base step, of a later step and of `x`, with the scheme's hash, default and fold spelled out.
* `inputForms_eval`: an assignment that holds `inputVals` on the input columns reads them back.
* `stepOn_pre`, `circuitFill_rows`: the prover's columns of an input and output of the transition that the
  circuit serves keep the input columns and satisfy the circuit's rows, for a cap below `q`.
* `step_complete`: each kind's circuit is complete for its layout when its rows and columns fit
  with the block's and the kind's lane layout encodes the prover's assignment of every step.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open Poseidon2 (zAt)

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

theorem ofNat_mod (n : ℕ) : Fin.ofNat Q (n % Q) = Fin.ofNat Q n :=
  Fin.ext (by rw [Fin.val_ofNat, Fin.val_ofNat, Nat.mod_mod])

theorem arrange_slots {α : Type} (k : CircuitKind) (s : Slots α) :
    arrange k (s.get k) (s.get (otherKind k)) = s := by
  cases k <;> rfl

section Scheme

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]
  (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- The state hash reads each slot's depth as a field element: depths that agree modulo `q` hash
alike. -/
theorem stateHash_depths (key : X.shape.Key) (i : ℕ) (z0 z : Fin X.zw → Fin Q)
    (prev : CircuitKind) (d d' : Slots ℕ) (slots : Slots X.shape.Acc)
    (hl : Fin.ofNat Q d.light = Fin.ofNat Q d'.light)
    (hr : Fin.ofNat Q d.refresh = Fin.ofNat Q d'.refresh) :
    X.stateHash ⟨key, i, z0, z, ⟨⟨prev, d⟩, slots⟩⟩ =
      X.stateHash ⟨key, i, z0, z, ⟨⟨prev, d'⟩, slots⟩⟩ := by
  unfold LaneTwoSlotIVC.stateHash LaneTwoSlotIVC.stateElems
  simp only [hl, hr]

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- A running instance with the selected slot first and both depths reduced modulo `q` hashes as
the running instance. -/
theorem stateHash_arrange (key : X.shape.Key) (i : ℕ) (z0 z : Fin X.zw → Fin Q)
    (U : Running X.shape.Acc) :
    X.stateHash ⟨key, i, z0, z, ⟨⟨U.schedule.previous, arrange U.schedule.previous
        (U.schedule.activeDepth % Q) (U.schedule.depths.get (otherKind U.schedule.previous) % Q)⟩,
        arrange U.schedule.previous U.active (U.slots.get (otherKind U.schedule.previous))⟩⟩ =
      X.stateHash ⟨key, i, z0, z, U⟩ := by
  obtain ⟨⟨p, ⟨dl, dr⟩⟩, ⟨al, ar⟩⟩ := U
  cases p
  · exact stateHash_depths X key i z0 z .light ⟨dl % Q, dr % Q⟩ ⟨dl, dr⟩ ⟨al, ar⟩ (ofNat_mod dl)
      (ofNat_mod dr)
  · exact stateHash_depths X key i z0 z .refresh ⟨dl % Q, dr % Q⟩ ⟨dl, dr⟩ ⟨al, ar⟩ (ofNat_mod dl)
      (ofNat_mod dr)

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- After a fold, a running instance with the selected slot first and the other slot's depth
reduced modulo `q` hashes as the running instance. -/
theorem stateHash_next (key : X.shape.Key) (i : ℕ) (z0 z : Fin X.zw → Fin Q)
    (U : Running X.shape.Acc) (cap : ℕ) (o : X.shape.Acc) :
    X.stateHash ⟨key, i, z0, z, (⟨⟨U.schedule.previous, arrange U.schedule.previous
        U.schedule.activeDepth (U.schedule.depths.get (otherKind U.schedule.previous) % Q)⟩,
        arrange U.schedule.previous U.active
          (U.slots.get (otherKind U.schedule.previous))⟩ : Running X.shape.Acc).next cap o⟩ =
      X.stateHash ⟨key, i, z0, z, U.next cap o⟩ := by
  obtain ⟨⟨p, ⟨dl, dr⟩⟩, ⟨al, ar⟩⟩ := U
  cases p
  · exact stateHash_depths X key i z0 z _ ⟨_, dr % Q⟩ ⟨_, dr⟩ ⟨o, ar⟩ rfl (ofNat_mod dr)
  · exact stateHash_depths X key i z0 z _ ⟨dl % Q, _⟩ ⟨dl, _⟩ ⟨al, o⟩ (ofNat_mod dl) rfl

variable {X}

/-- The transition's output state is the hash of the state the step leaves. -/
theorem transition_x {inp : Protocols.IVC.Input X.types} {out : Protocols.IVC.Output X.types}
    (h : X.scheme.Transition inp out) : out.x = X.stateHash (inp.next out) := by
  have hx := h.2.2.1
  rw [scheme_hash] at hx
  exact hx

/-- A base step of the transition starts at `z_0` and leaves the initial accumulator in both
slots. -/
theorem transition_base {inp : Protocols.IVC.Input X.types} {out : Protocols.IVC.Output X.types}
    (h : X.scheme.Transition inp out) (h0 : inp.iteration = 0) :
    inp.zi = inp.z0 ∧ out.runningNext = ⟨base, ⟨laneInitAcc, laneInitAcc⟩⟩ := by
  rcases h.2.2.2 with ⟨-, hz, hd⟩ | ⟨hpos, -, -⟩
  · rw [scheme_default] at hd
    exact ⟨hz, hd⟩
  · omega

/-- A later step of the transition: `u_i` carries `h_i` and has the kind that ran last, the proof
has the kind the schedule selects, the selected depth is within the cap, and the scheme's fold on
the selected slot accepts with the result the step leaves there. -/
theorem transition_fold {inp : Protocols.IVC.Input X.types} {out : Protocols.IVC.Output X.types}
    (h : X.scheme.Transition inp out) (h0 : inp.iteration ≠ 0) :
    (fun j => inp.fresh.inst.2 (Fin.natAdd X.w j)) = X.stateHash inp.prior ∧
      inp.fresh.kind = inp.running.schedule.previous ∧
      proofKind inp.proof = inp.running.schedule.kind X.cap ∧
      inp.running.schedule.activeDepth ≤ X.cap ∧
      ∃ o, X.folds.apply inp.key inp.fresh.kind inp.running.schedule.activeDepth
          inp.running.active inp.fresh.inst inp.proof = some o ∧
        out.runningNext = inp.running.next X.cap o := by
  rcases h.2.2.2 with ⟨hz, -, -⟩ | ⟨-, hout, hver⟩
  · exact absurd hz h0
  rw [scheme_out, scheme_hash] at hout
  rw [scheme_verify] at hver
  unfold verify at hver
  split_ifs at hver with hc
  obtain ⟨o, ho, hn⟩ := Option.map_eq_some_iff.mp hver
  exact ⟨hout, hc.1, hc.2.1, hc.2.2, o, ho, hn.symm⟩

end Scheme

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz} {kind : CircuitKind}

/-- An assignment that holds an input and output's coordinates on the first columns reads them
back: the iteration, the kind that ran last and the depths as field elements, the selected slot
before the other, and the proof parsed. -/
theorem inputForms_eval (G : FoldGadget (stepShape X h8) kind)
    (inp : Protocols.IVC.Input (stepShape X h8).types)
    (out : Protocols.IVC.Output (stepShape X h8).types) (env : Env Q)
    (h : ∀ j < (stepInSlot G).width, env j = (stepInSlot G).coord (inputVals G inp out) j) :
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
      (fun j => ((inputForms G).sIn j).eval env) = (stepShape X h8).stateHash inp.prior ∧
      (fun j => ((inputForms G).sOut j).eval env) = out.x := by
  have hv := (stepInSlot G).eval_forms (inputVals G inp out) 0 env fun j hj => by
    rw [zero_add]
    exact h j hj
  have hvals : inputVals G inp out = ((stepShape X h8).stateHash inp.prior, out.x, inp.key.light,
      inp.key.refresh, Fin.ofNat Q inp.iteration, inp.z0, inp.zi, out.zNext,
      LaneTwoSlotIVC.kindElem (q := Q) inp.running.schedule.previous,
      Fin.ofNat Q inp.running.schedule.activeDepth,
      Fin.ofNat Q (inp.running.schedule.depths.get (otherKind inp.running.schedule.previous)),
      inp.running.active, inp.running.slots.get (otherKind inp.running.schedule.previous),
      inp.fresh.inst.1, inp.fresh.inst.2, G.parse inp.proof) := rfl
  generalize (stepShape X h8).stateHash inp.prior = hi at hvals ⊢
  rw [hvals] at hv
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

/-- The step circuit's precondition holds on an assignment that holds, on the input columns, the
coordinates of an input and output of the shape's transition that the circuit serves, with
`i + 1 < q` and a cap below `q`. -/
theorem stepOn_pre (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q)
    (G : FoldGadget (stepShape X h8) kind) (inp : Protocols.IVC.Input (stepShape X h8).types)
    (out : Protocols.IVC.Output (stepShape X h8).types)
    (htr : (stepShape X h8).scheme.Transition inp out) (hsucc : inp.iteration + 1 < Q)
    (hkind : inp.iteration = 0 ∨ inp.running.schedule.kind X.cap = kind) (env : Env Q)
    (h : ∀ j < (stepInSlot G).width, env j = (stepInSlot G).coord (inputVals G inp out) j) :
    (stepOn G).Pre (stepInSlot G).width env := by
  have hdep := inputForms_depends G
  obtain ⟨hkey, hit, hz0, hzi, hzN, hprev, hdepth, hidle, hacc, hrest, hcm, hxu, hπ, hsIn, hsOut⟩ :=
    inputForms_eval G inp out env h
  have hitv : ((inputForms G).iter.eval env).val = inp.iteration := by
    rw [hit, Fin.val_ofNat, Nat.mod_eq_of_lt (by omega)]
  have hit0 : (inputForms G).iter.eval env = 0 ↔ inp.iteration = 0 :=
    ⟨fun h => by rw [← hitv, h]; rfl, fun h => Fin.ext (by rw [hitv, h]; rfl)⟩
  have hprior : (stepShape X h8).stateHash ((inputForms G).prior env) =
      (stepShape X h8).stateHash inp.prior := by
    unfold StepIn.prior StepIn.running
    rw [hkey, hitv, hz0, hzi, hprev, hdepth, hidle, hacc, hrest, kindOf_kindElem, Fin.val_ofNat,
      Fin.val_ofNat]
    exact stateHash_arrange (stepShape X h8) inp.key inp.iteration inp.z0 inp.zi inp.running
  have hfold : inp.iteration ≠ 0 → G.Depth ((inputForms G).depth.eval env).val ∧
      ∃ o, (inputForms G).folded env = some o ∧
        (stepShape X h8).stateHash ((inputForms G).next env o) =
          (stepShape X h8).stateHash (inp.next out) := by
    intro h0
    obtain ⟨-, hk, hpk, hle, o, ho, hn⟩ := transition_fold htr h0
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
      exact stateHash_next (stepShape X h8) inp.key (inp.iteration + 1) inp.z0 out.zNext
        inp.running X.cap o
  exact stepFC_pre (stepShape X h8) G hX hdep env (by rw [hitv]; exact hsucc)
    (by rw [hprev]; exact kindElem_bit _)
    (fun h j => (congrFun hzi j).trans
      ((congrFun (transition_base htr (hit0.mp h)).1 j).trans (congrFun hz0 j).symm))
    (fun h => by
      have h0 : inp.iteration ≠ 0 := fun h' => h (hit0.mpr h')
      obtain ⟨hD, o, ho, -⟩ := hfold h0
      refine ⟨hD, ⟨o, ho⟩, fun j => ?_⟩
      exact ((congrFun hxu _).trans (congrFun (transition_fold htr h0).1 j)).trans
        (congrFun hprior j).symm)
    (fun j => (congrFun hsIn j).trans (congrFun hprior j).symm)
    (fun j => by
      refine (congrFun hsOut j).trans ((congrFun (transition_x htr) j).trans (congrFun ?_ j))
      by_cases h0 : inp.iteration = 0
      · refine (congrArg (stepShape X h8).stateHash ?_).symm
        unfold StepIn.next StepIn.runningNext Protocols.IVC.Input.next
        rw [ite_eq_left (hit0.mpr h0), hkey, hitv, hz0, hzN, (transition_base htr h0).2]
      · obtain ⟨-, o, ho, hn⟩ := hfold h0
        unfold StepIn.accNext
        rw [ite_eq_right (fun h => h0 (hit0.mp h)), ho]
        exact hn.symm)

/-- The prover's columns of an input and output of the shape's transition that the circuit serves,
with `i + 1 < q` and a cap below `q`: they keep the input's coordinates and satisfy the circuit's
rows. -/
theorem circuitFill_rows (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q)
    (G : FoldGadget (stepShape X h8) kind) (inp : Protocols.IVC.Input (stepShape X h8).types)
    (out : Protocols.IVC.Output (stepShape X h8).types)
    (htr : (stepShape X h8).scheme.Transition inp out) (hsucc : inp.iteration + 1 < Q)
    (hkind : inp.iteration = 0 ∨ inp.running.schedule.kind X.cap = kind) :
    (∀ c < (stepInSlot G).width,
        circuitFill G inp out c = (stepInSlot G).coord (inputVals G inp out) c) ∧
      RowsHold (circuitFill G inp out) (stepRows G) := by
  obtain ⟨hag, hrows⟩ := (stepOn G).complete _ _
    (stepFC_assumptions (stepShape X h8) G (inputForms_depends G)).1
    (stepOn_pre hX hcap G inp out htr hsucc hkind _ fun _ _ => rfl)
  exact ⟨fun c hc => hag c (Or.inl hc), hrows⟩

variable (X h8) in
/-- Each kind's step circuit is complete for its layout: the prover's assignment of an input and
output of the two-slot augmented transition that the circuit serves, with `i + 1 < q`, has `1` in
column `0`, satisfies the kind's CCS and holds `x` and `h_i` as its public states, for a cap below
`q` and every block whose rows and columns fit with the circuit's, when the kind's lane layout
encodes the prover's assignment of every such step. -/
theorem step_complete (hX : X.sponge = Duplex.v1) (hcap : X.cap < Q)
    (G : ∀ kind, FoldGadget (stepShape X h8) kind)
    (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ)) (kind : CircuitKind)
    (hR : 4 + 4 + (stepRows (G kind)).length + X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + stepEnd (G kind) + X.app.k ≤ 2 ^ ℓz)
    (hE : ∀ inp out, (stepIVC X h8 G lays words).scheme.Transition inp out →
      inp.iteration + 1 < Q → (inp.iteration = 0 ∨ inp.running.schedule.kind X.cap = kind) →
      (stepIVC X h8 G lays words).LaneEncodes kind
        ((stepLayout X h8 G lays words kind).write inp out)) :
    (stepIVC X h8 G lays words).StepComplete kind (stepLayout X h8 G lays words kind) := by
  intro inp out htr hsucc hkind
  have htr₀ := (stepIVC_transition X h8 G lays words inp out).mp htr
  obtain ⟨hIn, hrows⟩ := circuitFill_rows hX hcap (G kind) inp out htr₀ hsucc hkind
  obtain ⟨-, -, -, hzi, hzN, -, -, -, -, -, -, -, -, hsIn, hsOut⟩ :=
    inputForms_eval (G kind) inp out (circuitFill (G kind) inp out) hIn
  have hdep := inputForms_depends (G kind)
  have hA := stepFC_assumptions (stepShape X h8) (G kind) hdep
  have hw8 : 4 + 4 ≤ (stepInSlot (G kind)).width := by
    show 4 + 4 ≤ 4 * 1 + (4 * 1 + _)
    omega
  have hle : (stepInSlot (G kind)).width ≤ stepEnd (G kind) := (stepOn (G kind)).le_next _
  have hFill : ∀ c < stepEnd (G kind),
      stepFill (G kind) inp out c = circuitFill (G kind) inp out c :=
    fun c hc => ite_eq_left hc
  have hcirc : ∀ c < stepEnd (G kind) + X.app.k,
      circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill (G kind) inp out)) c = stepFill (G kind) inp out c :=
    fun c hc => zAt_ccsOf_shift _ (by omega)
  have hagz : ∀ c < stepEnd (G kind), circuitFill (G kind) inp out c =
      circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill (G kind) inp out)) c :=
    fun c hc => ((hcirc c (by omega)).trans (hFill c hc)).symm
  have hz1 : ∀ j < 4 + 4, zAt (ccsOf (ℓ₁ := ℓz) (stepFill (G kind) inp out)) (1 + j) =
      circuitFill (G kind) inp out j :=
    fun j hj => (zAt_ccsOf_pub h8 _ hj).trans (hFill j (by omega))
  have hz0 := zAt_ccsOf_zero h8 (stepFill (G kind) inp out)
  have hrows' := ((stepOn (G kind)).local_rows _ hA.1 _ _ fun i hi => hagz i (by
    rw [stepEnd, (stepOn (G kind)).next_eq]
    exact hi)).mp hrows
  have hziC : (fun j => ((inputForms (G kind)).zi j).eval
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill (G kind) inp out)))) = inp.zi :=
    funext fun j => (hdep.2.2.2.1 j _ _ fun i hi => hagz i (by omega)).symm.trans (congrFun hzi j)
  have hzNC : ∀ j, ((inputForms (G kind)).zNext j).eval
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill (G kind) inp out))) = out.zNext j :=
    fun j => (hdep.2.2.2.2.1 j _ _ fun i hi => hagz i (by omega)).symm.trans (congrFun hzN j)
  have hwit : witnessOf (X := X) (h8 := h8) (G kind)
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill (G kind) inp out))) = inp.witness := by
    funext j
    by_cases hj : j.val < X.zw
    · have hstep := congrFun (witnessOf_step (G kind) inp.zi
        (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill (G kind) inp out)))) ⟨j.val, hj⟩
      exact hstep.trans ((hzNC ⟨j.val, hj⟩).trans (congrFun htr₀.2.1 _))
    · show circuitEnv _ (blockColumn X.zw (stepZiColumn X) (stepEnd (G kind)) (1 + X.zw + j.val)) = _
      have hjk : j.val < X.zw + X.app.k := j.isLt
      rw [blockColumn_own (by omega), hcirc _ (by omega)]
      unfold stepFill
      rw [ite_eq_right (by omega), dite_eq_left (show stepEnd (G kind) +
        (1 + X.zw + j.val - (1 + X.zw + X.zw)) - stepEnd (G kind) < X.app.k by omega)]
      refine congrArg inp.witness (Fin.ext ?_)
      show X.zw + _ = j.val
      omega
  have hblock : RowsHold (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill (G kind) inp out)))
      (X.app.rows.map (Row.place X.app.width
        (blockColumn X.zw (stepZiColumn X) (stepEnd (G kind))))) := by
    refine (X.app.rowsHold_place_iff _
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill (G kind) inp out)))).mpr ?_
    rw [block_zi (G kind)]
    have hv : X.app.valid inp.zi inp.witness := htr₀.1
    rw [← hziC, ← hwit] at hv
    exact hv
  have hcs : (stepIVC X h8 G lays words).cs kind =
      linkedCCS (2 ^ (ℓ₀ + ℓ₁)) 4 (stepBlock (G kind)) (2 ^ ℓz) := by
    cases kind <;> rfl
  refine ⟨fun c hc => by
      show (if c.val = 0 then 1 else _) = 1
      rw [ite_eq_left hc], ?_, funext fun j => ?_, funext fun j => ?_, hE inp out htr hsucc hkind⟩
  · rw [hcs]
    exact (satC_linkedCCS_iff _ hz0 4 _ (by
      simp only [stepBlock, assemble, List.length_append, List.length_map]
      omega)).mpr ⟨fun j hj => by
        rw [zAt_ccsOf_pub h8 _ hj, show 1 + 4 + 4 + j = j + (1 + 4 + 4) by omega,
          zAt_ccsOf_shift _ (by omega)], by
        rw [stepBlock, assemble, rowsHold_append]
        exact ⟨hrows', hblock⟩⟩
  · have hj : j.val < 4 := j.isLt
    show zAt (ccsOf (ℓ₁ := ℓz) (stepFill (G kind) inp out)) (4 + j.val + 1) = out.x j
    rw [show 4 + j.val + 1 = 1 + (4 + j.val) by omega, hz1 _ (by omega)]
    exact (sOut_eval (G kind) _ j).symm.trans (congrFun hsOut j)
  · have hj : j.val < 4 := j.isLt
    refine Eq.trans ?_ (congrFun (stepIVC_stateHash X h8 G lays words _) j).symm
    show zAt (ccsOf (ℓ₁ := ℓz) (stepFill (G kind) inp out)) (j.val + 1) = _
    rw [show j.val + 1 = 1 + j.val by omega, hz1 _ (by omega)]
    exact (sIn_eval (G kind) _ j).symm.trans (congrFun hsIn j)

end ProtogaLattice.Exec.Circuit.TwoSlotStep
