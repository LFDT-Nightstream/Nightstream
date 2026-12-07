import ProtogaLattice.Implementation.Circuits.Gadgets.CompactLayout
import ProtogaLattice.Implementation.Circuits.Gadgets.CompactComplete

/-!
# Soundness and completeness of the assembled compact verifier
-/

namespace ProtogaLattice.Exec.Circuit.CompactLane

open IVC
open Poseidon2 (zAt)
open ProtogaLattice.Exec.CompactLane (project)
open ProtogaLattice.Exec.IVC.CompactLane (compactTypes compactScheme compactStateHash)
local notation "Q" => Params.v1Modulus
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64
set_option maxHeartbeats 2400000
set_option maxRecDepth 20000
attribute [local irreducible] slotFC

variable {ℓz : ℕ} (X : LaneIVC Q 2 64 64 17 6 19 ℓz 4 3 1) (h8 : 4 + 4 < 2 ^ ℓz)

theorem transition_assembled (inp : Protocols.IVC.Input (compactTypes (assembled X h8)))
    (out : Protocols.IVC.Output (compactTypes (assembled X h8))) :
    (compactScheme (assembled X h8)).Transition inp out ↔
      (compactScheme (laneFprimeShape X h8)).Transition inp out := by
  have hv : (compactScheme (assembled X h8)).verify = (compactScheme (laneFprimeShape X h8)).verify := by
    funext key k U u π
    exact congrArg (Option.map fun p : X.types.Running × ℕ => project p.1)
      (laneFsVerify_linkedCCS (ℓz := ℓz) _ X.b X.L X.idx X.bits 4
        (assemble (rowsOf X h8) (laneZiColumn X) (slotEnd X h8) X.app) _ _)
  unfold Protocols.IVC.Scheme.Transition
  rw [hv]
  exact Iff.rfl

theorem inputForms_depends : inputDepends (X := X) (inputForms X) (inputSlot X).width := by
  have h := (inputSlot X).depends 0
  rw [zero_add] at h
  exact ⟨h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.1,
    h.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2, h.1, h.2.1⟩

theorem evalInput_agree {X : LaneIVC Q 2 64 64 17 6 19 ℓz 4 3 1} {inp : Input X} {m : ℕ}
    (h : inputDepends (X := X) inp m) {E env : Env Q} (hag : ∀ i < m, E i = env i) {ω : Fin X.ww → Fin Q} :
    evalInput X inp E ω = evalInput X inp env ω := by
  obtain ⟨hkey, hit, hz0, hzi, _, hU, hcm, hxu, hπ, _, _⟩ := h
  simp only [evalInput, fun j => hkey j _ _ hag, hit _ _ hag, fun j => hz0 j _ _ hag,
    fun j => hzi j _ _ hag, evalCompact_agree 2 hU hag, fun i => rLin_eval_agree (hcm i) hag,
    fun j => hxu j _ _ hag, LStackProof.eval_agree 2 hπ hag]

theorem evalOutput_agree {X : LaneIVC Q 2 64 64 17 6 19 ℓz 4 3 1} {inp : Input X}
    {out : Output X} {m : ℕ} (hi : inp.iter.DependsBelow m) (h : outputDepends (X := X) out m)
    {E env : Env Q} (hag : ∀ i < m, E i = env i) : evalOutput X inp out E = evalOutput X inp out env := by
  obtain ⟨hz,hU,hx⟩ := h
  simp only [evalOutput, hi _ _ hag, fun j => hz j _ _ hag, evalCompact_agree 2 hU hag, fun j => hx j _ _ hag]

theorem basisChange_outside (T : (Fin 3 → Fin Q) → Fin 3 → Fin Q) (z : Env Q) {i : ℕ}
    (hi : i < (inputSlot (laneFprimeShape X h8)).width ∨ slotEnd X h8 ≤ i) :
    basisChange X h8 T z i = z i := by
  rw [slotEnd, (slotOn X h8).next_eq] at hi
  exact KaratsubaBasis.change_outside _ _ hi T z

theorem basisChange_congr (T : (Fin 3 → Fin Q) → Fin 3 → Fin Q) {v w : Env Q}
    (h : ∀ i < slotEnd X h8, v i = w i) :
    ∀ i < slotEnd X h8, basisChange X h8 T v i = basisChange X h8 T w i := by
  rw [slotEnd, (slotOn X h8).next_eq] at h ⊢
  exact KaratsubaBasis.change_congr _ _ _ le_rfl _ h

theorem decode_blockColumn (z : Env Q) (c : ℕ) (hc : 0 < c) :
    decodeSlot X h8 z (blockColumn X.zw (laneZiColumn X) (slotEnd X h8) c) =
      z (blockColumn X.zw (laneZiColumn X) (slotEnd X h8) c) := by
  apply basisChange_outside
  unfold blockColumn
  split
  · left
    have h : laneZiColumn X + X.zw + X.zw ≤ (inputSlot (laneFprimeShape X h8)).width := by
      change 4 + 4 + 4 + 1 + X.zw + X.zw + X.zw ≤
        4 * 1 + (4 * 1 + (4 * 1 + (1 + (X.zw * 1 + (X.zw * 1 + (X.zw * 1 + _))))))
      omega
    omega
  · right; omega

theorem decode_appRows (z : Env Q) :
    RowsHold (decodeSlot X h8 z) (X.app.rows.map (Row.place X.app.width
      (blockColumn X.zw (laneZiColumn X) (slotEnd X h8)))) ↔
    RowsHold z (X.app.rows.map (Row.place X.app.width
      (blockColumn X.zw (laneZiColumn X) (slotEnd X h8)))) := by
  rw [X.app.rowsHold_place_iff, X.app.rowsHold_place_iff]
  have h₁ (j : Fin X.zw) := decode_blockColumn X h8 z (1 + j.val) (by omega)
  have h₂ (j : Fin X.ww) := decode_blockColumn X h8 z (1 + X.zw + j.val) (by omega)
  simp_rw [h₁, h₂]

def witnessOf (E : Env Q) : Fin X.ww → Fin Q :=
  fun j => E (blockColumn X.zw (laneZiColumn X) (slotEnd X h8) (1 + X.zw + j.val))

def slotInputEnv (inp : Protocols.IVC.Input (compactTypes (laneFprimeShape X h8)))
    (out : Protocols.IVC.Output (compactTypes (laneFprimeShape X h8))) : Env Q :=
  (inputSlot (laneFprimeShape X h8)).coord (inputVals (laneFprimeShape X h8) inp
    out.zNext (compactStateHash (laneFprimeShape X h8) inp.prior) out.x)

def slotFill (inp : Protocols.IVC.Input (compactTypes (laneFprimeShape X h8)))
    (out : Protocols.IVC.Output (compactTypes (laneFprimeShape X h8))) : Env Q :=
  fill (slotOps X h8) (slotInputEnv X h8 inp out)

def encodedSlotFill (inp : Protocols.IVC.Input (compactTypes (laneFprimeShape X h8)))
    (out : Protocols.IVC.Output (compactTypes (laneFprimeShape X h8))) : Env Q :=
  fill (encodedSlotOps X h8) (encodeSlot X h8 (slotInputEnv X h8 inp out))

theorem encodedSlotFill_eq (inp : Protocols.IVC.Input (compactTypes (laneFprimeShape X h8)))
    (out : Protocols.IVC.Output (compactTypes (laneFprimeShape X h8))) :
    encodedSlotFill X h8 inp out = encodeSlot X h8 (slotFill X h8 inp out) :=
  KaratsubaBasis.encodedFill _ _ _ _

/-- The prover's circuit columns of a step: `F'`'s, then the block's own from the witness. -/
def stepFill (inp : Protocols.IVC.Input (compactTypes (laneFprimeShape X h8)))
    (out : Protocols.IVC.Output (compactTypes (laneFprimeShape X h8))) : Env Q := fun c =>
  if c < slotEnd X h8 then encodedSlotFill X h8 inp out c else
  if h : c - slotEnd X h8 < X.app.k then
    inp.witness ⟨X.zw + (c - slotEnd X h8), show X.zw + _ < X.zw + X.app.k by omega⟩
  else 0

/-- `F'`'s layout: read the inputs, the application's witness and `F'`'s outputs off the circuit's
columns; write the prover's. -/
def layout : IVC.CompactLane.Layout (assembled X h8) where
  read z := (evalInput (laneFprimeShape X h8) (inputForms (laneFprimeShape X h8)) (decodeSlot X h8 (circuitEnv z))
      (witnessOf X h8 (decodeSlot X h8 (circuitEnv z))),
    evalOutput (laneFprimeShape X h8) (inputForms (laneFprimeShape X h8))
      ((slotOn X h8).main.output (inputSlot (laneFprimeShape X h8)).width)
      (decodeSlot X h8 (circuitEnv z)))
  write inp out := ccsOf (stepFill X h8 inp out)
  read_priv z z' h := by
    have hc : circuitEnv z = circuitEnv z' := funext fun c => by
      show Poseidon2.zAt z (c + (1 + 4 + 4)) = Poseidon2.zAt z' (c + (1 + 4 + 4))
      unfold Poseidon2.zAt
      split_ifs with hlt
      · exact h _ (by
          show decide (0 < c + (1 + 4 + 4) ∧ c + (1 + 4 + 4) ≤ 4 + 4) = false
          simp)
      · rfl
    simp only [hc]

theorem sIn_eval (env : Env Q) (j : Fin 4) :
    ((inputForms (laneFprimeShape X h8)).sIn j).eval env = env j := by
  show (Lin.var (0 + 1 * j.val)).eval env = env j.val
  rw [Lin.eval_var, zero_add, one_mul]

theorem sOut_eval (env : Env Q) (j : Fin 4) :
    ((inputForms (laneFprimeShape X h8)).sOut j).eval env = env (4 + j) := by
  show (Lin.var (0 + 4 * 1 + 1 * j.val)).eval env = env (4 + j.val)
  rw [Lin.eval_var]
  congr 1
  omega

theorem zi_eval (env : Env Q) (j : Fin X.zw) :
    ((inputForms (laneFprimeShape X h8)).zi j).eval env = env (laneZiColumn X + j) := by
  show (Lin.var (0 + 4 * 1 + 4 * 1 + 4 * 1 + 1 + X.zw * 1 + 1 * j.val)).eval env = _
  rw [Lin.eval_var]
  congr 1
  unfold laneZiColumn
  omega

theorem zNext_eval (env : Env Q) (j : Fin X.zw) :
    ((inputForms (laneFprimeShape X h8)).zNext j).eval env =
      env (laneZiColumn X + X.zw + j) := by
  show (Lin.var (0 + 4 * 1 + 4 * 1 + 4 * 1 + 1 + X.zw * 1 + X.zw * 1 + 1 * j.val)).eval env = _
  rw [Lin.eval_var]
  congr 1
  unfold laneZiColumn
  omega

/-- On the block's local columns `1, …, zw`, the assembly reads `F'`'s input `z_i`. -/
theorem block_zi (E : Env Q) :
    (fun j : Fin X.zw =>
        E (blockColumn X.zw (laneZiColumn X) (slotEnd X h8) (1 + j.val))) =
      fun j => ((inputForms (laneFprimeShape X h8)).zi j).eval E := by
  funext j
  rw [zi_eval, blockColumn_state (by omega)]
  congr 1
  omega

/-- The witness's step is `F'`'s input `z_{i+1}`. -/
theorem witnessOf_step (z : Fin X.zw → Fin Q) (E : Env Q) :
    X.F z (witnessOf X h8 E) =
      fun j => ((inputForms (laneFprimeShape X h8)).zNext j).eval E := by
  funext j
  show E (blockColumn X.zw (laneZiColumn X) (slotEnd X h8) (1 + X.zw + j.val)) = _
  rw [zNext_eval, blockColumn_state (by omega)]
  congr 1
  omega


theorem slotOn_assumptions :
    (slotOn X h8).Assumptions (inputSlot (laneFprimeShape X h8)).width ∧
      outputDepends (X := laneFprimeShape X h8)
        ((slotOn X h8).main.output (inputSlot (laneFprimeShape X h8)).width) (slotEnd X h8) := by
  simp only [slotEnd, slotOn]
  exact slotFC_assumptions (laneFprimeShape X h8) fprime_hN Nat.zero_lt_one 6 v1_hk
    (inp := inputForms (laneFprimeShape X h8)) (m := (inputSlot (laneFprimeShape X h8)).width)
    (inputForms_depends (laneFprimeShape X h8))

theorem rowsOf_dependsBelow : ∀ r ∈ rowsOf X h8, r.DependsBelow (slotEnd X h8) := by
  rw [rowsOf, slotEnd, (slotOn X h8).next_eq]
  apply KaratsubaBasis.encoded_depends
  exact (slotOn X h8).rows_depend (inputSlot (laneFprimeShape X h8)).width (slotOn_assumptions X h8).1

theorem fill_spec (hX : X.sponge = Duplex.v1) (hL : X.L = 64)
    (hR : 4 + 4 + (rowsOf X h8).length + X.app.rows.length ≤ 2 ^ 25)
    (hC : 1 + 4 + 4 + slotEnd X h8 + X.app.k ≤ 2 ^ ℓz)
    (inp : Protocols.IVC.Input (compactTypes (laneFprimeShape X h8)))
    (out : Protocols.IVC.Output (compactTypes (laneFprimeShape X h8)))
    (htr₀ : (compactScheme (laneFprimeShape X h8)).Transition inp out) (hsucc : inp.iteration + 1 < Q) :
    (∀ c : Fin (2 ^ ℓz), c.val = 0 → ccsOf (stepFill X h8 inp out) c = 1) ∧
      (assembledCCS X h8).satC (ccsOf (stepFill X h8 inp out)) = true ∧
      (layout X h8).read (ccsOf (stepFill X h8 inp out)) = (inp, out) ∧
      (∀ j : Fin (laneFprimeShape X h8).dk.cs.w,
        zAt (ccsOf (ℓ₁ := ℓz) (stepFill X h8 inp out)) (4 + j.val + 1) = out.x j) ∧
      ∀ j : Fin (laneFprimeShape X h8).dk.cs.w,
        zAt (ccsOf (ℓ₁ := ℓz) (stepFill X h8 inp out)) (j.val + 1) =
          compactStateHash (laneFprimeShape X h8) inp.prior j := by
  have hiG : inp.iteration < Q := by omega
  obtain ⟨hinp, hzN, hsIn, hsOut⟩ := inputForms_eval (laneFprimeShape X h8) inp out.zNext _ _
    _ (fun _ _ => rfl) hiG
  have hdep := inputForms_depends (laneFprimeShape X h8)
  have hA := slotOn_assumptions X h8
  obtain ⟨hag, hrows⟩ := slotFC_complete (laneFprimeShape X h8) fprime_hN Nat.zero_lt_one 6 v1_hk
    hX (by decide) (by decide) hL hdep _ out inp.witness (by rw [hinp]; exact htr₀) hzN
    (by rw [hsIn, hinp]) hsOut
  have hE : ∀ c < (inputSlot (laneFprimeShape X h8)).width, slotFill X h8 inp out c =
      (inputSlot (laneFprimeShape X h8)).coord (inputVals (laneFprimeShape X h8) inp
        out.zNext (compactStateHash (laneFprimeShape X h8) inp.prior) out.x) c :=
    fun c hc => hag c (Or.inl hc)
  have hw8 : 4 + 4 ≤ (inputSlot (laneFprimeShape X h8)).width := by
    show 4 + 4 ≤ 4 * 1 + (4 * 1 + _); omega
  have hle : (inputSlot (laneFprimeShape X h8)).width ≤ slotEnd X h8 :=
    (slotOn X h8).le_next (inputSlot (laneFprimeShape X h8)).width
  have hFill : ∀ c < slotEnd X h8,
      stepFill X h8 inp out c = encodeSlot X h8 (slotFill X h8 inp out) c :=
    fun c hc => (ite_eq_left hc).trans (congrFun (encodedSlotFill_eq X h8 inp out) c)
  let Z := circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill X h8 inp out))
  have hcirc : ∀ c < slotEnd X h8 + X.app.k, Z c = stepFill X h8 inp out c :=
    fun c hc => zAt_ccsOf_shift _ (by omega)
  have hagz : ∀ c < slotEnd X h8, slotFill X h8 inp out c = decodeSlot X h8 Z c := by
    have hh := basisChange_congr X h8 (KaratsubaBasis.backward 2)
      (v := Z) (w := encodeSlot X h8 (slotFill X h8 inp out))
      (fun c hc => (hcirc c (by omega)).trans (hFill c hc))
    intro c hc
    exact (hh c hc).trans (congrFun (KaratsubaBasis.backEnc _ _ _) c) |>.symm
  have hz1 : ∀ j < 4 + 4, zAt (ccsOf (ℓ₁ := ℓz) (stepFill X h8 inp out)) (1 + j) =
      slotFill X h8 inp out j :=
    fun j hj => (zAt_ccsOf_pub h8 _ hj).trans ((hFill j (by omega)).trans
      (basisChange_outside X h8 _ _ (Or.inl (by omega))))
  have hz0 := zAt_ccsOf_zero h8 (stepFill X h8 inp out)
  have hrows' := ((slotOn X h8).local_rows (inputSlot (laneFprimeShape X h8)).width hA.1
    (slotFill X h8 inp out) (decodeSlot X h8 Z)
    fun i hi => hagz i (by
      rw [slotEnd, (slotOn X h8).next_eq]
      exact hi)).mp hrows
  have hreadF : evalInput (laneFprimeShape X h8) (inputForms (laneFprimeShape X h8)) (slotFill X h8 inp out)
      inp.witness = inp := by
    rw [evalInput_agree hdep hE, hinp]
  have hreadC : evalInput (laneFprimeShape X h8) (inputForms (laneFprimeShape X h8))
      (decodeSlot X h8 Z) inp.witness = inp := by
    rw [← evalInput_agree hdep fun i hi => hagz i (by omega), hreadF]
  have hwit : witnessOf X h8
      (decodeSlot X h8 Z) = inp.witness := by
    funext j
    by_cases hj : j.val < X.zw
    · have hstep := congrFun (witnessOf_step X h8 inp.zi
        (decodeSlot X h8 Z)) ⟨j.val, hj⟩
      have hzv : ((inputForms (laneFprimeShape X h8)).zNext ⟨j.val, hj⟩).eval
          (decodeSlot X h8 Z) =
            out.zNext ⟨j.val, hj⟩ := by
        rw [← hdep.2.2.2.2.1 ⟨j.val, hj⟩ _ _ fun i hi => hagz i (by omega),
          hdep.2.2.2.2.1 ⟨j.val, hj⟩ _ _ hE]
        exact congrFun hzN _
      exact hstep.trans (hzv.trans (congrFun htr₀.2.1 _))
    · show decodeSlot X h8 Z
        (blockColumn X.zw (laneZiColumn X) (slotEnd X h8) (1 + X.zw + j.val)) = _
      have hjk : j.val < X.zw + X.app.k := j.isLt
      rw [decode_blockColumn X h8 Z _ (by omega), blockColumn_own (by omega), hcirc _ (by omega)]
      unfold stepFill
      rw [ite_eq_right (by omega), dite_eq_left (show slotEnd X h8 +
        (1 + X.zw + j.val - (1 + X.zw + X.zw)) - slotEnd X h8 < X.app.k by omega)]
      refine congrArg inp.witness (Fin.ext ?_)
      show X.zw + _ = j.val
      omega
  have hblock : RowsHold (decodeSlot X h8 Z)
      (X.app.rows.map (Row.place X.app.width
        (blockColumn X.zw (laneZiColumn X) (slotEnd X h8)))) := by
    refine (X.app.rowsHold_place_iff _
      (decodeSlot X h8 Z)).mpr ?_
    rw [block_zi X h8]
    have hzi : (fun j => ((inputForms (laneFprimeShape X h8)).zi j).eval
        (decodeSlot X h8 Z)) = inp.zi :=
      congrArg Protocols.IVC.Input.zi hreadC
    have hv : X.app.valid inp.zi inp.witness := htr₀.1
    rw [← hzi, ← hwit] at hv
    exact hv
  have hread₂ : evalOutput (laneFprimeShape X h8) (inputForms (laneFprimeShape X h8)) ((slotOn X h8).main.output
      (inputSlot (laneFprimeShape X h8)).width)
        (decodeSlot X h8 Z) = out := by
    refine (evalOutput_agree (hdep.2.1.mono hle) hA.2 fun i hi => hagz i hi).symm.trans ?_
    have hspec := (slotOn X h8).sound (inputSlot (laneFprimeShape X h8)).width (slotFill X h8 inp out) hA.1 hrows
    have h := (slotFC_sound (laneFprimeShape X h8) fprime_hN Nat.zero_lt_one 6 v1_hk
      hX (by decide) (by decide) hL (inputForms (laneFprimeShape X h8))
      (inputSlot (laneFprimeShape X h8)).width (slotFill X h8 inp out) hspec inp.witness
      (by rw [hreadF]; exact htr₀.1)
      (by
        rw [hreadF]
        refine (htr₀.2.1.symm.trans hzN.symm).trans (funext fun j => ?_)
        exact (hdep.2.2.2.2.1 j _ _ hE).symm)).1
    rw [hreadF] at h
    exact (compactScheme (laneFprimeShape X h8)).transition_unique h htr₀
  refine ⟨fun c hc => by
      show (if c.val = 0 then 1 else _) = 1
      rw [ite_eq_left hc],
    (satC_linkedCCS_iff _ hz0 4 _ (by
      simp only [assemble, List.length_append, List.length_map]
      omega)).mpr ⟨fun j hj => by
        rw [zAt_ccsOf_pub h8 _ hj, show 1 + 4 + 4 + j = j + (1 + 4 + 4) by omega,
          zAt_ccsOf_shift _ (by omega)], by
        rw [assemble, rowsHold_append]
        constructor
        · rw [rowsOf, encodedSlotOps, KaratsubaBasis.encodedOps, KaratsubaBasis.rewriteRows,
            KaratsubaBasis.rows_iff]
          exact hrows'
        · exact (decode_appRows X h8 Z).mp hblock⟩,
    Prod.ext (by
      show evalInput (laneFprimeShape X h8) (inputForms (laneFprimeShape X h8))
        (decodeSlot X h8 Z)
        (witnessOf X h8
          (decodeSlot X h8 Z)) = inp
      rw [hwit]
      exact hreadC) hread₂, fun j => ?_, fun j => ?_⟩
  · have hj : j.val < 4 := j.isLt
    rw [show 4 + j.val + 1 = 1 + (4 + j.val) by omega, hz1 _ (by omega), hE _ (by omega)]
    exact (sOut_eval X h8 _ j).symm.trans (congrFun hsOut j)
  · have hj : j.val < 4 := j.isLt
    rw [show j.val + 1 = 1 + j.val by omega, hz1 _ (by omega), hE _ (by omega)]
    exact (sIn_eval X h8 _ j).symm.trans (congrFun hsIn j)

/-- `F'` is sound for its layout: an assignment with `1` in column `0` that satisfies the
assembled CCS reads as an input and output of the augmented transition, with its public columns
`h_i` and `x` and `i + 1 < q`, for every block whose rows fit with `F'`'s. -/
theorem assembledSound (hX : X.sponge = Duplex.v1) (hL : X.L = 64)
    (hR : 4 + 4 + (rowsOf X h8).length + X.app.rows.length ≤ 2 ^ 25) :
    IVC.CompactLane.FPrimeSound (assembled X h8) (layout X h8) := by
  intro z hz1 hsat
  have hz : zAt z 0 = 1 := by
    have h0 : 0 < 2 ^ ℓz := by omega
    rw [zAt, dite_eq_left h0]
    exact hz1 _ rfl
  obtain ⟨hlink, hrows⟩ := (satC_linkedCCS_iff z hz 4 _ (by
    simp only [assemble, List.length_append, List.length_map]
    omega)).mp hsat
  rw [assemble, rowsHold_append] at hrows
  have hslot := hrows.1
  rw [rowsOf, encodedSlotOps, KaratsubaBasis.encodedOps, KaratsubaBasis.rewriteRows, KaratsubaBasis.rows_iff] at hslot
  have happ := (decode_appRows X h8 (circuitEnv z)).mpr hrows.2
  have hA := (slotOn_assumptions X h8).1
  have hspec := (slotOn X h8).sound (inputSlot (laneFprimeShape X h8)).width (decodeSlot X h8 (circuitEnv z)) hA hslot
  have hval := (X.app.rowsHold_place_iff _ (decodeSlot X h8 (circuitEnv z))).mp happ
  rw [block_zi X h8] at hval
  obtain ⟨htr, hsIn, hsOut, hit⟩ := slotFC_sound (laneFprimeShape X h8) fprime_hN Nat.zero_lt_one 6 v1_hk
    hX (by decide) (by decide) hL (inputForms (laneFprimeShape X h8))
    (inputSlot (laneFprimeShape X h8)).width (decodeSlot X h8 (circuitEnv z)) hspec (witnessOf X h8 (decodeSlot X h8 (circuitEnv z))) hval
    (witnessOf_step X h8 _ _)
  refine ⟨(transition_assembled X h8 _ _).mpr htr, funext fun j => ?_,
    funext fun j => ?_, hit⟩
  · have hj : j.val < 4 := j.isLt
    refine Eq.trans ?_ (congrFun hsOut j)
    refine Eq.trans ?_ (sOut_eval X h8 (decodeSlot X h8 (circuitEnv z)) j).symm
    rw [show decodeSlot X h8 (circuitEnv z) (4 + j.val) = circuitEnv z (4 + j.val) from
      basisChange_outside X h8 _ _ (Or.inl (by change _ < 4 * 1 + (4 * 1 + _); omega))]
    show zAt z (4 + j.val + 1) = zAt z (4 + j.val + (1 + 4 + 4))
    rw [show 4 + j.val + 1 = 1 + (4 + j.val) by omega, hlink _ (by omega),
      Nat.add_comm (4 + j.val)]
  · have hj : j.val < 4 := j.isLt
    refine Eq.trans ?_ (congrFun hsIn j)
    refine Eq.trans ?_ (sIn_eval X h8 (decodeSlot X h8 (circuitEnv z)) j).symm
    rw [show decodeSlot X h8 (circuitEnv z) j.val = circuitEnv z j.val from
      basisChange_outside X h8 _ _ (Or.inl (by change _ < 4 * 1 + _; omega))]
    show zAt z (j.val + 1) = zAt z (j.val + (1 + 4 + 4))
    rw [show j.val + 1 = 1 + j.val by omega, hlink _ (by omega), Nat.add_comm j.val]

def Fits (B : Block Q 4) (spans : List Span) : Prop :=
  firstRow + B.rows.length ≤ 2 ^ 25 ∧ firstColumn + B.k ≤ 2 ^ ℓz ∧
    spans.length = B.k ∧ spanElements 64 41 firstColumn spans ≤ 2 ^ 19

theorem spanEncodes (seed : List UInt8) (B : Block Q 4) (spans : List Span)
    (hB : Fits (ℓz := ℓz) B spans) (hS : B.FitsSpans spans)
    (inp : Protocols.IVC.Input (compactTypes (assembled (base h8 seed B spans) h8)))
    (out : Protocols.IVC.Output (compactTypes (assembled (base h8 seed B spans) h8)))
    (htr : (compactScheme (assembled (base h8 seed B spans) h8)).Transition inp out) :
    (assembled (base h8 seed B spans) h8).LaneEncodes
      ((layout (base h8 seed B spans) h8).write inp out) := by
  obtain ⟨-, -, hlen, hel⟩ := hB
  have hend : slotEnd (base h8 seed B spans) h8 = 91763 := by
    have := firstColumn_eq (base h8 seed B spans) h8 rfl rfl
    unfold firstColumn at this
    omega
  have hval : ∀ c : Fin (2 ^ ℓz), 9 ≤ c.val →
      (layout (base h8 seed B spans) h8).write inp out c =
        stepFill (base h8 seed B spans) h8 inp out (c.val - 9) := by
    intro c hc
    show ccsOf _ c = _
    unfold ccsOf
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
  have hk : (base h8 seed B spans).app.k = B.k := rfl
  have hpast : ∀ n, 91772 + B.k ≤ n →
      stepFill (base h8 seed B spans) h8 inp out (n - 9) = 0 := by
    intro n hn
    have e1 : ¬ n - 9 < slotEnd (base h8 seed B spans) h8 := by omega
    have e2 : ¬ n - 9 - slotEnd (base h8 seed B spans) h8 <
        (base h8 seed B spans).app.k := by rw [hk]; omega
    unfold stepFill
    rw [ite_eq_right e1, dite_eq_right e2]
  have hown : ∀ j (hj : j < B.k),
      stepFill (base h8 seed B spans) h8 inp out (91772 + j - 9) =
        inp.witness ⟨4 + j, by show 4 + j < 4 + B.k; omega⟩ := by
    intro j hj
    have e : 91772 + j - 9 - slotEnd (base h8 seed B spans) h8 = j := by
      omega
    have e1 : ¬ 91772 + j - 9 < slotEnd (base h8 seed B spans) h8 := by omega
    have e2 : 91772 + j - 9 - slotEnd (base h8 seed B spans) h8 <
        (base h8 seed B spans).app.k := by rw [hk, e]; exact hj
    unfold stepFill
    rw [ite_eq_right e1, dite_eq_left e2]
    simp only [e]
    rfl
  have hlay : (assembled (base h8 seed B spans) h8).lay =
      spanLayoutC ℓz (2 ^ 19) 64 41 firstColumn spans := rfl
  unfold LaneIVC.LaneEncodes
  rw [hlay]
  refine ⟨fun c hc hp => ?_, fun c hw => ?_⟩
  · by_cases hw : 1 ≤ (spanLayoutC ℓz (2 ^ 19) 64 41 firstColumn spans).span.width c
    · exact Or.inl hw
    right
    have hp' : decide (0 < (binEquiv ℓz c : ℕ) ∧ (binEquiv ℓz c : ℕ) ≤ 4 + 4) = false := hp
    have h0 : (binEquiv ℓz c : ℕ) ≠ 0 := fun h => hc ((binEquiv_eq_zero_iff ℓz c).mp h)
    simp only [decide_eq_false_iff_not, not_and, not_le] at hp'
    have h9 : 9 ≤ (binEquiv ℓz c : ℕ) := by have := hp' (by omega); omega
    have hn : 91772 + B.k ≤ binEquiv ℓz c := by
      by_contra hlt
      exact hw (spanLayoutC_width_pos hc (by norm_num)
        (by rw [hlen]; unfold firstColumn; omega) hel)
    rw [hval _ h9, hpast _ hn]
  · rcases spanLayoutC_width hw with h41 | ⟨hh, hs, h1⟩
    · rw [h41]
      exact abs_centre_le_balReach41 _
    · rw [h1]
      unfold firstColumn at hh hs
      have hj : (binEquiv ℓz c : ℕ) - 91772 < B.k := by
        rw [← hlen]
        exact (List.getElem?_eq_some_iff.mp hs).1
      rw [hval _ (by omega), show (binEquiv ℓz c : ℕ) - 9 =
        91772 + ((binEquiv ℓz c : ℕ) - 91772) - 9 by omega, hown _ hj]
      have hb1 : balReach 3 1 1 = 1 := by simp [balReach]
      rw [hb1]
      exact hS inp.zi inp.witness htr.1 _ hj hs

theorem sound (seed : List UInt8) (B : Block Q 4) (spans : List Span) (hB : Fits (ℓz := ℓz) B spans) :
    IVC.CompactLane.FPrimeSound (assembled (base h8 seed B spans) h8) (layout (base h8 seed B spans) h8) := by
  apply assembledSound (base h8 seed B spans) h8 rfl rfl
  rw [show 4 + 4 = 8 from rfl, firstRow_eq _ _ rfl rfl]
  exact hB.1

def FPrimeComplete (L : IVC.CompactLane.Layout X) : Prop :=
  ∀ inp out, (compactScheme X).Transition inp out → inp.iteration + 1 < Q →
      (∀ j : Fin (2 ^ ℓz), j.val = 0 → L.write inp out j = 1) ∧
      X.dk.cs.satC (L.write inp out) = true ∧ L.read (L.write inp out) = (inp, out) ∧
      X.dk.cs.outOf (L.write inp out) = out.x ∧
      X.dk.cs.inOf (L.write inp out) = compactStateHash X inp.prior ∧ X.LaneEncodes (L.write inp out)

theorem complete (seed : List UInt8) (B : Block Q 4) (spans : List Span)
    (hB : Fits (ℓz := ℓz) B spans) (hS : B.FitsSpans spans) :
    FPrimeComplete (assembled (base h8 seed B spans) h8) (layout (base h8 seed B spans) h8) := by
  let X := base h8 seed B spans
  intro inp out htr hi
  obtain ⟨h1, h2, h3, h4, h5⟩ := fill_spec X h8 rfl rfl (by
    rw [show 4 + 4 = 8 from rfl, firstRow_eq _ _ rfl rfl]; exact hB.1) (by
    rw [firstColumn_eq _ _ rfl rfl]; exact hB.2.1) inp out ((transition_assembled X h8 inp out).mp htr) hi
  exact ⟨h1, h2, h3, funext h4, funext h5, spanEncodes h8 seed B spans hB hS inp out htr⟩

end ProtogaLattice.Exec.Circuit.CompactLane
