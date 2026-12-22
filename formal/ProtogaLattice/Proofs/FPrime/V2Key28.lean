import ProtogaLattice.Proofs.FPrime.Key28Size
import ProtogaLattice.Proofs.FPrime.SamplerComplete

/-! # Assembly and encoding of the rank-16 augmented circuit -/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Exec.IVC
open Poseidon2 (zAt)

local notation "Q" => Params.v1Modulus
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1

def v2Key28LaneFirstRow : ℕ := 94428
def v2Key28LaneFirstColumn : ℕ := 97927

def radixSpanLayoutC (ℓz : ℕ) (spans : List Span) :=
  spanLayoutC ℓz (2 ^ 18) 64 23 v2Key28LaneFirstColumn spans

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

def v2Key28LaneBase (seed : List UInt8) (B : Block Q 4) (spans : List Span) : Key28Shape ℓz where
  sponge := Duplex.v1
  params := Params.v2Key28.words
  dk := ⟨seed, linkedCCS (2 ^ (6 + 18)) 4 [] (2 ^ ℓz), h8⟩
  lay := radixSpanLayoutC ℓz spans
  layWords := spanWords v2Key28LaneFirstColumn spans
  b := 4
  L := 64
  T := 27
  idx := binEquiv 6
  bits := Protocols.binBits (by decide : 4 + 2 ≤ 2 ^ 3)
  zw := 4
  app := B

def V2Key28LaneFits {ℓz : ℕ} (_ : 4 + 4 < 2 ^ ℓz) (B : Block Q 4) (spans : List Span) : Prop :=
  v2Key28LaneFirstRow + B.rows.length ≤ 2 ^ 24 ∧
  v2Key28LaneFirstColumn + B.k ≤ 2 ^ ℓz ∧ spans.length = B.k ∧
  spanElements 64 23 v2Key28LaneFirstColumn spans ≤ 2 ^ 18

theorem v2Key28_chainApp_fits (h17 : 17 ≤ ℓz) :
    V2Key28LaneFits h8 chainApp.block chainApp.block.fields := by
  unfold V2Key28LaneFits
  rw [Block.length_fields, Block.fields, chainApp_block_sized.1, chainApp_block_sized.2]
  refine ⟨by decide, le_trans (by decide) (Nat.pow_le_pow_right (by decide) h17), rfl, ?_⟩
  rw [spanElements, spanLanes, List.count_replicate, List.count_replicate]
  decide

namespace Key28

abbrev Advice := Fin 4 → Fin 1 → Fin Q

variable (X : Key28Shape ℓz)

def onInputs := circuit X (laneInputForms X)
def lastCol := (program X (laneInputForms X)).next (slot X).width
def assembled : Key28Shape ℓz :=
  X.withCCS X.dk.seed (linkedCCS (2 ^ (6 + 18)) 4
    (assemble (rows (ops X)) (laneZiColumn X) (lastCol X) X.app) (2 ^ ℓz)) h8

theorem ops_eq : ops X = (onInputs X).main.ops (slot X).width := by
  rw [ops, program_eq, onInputs]

theorem lastCol_eq : lastCol X = (onInputs X).main.next (slot X).width := by
  rw [lastCol, program_eq, onInputs]

theorem depends :
    (onInputs X).Assumptions (slot X).width ∧
      ((onInputs X).main.output (slot X).width).DependsBelow (lastCol X) := by
  rw [lastCol_eq, onInputs, circuit_eq]
  have h := (slot X).depends 0
  rw [zero_add] at h
  exact v2SamplerT27B8.fPrime_depends X (aux X) 6 v1_hk h.2
    ((laneInputForms_depends X).mono (Nat.le_add_right _ _))

def witnessOf (E : Env Q) : Fin X.ww → Fin Q :=
  fun j => E (blockColumn X.zw (laneZiColumn X) (lastCol X) (1 + X.zw + j.val))

def read (env : Env Q) : Protocols.IVC.Input X.types × Protocols.IVC.Output X.types :=
  ((laneInputForms X).eval env (witnessOf X env), ((onInputs X).main.output (slot X).width).eval env)

def adviceAt (env : Env Q) : Advice := fun i j => (aux X i j).eval env

theorem transition (hX : X.sponge = Duplex.v1) (hL : X.L = 2 ^ 6) (env : Env Q)
    (h : (onInputs X).Spec (slot X).width env)
    (hv : X.valid (read X env).1.zi (witnessOf X env))
    (hf : X.F (read X env).1.zi (witnessOf X env) = fun j => ((laneInputForms X).zNext j).eval env) :
    (v2SamplerT27B8.scheme X (adviceAt X env)).Transition (read X env).1 (read X env).2 ∧
      (fun j => ((laneInputForms X).sIn j).eval env) = X.stateHash (read X env).1.prior ∧
      (fun j => ((laneInputForms X).sOut j).eval env) = (read X env).2.x ∧
      (read X env).1.iteration + 1 < Q := by
  unfold read at *
  unfold onInputs at *
  rw [circuit_eq] at h ⊢
  exact v2SamplerT27B8.transition X (aux X) 6 v1_hk hX le_rfl hL _ _ env h (witnessOf X env) hv hf

def initial (a : Advice) (inp : Protocols.IVC.Input X.types) (out : Protocols.IVC.Output X.types) : Env Q :=
  (slot X).coord (laneInputVals X inp out.zNext (X.stateHash inp.prior) out.x, a)

def Honest (a : Advice) (inp : Protocols.IVC.Input X.types) (out : Protocols.IVC.Output X.types) : Prop :=
  v2SamplerT27B8.HonestInput X (aux X) (laneInputForms X) (initial X a inp out)

theorem nonce_read {α β : Type} (sl : Slot α β) (values : α) (a : Advice) :
    let both := sl.pair ((linSlot.vec 1).vec 4)
    v2SamplerT27B8.readAdvice (both.forms 0).2 (both.coord (values, a)) = a := by
  let both := sl.pair ((linSlot.vec 1).vec 4)
  have he := both.eval_forms (values, a) 0 (both.coord (values, a)) fun j _ => by rw [zero_add]
  exact congrArg Prod.snd he

set_option maxRecDepth 20000 in
set_option maxHeartbeats 400000 in
theorem pre_from_eval (hX : X.sponge = Duplex.v1) (hL : X.L = 2 ^ 6)
    (a : Advice) (inp : Protocols.IVC.Input X.types) (out : Protocols.IVC.Output X.types)
    (E : Env Q) (had : v2SamplerT27B8.AuxBelow (aux X) (slot X).width)
    (hon : v2SamplerT27B8.HonestInput X (aux X) (laneInputForms X) E)
    (hin : (laneInputForms X).eval E inp.witness = inp)
    (ha : v2SamplerT27B8.readAdvice (aux X) E = a)
    (hn : (fun j => ((laneInputForms X).zNext j).eval E) = out.zNext)
    (hs : (fun j => ((laneInputForms X).sIn j).eval E) = X.stateHash inp.prior)
    (ho : (fun j => ((laneInputForms X).sOut j).eval E) = out.x)
    (htr : (v2SamplerT27B8.scheme X a).Transition inp out) :
    (onInputs X).Pre (slot X).width E := by
  unfold onInputs
  rw [circuit_eq]
  refine v2SamplerT27B8.fPrime_pre X (aux X) 6 v1_hk hX le_rfl hL had
    ((laneInputForms_depends X).mono (Nat.le_add_right _ _)) E out inp.witness hon ?_ hn ?_ ho
  · rw [hin, ha]
    exact htr
  · rw [hin]
    exact hs

theorem first_read {α β : Type} (sl : Slot α β) (values : α) (a : Advice) :
    ∀ j < sl.width, (sl.pair ((linSlot.vec 1).vec 4)).coord (values, a) j = sl.coord values j :=
  fun _ hj => ite_eq_left hj

set_option maxRecDepth 20000 in
set_option maxHeartbeats 400000 in
theorem pre_with_slots (hX : X.sponge = Duplex.v1) (hL : X.L = 2 ^ 6)
    (a : Advice) (inp : Protocols.IVC.Input X.types) (out : Protocols.IVC.Output X.types)
    (htr : (v2SamplerT27B8.scheme X a).Transition inp out)
    (hi : inp.iteration < Q) (E : Env Q)
    (hE : ∀ j < (laneInSlot X).width, E j = (laneInSlot X).coord
      (laneInputVals X inp out.zNext (X.stateHash inp.prior) out.x) j)
    (ha : v2SamplerT27B8.readAdvice (aux X) E = a)
    (hon : v2SamplerT27B8.HonestInput X (aux X) (laneInputForms X) E) :
    (onInputs X).Pre (slot X).width E := by
  have h := (slot X).depends 0
  rw [zero_add] at h
  have he := laneInputForms_eval X inp out.zNext (X.stateHash inp.prior) out.x E hE hi
  exact pre_from_eval X hX hL a inp out E h.2 hon he.1 ha he.2.1 he.2.2.1 he.2.2.2 htr

set_option maxRecDepth 20000 in
set_option maxHeartbeats 400000 in
theorem pre (hX : X.sponge = Duplex.v1) (hL : X.L = 2 ^ 6)
    (a : Advice) (inp : Protocols.IVC.Input X.types) (out : Protocols.IVC.Output X.types)
    (htr : (v2SamplerT27B8.scheme X a).Transition inp out)
    (hi : inp.iteration < Q) (hon : Honest X a inp out) :
    (onInputs X).Pre (slot X).width (initial X a inp out) := by
  exact pre_with_slots X hX hL a inp out htr hi (initial X a inp out)
    (first_read (laneInSlot X) (laneInputVals X inp out.zNext (X.stateHash inp.prior) out.x) a)
    (nonce_read (laneInSlot X) (laneInputVals X inp out.zNext (X.stateHash inp.prior) out.x) a) hon

def stepFill (a : Advice) (inp : Protocols.IVC.Input X.types) (out : Protocols.IVC.Output X.types) :
    Env Q := fun c =>
  if c < lastCol X then fill (ops X) (initial X a inp out) c else
  if h : c - lastCol X < X.app.k then
    inp.witness ⟨X.zw + (c - lastCol X), show X.zw + _ < X.zw + X.app.k by omega⟩
  else 0

def write (a : Advice) (inp : Protocols.IVC.Input X.types) (out : Protocols.IVC.Output X.types) :
    Fin (2 ^ ℓz) → Fin Q := ccsOf (stepFill X a inp out)

variable (seed : List UInt8) (B : Block Q 4) (spans : List Span)

local notation "Y" => v2Key28LaneBase h8 seed B spans

set_option maxRecDepth 20000 in
theorem dimensions :
    (slot Y).width = 3701 ∧ (rows (ops Y)).length = 94420 ∧ lastCol Y = 97918 := by
  have h := sized Y rfl rfl rfl (laneInputForms Y)
  have hw : (slot Y).width = 3701 := by
    simp only [slot, laneInSlot, laneAccSlot, proofSlot, Slot.pair, Slot.vec, Slot.map, linSlot,
      rSlot, eSlot, show (Y).dk.cs.w = 4 from rfl, show (Y).zw = 4 from rfl,
      show (Y).b = 4 from rfl, show (Y).dk.cs.degree = 7 from rfl]
    rfl
  rw [ops_eq, lastCol_eq, onInputs]
  refine ⟨hw, h.rows _, ?_⟩
  rw [h.next, hw]

theorem block_zi (E : Env Q) :
    (fun j : Fin (Y).zw => E (blockColumn (Y).zw (laneZiColumn Y) (lastCol Y) (1 + j.val))) =
      fun j => ((laneInputForms Y).zi j).eval E := by
  funext j
  have hz : ((laneInputForms Y).zi j).eval E = E (laneZiColumn Y + j) := laneZi_eval Y h8 E j
  rw [hz, blockColumn_state (by omega)]
  congr 1
  omega

theorem witness_step (z : Fin (Y).zw → Fin Q) (E : Env Q) :
    (Y).F z (witnessOf Y E) = fun j => ((laneInputForms Y).zNext j).eval E := by
  funext j
  show E (blockColumn (Y).zw (laneZiColumn Y) (lastCol Y) (1 + (Y).zw + j.val)) = _
  have hz : ((laneInputForms Y).zNext j).eval E = E (laneZiColumn Y + (Y).zw + j) :=
    laneZNext_eval Y h8 E j
  rw [hz, blockColumn_state (by omega)]
  congr 1
  omega

end Key28

open Key28
variable (seed : List UInt8) (B : Block Q 4) (spans : List Span)
local notation "Y" => v2Key28LaneBase h8 seed B spans

set_option maxRecDepth 20000 in
set_option maxHeartbeats 900000 in
theorem v2Key28_fprime_sound (fits : V2Key28LaneFits h8 B spans)
    (z : Fin (2 ^ ℓz) → Fin Q) (hz1 : ∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1)
    (hsat : (assembled h8 Y).dk.cs.satC z = true) :
    let step := read Y (circuitEnv z)
    (v2SamplerT27B8.scheme Y (adviceAt Y (circuitEnv z))).Transition step.1 step.2 ∧
      (assembled h8 Y).dk.cs.outOf z = step.2.x ∧
      (assembled h8 Y).dk.cs.inOf z = (Y).stateHash step.1.prior ∧ step.1.iteration + 1 < Q := by
  have hR : 4 + 4 + (rows (ops Y)).length + (Y).app.rows.length ≤ 2 ^ (6 + 18) := by
    rw [(dimensions h8 seed B spans).2.1]
    exact fits.1
  have hz : zAt z 0 = 1 := by
    have h0 : 0 < 2 ^ ℓz := by omega
    rw [zAt, dite_eq_left h0]
    exact hz1 _ rfl
  obtain ⟨hlink, hrows⟩ := (satC_linkedCCS_iff z hz 4 _ (by
    simp only [assemble, List.length_append, List.length_map]
    omega)).mp hsat
  rw [assemble, rowsHold_append, ops_eq] at hrows

  have hspec := (onInputs Y).sound _ (circuitEnv z) (depends Y).1 hrows.1
  have hval := ((Y).app.rowsHold_place_iff _ (circuitEnv z)).mp hrows.2
  rw [block_zi h8 seed B spans] at hval
  obtain ⟨htr, hsIn, hsOut, hit⟩ := transition Y rfl rfl (circuitEnv z) hspec hval
    (witness_step h8 seed B spans _ _)
  refine ⟨htr, funext fun j => ?_, funext fun j => ?_, hit⟩
  · have hj : j.val < 4 := j.isLt
    refine Eq.trans ?_ (congrFun hsOut j)
    refine Eq.trans ?_ (laneSOut_eval Y h8 (circuitEnv z) j).symm
    show zAt z (4 + j.val + 1) = zAt z (4 + j.val + (1 + 4 + 4))
    rw [show 4 + j.val + 1 = 1 + (4 + j.val) by omega, hlink _ (by omega),
      Nat.add_comm (4 + j.val)]
  · have hj : j.val < 4 := j.isLt
    refine Eq.trans ?_ (congrFun hsIn j)
    refine Eq.trans ?_ (laneSIn_eval Y h8 (circuitEnv z) j).symm
    show zAt z (j.val + 1) = zAt z (j.val + (1 + 4 + 4))
    rw [show j.val + 1 = 1 + j.val by omega, hlink _ (by omega), Nat.add_comm j.val]

set_option maxRecDepth 20000 in
theorem v2Key28_fprime_encodes (fits : V2Key28LaneFits h8 B spans)
    (a : Advice) (inp : Protocols.IVC.Input (Y).types) (out : Protocols.IVC.Output (Y).types)
    (htr₀ : (v2SamplerT27B8.scheme Y a).Transition inp out)
    (hsucc : inp.iteration + 1 < Q)
    (hon : Honest Y a inp out) :
    (assembled h8 Y).dk.cs.satC (write Y a inp out) = true ∧
    (assembled h8 Y).dk.cs.outOf (write Y a inp out) = out.x := by
  have hR : 4 + 4 + (rows (ops Y)).length + (Y).app.rows.length ≤ 2 ^ (6 + 18) := by
    rw [(dimensions h8 seed B spans).2.1]
    exact fits.1
  have hC : 1 + 4 + 4 + lastCol Y + (Y).app.k ≤ 2 ^ ℓz := by
    rw [(dimensions h8 seed B spans).2.2]
    exact fits.2.1
  have hiG : inp.iteration < Q := by omega
  have hdep := laneInputForms_depends Y
  have hA := depends Y
  obtain ⟨hag, hrows⟩ := (onInputs Y).complete _ _ hA.1
    (pre Y rfl rfl a inp out htr₀ hiG hon)
  rw [← ops_eq] at hag
  have hle : (laneInSlot Y).width ≤ lastCol Y := by
    rw [lastCol_eq]
    exact le_trans (Nat.le_add_right _ _) ((onInputs Y).le_next (slot Y).width)
  have hw8 : 4 + 4 ≤ (laneInSlot Y).width := laneInSlot_width Y h8
  have hE : ∀ c < (laneInSlot Y).width, fill (ops Y) (initial Y a inp out) c =
      (laneInSlot Y).coord (laneInputVals Y inp out.zNext ((Y).stateHash inp.prior) out.x) c := by
    intro c hc
    exact (hag c (Or.inl (lt_of_lt_of_le hc (Nat.le_add_right _ _)))).trans (ite_eq_left hc)
  obtain ⟨hinp, hzN, -, hOut⟩ := laneInputForms_eval Y inp out.zNext _ _ _ hE hiG
  have hFill : ∀ c < lastCol Y,
      stepFill Y a inp out c = fill (ops Y) (initial Y a inp out) c :=
    fun c hc => ite_eq_left hc
  refine ⟨?_, funext fun j => ?_⟩
  case refine_2 =>
    have hj : j.val < 4 := j.isLt
    refine Eq.trans ?_ (congrFun hOut j)
    refine Eq.trans ?_ (laneSOut_eval Y h8 (fill (ops Y) (initial Y a inp out)) j).symm
    show zAt (ccsOf (ℓ₁ := ℓz) (stepFill Y a inp out)) (4 + j.val + 1) = _
    rw [show 4 + j.val + 1 = 1 + (4 + j.val) by omega, zAt_ccsOf_pub h8 _ (by omega),
      hFill _ (by omega)]
  have hcirc : ∀ c < lastCol Y + (Y).app.k,
      circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill Y a inp out)) c =
        stepFill Y a inp out c :=
    fun c hc => zAt_ccsOf_shift _ (by omega)
  have hagz : ∀ c < lastCol Y, fill (ops Y) (initial Y a inp out) c =
      circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill Y a inp out)) c :=
    fun c hc => ((hcirc c (by omega)).trans (hFill c hc)).symm
  have hz0 := zAt_ccsOf_zero h8 (stepFill Y a inp out)
  have hlocal := (onInputs Y).local_rows _ hA.1 (fill (ops Y) (initial Y a inp out))
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill Y a inp out))) (by
    rw [← (onInputs Y).next_eq, ← lastCol_eq]
    exact hagz)
  rw [← ops_eq] at hlocal hrows
  have hrows' := hlocal.mp hrows
  have hreadC : (laneInputForms (Y)).eval
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill Y a inp out))) inp.witness = inp := by
    rw [← LaneFInput.eval_agree hdep fun i hi => hagz i (by omega), hinp]
  have hwit : witnessOf Y
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill Y a inp out))) = inp.witness := by
    funext j
    by_cases hj : j.val < (Y).zw
    · have hstep := congrFun (witness_step h8 seed B spans inp.zi
        (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill Y a inp out)))) ⟨j.val, hj⟩
      have hzv : ((laneInputForms (Y)).zNext ⟨j.val, hj⟩).eval
          (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill Y a inp out))) =
            out.zNext ⟨j.val, hj⟩ := by
        rw [← hdep.2.2.2.2.1 ⟨j.val, hj⟩ _ _ fun i hi => hagz i (by omega)]
        exact congrFun hzN _
      exact hstep.trans (hzv.trans (congrFun htr₀.2.1 _))
    · show circuitEnv _
        (blockColumn (Y).zw (laneZiColumn Y) (lastCol Y) (1 + (Y).zw + j.val)) = _
      have hjk : j.val < (Y).zw + (Y).app.k := j.isLt
      rw [blockColumn_own (by omega), hcirc _ (by omega)]
      unfold stepFill
      rw [ite_eq_right (by omega), dite_eq_left (show lastCol Y +
        (1 + (Y).zw + j.val - (1 + (Y).zw + (Y).zw)) - lastCol Y < (Y).app.k by omega)]
      refine congrArg inp.witness (Fin.ext ?_)
      show (Y).zw + _ = j.val
      omega
  have hblock : RowsHold (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill Y a inp out)))
      ((Y).app.rows.map (Row.place (Y).app.width
        (blockColumn (Y).zw (laneZiColumn Y) (lastCol Y)))) := by
    refine ((Y).app.rowsHold_place_iff _
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill Y a inp out)))).mpr ?_
    rw [block_zi h8 seed B spans]
    have hzi : (fun j => ((laneInputForms (Y)).zi j).eval
        (circuitEnv (ccsOf (ℓ₁ := ℓz) (stepFill Y a inp out)))) = inp.zi :=
      congrArg Protocols.IVC.Input.zi hreadC
    have hv : (Y).app.valid inp.zi inp.witness := htr₀.1
    rw [← hzi, ← hwit] at hv
    exact hv

  refine (satC_linkedCCS_iff _ hz0 4 _ (by
    simp only [assemble, List.length_append, List.length_map]
    omega)).mpr ⟨fun j hj => ?_, ?_⟩
  · rw [zAt_ccsOf_pub h8 _ hj, show 1 + 4 + 4 + j = j + (1 + 4 + 4) by omega,
      zAt_ccsOf_shift _ (by omega)]
  · rw [assemble, rowsHold_append]
    exact ⟨hrows', hblock⟩

theorem Key28.reach (v : Fin Q) : |centre v| ≤ balReach 7 3 23 := by
  have hr : balReach 7 3 23 = 13684373670040458171 := by
    norm_num [balReach, Finset.sum_range_succ]
  have hQ : Q = 18446744073709551557 := by norm_num [Params.v1Modulus]
  have hv := v.isLt
  rw [hr, abs_le]
  unfold centre
  split_ifs <;> constructor <;> omega

def Key28.Encoded (X : Key28Shape ℓz) (z : Fin (2 ^ ℓz) → Fin Q) : Prop :=
  let w := X.lay.encodeLaneCBase 7 z
  (∀ k, RqC.infNorm (w k) ≤ 3) ∧ X.lay.decodeLaneCBase 7 w = z

set_option maxRecDepth 20000 in
theorem v2Key28_radix_encoding (fits : V2Key28LaneFits h8 B spans) (hs : B.FitsSpans spans)
    (a : Advice) (inp : Protocols.IVC.Input (Y).types) (out : Protocols.IVC.Output (Y).types)
    (tr : (v2SamplerT27B8.scheme Y a).Transition inp out) :
    Encoded Y (write Y a inp out) := by
  obtain ⟨-, -, hlen, hel⟩ := fits
  have hend := (dimensions h8 seed B spans).2.2
  have hval : ∀ c : Fin (2 ^ ℓz), 9 ≤ c.val →
      write Y a inp out c =
        stepFill Y a inp out (c.val - 9) := by
    intro c hc
    show ccsOf _ c = _
    unfold ccsOf
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
  have hk : (Y).app.k = B.k := rfl
  have hpast : ∀ n, 97927 + B.k ≤ n →
      stepFill Y a inp out (n - 9) = 0 := by
    intro n hn
    have e1 : ¬ n - 9 < lastCol Y := by omega
    have e2 : ¬ n - 9 - lastCol Y <
        (Y).app.k := by rw [hk]; omega
    unfold stepFill
    rw [ite_eq_right e1, dite_eq_right e2]
  have hown : ∀ j (hj : j < B.k),
      stepFill Y a inp out (97927 + j - 9) =
        inp.witness ⟨4 + j, by show 4 + j < 4 + B.k; omega⟩ := by
    intro j hj
    have e : 97927 + j - 9 - lastCol Y = j := by
      omega
    have e1 : ¬ 97927 + j - 9 < lastCol Y := by omega
    have e2 : 97927 + j - 9 - lastCol Y <
        (Y).app.k := by rw [hk, e]; exact hj
    unfold stepFill
    rw [ite_eq_right e1, dite_eq_left e2]
    simp only [e]
    rfl
  have hlay : (Y).lay = spanLayoutC ℓz (2 ^ 18) 64 23 v2Key28LaneFirstColumn spans := rfl
  unfold Encoded
  rw [hlay]
  refine ⟨LaneLayoutC.infNorm_encodeLaneCBase_le _ _ (by decide) _ ?_, ?_⟩
  · intro c hw
    rcases spanLayoutC_width hw with hw | ⟨hh, hl, hw⟩
    · rw [hw]
      exact reach _
    rw [hw]
    unfold v2Key28LaneFirstColumn at hh hl
    have hj : (binEquiv ℓz c : ℕ) - 97927 < B.k := by
      rw [← hlen]
      exact (List.getElem?_eq_some_iff.mp hl).1
    rw [hval _ (by omega), show (binEquiv ℓz c : ℕ) - 9 =
      97927 + ((binEquiv ℓz c : ℕ) - 97927) - 9 by omega, hown _ hj]
    exact le_trans (hs inp.zi inp.witness tr.1 _ hj hl) (by norm_num [balReach])
  · funext j
    obtain ⟨c, rfl⟩ := (binEquiv ℓz).surjective j
    by_cases hc : c = fun _ => false
    · have h0 := (binEquiv_eq_zero_iff ℓz c).mpr hc
      rw [LaneLayoutC.decodeLaneCBase, Equiv.symm_apply_apply, LaneLayoutC.decodeAtBase,
        ite_eq_left hc, write, ccsOf, ite_eq_left h0]
    by_cases hw : 1 ≤ (spanLayoutC ℓz (2 ^ 18) 64 23 v2Key28LaneFirstColumn spans).span.width c
    · exact LaneLayoutC.decodeLaneCBase_encodeLaneCBase _ _ _ c hc hw
    have hn : 97927 + B.k ≤ binEquiv ℓz c := by
      by_contra hlt
      exact hw (spanLayoutC_width_pos hc (by decide)
        (by rw [hlen]; unfold v2Key28LaneFirstColumn; omega) hel)
    rw [hval _ (by omega), hpast _ hn, LaneLayoutC.decodeLaneCBase, Equiv.symm_apply_apply,
      LaneLayoutC.decodeAtBase, ite_eq_right hc]
    apply toZ_injective
    rw [toZ_sumFin, toZ_zero]
    exact Finset.sum_eq_zero fun i _ => absurd (Nat.succ_le_of_lt i.isLt) (by omega)

theorem Key28.baseTransition (X : Key28Shape ℓz) (a : Advice)
    (key : Fin 4 → Fin Q) (z z' : Fin X.zw → Fin Q) (ω : Fin X.ww → Fin Q)
    (hw : X.valid z ω) (hz : X.F z ω = z') :
    (v2SamplerT27B8.scheme X a).Transition
      ⟨key, 0, z, z, laneInitAcc, (fun _ => 0, fun _ => 0), ω, X.zeroProof⟩
      ⟨z', laneInitAcc, X.stateHash ⟨key, 1, z, z', laneInitAcc⟩⟩ := by
  subst z'
  exact ⟨hw, rfl, rfl, Or.inl ⟨rfl, rfl, rfl⟩⟩

section Base

local notation "Z" => v2Key28LaneBase h8 seed chainApp.block chainApp.block.fields

def key28BaseInput (key z : Fin 4 → Fin Q) : Protocols.IVC.Input (Z).types :=
  ⟨key, 0, z, z, laneInitAcc, (fun _ => 0, fun _ => 0), chainApp.witness z, (Z).zeroProof⟩

def key28BaseOutput (key z : Fin 4 → Fin Q) : Protocols.IVC.Output (Z).types :=
  ⟨chainF z, laneInitAcc, (Z).stateHash ⟨key, 1, z, chainF z, laneInitAcc⟩⟩

set_option maxRecDepth 20000 in
theorem v2Key28_fprime_base (h17 : 17 ≤ ℓz) (key z : Fin 4 → Fin Q) (a : Advice)
    (hon : Honest Z a (key28BaseInput h8 seed key z) (key28BaseOutput h8 seed key z)) :
    (v2SamplerT27B8.scheme Z a).Transition (key28BaseInput h8 seed key z) (key28BaseOutput h8 seed key z) ∧
      (assembled h8 Z).dk.cs.satC (write Z a (key28BaseInput h8 seed key z)
        (key28BaseOutput h8 seed key z)) = true ∧
      Encoded Z (write Z a (key28BaseInput h8 seed key z) (key28BaseOutput h8 seed key z)) := by
  have hw := chainApp.block_complete z
  have tr : (v2SamplerT27B8.scheme Z a).Transition
      (key28BaseInput h8 seed key z) (key28BaseOutput h8 seed key z) :=
    Key28.baseTransition Z a key z (chainF z) (chainApp.witness z) hw.1 hw.2
  exact ⟨tr, (v2Key28_fprime_encodes h8 seed _ _ (v2Key28_chainApp_fits h8 h17)
    a _ _ tr (by change 0 + 1 < Q; decide) hon).1,
    v2Key28_radix_encoding h8 seed _ _ (v2Key28_chainApp_fits h8 h17)
      chainApp.block.fitsSpans_fields a _ _ tr⟩

end Base
end ProtogaLattice.Exec.Circuit
