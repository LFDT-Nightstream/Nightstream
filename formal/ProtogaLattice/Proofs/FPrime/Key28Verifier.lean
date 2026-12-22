import ProtogaLattice.Proofs.FPrime.V2Key28

/-! # Canonical rank-16 step bytes and bounded transcript replay -/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Math ProtogaLattice.Exec.IVC ProtogaLattice.Relations
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

def q15Passes (T : ℕ) (xs : Fin 5 → Fin Q) : Bool :=
  let c : RqC Q 64 := challengeOfDraw xs
  (List.finRange 32).all fun k =>
    decide (eval32SqQ15 (fun i => centre (c.coeff i)) k ≤ (q15ThresholdSq T : ℤ))

theorem q15Passes_iff (T : ℕ) (xs : Fin 5 → Fin Q) :
    q15Passes T xs = true ↔ drawDigits xs ∈ boxQ15Accept T := by
  have hc := toRq_challengeOfDraw_drawDigits xs
  rw [RqC.toRq_eq_iff, challengeOfDigits, cf_negaOfIntCoeffs] at hc
  have eq : (fun i : Fin 64 => centre ((challengeOfDraw xs).coeff i)) = boxCoeffs (drawDigits xs) := by
    funext i
    rw [centre_eq_valMinAbs]
    change (RqC.zcoeff (challengeOfDraw xs) i).valMinAbs = _
    rw [congrFun hc i]
    exact valMinAbs_intCast_of_mem_Icc (a := 2) (by decide) (abs_le.mp (boxCoeffs_abs_le _ i))
  simp only [q15Passes, eq, List.all_eq_true, List.mem_finRange, true_implies, decide_eq_true_eq,
    mem_boxQ15Accept]

namespace Key28

abbrev Shape (κ m ℓz : ℕ) := LaneIVC Q 2 64 64 κ 6 m ℓz 4 3 1
abbrev Statement {κ m ℓz : ℕ} (X : Shape κ m ℓz) :=
  LaneStatement Q 2 64 κ 6 m 4 3 1 X.dk.cs.w

def profile (m : ℕ) := { Params.v2Key28 with m := 2 ^ m, ℓn := m }

def pass (bs : List UInt8) (n : Fin Q) : Bool :=
  decide (n.val < 256) && q15Passes 27 (boundedNonceDraw bs n)

def passes (offset : ℕ) (outs : List (List (Fin Q))) (a : Advice) : Bool :=
  (List.finRange 4).all fun i => pass (drawBytes (outs.getD (offset + i.val) [])) (a i 0)

theorem passes_iff (offset : ℕ) (outs : List (List (Fin Q))) (a : Advice) :
    passes offset outs a = true ↔ v2SamplerT27B8.HonestRequests offset outs a := by
  simp only [passes, List.all_eq_true, List.mem_finRange, true_implies, pass, Bool.and_eq_true,
    decide_eq_true_eq, q15Passes_iff]
  rfl

def replay (m : ℕ) (a : Advice) (outs : List (List (Fin Q))) :
    StackChallenges Q 2 64 6 (6 + m) 3 :=
  let c := fun i : Fin 4 =>
    challengeOfDraw (N := 64) (boundedNonceDraw (drawBytes (outs.getD (4 + (6 + m) + i.val) [])) (a i 0))
  { stackChallengesOf (N := 64) 6 (6 + m) 3 outs with σ := c 0, δ := c 1, αF := c 2, c := c 3 }

theorem replay_eq (m : ℕ) (a : Advice) (outs : List (List (Fin Q))) :
    replay m a outs = v2SamplerT27B8.replay (ℓ₁ := m) a outs := by
  simp only [replay, show 4 + (6 + m) + (1 : Fin 4).val = 5 + (6 + m) by omega,
    show 4 + (6 + m) + (2 : Fin 4).val = 6 + (6 + m) by omega,
    show 4 + (6 + m) + (3 : Fin 4).val = 7 + (6 + m) by omega]
  rfl

set_option maxHeartbeats 1200000 in
theorem replay_bound (m : ℕ) (a : Advice) (outs : List (List (Fin Q)))
    (h : passes (4 + (6 + m)) outs a = true) :
    SamplerContract.ReplayBound (ℓ₁ := m) 27 (replay m a outs) := by
  have hb (i : Fin 4) : exactL2OpNorm (RqC.toRq (challengeOfDraw
      (boundedNonceDraw (drawBytes (outs.getD (4 + (6 + m) + i.val) [])) (a i 0)))) ≤ 27 :=
    boxQ15ChallengeSet_opNorm_le 27 (by decide)
      ((challengeOfDraw_mem_boxQ15ChallengeSet_iff (by decide : 1 ≤ 27) _).mpr
        (((passes_iff _ _ _).mp h i).2))
  exact ⟨hb 0, hb 1, hb 2, hb 3⟩

variable {κ m ℓz : ℕ} (X : Shape κ m ℓz)

def encode (π : X.types.Proof) (a : Advice) : List UInt8 :=
  encodeStackProof π ++ (RqC.ofFn fun i => a i 0).encode

def decode (bs : List UInt8) : Option (X.types.Proof × Advice) :=
  let kh := mergedKh X.b X.dk.cs.degree
  (decodePair (stackProofLen 64 6 m kh kh 6 1) (decodeStackProof 64 6 m kh kh 6 1)
    (RqC.decode (q := Q) (N := 4)) bs).map fun p => (p.1, fun i _ => p.2.coeff i)

theorem decode_encode (π : X.types.Proof) (a : Advice) :
    decode X (encode X π a) = some (π, a) := by
  unfold decode encode decodePair
  dsimp only
  rw [← length_encodeStackProof π, List.take_left, List.drop_left,
    decodeStackProof_encodeStackProof modulus_le_pow64, RqC.decode_encode modulus_le_pow64]
  simp only [Option.map_some, RqC.coeff_ofFn]
  exact congrArg (fun v => some (π, v)) (funext₂ fun i j => congrArg (a i) (Subsingleton.elim _ _))

theorem decode_eq_some_iff (bs : List UInt8) (π : X.types.Proof) (a : Advice) :
    decode X bs = some (π, a) ↔ bs = encode X π a := by
  constructor
  · intro h
    obtain ⟨⟨p, ns⟩, hd, he⟩ := Option.map_eq_some_iff.mp h
    cases he
    have enc := (decodePair_eq_some_iff (decodeStackProof_eq_some_iff modulus_le_pow64)
      length_encodeStackProof (RqC.decode_eq_some_iff modulus_le_pow64) _ _).mp hd
    simpa only [encode, RqC.ofFn_coeff] using enc.symm
  · rintro rfl
    exact decode_encode X π a

def ValidProfile : Prop :=
  κ = 16 ∧ X.params = (profile m).words ∧ X.b = 4 ∧ X.L = 64 ∧ X.dk.cs.degree = 7

instance : Decidable (ValidProfile X) := by unfold ValidProfile; infer_instance

def check (x : Statement X) (π : X.types.Proof) (a : Advice) : Option X.types.Running :=
  let outs := SamplerContract.requestsWith X a x π
  let ch := replay m a outs
  if passes (4 + (6 + m)) outs a ∧ x.index < X.L ∧ laneHolds X.idx X.bits X.b X.dk.cs
    x.state x.acc ch.α ch.βlo ch.γ ch.ρ ch.lam π.msgs π.v1 π.v0 π.Y1 π.Y0 = true then
    some (laneOut X.idx X.bits x ch π)
  else none

end Key28

open Key28

variable {κ m ℓz : ℕ} (X : Shape κ m ℓz) (x : Statement X)

def v2Key28FsCheck (bs : List UInt8) : Option X.types.Running :=
  if ValidProfile X then (decode X bs).bind fun p => check X x p.1 p.2 else none

def v2Key28FsVerify (bs : List UInt8) := v2Key28FsCheck X x bs

theorem v2Key28FsVerify_bound {bs : List UInt8} {U : X.types.Running}
    (h : v2Key28FsVerify X x bs = some U) :
    ValidProfile X ∧ ∃ π a, decode X bs = some (π, a) ∧
      v2SamplerT27B8.HonestRequests (4 + (6 + m)) (SamplerContract.requestsWith X a x π) a ∧
      SamplerContract.ReplayBound (ℓ₁ := m) 27 (replay m a (SamplerContract.requestsWith X a x π)) := by
  unfold v2Key28FsVerify v2Key28FsCheck at h
  split at h
  · rename_i hp
    obtain ⟨⟨π,a⟩, hd, hv⟩ := Option.bind_eq_some_iff.mp h
    dsimp only [check] at hv
    split at hv
    · rename_i ok
      exact ⟨hp, π, a, hd, (passes_iff _ _ _).mp ok.1, replay_bound _ _ _ ok.1⟩
    contradiction
  contradiction

theorem v2Key28FsVerify_encode (hp : ValidProfile X) (π : X.types.Proof) (a : Advice)
    (hon : v2SamplerT27B8.HonestRequests (4 + (6 + m)) (SamplerContract.requestsWith X a x π) a) :
    v2Key28FsVerify X x (encode X π a) = v2SamplerT27B8.verify X a x π := by
  simp only [v2Key28FsVerify, v2Key28FsCheck, hp, ↓reduceIte, decode_encode, Option.bind_some,
    check, (passes_iff _ _ _).mpr hon, true_and, replay_eq, SamplerContract.verify, SamplerContract.requests]
  rfl

namespace Key28

set_option maxRecDepth 20000
set_option maxHeartbeats 1200000
variable {n : ℕ} (Y : Key28Shape n)

def priorStatement (i : Protocols.IVC.Input Y.types) : Statement Y :=
  ⟨Duplex.bytesOfElems (List.ofFn i.key), i.iteration - 1, i.running, i.fresh.1, i.fresh.2⟩

def inputStatement (i : Protocols.IVC.Input Y.types) : Statement Y :=
  { priorStatement Y i with index := (Fin.ofNat Q i.iteration - 1).val }

theorem inputStatement_pos (i : Protocols.IVC.Input Y.types) (hi : 0 < i.iteration)
    (hq : i.iteration < Q) : inputStatement Y i = priorStatement Y i := by
  have hv : (Fin.ofNat Q i.iteration).val = i.iteration := Nat.mod_eq_of_lt hq
  have hn : Fin.ofNat Q i.iteration ≠ 0 := fun h => by rw [h, Fin.val_zero] at hv; omega
  simp only [inputStatement, priorStatement, val_sub_one_Q hn, hv]

theorem stmt_eval (inp : LaneFInput Y) (env : Env Q) (w : Y.types.Witness) :
    inp.stmt.eval 2 env = inputStatement Y (inp.eval env w) := by
  simp only [inputStatement, priorStatement, LaneFInput.eval, LaneFInput.stmt,
    LLaneStatement.eval, Lin.eval_sub, Lin.eval_ofConst, Fin.ofNat_val_eq_self]

def ValidAdvice (i : Protocols.IVC.Input Y.types) (a : Advice) :=
  v2SamplerT27B8.HonestRequests 28 (SamplerContract.requestsWith Y a (inputStatement Y i) i.proof) a

theorem honest_initial (i : Protocols.IVC.Input Y.types) (o : Protocols.IVC.Output Y.types)
    (a : Advice) (hi : i.iteration < Q) (h : ValidAdvice Y i a) : Honest Y a i o := by
  have he := (laneInputForms_eval Y i o.zNext (Y.stateHash i.prior) o.x (initial Y a i o)
    (first_read (laneInSlot Y) (laneInputVals Y i o.zNext (Y.stateHash i.prior) o.x) a) hi).1
  have ha : v2SamplerT27B8.readAdvice (aux Y) (initial Y a i o) = a :=
    nonce_read (laneInSlot Y) (laneInputVals Y i o.zNext (Y.stateHash i.prior) o.x) a
  unfold Honest SamplerContract.HonestInput
  rw [stmt_eval Y _ _ i.witness, ha]
  change ValidAdvice Y ((laneInputForms Y).eval (initial Y a i o) i.witness) a
  rw [he]
  exact h

theorem gadget_pass (ys : List (Lin Q)) (a : Fin 1 → Lin Q) (j : ℕ) (e : Env Q)
    (h : (v2SamplerT27B8.gadget ys a).Spec j e) :
    v2SamplerT27B8.honest (drawBytes (ys.map (·.eval e))) (fun k => (a k).eval e) := by
  simp only [v2SamplerT27B8, boundedNonceSamplerContract, boundedNonceDraw, boundedNonceSeed_eval]
  exact ⟨h.1, (challengeOfDraw_mem_boxQ15ChallengeSet_iff (by decide : 1 ≤ 27) _).mp h.2.2⟩

theorem transcript_valid (a : Fin 4 → Fin 1 → Lin Q) (inp : LaneFInput Y)
    (dig : List (Lin Q)) (j : ℕ) (e : Env Q)
    (h : (v2SamplerT27B8.sampledTranscriptFC Y a inp.stmt dig inp.π).Spec j e)
    (hdig : dig.map (·.eval e) = laneAccDigest 2 Y.params (laneAccEval 2 inp.U e)) :
    v2SamplerT27B8.HonestInput Y a inp e := by
  unfold SamplerContract.sampledTranscriptFC at h
  obtain ⟨ho, hσ, hδ, hα, hc⟩ := h
  have hops := opsFC_sound _ _ _ e ho
  erw [v2SamplerT27B8.map_boundedStackOps e a, map_laneStmtForms 2 modulus_le_pow64 inp.stmt _ e
      (fun b => Duplex.bytesOfElems (laneAccDigest 2 Y.params b)) (by rw [hdig]; rfl),
    map_stackMsgForms 2 modulus_le_pow64 inp.π e, map_stackValueForms 2 modulus_le_pow64 inp.π e,
    map_stackClaimForms 2 modulus_le_pow64 inp.π e, map_stackFForms 2 modulus_le_pow64 inp.π e,
    evalState_init] at hops
  have hout := congrArg Prod.fst hops
  dsimp only at hout
  have p := gadget_pass _ _ _ e hσ
  have q := gadget_pass _ _ _ e hδ
  have r := gadget_pass _ _ _ e hα
  have s := gadget_pass _ _ _ e hc
  rw [getD_map_lists, hout] at p q r s
  intro i
  fin_cases i
  · exact p
  · exact q
  · exact r
  · exact s

theorem fprime_valid (a : Fin 4 → Fin 1 → Lin Q) (inp : LaneFInput Y) (m : ℕ) (e : Env Q)
    (h : (v2SamplerT27B8.fPrimeFC Y a 6 v1_hk inp).Spec m e) :
    v2SamplerT27B8.HonestInput Y a inp e := by
  unfold SamplerContract.fPrimeFC at h
  obtain ⟨_, hf, _⟩ := h
  unfold SamplerContract.foldStepFC at hf
  obtain ⟨hd, hv, _⟩ := hf
  unfold SamplerContract.sampledVerifierFC at hv
  exact transcript_valid Y a inp _ _ e hv.1 (laneAccDigestFC_sound Y.params 2 inp.U _ e hd)

theorem valid_read (a : Fin 4 → Fin 1 → Lin Q) (inp : LaneFInput Y) (e : Env Q)
    (w : Y.types.Witness) (hv : v2SamplerT27B8.HonestInput Y a inp e) :
    ValidAdvice Y (inp.eval e w) (v2SamplerT27B8.readAdvice a e) := by
  unfold SamplerContract.HonestInput at hv
  rw [stmt_eval Y _ _ w] at hv
  exact hv

theorem circuit_valid (e : Env Q) (h : (onInputs Y).Spec (slot Y).width e) :
    ValidAdvice Y (read Y e).1 (adviceAt Y e) := by
  unfold onInputs at h
  rw [circuit_eq] at h
  exact valid_read Y (aux Y) (laneInputForms Y) e (witnessOf Y e)
    (fprime_valid Y _ _ _ _ h)

open Poseidon2 (zAt)

theorem advice_sound (h8 : 4 + 4 < 2 ^ n) (seed : List UInt8) (B : Block Q 4) (spans : List Span)
    (fits : V2Key28LaneFits h8 B spans) (z : Fin (2 ^ n) → Fin Q)
    (hz1 : ∀ j : Fin (2 ^ n), j.val = 0 → z j = 1)
    (hsat : (assembled h8 (v2Key28LaneBase h8 seed B spans)).dk.cs.satC z = true) :
    let Z := v2Key28LaneBase h8 seed B spans
    ValidAdvice Z (read Z (circuitEnv z)).1 (adviceAt Z (circuitEnv z)) := by
  intro Z
  have hR : 4 + 4 + (rows (ops Z)).length + Z.app.rows.length ≤ 2 ^ (6 + 18) := by
    rw [(dimensions h8 seed B spans).2.1]
    exact fits.1
  have hz : zAt z 0 = 1 := by
    rw [zAt, dite_eq_left (show 0 < 2 ^ n by omega)]
    exact hz1 _ rfl
  obtain ⟨_, hrows⟩ := (satC_linkedCCS_iff z hz 4 _ (by
    simp only [assemble, List.length_append, List.length_map]
    rw [← Nat.add_assoc]; exact hR)).mp hsat
  rw [assemble, rowsHold_append] at hrows
  exact circuit_valid Z _ ((onInputs Z).sound _ _ (depends Z).1 hrows.1)

end Key28
end ProtogaLattice.Exec.Circuit
