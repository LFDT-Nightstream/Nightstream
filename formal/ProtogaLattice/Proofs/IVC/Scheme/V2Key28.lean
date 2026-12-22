import ProtogaLattice.Proofs.IVC.Scheme.Key28Compression
import ProtogaLattice.Proofs.FPrime.V2Key28
import ProtogaLattice.Proofs.IVC.Scheme.Key28Extraction
import ProtogaLattice.Proofs.IVC.Scheme.Lemma17
import ProtogaLattice.Spec.Folding.Lane.Schedule
import ProtogaLattice.Spec.Parameters.Ring
import ProtogaLattice.Proofs.Transcript.Encoding.Spec

/-! # Rank-16 lane scheme with per-step advice -/

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC Circuit
open scoped Matrix

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

namespace Key28

variable {ℓz : ℕ} (Y : Key28Shape ℓz)

def types : Types := { Y.types with Proof := Y.types.Proof × Circuit.Key28.Advice }

noncomputable def scheme (key : Fin 4 → Fin Q) : Scheme (types Y) where
  key := key
  verify k i U u π := (v2SamplerT27B8.scheme Y π.2).verify k i U u π.1
  default := laneInitAcc
  step := Y.F
  valid := Y.valid
  hash h := Y.stateHash ⟨h.key, h.iteration, h.z0, h.current, h.running⟩
  out := Y.scheme.out
  decEq := Classical.decEq _

def attach (a : Circuit.Key28.Advice) (i : Input Y.types) (o : Output Y.types) :
    Input (types Y) × Output (types Y) :=
  (⟨i.key, i.iteration, i.z0, i.zi, i.running, i.fresh, i.witness, i.proof, a⟩,
    ⟨o.zNext, o.runningNext, o.x⟩)

def read (env : Env Q) : Input (types Y) × Output (types Y) :=
  attach Y (Circuit.Key28.adviceAt Y env) (Circuit.Key28.read Y env).1 (Circuit.Key28.read Y env).2

set_option maxHeartbeats 1600000 in
set_option maxRecDepth 20000 in
theorem transition (key : Fin 4 → Fin Q) (a : Circuit.Key28.Advice)
    (i : Input Y.types) (o : Output Y.types) (h : (v2SamplerT27B8.scheme Y a).Transition i o) :
    (scheme Y key).Transition (attach Y a i o).1 (attach Y a i o).2 := by
  obtain ⟨hv, hz, hx, hc⟩ := h
  exact ⟨hv, hz, hx, hc⟩

def Sound {T : Types} (S : Scheme T) (R : Relations T) : Prop :=
  ∀ {Admitted : NifsAdversary T → Prop} {StageAdmitted : Stage T T.RunningWitness → Prop}
    {Efficient : (A : NifsAdversary T) → NifsExtractor A → Prop} {ε : ℝ},
    Assumption1 S R Admitted Efficient ε → Closed S R Admitted StageAdmitted Efficient →
    ∀ (A : Adversary T T.RunningWitness) (n : ℕ),
      StageAdmitted (A.stage S fun _ _ W => W) → (∀ t, (A.claim t).steps ≤ n) →
      ∃ ch : Chain S R (A.stage S fun _ _ W => W) n, ch.Efficient Efficient ∧
        ((ch.last.failures S R (fun k U W => k ≤ 64 ∧ R.running k U W)).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape

theorem sound {T : Types} (S : Scheme T) (R : Relations T) (hc : S.CircuitSound R) : Sound S R := by
  intro Admitted StageAdmitted Efficient ε ha hcl A n hs hn
  let d := fun k U W => k ≤ 64 ∧ R.running k U W
  obtain ⟨ch, he, hf⟩ := Scheme.knowledgeSound S R ha hc hcl A n
    (deciderSound_clear S R (decide := d) (fun _ _ _ h => h.2) A) hs hn
  exact ⟨ch, he, by simpa only [add_zero] using hf⟩

local notation "Rq" => NegaQ Q 64
local notation "Ext" => Fq2 Q 2

def Honest (f : LaneFresh Q Rq Ext 6 18 ℓz 3 (2 ^ 18)) : Prop :=
  ∃ (x : LaneStatement Q 2 64 16 6 18 4 3 1 Y.dk.cs.w) (π : Y.types.Proof)
    (a : Circuit.Key28.Advice),
    let outs := SamplerContract.requests Y x π
    v2SamplerT27B8.HonestRequests 28 outs a ∧
    f.y = stackTuple (ℓ₁ := 18) (v2SamplerT27B8.replay (r := 2) (ℓ₁ := 18) a outs)

def Complete : Prop :=
  let C := chain Y
  ∀ l : List (LaneFresh Q Rq Ext 6 18 ℓz 3 (2 ^ 18)), l.length ≤ 64 →
    (∀ f ∈ l, CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P f.x 3 (C.A *ᵥ f.w) f.w ∧ Honest Y f) →
    let init : StackState Rq Ext 16 24 (2 ^ 18) 4 64 2 1 := ⟨⟨0, 0, 0, 0, 0, 0, 0⟩, 0, 0⟩
    (∀ a ∈ C.honestRun 128 init l, a.bound ≤ 24576 ∧
        LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) a.bound a.inst a.w) ∧
      (∀ a ∈ (C.honestRun 128 init l).tail, a.inst.e = 0) ∧ C.HonestRunAccepts 128 init l

set_option maxRecDepth 20000 in
set_option maxHeartbeats 800000 in
theorem complete : Complete Y := by
  intro l hl hf init
  refine (chain Y).run_complete_zero (fun _ _ => negaInfNorm_le_iff)
    (by change 1 ≤ 4; decide) le_rfl Params.nega64ChallengeSet 0 0 l ?_ ?_
  · change l.length * 128 * (4 - 1) ≤ 24576
    omega
  · intro f h
    obtain ⟨fresh, x, π, a, _, hc⟩ := hf f h
    refine ⟨fresh, ?_⟩
    rw [hc, Params.nega64ChallengeSet_C]
    exact toRq_challengeOfDraw_mem (by decide : 5 ≤ Q)
      (boundedNonceDraw (drawBytes ((SamplerContract.requests Y x π).getD 31 [])) (a 3 0))

def fresh (u : Y.types.Fresh) (w : Y.types.FreshWitness) : Prop :=
  Y.key *ᵥ w = u.1 ∧ (∀ j, RqC.infNorm (w j) ≤ 3) ∧
    ∃ z, (∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) ∧ Y.dk.cs.pubOf z = u.2 ∧
      Y.dk.cs.satC z = true ∧ circuitEnv z = circuitEnv (Y.lay.decodeLaneCBase 7 w)

set_option maxRecDepth 20000 in
set_option maxHeartbeats 800000 in
theorem fresh_write (z : Fin (2 ^ ℓz) → Fin Q)
    (hz : ∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) (hs : Y.dk.cs.satC z = true)
    (w : Y.types.FreshWitness) (hd : ∀ j, RqC.infNorm (w j) ≤ 3)
    (he : Y.lay.decodeLaneCBase 7 w = z) :
    fresh Y (Y.key *ᵥ w, Y.dk.cs.pubOf z) w := by
  unfold fresh
  dsimp only
  exact ⟨Eq.refl _, hd, z, hz, Eq.refl _, hs, congrArg circuitEnv he.symm⟩

theorem output_hash (a : Circuit.Key28.Advice) (i : Input Y.types) (o : Output Y.types)
    (key : Fin 4 → Fin Q) (hk : i.key = key)
    (tr : (v2SamplerT27B8.scheme Y a).Transition i o) :
    o.x = (scheme Y key).hash ⟨key, i.iteration + 1, i.z0, o.zNext, o.runningNext⟩ := by
  subst key
  exact tr.2.2.1

theorem running_bound (b k : ℕ) (hb : b ≤ 24576) (W : Fin (2 ^ 18) → NegaQ Q 64)
    (hw : (negaNorm Q 64).vecNorm W ≤ b) :
    wholeVecL2Real W ≤ 100663296 + ((64 - k : ℕ) : ℝ) * 27 * 12288 := by
  have hcoeff : ∀ j t, (Nega.cf (ZMod Q) 64 (W j) t).valMinAbs.natAbs ≤ b :=
    fun j => negaInfNorm_le_iff.mp ((negaNorm Q 64).vecNorm_le_iff.mp hw j)
  have hnorm := wholeVecL2Real_le_of_infNorm _ hcoeff
  have root : Real.sqrt (64 * ((2 ^ 18 : ℕ) : ℝ)) = 4096 := by
    rw [Real.sqrt_eq_iff_mul_self_eq_of_pos (by norm_num)]
    norm_num
  refine hnorm.trans ?_
  rw [root]
  have hbr : (b : ℝ) ≤ 24576 := by exact_mod_cast hb
  exact le_add_of_le_of_nonneg (by linarith) (by positivity)

end Key28

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span)

local notation "Y" => v2Key28LaneBase h8 seed B spans

def v2Key28LaneIVC := Circuit.Key28.assembled h8 Y

local notation "X" => v2Key28LaneIVC h8 seed B spans

noncomputable def v2Key28LaneScheme := Key28.scheme Y (X).ppElems

noncomputable def v2Key28LaneRelations : Relations (Key28.types Y) where
  running k U W :=
    let C := Key28.chain X
    LaneAccRelWholeL2 C.bE C.rt C.pos C.lay C.A (C.cs.priv C.P)
      (100663296 + ((64 - k : ℕ) : ℝ) * 27 * 12288) (toLaneAcc (X).idx (X).bits U)
      (fun j => RqC.toRq (W j))
  fresh := Key28.fresh X
  read w := Key28.read Y (circuitEnv ((X).lay.decodeLaneCBase 7 w))
  breaks v := IsWholeL2MSISSolution (Key28.chain X).A Params.v2Key28.wholeL2MSIS.β
    fun j => RqC.toRq (v j)

local notation "S" => v2Key28LaneScheme h8 seed B spans
local notation "R" => v2Key28LaneRelations h8 seed B spans

set_option maxRecDepth 20000 in
theorem v2Key28Lane_circuitSound (fits : V2Key28LaneFits h8 B spans) : (S).CircuitSound R := by
  rintro u w ⟨-, -, z, hz, hp, hs, he⟩
  obtain ⟨tr, ho, -, -⟩ := v2Key28_fprime_sound h8 seed B spans fits z hz hs
  rw [he] at tr ho
  refine ⟨Key28.transition Y _ _ _ _ tr, funext fun j => ?_⟩
  change u.2 (Fin.natAdd (X).dk.cs.w j) = (Circuit.Key28.read Y
    (circuitEnv ((X).lay.decodeLaneCBase 7 w))).2.x j
  rw [← ho, ← hp]
  rfl

def Key28Terminal : Prop :=
  V2Key28LaneFits h8 B spans → B.FitsSpans spans →
  ∀ (a : Circuit.Key28.Advice) (i : Input (Y).types) (o : Output (Y).types)
    (W : (Y).types.RunningWitness) (b : ℕ),
    i.key = (X).ppElems → i.iteration < 64 →
    (v2SamplerT27B8.scheme Y a).Transition i o → Circuit.Key28.Honest Y a i o →
    let C := Key28.chain X
    b ≤ 24576 → LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) b
      (toLaneAcc (X).idx (X).bits o.runningNext) (fun j => RqC.toRq (W j)) →
    let z := Circuit.Key28.write Y a i o
    let w := (X).lay.encodeLaneCBase 7 z
    let u := ((X).key *ᵥ w, (X).dk.cs.pubOf z)
    (S).AcceptsSplit (P := (Y).types.RunningWitness × (Y).types.FreshWitness)
      (fun n U f pair => (R).running (n - 1) U pair.1 ∧ (R).fresh f pair.2)
      ⟨i.iteration + 1, i.z0, o.zNext, some ⟨o.runningNext, u, (i.proof, a), W, w⟩⟩

set_option maxRecDepth 20000 in
set_option maxHeartbeats 1200000 in
theorem v2Key28Lane_terminal : Key28Terminal h8 seed B spans := by
  unfold Key28Terminal
  intro fits hs a i o W b hk hi tr hon C hb hr z w u
  have hq : i.iteration + 1 < Q := by have := v1_hk; omega
  obtain ⟨hsat, hout⟩ := v2Key28_fprime_encodes h8 seed B spans fits a i o tr hq hon
  have enc := v2Key28_radix_encoding h8 seed B spans fits hs a i o tr
  have hz : ∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1 := by
    intro j hj
    unfold z Circuit.Key28.write ccsOf
    rw [ite_eq_left hj]
  have fresh := Key28.fresh_write X z hz hsat w enc.1 enc.2
  exact ⟨Nat.succ_pos _, hout.trans (Key28.output_hash Y a i o _ hk tr),
    ⟨hr.1, Key28.running_bound b (i.iteration + 1 - 1) hb _ hr.2.1, hr.2.2⟩, fresh⟩

theorem v2Key28Lane_complete : Key28.Complete X ∧ Key28Terminal h8 seed B spans :=
  ⟨Key28.complete X, v2Key28Lane_terminal h8 seed B spans⟩

def Key28Knowledge : Prop :=
  Key28.Extraction X ∧ (∀ j ≤ 64, Key28.beta j ≤ Params.v2Key28.wholeL2MSIS.β) ∧
    Params.v2Key28.wholeL2MSIS.β < Params.adps16Ceiling ∧
    v2SamplerT27B8.BoundedTransition 27 ∧ (S).CircuitSound R ∧ Key28.Sound S R

theorem v2Key28Lane_knowledgeSound (fits : V2Key28LaneFits h8 B spans) :
    Key28Knowledge h8 seed B spans := by
  have hc := v2Key28Lane_circuitSound h8 seed B spans fits
  exact ⟨Key28.extraction X rfl, fun _ => Key28.beta_le, Params.v2Key28_bounds_below_ceiling.1,
    v2SamplerT27B8_transition, hc, Key28.sound _ _ hc⟩

open ProtogaLattice.Compression.Verifier Lane.CompressionKey Lane.DirectFile Lane.CompressedTranscript Lane.CompressedArgument

local notation "KT" => Key28.types Y

def Key28CompressedKnowledge : Prop :=
  Key28Knowledge h8 seed B spans ∧
  (∀ a b : KeyRecord, a.Fits → b.Fits → encodeVK2 a = encodeVK2 b → a = b) ∧
  (∀ p k runs w ops, Diverged
    (runFrom (freshOnlyStart p k runs (Fin.ofNat Q 16) w) ops).2
    (runFrom (freshOnlyStart p k runs (Fin.ofNat Q 17) w) ops).2) ∧
  ∀ {n : ℕ} (L : Fin n → SpanLayout ℓz (2 ^ 18) (2 ^ 6))
    (cs : Fin n → FieldCCS (ZMod Q) (6 + 18) ℓz 4)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (layout : Compress.Layout n),
    let P := Key28.compression (Key28.chain X).A L cs bound table layout
    ∀ vf : VerifierData P, Key28.Fits (Key28.chain X).A L cs bound table layout vf →
      WellFormed P → CountsNonzero P → MatrixSpec vf →
      (∀ c, (P.shape c).witness.vars - P.laneVars ≤ P.keyBlockVars) →
      ∀ {D : Type} (accept : ℕ → (KT).Running → (KT).Fresh → D → Prop)
        (extract : ℕ → (KT).Running → (KT).Fresh → D → (KT).RunningWitness × (KT).FreshWitness)
        (queries : ℕ) (opening : ℝ),
        Key28.Transfer (Key28.chain X).A L cs bound table layout S R accept extract vf queries opening

theorem v2Key28Lane_knowledgeSound_compressed (fits : V2Key28LaneFits h8 B spans) :
    Key28CompressedKnowledge h8 seed B spans := by
  have know := v2Key28Lane_knowledgeSound h8 seed B spans fits
  refine ⟨know, fun _ _ => encodeVK2_injective, fun p k runs w ops =>
    freshOnly_never_merges p k runs wire_kind_16_ne_17 w ops, ?_⟩
  intro n L cs bound table layout P vf fit wf counts matrix keys D accept extract queries opening
  exact Key28.transfer (Key28.chain X).A L cs bound table layout S R accept extract know.2.2.2.2.1
    vf fit wf counts matrix keys queries opening

end ProtogaLattice.Exec.IVC
