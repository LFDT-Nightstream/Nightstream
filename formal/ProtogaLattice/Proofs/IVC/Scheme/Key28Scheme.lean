import ProtogaLattice.Proofs.IVC.Scheme.Key28Bridge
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

variable {n : ℕ} (Z : Key28Shape n) (i : ℕ) (z z' : Z.types.State)
  (U : Z.types.Running) (u : Z.types.Fresh) (π : Z.types.Proof) (a : Circuit.Key28.Advice)
  (W : Z.types.RunningWitness) (w : Z.types.FreshWitness)

def Terminal : Prop :=
  (scheme Z).AcceptsSplit (P := Z.types.RunningWitness × Z.types.FreshWitness)
    (fun k A f pair =>
      let C := chain Z
      LaneAccRelWholeL2 C.bE C.rt C.pos C.lay C.A (C.cs.priv C.P)
        (100663296 + ((64 - (k - 1) : ℕ) : ℝ) * 27 * 12288) (toLaneAcc Z.idx Z.bits A)
        (fun j => RqC.toRq (pair.1 j)) ∧ fresh Z f pair.2)
    ⟨i + 1, z, z', some ⟨U, u, (π, a), W, w⟩⟩

theorem terminal (b : ℕ) (hb : b ≤ 24576) (hr : Running Z b U W) (hf : fresh Z u w)
    (hh : Z.scheme.out u = Z.stateHash ⟨Z.ppElems, i+1, z, z', U⟩) :
    Terminal Z i z z' U u π a W w :=
  ⟨Nat.succ_pos _, hh, ⟨hr.1, running_bound b (i+1-1) hb _ hr.2.1, hr.2.2⟩, hf⟩

def TerminalFor (write : Writer Z) : Prop :=
  ∀ (a : Circuit.Key28.Advice) (i : Input Z.types) (o : Output Z.types)
    (W : Z.types.RunningWitness) (b : ℕ),
    i.key = Z.ppElems → i.iteration < 64 →
    (v2SamplerT27B8.scheme Z a).Transition i o → Circuit.Key28.ValidAdvice Z i a →
    Running Z b o.runningNext W → b ≤ 24576 →
    let z := write a i o
    let w := Z.lay.encodeLaneCBase 7 z
    let u := (Z.key *ᵥ w, Z.dk.cs.pubOf z)
    Terminal Z i.iteration i.z0 o.zNext o.runningNext u i.proof a W w

theorem terminal_for (write : Writer Z) (hw : Encodes Z write) : TerminalFor Z write := by
  intro a i o W b hk hi tr hon hr hb z w u
  have enc := hw a i o tr hi hon
  have hh : o.x = Z.stateHash ⟨i.key, i.iteration + 1, i.z0, o.zNext, o.runningNext⟩ := tr.2.2.1
  rw [hk] at hh
  exact terminal Z i.iteration i.z0 o.zNext o.runningNext u i.proof a W w b hb hr enc.1 (enc.2.trans hh)

end Key28

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span)

local notation "Y" => v2Key28LaneBase h8 seed B spans

local notation "X" => v2Key28LaneIVC h8 seed B spans

set_option maxRecDepth 20000
set_option maxHeartbeats 1200000

noncomputable def v2Key28LaneRelations : Relations (Key28.types X) where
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

theorem Key28.finalCheck_running (k : ℕ) (U : (X).types.Running) (W : (X).types.RunningWitness)
    (h : Key28.finalCheck X k U W) : (R).running k U W := by
  obtain ⟨hk, hd⟩ := h
  have hr := (RadixSeven.laneDecide_iff _ _ _ _ _ _ _ _).mp hd
  exact ⟨hr.1, Key28.running_bound (k * 384) k (by omega) _ hr.2.1, hr.2.2⟩

def Key28.Sound : Prop :=
  ∀ {Admitted : NifsAdversary (Key28.types X) → Prop} {StageAdmitted : Stage (Key28.types X) (X).types.RunningWitness → Prop}
    {Efficient : (A : NifsAdversary (Key28.types X)) → NifsExtractor A → Prop} {ε : ℝ},
    Assumption1 S R Admitted Efficient ε → Closed S R Admitted StageAdmitted Efficient →
    ∀ (A : Adversary (Key28.types X) (X).types.RunningWitness) (n : ℕ),
      StageAdmitted (A.stage S fun _ _ W => W) → (∀ t, (A.claim t).steps ≤ n) →
      ∃ ch : Chain S R (A.stage S fun _ _ W => W) n, ch.Efficient Efficient ∧
        ((ch.last.failures S R (Key28.finalCheck X)).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape

theorem Key28.sound (hc : (S).CircuitSound R) : Key28.Sound h8 seed B spans := by
  intro Admitted StageAdmitted Efficient ε ha hcl A n hs hn
  obtain ⟨ch, he, hf⟩ := Scheme.knowledgeSound S R ha hc hcl A n
    (deciderSound_clear S R (decide := Key28.finalCheck X) (Key28.finalCheck_running h8 seed B spans) A) hs hn
  rw [add_zero] at hf
  exact ⟨ch, he, hf⟩

theorem v2Key28Lane_circuitSound (fits : V2Key28LaneFits h8 B spans) : (S).CircuitSound R := by
  intro u w hf
  obtain ⟨z, hz, hp, hs, he⟩ := Key28.fresh_read X u w rfl hf
  obtain ⟨tr, ho, -, hq⟩ := v2Key28_fprime_sound h8 seed B spans fits z hz hs
  have ha := Circuit.Key28.advice_sound h8 seed B spans fits z hz hs
  have ht := (key28_transition h8 seed B spans _ _ _).mpr tr
  have hf' := Key28.transition X (key28_profile h8 seed B spans) _ _ _ ht ha (Nat.lt_of_succ_lt hq)
  rw [he] at hf' ho
  refine ⟨hf', funext fun j => ?_⟩
  change u.2 (Fin.natAdd (X).dk.cs.w j) = (Circuit.Key28.read Y
    (circuitEnv ((X).lay.decodeLaneCBase 7 w))).2.x j
  rw [← ho, ← hp]
  rfl

def Key28Terminal := Key28.TerminalFor X (Circuit.Key28.write Y)

theorem v2Key28Lane_terminal (fits : V2Key28LaneFits h8 B spans) (hs : B.FitsSpans spans) :
    Key28Terminal h8 seed B spans :=
  Key28.terminal_for X (Circuit.Key28.write Y) (key28_encodes h8 seed B spans fits hs)

def Key28Complete : Prop :=
  V2Key28LaneFits h8 B spans → B.FitsSpans spans →
    ∀ (z : (X).types.State) (ws : List (X).types.Witness),
      (S).ValidRun z ws → ws.length ≤ 64 → Key28.NoncesFound X z (Circuit.Key28.write Y) ws →
      (S).Accepts (Key28.finalCheck X)
        ⟨ws.length, z, ws.foldl (X).F z, Key28.prove X (Circuit.Key28.write Y) z ws⟩

theorem v2Key28Lane_run : Key28Complete h8 seed B spans :=
  fun fits hs => Key28.complete_on X (Circuit.Key28.write Y)
    (key28_profile h8 seed B spans) (key28_encodes h8 seed B spans fits hs)

theorem v2Key28Lane_complete : Key28Complete h8 seed B spans ∧
    (V2Key28LaneFits h8 B spans → B.FitsSpans spans → Key28Terminal h8 seed B spans) :=
  ⟨v2Key28Lane_run h8 seed B spans, v2Key28Lane_terminal h8 seed B spans⟩

theorem v2Key28Lane_reverse (fits : V2Key28LaneFits h8 B spans) : Key28.Sound h8 seed B spans :=
  Key28.sound h8 seed B spans (v2Key28Lane_circuitSound h8 seed B spans fits)

def Key28Knowledge : Prop :=
  Key28.Extraction X ∧ (∀ j ≤ 64, Key28.beta j ≤ Params.v2Key28.wholeL2MSIS.β) ∧
    Params.v2Key28.wholeL2MSIS.β < Params.adps16Ceiling ∧
    v2SamplerT27B8.BoundedTransition 27 ∧ (S).CircuitSound R ∧ Key28.Sound h8 seed B spans

theorem v2Key28Lane_knowledgeSound (fits : V2Key28LaneFits h8 B spans) :
    Key28Knowledge h8 seed B spans := by
  have hc := v2Key28Lane_circuitSound h8 seed B spans fits
  exact ⟨Key28.extraction X rfl, fun _ => Key28.beta_le, Params.v2Key28_bounds_below_ceiling.1,
    v2SamplerT27B8_transition, hc, Key28.sound h8 seed B spans hc⟩

end ProtogaLattice.Exec.IVC
