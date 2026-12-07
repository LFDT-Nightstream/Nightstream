import ProtogaLattice.Proofs.History.Checkpoint.Replay.Prefix.Row
import ProtogaLattice.Proofs.History.Checkpoint.Fold.Residual
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Uniform
import ProtogaLattice.Proofs.History.Checkpoint.Block.Wide

/-! # The saved witness’s row over a fresh final permutation block -/

namespace ProtogaLattice.Exec.IVC.CheckpointPrefixProjection
open Math Protocols Protocols.IVC LaneCost Relations CheckpointPrefixRow
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "R" => RqC Params.v1Modulus 64

def part (U : k.lane.types.Running) (u : R) (Y : Fin 2 → R) (W : k.lane.types.RunningWitness) (i : Fin 2) :=
  laneRowsC k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs {U with u := u,Y := Y} W i

theorem affine_line (U : k.lane.types.Running) (u c : R) (Y Z : Fin 2 → R)
    (W V : k.lane.types.RunningWitness) (i : Fin 2) :
    part k U (u+c) (Y+c • Z) (W+c • V) i = part k U u Y W i + c * part k U 1 Z V i := by
  apply RqC.toRq_injective
  simp only [part,toRq_laneRowsC,toLaneAcc,Pi.add_apply,Pi.smul_apply,smul_eq_mul,RqC.toRq_add,RqC.toRq_mul,RqC.toRq_one]
  let U' := toLaneAcc k.lane.idx k.lane.bits U
  have h := laneStackRow_add_smul (Fq2.basis (q := Params.v1Modulus) (r := 2))
    (negaRingTwist Params.v1Modulus 64) (binEquiv 19) (k.lane.lay.span.toLayout Params.v1Modulus)
    (k.lane.dk.cs.toSpec.priv k.lane.dk.cs.pubSet) U'.r U'.G i c.toRq u.toRq 1
    (fun j => (Y j).toRq) (fun j => (Z j).toRq) (fun j => (W j).toRq) (fun j => (V j).toRq)
  simp only [mul_one] at h
  exact h

theorem affine (U : k.lane.types.Running) (u c : R) (Y Z : Fin 2 → R) (W : k.lane.types.RunningWitness) (i : Fin 2) :
    part k U (u+c) (Y+c • Z) W i = part k U u Y W i + c * part k U 1 Z 0 i := by
  simpa only [smul_zero,add_zero] using affine_line k U u c Y Z W 0 i

abbrev Challenges := StackChallenges Params.v1Modulus 2 64 6 25 3

def output (inp : Input k.lane.types) (ch : Challenges) (a c : R) :=
  laneOut k.lane.idx k.lane.bits (transcript k inp) {ch with αF := a,c := c} inp.proof

def residual (inp : Input k.lane.types) (ch : Challenges) (W : k.lane.types.RunningWitness) (a c : R) :=
  let V := output k inp ch a c
  CheckpointInnerPrefix.rowSum k V W - V.e

theorem along_line (i : Input k.lane.types) (ch : Challenges) (a c : R) (W V : k.lane.types.RunningWitness) :
    let U := output k i ch 0 0
    let b := ch.σ + a*ch.δ
    let base := part k U i.running.u i.proof.Y0 W
    let slope := part k U 1 i.proof.Y1 V
    CheckpointPrefixProjection.residual k i ch (W+c • V) a c =
      (base 0 + b * base 1 - i.proof.F 0 * a) + c * (slope 0 + b * slope 1) := by
  intro U b base slope
  let next := output k i ch a c
  have eqn (j : Fin 2) : laneRowsC k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs next (W+c • V) j =
      base j + c * slope j := by
    have h := affine_line k U i.running.u c i.proof.Y0 i.proof.Y1 W V j
    change _ = base j + c * slope j at h
    unfold part at h
    simpa only [next,U,output,laneOut,withTab₂,execVerifier,pointFoldInput,CheckpointPrefixRow.transcript,laneRowsC,withTab] using h
  have beta : next.β 0 = b := by simp [next,output,laneOut,withTab₂,execVerifier,pointFoldInput,sigmaVec,b]
  have target : next.e = i.proof.F 0 * a := by simp [next,output,laneOut,withTab₂,execVerifier,pointFoldInput]
  change (∑ j : Fin 2, pow next.β j * laneRowsC _ _ _ _ next (W+c • V) j) - next.e = _
  simp [Fin.sum_univ_two,pow,beta,target,eqn]
  ring

theorem projection (inp : Input k.lane.types) (ch : Challenges) (W : k.lane.types.RunningWitness) (a c : R) :
    let U := output k inp ch 0 0
    let base := part k U inp.running.u inp.proof.Y0 W
    let slope := part k U 1 inp.proof.Y1 0
    residual k inp ch W a c = base 0 + c * slope 0 +
      (ch.σ + a * ch.δ) * (base 1 + c * slope 1) - inp.proof.F 0 * a := by
  intro U base slope
  rw [show W = W+c • (0 : k.lane.types.RunningWitness) by rw [smul_zero,add_zero]]
  rw [along_line]
  ring

open CheckpointFinalEntry Finset Fintype
open scoped BigOperators Classical

theorem one_root (u v x : R) (bad : u + x*v ≠ 0) :
    (𝔼 t : Words, if u + decode t * v = 0 then (1:ℝ) else 0) ≤ (1+1/2^171)/5^64 := by
  have nz : u.toRq ≠ 0 ∨ v.toRq ≠ 0 := by
    by_contra! eqn
    obtain ⟨hu,hv⟩ := eqn
    exact bad (by rw [RqC.toRq_injective (hu.trans RqC.toRq_zero.symm),
      RqC.toRq_injective (hv.trans RqC.toRq_zero.symm),mul_zero,add_zero])
  have eqn (t : Words) : u + decode t * v = 0 ↔ u.toRq + (decode t).toRq * v.toRq = 0 := by
    rw [← RqC.toRq_mul,← RqC.toRq_add,← RqC.toRq_zero,RqC.toRq_injective.eq_iff]
  simpa only [eqn] using CheckpointFoldResidual.affine_atom u.toRq v.toRq nz

theorem fixed_line_bound (inp : Input k.lane.types) (ch : Challenges) (W V : k.lane.types.RunningWitness)
    (a₀ c₀ : R) (bad : residual k inp ch (W+c₀ • V) a₀ c₀ ≠ 0) :
    (𝔼 s : Words, 𝔼 t : Words, if residual k inp ch (W+decode t • V) (decode s) (decode t) = 0 then (1:ℝ) else 0) ≤
      2*((1+1/2^171)/5^64) := by
  let U := output k inp ch 0 0
  let base := part k U inp.running.u inp.proof.Y0 W
  let slope := part k U 1 inp.proof.Y1 V
  let intercept (a : R) := base 0 + (ch.σ + a * ch.δ) * base 1 - inp.proof.F 0 * a
  let gradient (a : R) := slope 0 + (ch.σ + a * ch.δ) * slope 1
  have atC (a c : R) : residual k inp ch (W+c • V) a c = intercept a + c * gradient a :=
    along_line k inp ch a c W V
  let h₀ := base 0 + c₀*slope 0 + ch.σ*(base 1+c₀*slope 1)
  let h₁ := ch.δ*(base 1+c₀*slope 1) - inp.proof.F 0
  have atA (a : R) : residual k inp ch (W+c₀ • V) a c₀ = h₀ + a*h₁ := by
    rw [atC]
    unfold intercept gradient h₀ h₁
    ring
  let atom : ℝ := (1+1/2^171)/5^64
  have conditional (s : Words) :
      (𝔼 t : Words, if residual k inp ch (W+decode t • V) (decode s) (decode t) = 0 then (1:ℝ) else 0) ≤
        (if residual k inp ch (W+c₀ • V) (decode s) c₀ = 0 then (1:ℝ) else 0) + atom := by
    split
    · apply le_trans _ (le_add_of_nonneg_right (by positivity : 0 ≤ (1+1/2^171)/(5:ℝ)^64))
      apply le_trans _ (Fintype.expect_const (ι := Words) (1:ℝ)).le
      apply expect_le_expect
      intro t _
      split <;> norm_num
    · rename_i nz
      simp only [atC] at nz ⊢
      exact (one_root _ _ c₀ nz).trans (le_of_eq (zero_add atom).symm)
  calc
    _ ≤ _ := expect_le_expect (fun s _ => conditional s)
    _ = _ := expect_add_distrib _ _ _
    _ ≤ atom + atom := by
      simp only [atA] at bad ⊢
      exact add_le_add (one_root _ _ a₀ bad) (Fintype.expect_const atom).le
    _ = _ := (two_mul atom).symm

theorem fixed_witness_bound (inp : Input k.lane.types) (ch : Challenges) (W : k.lane.types.RunningWitness)
    (a₀ c₀ : R) (bad : residual k inp ch W a₀ c₀ ≠ 0) :
    (𝔼 s : Words, 𝔼 t : Words, if residual k inp ch W (decode s) (decode t) = 0 then (1:ℝ) else 0) ≤
      2*((1+1/2^171)/5^64) := by
  simpa only [smul_zero,add_zero] using fixed_line_bound k inp ch W 0 a₀ c₀ (by simpa only [smul_zero,add_zero] using bad)

open CheckpointPermutation CheckpointFullOutput
open CheckpointFinalBlock (alphaWords finalWords)
local notation "Q" => Params.v1Modulus

def splitFinal : Block ≃ (Words × Words) × ((Fin 2 → Fin Q) × (Fin 4 → Fin Q)) where
  toFun b := ((alphaWords b,finalWords b),(fun i => b.1 ⟨10+i.val,by have := i.isLt; change _ < 12; omega⟩,b.2))
  invFun t := (Fin.append t.1.1 (Fin.append t.1.2 t.2.1),t.2.2)
  left_inv b := by apply Prod.ext; · funext i; fin_cases i <;> rfl
                   · rfl
  right_inv t := by
    obtain ⟨⟨a,c⟩,d,b⟩ := t
    apply Prod.ext
    · apply Prod.ext <;> funext i <;> fin_cases i <;> rfl
    · apply Prod.ext
      · funext i; fin_cases i <;> rfl
      · rfl

theorem block_mean (test : Words → Words → ℝ) :
    (𝔼 b : Block, test (alphaWords b) (finalWords b)) = 𝔼 a : Words, 𝔼 c : Words, test a c := by
  rw [Fintype.expect_equiv splitFinal (fun b => test (alphaWords b) (finalWords b)) (fun t => test t.1.1 t.1.2) (fun _ => rfl),
    ←univ_product_univ,expect_product]
  simp only [Fintype.expect_const,←univ_product_univ,expect_product]

theorem fresh_line_bound (inp : Input k.lane.types) (ch : Challenges) (W V : k.lane.types.RunningWitness)
    (a₀ c₀ : R) (bad : residual k inp ch (W+c₀ • V) a₀ c₀ ≠ 0)
    (h : Hist Block) (p₀ : Completion h) (x : Block) (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^16) :
    (𝔼 p : Completion h, if residual k inp ch (W+decode (finalWords (p.val x)) • V) (decode (alphaWords (p.val x))) (decode (finalWords (p.val x))) = 0
      then (1:ℝ) else 0) ≤ 2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-h.length : ℕ)) := by
  let test (b : Block) := decide (residual k inp ch (W+decode (finalWords b) • V) (decode (alphaWords b)) (decode (finalWords b)) = 0)
  let stat (p : Completion h) := if test (p.val x) then (1:ℝ) else 0
  let anchor : Unused h := ⟨p₀.val x,current_unused fresh p₀⟩
  let ref := (split fresh anchor p₀).1
  let : Nonempty (Reference x anchor.val h) := ⟨ref⟩
  have pop : (𝔼 b : Block, if test b then (1:ℝ) else 0) ≤ 2*((1+1/2^171)/5^64) := by
    simp only [test,decide_eq_true_eq]
    rw [block_mean (fun a c => if residual k inp ch (W+decode c • V) (decode a) (decode c) = 0 then (1:ℝ) else 0)]
    exact fixed_line_bound k inp ch W V a₀ c₀ bad
  suffices goal : (𝔼 p : Completion h, stat p) ≤ _ by
    simpa only [stat,test,decide_eq_true_eq] using goal
  rw [independent fresh anchor stat]
  have eval (r : Reference x anchor.val h) (y : Unused h) :
      stat ((split fresh anchor).symm (r,y)) = if test y.val then (1:ℝ) else 0 := by
    unfold stat
    rw [show ((split fresh anchor).symm (r,y)).val x = y.val from replace_at ..]
  simp only [eval,Fintype.expect_const]
  simpa only [CheckpointLambdaUniform.block_card,Nat.cast_pow] using
    CheckpointLambdaUniform.restrict_output test _ pop h h.length le_rfl
      (CheckpointLambdaUniform.block_card.symm ▸ room)

theorem fresh_bound (inp : Input k.lane.types) (ch : Challenges) (W : k.lane.types.RunningWitness)
    (a₀ c₀ : R) (bad : residual k inp ch W a₀ c₀ ≠ 0)
    (h : Hist Block) (p₀ : Completion h) (x : Block) (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^16) :
    (𝔼 p : Completion h, if residual k inp ch W (decode (alphaWords (p.val x))) (decode (finalWords (p.val x))) = 0
      then (1:ℝ) else 0) ≤ 2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-h.length : ℕ)) := by
  simpa only [smul_zero,add_zero] using fresh_line_bound k inp ch W 0 a₀ c₀
    (by simpa only [smul_zero,add_zero] using bad) h p₀ x fresh room

open AdaptiveFoldGame CheckpointBlockLeaf CheckpointRoundCausal
open CheckpointFinalBlock (finalInput absorbProgram beforeF)
local notation "seed" => List.ofFn k.seed

def embeddedFile (inp : Input k.lane.types) : FoldClaim k.lane.types :=
  ⟨inp.iteration-1,inp.running,inp.fresh,inp.proof,inp.running,0⟩

noncomputable def verifierRow (inp : Input k.lane.types) (W : k.lane.types.RunningWitness) (q : Equiv.Perm Block) :=
  let H := leafOracle k.app seed q
  let st := transcript k inp
  let next := laneOut k.lane.idx k.lane.bits st
    (laneChallenges (LaneReplyFork.withOracle k.lane.xof H) st inp.proof) inp.proof
  CheckpointInnerPrefix.rowSum k next W = next.e

theorem logged_line_bound (inp : Input k.lane.types) (W V : k.lane.types.RunningWitness) (key : inp.key = k.lane.scheme.key)
    (h : Hist Block) (p : Completion h) (a₀ c₀ : R) :
    let f := embeddedFile k inp
    let early := ch k.app seed (leafOracle k.app seed p.val) f
    let x := finalInput k.app seed f p.val
    (∀ e ∈ (absorbProgram (tag k.app seed) (beforeF k.app seed f) (RqC.encodeVec inp.proof.F)).trace p.val, e ∈ h) →
    x ∉ h.map Prod.fst → h.length < Q^16 → residual k inp early (W+c₀ • V) a₀ c₀ ≠ 0 →
    (𝔼 q : Completion h, if verifierRow k inp (W+decode (finalWords (q.val x)) • V) q.val then (1:ℝ) else 0) ≤
      2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-h.length : ℕ)) := by
  intro f early x logged fresh room bad
  have st : transcript k inp = HistoryFoldCollision.fileStatement k.app seed f := by
    simp only [transcript,HistoryFoldCollision.fileStatement,embeddedFile,f,key]
  have check (q : Completion h) : verifierRow k inp (W+decode (finalWords (q.val x)) • V) q.val ↔
      residual k inp early (W+decode (finalWords (q.val x)) • V) (decode (alphaWords (q.val x))) (decode (finalWords (q.val x))) = 0 := by
    have prior := CheckpointBlockWide.original_challenges k.app seed f p.val q.val
      (fun e mem => q.property e (logged e mem))
    unfold verifierRow residual output
    rw [sub_eq_zero]
    have choices : laneChallenges (LaneReplyFork.withOracle k.lane.xof (leafOracle k.app seed q.val))
        (transcript k inp) inp.proof = {early with αF := decode (alphaWords (q.val x)), c := decode (finalWords (q.val x))} := by
      rw [st]
      exact prior
    dsimp only
    rw [choices]
  simp only [check]
  exact fresh_line_bound k inp early W V a₀ c₀ bad h p x fresh room

theorem logged_row_bound (inp : Input k.lane.types) (W : k.lane.types.RunningWitness) (key : inp.key = k.lane.scheme.key)
    (h : Hist Block) (p : Completion h) (a₀ c₀ : R) :
    let f := embeddedFile k inp
    let early := ch k.app seed (leafOracle k.app seed p.val) f
    let x := finalInput k.app seed f p.val
    (∀ e ∈ (absorbProgram (tag k.app seed) (beforeF k.app seed f) (RqC.encodeVec inp.proof.F)).trace p.val, e ∈ h) →
    x ∉ h.map Prod.fst → h.length < Q^16 → residual k inp early W a₀ c₀ ≠ 0 →
    (𝔼 q : Completion h, if verifierRow k inp W q.val then (1:ℝ) else 0) ≤
      2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-h.length : ℕ)) := by
  intro f early x logged fresh room bad
  simpa only [smul_zero,add_zero] using logged_line_bound k inp W 0 key h p a₀ c₀ logged fresh room
    (by simpa only [smul_zero,add_zero] using bad)

end ProtogaLattice.Exec.IVC.CheckpointPrefixProjection
