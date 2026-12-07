import ProtogaLattice.Proofs.History.Checkpoint.Tree.JointSum
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Value.Causal

/-! # The single multilinear discrepancy selected by the alternate stack opening -/

namespace ProtogaLattice.Exec.IVC.CheckpointLambdaPoly
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
  CheckpointRoundCausal
  CheckpointPredecessor CheckpointJointSum CheckpointKernelCheck CheckpointValueMix
  HistoryAddressResume CheckpointSupport Math Protocols OracleComp OracleSpec
  CheckpointEndRead CheckpointTrueRound HistoryJointOracle CheckpointValueAddress
  Finset Fintype MvPolynomial RoK
open CheckpointGamma (E)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8)

noncomputable def polynomial (v w : Values) : MvPolynomial (Fin 3) E :=
  ∑ k, C (v k - w k) * eqPoly (cube ((a.lane seed).bits k))

theorem eval_eq (v w : Values) (x : Draw) :
    eval x (polynomial a seed v w) = mix a seed x v - mix a seed x w := by
  simp only [polynomial,map_sum,map_mul,eval_C,eval_eqPoly,mix,←sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro k _
  rw [eqVal_comm]
  ring

theorem degree (v w : Values) : (polynomial a seed v w).totalDegree ≤ 3 := by
  apply totalDegree_finsetSum_le
  intro k _
  apply (totalDegree_mul _ _).trans
  rw [totalDegree_C,zero_add,eqPoly_cube]
  apply (totalDegree_finsetProd _ _).trans
  calc _ ≤ ∑ _ : Fin 3, 1 := sum_le_sum fun j _ => by
         split
         · exact MvPolynomial.totalDegree_X_le _
         · exact (totalDegree_sub _ _).trans (max_le (by simp) (MvPolynomial.totalDegree_X_le _))
       _ = 3 := by simp

theorem polynomial_ne (v w : Values) (ne : v ≠ w) : polynomial a seed v w ≠ 0 := by
  intro h
  obtain ⟨i,neq⟩ := Function.ne_iff.mp ne
  have atPoint := congrArg (eval (cube ((a.lane seed).bits i) : Draw)) h
  simp only [polynomial,map_sum,map_mul,eval_C,eval_eqPoly,eqVal_cube_cube,map_zero] at atPoint
  have atOne (k : Fin 6) : ((a.lane seed).bits i = (a.lane seed).bits k) ↔ i = k := (a.lane seed).bits.injective.eq_iff
  simp only [atOne,mul_ite,mul_one,mul_zero,Fintype.sum_ite_eq] at atPoint
  exact neq (sub_eq_zero.mp atPoint)

noncomputable def actual (H : Oracle) (f : File a seed) (uv : Witness × Witness) (b : Bool) : Values :=
  if b then readings a seed H f 1 uv.2 else readings a seed H f (RqC.toRq f.running.u) uv.1
def claim (f : File a seed) (b : Bool) : Values := if b then f.proof.v1 else f.proof.v0

structure Comparison where
  fresh : Bool
  advertised : Values
  recovered : Values

def select (freshClaim freshRead runningClaim runningRead : Values) : Comparison :=
  if freshClaim ≠ freshRead then ⟨true,freshClaim,freshRead⟩ else ⟨false,runningClaim,runningRead⟩

noncomputable def reference (H : Oracle) (f : File a seed) (uv : Witness × Witness) :=
  select (claim a seed f true) (actual a seed H f uv true) (claim a seed f false) (actual a seed H f uv false)

theorem reference_ne (H : Oracle) (f : File a seed) (uv : Witness × Witness)
    (wrong : ∃ b, claim a seed f b ≠ actual a seed H f uv b) :
    (reference a seed H f uv).advertised ≠ (reference a seed H f uv).recovered := by
  unfold reference select
  split
  next ne => exact ne
  next eq =>
    obtain ⟨b,ne⟩ := wrong
    cases b
    · exact ne
    · exact (eq ne).elim

noncomputable def Comparison.polynomial (cmp : Comparison) := CheckpointLambdaPoly.polynomial a seed cmp.advertised cmp.recovered

theorem fixed_comparison (cmp : Comparison) :
    (𝔼 x : Draw, if cmp.advertised ≠ cmp.recovered ∧ MvPolynomial.eval x (cmp.polynomial a seed) = 0 then (1:ℝ) else 0)
      ≤ 3/(Params.v1Modulus:ℝ)^2 := by
  classical
  by_cases ne : cmp.advertised = cmp.recovered
  · simp only [ne,ne_self_iff_false,false_and,ite_false,Fintype.expect_const]
    positivity
  · have yes : (cmp.advertised ≠ cmp.recovered) = True := eq_true ne
    simp only [yes,true_and,Comparison.polynomial,eval_eq,sub_eq_zero]
    exact CheckpointValueMix.uniform a seed _ _ ne

theorem checked_mix (H : Oracle) (s : Submission a seed) (uv : Witness × Witness)
    (ok : evalWithAnswerFn (answer H) (check a seed s) = true)
    (rows : ∀ b : Bool, witnessRow a seed H s.1 (if b then uv.2 else uv.1) b = 0) :
    ∀ b, mix a seed (ch a seed H s.1).lam (claim a seed s.1 b) = mix a seed (ch a seed H s.1).lam (actual a seed H s.1 uv b) := by
  let X := a.lane seed
  let f := s.1
  let c := ch a seed H f
  let L := toRqLin (laneToLinC X.idx X.bits f.running)
  let C := laneCf (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis L c.βlo c.ρ
  have exactRow := ctR_of_laneStackRows (negaCoeffRep Params.v1Modulus 64) Fq2.basis (negaRingTwist Params.v1Modulus 64)
    (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus) X.bits (X.dk.cs.toSpec.priv X.dk.cs.pubSet) c.ρ C c.lam
  have valid := (decision_iff a seed f s.2 _).2 ((checked_row a seed H s).1 ok)
  simp only [decision,laneHolds,Bool.and_eq_true,decide_eq_true_eq] at valid
  intro b
  cases b
  · exact valid.1.2.2.symm.trans ((ctRC_eq _).trans (exactRow _ _ uv.1 (congrFun (rows false))))
  · exact valid.1.2.1.2.symm.trans ((ctRC_eq _).trans (exactRow 1 _ uv.2 (congrFun (rows true))))

end ProtogaLattice.Exec.IVC.CheckpointLambdaPoly
