import ProtogaLattice.Proofs.History.Checkpoint.Tree.StackLoss

/-! # Joint accounting for the sum-check rounds and the terminal stacking challenge -/

namespace ProtogaLattice.Exec.IVC.CheckpointJointSum

open AdaptiveFoldGame HistoryAddressResume HistoryByteSubmission CheckpointSupport CheckpointPairLoss CheckpointEndRead
  CheckpointValueMix CheckpointNestedPair CheckpointValueAddress HistoryAddressPrefixes Finset Fintype
open HistoryAdaptiveFork.ChosenFile.Retry (Tape)
open CheckpointFinalEntry (Words)
open CheckpointGamma (E)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)

theorem disjoint : Disjoint (CheckpointRound.roundKeys a seed) (keys a seed) := by
  apply Finset.disjoint_left.mpr
  intro tr round stack
  obtain ⟨⟨g,ms,j⟩,_,left⟩ := Finset.mem_image.mp round
  obtain ⟨⟨k,v,w⟩,_,right⟩ := Finset.mem_image.mp stack
  have last := CheckpointFoldTree.round_end g.val ((CheckpointRound.roundBytes ms).take (j.val+1))
    (show (CheckpointRound.roundBytes ms).take (j.val+1) ≠ [] by simp [CheckpointRound.roundBytes])
  have other : (appendValues k.val v w).getLast? = some (squeeze "sum/lambda" kindE 3) := by simp [appendValues]
  have mismatch := (Option.some.inj (last.symm.trans ((congrArg List.getLast? (left.trans right.symm)).trans other)))
  exact (by decide : (squeeze "sum/r" kindE 1).payload ≠ (squeeze "sum/lambda" kindE 3).payload) (congrArg Op.payload mismatch)

open Math Protocols CheckpointEndRead CheckpointRoundCausal

noncomputable def witnessRow (H : Oracle) (f : HistoryAdaptiveFork.ChosenFile.File a seed) (w : CheckpointTrueRound.Witness) (fresh : Bool) (i : Fin 2) :=
  let X := a.lane seed
  let c := ch a seed H f
  let L := toRqLin (laneToLinC X.idx X.bits f.running)
  let C := laneCf (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis L c.βlo c.ρ
  laneStackRow Fq2.basis (negaRingTwist Params.v1Modulus 64) (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus)
    (X.dk.cs.toSpec.priv X.dk.cs.pubSet) c.ρ (stackCf X.bits C c.lam) i (if fresh then 1 else RqC.toRq f.running.u)
    (fun j => RqC.toRq (if fresh then f.proof.Y1 j else f.proof.Y0 j)) w

noncomputable def residual (H : Oracle) (p : Pair a seed) (fresh : Bool) (i : Fin 2) :=
  let w := witnesses a seed H p
  witnessRow a seed H p.1.1 (if fresh then w.2 else w.1) fresh i

def NonzeroRow (H : Oracle) (p : Pair a seed) := ∃ b i, residual a seed H p b i ≠ 0

theorem nonzero (H : Oracle) (p : Pair a seed) (bad : Revealed a seed H p) : NonzeroRow a seed H p := by
  classical
  by_contra miss
  change ¬ ∃ b i, residual a seed H p b i ≠ 0 at miss
  push Not at miss
  let X := a.lane seed
  let f := p.1.1
  let w := witnesses a seed H p
  let c := ch a seed H f
  let L := toRqLin (laneToLinC X.idx X.bits f.running)
  let C := laneCf (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis L c.βlo c.ρ
  have exactRow := ctR_of_laneStackRows (negaCoeffRep Params.v1Modulus 64) Fq2.basis (negaRingTwist Params.v1Modulus 64)
    (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus) X.bits (X.dk.cs.toSpec.priv X.dk.cs.pubSet) c.ρ C c.lam
  rcases bad with fresh | running
  · exact fresh ((ctRC_eq _).trans (exactRow 1 _ w.2 (miss true)))
  · exact running ((ctRC_eq _).trans (exactRow (RqC.toRq f.running.u) _ w.1 (miss false)))

variable (base : Oracle)
theorem commute (t : CheckpointReportFork.Table a seed) (s : CheckpointValueLoss.Table a seed) :
    CheckpointRoundRoots.field a seed (CheckpointValueLoss.field a seed base s) t =
      CheckpointValueLoss.field a seed (CheckpointRoundRoots.field a seed base t) s := by
  funext tr i
  by_cases r : tr ∈ CheckpointRound.roundKeys a seed
  · have no := Finset.disjoint_left.mp (disjoint a seed) r
    simp [CheckpointRoundRoots.field,CheckpointValueLoss.field,CheckpointTableRetry.oracle,r,no]
  · simp [CheckpointRoundRoots.field,CheckpointValueLoss.field,CheckpointTableRetry.oracle,r]

noncomputable def mean (stat : Oracle → ℝ) :=
  𝔼 s : CheckpointValueLoss.Table a seed, 𝔼 t : CheckpointReportFork.Table a seed,
    stat (CheckpointRoundRoots.field a seed (CheckpointValueLoss.field a seed base s) t)

theorem swapped (stat : Oracle → ℝ) :
    mean a seed base stat = 𝔼 t : CheckpointReportFork.Table a seed, 𝔼 s : CheckpointValueLoss.Table a seed,
      stat (CheckpointValueLoss.field a seed (CheckpointRoundRoots.field a seed base t) s) := by
  unfold mean
  simp_rw [commute]
  exact expect_comm _ _ _

variable (A : Submitter a seed) (n : ℕ) (xs : Tape Words n) (m k : ℕ)

noncomputable def reported (event : Oracle → Pair a seed → Prop) (H : Oracle) :=
  mass (∃ p, CheckpointPairLoss.original a seed A n xs H = some p ∧ event H p)

noncomputable def roundLoss (G : Oracle) :=
  let H := CheckpointRoundRoots.field a seed G
  let P := CheckpointReportFork.submit a seed Prod.fst (reports a seed A n xs)
  (𝔼 t : CheckpointReportFork.Table a seed, 𝔼 ys : Tape E m, mass (Exposed a seed A n xs m (H t) ys)) +
    readCost a seed G A * (8/(Params.v1Modulus:ℝ)^2) + readCost a seed G P * CheckpointReportFork.loss m

noncomputable def stackingLoss (G : Oracle) :=
  let H := CheckpointValueLoss.field a seed G
  let P := CheckpointReportFork.submit a seed Prod.fst (reports a seed A n xs)
  (𝔼 t : CheckpointValueLoss.Table a seed, 𝔼 ys : Tape Draw k, mass (CheckpointStackLoss.BreakFound a seed A n xs k (H t) ys)) +
    CheckpointStackLoss.cost a seed G A * (3/(Params.v1Modulus:ℝ)^2) +
    CheckpointStackLoss.cost a seed G P * (1/((k:ℝ)+1)+1/(Params.v1Modulus:ℝ)^6)

theorem combined :
    let rate := fun event => mean a seed base (reported a seed A n xs event)
    rate (WrongStart a seed) ≤ rate (NonzeroRow a seed) +
      (𝔼 t : CheckpointReportFork.Table a seed, stackingLoss a seed A n xs k (CheckpointRoundRoots.field a seed base t)) +
      (𝔼 s : CheckpointValueLoss.Table a seed, roundLoss a seed A n xs m (CheckpointValueLoss.field a seed base s)) := by
  intro rate
  have round := expect_le_expect (s := univ) fun (s : CheckpointValueLoss.Table a seed) _ =>
    initial_sum a seed A n xs m (CheckpointValueLoss.field a seed base s)
  rw [expect_add_distrib] at round
  have widen : rate (Revealed a seed) ≤ rate (NonzeroRow a seed) := by
    apply expect_le_expect
    intro s _
    apply expect_le_expect
    intro t _
    unfold reported mass
    split
    · rename_i yes
      obtain ⟨p,got,bad⟩ := yes
      rw [ite_eq_left ⟨p,got,nonzero a seed _ p bad⟩]
    · split <;> norm_num
  apply le_trans _ (add_le_add_left (add_le_add_left widen _) _)
  apply round.trans
  apply add_le_add_left
  change rate (WrongRead a seed) ≤ rate (Revealed a seed) + _
  have left := swapped a seed base (reported a seed A n xs (WrongRead a seed))
  have right := swapped a seed base (reported a seed A n xs (Revealed a seed))
  change mean _ _ _ _ ≤ mean _ _ _ _ + _
  rw [left,right]
  have h (t : CheckpointReportFork.Table a seed) :
      (𝔼 s, reported a seed A n xs (WrongRead a seed) (CheckpointValueLoss.field a seed (CheckpointRoundRoots.field a seed base t) s)) ≤
      (𝔼 s, reported a seed A n xs (Revealed a seed) (CheckpointValueLoss.field a seed (CheckpointRoundRoots.field a seed base t) s)) +
      stackingLoss a seed A n xs k (CheckpointRoundRoots.field a seed base t) := by
    simpa only [stackingLoss,reported,add_assoc] using
      (CheckpointStackLoss.charged a seed A n xs k (CheckpointRoundRoots.field a seed base t)).1
  rw [← expect_add_distrib]
  exact expect_le_expect (fun t _ => h t)

end ProtogaLattice.Exec.IVC.CheckpointJointSum
