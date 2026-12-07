import ProtogaLattice.Proofs.History.Checkpoint.Tree.Rows

/-! # Sum-check polynomials fixed before a rewound round challenge -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundCausal
open AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile HistoryJointOracle CheckpointSupport
open HistoryAddressPrefixes
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8)

theorem claim_prefix {q r n : ℕ} [NeZero q] (ms ns : Fin n → List (Fq2 q r)) (u v : Fin n → Fq2 q r) (c : Fq2 q r)
    (k : ℕ) (hk : k ≤ n) (agree : ∀ i : Fin n, i.val < k → ms i = ns i ∧ u i = v i) :
    roundClaim ms u c k hk = roundClaim ns v c k hk := by
  induction k with
  | zero => rfl
  | succ k ih =>
    obtain ⟨msg,pt⟩ := agree ⟨k,hk⟩ (Nat.lt_succ_self _)
    rw [roundClaim,roundClaim,msg,pt,ih (by omega) (fun i h => agree i (by omega))]

noncomputable def ch (H : Oracle) (f : File a seed) :=
  laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof H) (fileStatement a seed f) f.proof

theorem early (H : Oracle) (f g : File a seed) (j : Fin 25) (y : CheckpointGamma.E)
    (st : fileStatement a seed f = fileStatement a seed g) :
    let G := CheckpointReportFork.replace H (CheckpointRound.addr a seed f j) y
    (ch a seed H f).α = (ch a seed G g).α ∧ (ch a seed H f).βlo = (ch a seed G g).βlo ∧
      (ch a seed H f).γ = (ch a seed G g).γ := by
  intro G
  let addr := CheckpointRound.addr a seed f j
  have nonempty : f.proof.roundBytes.take (j.val+1) ≠ [] := by simp [StackProof.roundBytes]
  have last : addr.getLast? = some (squeeze "sum/r" kindE 1) := CheckpointFoldTree.round_end _ _ nonempty
  have other (tr : List Op) (op : Op) (ne : op ≠ squeeze "sum/r" kindE 1) (n : ℕ) : G (tr ++ [op]) n = H (tr ++ [op]) n := by
    have diff : tr ++ [op] ≠ addr := by
      intro eq
      have clash := (congrArg List.getLast? eq).trans last
      exact ne (by simpa using clash)
    exact ite_eq_right diff
  have different (label : String) (n : ℕ) (h : label.toUTF8.size ≠ "sum/r".toUTF8.size) : squeeze label kindE n ≠ squeeze "sum/r" kindE 1 := by
    intro eq
    have lengths := congrArg (fun x : Op => x.label.length) eq
    change (labelBytes label).length = (labelBytes "sum/r").length at lengths
    simp only [labelBytes,ByteArray.toList,LaneCost.KeccakMachine.byteArray_length] at lengths
    apply h
    simpa using lengths
  have alpha := fun tr => other tr (squeeze "sum/alpha" kindE 25) (different _ _ (by decide)) 400
  have beta := fun tr => other tr (squeeze "sum/beta" kindE 6) (different _ _ (by decide)) 96
  have gamma := fun tr => other tr (squeeze "sum/gamma" kindE 1) (different _ _ (by decide)) 16
  simp only [ch,laneChallenges,LaneReplyFork.withOracle_reads,← st,Transcript.squeeze]
  constructor
  · apply congrArg
    exact (alpha _).symm
  constructor
  · apply congrArg
    exact (beta _).symm
  · apply congrArg
    exact (gamma _).symm

noncomputable def polynomial (H : Oracle) (f : File a seed) :=
  let X := a.lane seed
  laneRoundPolys X.idx X.bits f.running (ch a seed H f) f.proof

theorem fork_prefix (H : Oracle) (f g : File a seed) (j : Fin 25) (y : CheckpointGamma.E)
    (ok : CheckpointRoundTree.compatible a seed H j f g y) (cap : f.folds < 64) (cap' : g.folds < 64)
    (same : f.running = g.running) :
    let G := CheckpointReportFork.replace H (CheckpointRound.addr a seed f j) y
    (ch a seed H f).α = (ch a seed G g).α ∧ (ch a seed H f).βlo = (ch a seed G g).βlo ∧
    (ch a seed H f).γ = (ch a seed G g).γ ∧
      ∀ i ≤ j, polynomial a seed H f i = polynomial a seed G g i := by
  intro G
  obtain ⟨k,ms,prior,_⟩ := ok
  obtain ⟨gamma,_⟩ := CheckpointRound.compatible a seed g f j k
  obtain ⟨index,fresh,_⟩ := CheckpointGammaFork.same_inputs a seed f g gamma.symm cap cap'
  have st : fileStatement a seed f = fileStatement a seed g := by simp only [fileStatement,index,same,fresh]
  obtain ⟨alpha,beta,gamma⟩ := early a seed H f g j y st
  refine ⟨alpha,beta,gamma,fun i hi => ?_⟩
  simp only [polynomial,laneRoundPolys,roundPolys,same,beta,gamma,ms i hi]
  congr 2
  apply claim_prefix
  intro k lt
  exact ⟨ms k (le_trans (Fin.le_of_lt lt) hi),prior k (lt_of_lt_of_le lt hi)⟩

open HistoryByteSubmission HistoryAddressResume CheckpointReportFork OracleComp

theorem retained (H : Oracle) (A : Submitter a seed) (j : Fin 25) (n : ℕ) (xs : Retry.Tape CheckpointGamma.E n)
    (r s : Submission a seed) (y : CheckpointGamma.E)
    (got : (evalWithAnswerFn (answer H) (fork a seed id A j n xs)).1 = some (r,y,s)) :
    let G := replace H (CheckpointRound.addr a seed r.1 j) y
    (r.1.running ≠ s.1.running ∧ (a.lane seed).xof.digest r.1.running = (a.lane seed).xof.digest s.1.running) ∨
      ((ch a seed H r.1).α = (ch a seed G s.1).α ∧ (ch a seed H r.1).βlo = (ch a seed G s.1).βlo ∧
       (ch a seed H r.1).γ = (ch a seed G s.1).γ ∧ (∀ i ≤ j, polynomial a seed H r.1 i = polynomial a seed G s.1 i) ∧
       (∀ i < j, (ch a seed H r.1).ρ i = (ch a seed G s.1).ρ i) ∧ (ch a seed H r.1).ρ j ≠ y ∧ (ch a seed G s.1).ρ j = y) := by
  intro G
  obtain ⟨left,right,key,diff⟩ := CheckpointReportFork.retained a seed id A j H n xs r s y got
  have cap := CheckpointTreeRows.depth a seed H r ((validation a seed id A H r).1 left).2
  have cap' := CheckpointTreeRows.depth a seed G s ((validation a seed id A G s).1 right).2
  have ok := CheckpointRoundTree.compatible_of_hit a seed H j r.1 s.1 y key diff
  by_cases same : r.1.running = s.1.running
  · obtain ⟨alpha,beta,gamma,polys⟩ := fork_prefix a seed H r.1 s.1 j y ok cap cap' same
    obtain ⟨_,_,prior,changed,value⟩ := ok
    exact Or.inr ⟨alpha,beta,gamma,polys,prior,value ▸ changed,value⟩
  · have gamma := (CheckpointRound.compatible a seed s.1 r.1 j key).1
    exact Or.inl ⟨same,(CheckpointGammaFork.same_inputs a seed r.1 s.1 gamma.symm cap cap').2.2⟩

end ProtogaLattice.Exec.IVC.CheckpointRoundCausal
