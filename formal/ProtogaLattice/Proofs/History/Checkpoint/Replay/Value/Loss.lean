import ProtogaLattice.Proofs.History.Checkpoint.Replay.Value.Mix

/-! # Adaptive selection of the checked stacking address -/

namespace ProtogaLattice.Exec.IVC.CheckpointValueLoss
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport CheckpointValueAddress CheckpointTableRetry CheckpointEntryRetry CheckpointValueMix Finset Fintype OracleComp
open scoped BigOperators
variable (a : Application) (seed : List UInt8)

abbrev Key := ↥(keys a seed)
abbrev Table := Key a seed → Draw
abbrev Reference := Oracle → Key a seed → Bool × Values
def side (fresh : Bool) (v w : Values) := if fresh then v else w
def entry (_ : Key a seed) (x : Draw) (n : ℕ) := (encodeRound x).take n
noncomputable def field (base : Oracle) (t : Table a seed) := oracle _ base (entry a seed) t
def mask (H : Oracle) (k : Key a seed) := replaceEntry k.val H (entry a seed k) 0

def Collides (x : Draw) (v w : Values) := v ≠ w ∧ mix a seed x v = mix a seed x w
variable (A : Submitter a seed) (base : Oracle) (ref : Reference a seed)

def Returned (t : Table a seed) : Prop :=
  let H := field a seed base t
  ∃ r : Submission a seed, evalWithAnswerFn (answer H) (checked a seed A) = some r ∧
    ∃ k : Key a seed, addr a seed r.1 = k.val ∧
      let cmp := ref (mask a seed H k) k
      Collides a seed (CheckpointRoundCausal.ch a seed H r.1).lam (side cmp.1 r.1.proof.v1 r.1.proof.v0) cmp.2

open Classical in
theorem adaptive :
    (𝔼 t : Table a seed, if Returned a seed A base ref t then (1:ℝ) else 0) ≤
      ((𝔼 t : Table a seed, ((atDepth (stageDepth a seed 28) (reads (field a seed base t) A)).length : ℝ)) + 1) *
        (3/(Params.v1Modulus:ℝ)^2) := by
  let H := field a seed base
  let score (G Z : Oracle) (k : Key a seed) (x : Draw) : ℝ :=
    let cmp := ref Z k
    let v := payload a seed k
    if picked a seed A 28 G k.val ∧ Collides a seed x (side cmp.1 v.1 v.2) cmp.2 then 1 else 0
  let stat (t : Table a seed) (k : Key a seed) (x : Draw) := score (replaceEntry k.val (H t) (entry a seed k) x) (mask a seed (H t) k) k x
  have blind k x t u (eq : ∀ i, i ≠ k → t i = u i) : stat t k x = stat u k x := by
    have outside := CheckpointTableRetry.outside _ base (entry a seed) t u k eq
    exact congrArg₂ (fun G Z => score G Z k x) (outside x) (outside 0)
  have zero t k x (no : selected a seed A 28 k.val (H t) (entry a seed k) x = false) : stat t k x = 0 := by
    change picked a seed A 28 (replaceEntry k.val (H t) (entry a seed k) x) k.val = false at no
    simp [stat,score,no]
  have each t k : (𝔼 x, stat t k x) ≤ 3/(Params.v1Modulus:ℝ)^2 := by
    let cmp := ref (mask a seed (H t) k) k
    let v := side cmp.1 (payload a seed k).1 (payload a seed k).2
    by_cases ne : v ≠ cmp.2
    · apply le_trans _ (uniform a seed v cmp.2 ne)
      apply expect_le_expect
      intro x _
      change (if _ ∧ Collides a seed x v cmp.2 then (1:ℝ) else 0) ≤ _
      by_cases eq : mix a seed x v = mix a seed x cmp.2 <;> simp [Collides,eq,ne]; split <;> norm_num
    · have empty (x : Draw) : stat t k x = 0 := by
        change (if _ ∧ Collides a seed x v cmp.2 then (1:ℝ) else 0) = 0
        simp [Collides,ne]
      simp only [empty,Fintype.expect_const]; positivity
  apply le_trans _ (charge _ base (entry a seed) a seed A 28 stat (by positivity) blind zero each)
  apply expect_le_expect
  intro t _
  have pos k : 0 ≤ stat t k (t k) := by unfold stat score; dsimp only; split <;> norm_num
  split
  · rename_i returned
    obtain ⟨r,ok,k,addrEq,col⟩ := returned
    have pick : picked a seed A 28 (H t) k.val = true := by simp [picked,H,ok,scheduled,addrEq]
    have val : (CheckpointRoundCausal.ch a seed (H t) r.1).lam = t k := by
      rw [challenge,addrEq]
      change sampleEs _ _ 3 ((oracle _ base (entry a seed) t) k.val 48) = t k
      simp only [CheckpointTableRetry.oracle,dite_eq_left k.property,entry,List.take_of_length_le (show (encodeRound (t k)).length ≤ 48 by rw [length_encodeRound])]
      exact HistoryPathFeed.field_vector (by decide) _
    have one : stat t k (t k) = 1 := by
      have stored := CheckpointTableRetry.stored _ base (entry a seed) t k
      change score (replaceEntry k.val (H t) (entry a seed k) (t k)) _ _ _ = 1
      rw [show replaceEntry k.val (H t) (entry a seed k) (t k) = H t from stored]
      simp only [score,pick,payload_eq a seed r.1 k addrEq,true_and]
      exact ite_eq_left (val ▸ col)
    exact one.symm.le.trans (Finset.single_le_sum (fun i _ => pos i) (mem_univ k))
  · exact Finset.sum_nonneg fun i _ => pos i

end ProtogaLattice.Exec.IVC.CheckpointValueLoss
