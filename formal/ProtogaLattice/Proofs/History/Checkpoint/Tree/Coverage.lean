import ProtogaLattice.Proofs.History.Checkpoint.Tree.Strategy

/-! # Uniform path mass represented by the checked binary sum-check tree -/

namespace ProtogaLattice.Exec.IVC.CheckpointTreeCoverage
open AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile CheckpointSupport HistoryByteSubmission HistoryAddressResume
  HistoryJointOracle OracleComp InteractiveGame CheckpointTreeStrategy
open CheckpointRoundTree (Schedule Coins Tree)
open CheckpointDistinct (Three)
open CheckpointFinalEntry (Words)
open CheckpointTreeRows (rootFile collect recover)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths CheckpointRoundCausal.ch

variable (a : Application) (seed : List UInt8) (H : Oracle) (ss : Schedule) (tr : Tree (Three (Submission a seed)) ss)

open Classical in
noncomputable def covered :=
  paths.filter fun y => ∃ k : Index ss, path a seed H ss tr k = y

theorem sparse_paths (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (cs : Coins ss)
    (ord : ss.Pairwise (fun i j => i.1 < j.1))
    (hit : evalWithAnswerFn (answer H) (CheckpointFoldTree.build a seed id A n xs ys ss cs) = some tr)
    (miss : recover a seed (rootFile a seed ss tr) (evalWithAnswerFn (answer H) (collect a seed ss tr)) = none) :
    ((covered a seed H ss tr).card : ℚ) / paths.card ≤ 3/(5^64) + 236/(Params.v1Modulus : ℚ)^2 := by
  classical
  let f := rootFile a seed ss tr
  let rows := evalWithAnswerFn (answer H) (collect a seed ss tr)
  have cert := CheckpointFoldTree.certified a seed id A H n xs ys ss cs tr hit
  obtain ⟨pr,accept⟩ := original_strategy a seed H ss tr A n xs ys cs ord hit miss
  obtain ⟨l,v,tail,shape,_,_,density⟩ := CheckpointTreeRows.sparse a seed H A n xs ys ss cs tr hit miss
  let uv := CheckpointPredecessor.candidate l.2 v.2
  obtain ⟨_,ob⟩ := CheckpointTreeRows.outcome a seed H A n xs ys ss cs tr hit
  change (match recover a seed f rows with | some val => ValidFor a seed f (some val) | none => CheckpointTreeRows.Obstruction a seed f rows) at ob
  rw [miss] at ob
  obtain ⟨l',v',tail',eq,_,_,all⟩ := ob
  obtain ⟨rfl,rfl,rfl⟩ := List.cons.inj (shape.symm.trans eq) |>.imp_right List.cons.inj
  have subset : covered a seed H ss tr ⊆ paths.filter (fun y => foldChecks seed ⟨a,f.folds,f.running,f.fresh⟩ pr y ∧
      Protocols.OnLine pr (Fin.cons uv.1 (fun _ : Fin 1 => uv.2)) y) := by
    intro y hy
    obtain ⟨inside,⟨k,rfl⟩⟩ := Finset.mem_filter.mp hy
    let t := CheckpointTerminalRows.terminal a seed H ss tr k.1
    let z := observed a seed H ss tr k
    have localCert := (CheckpointTerminalRows.located a seed A n xs ys H ss tr k.1 cert).2
    have atRow := all _ (membership a seed H ss tr k)
    have atFirst := (all _ (membership a seed H ss tr (k.1,.original))).1
    have safe : ¬ CheckpointTerminalRows.DigestCollision a seed (CheckpointFoldTree.first t.2).1 z.2 :=
      fun bad => bad.1 (atFirst.symm.trans atRow.1)
    have valueEq := (metadata a seed A n xs ys t.1 t.2 k.2 localCert safe).2
    have last : (path a seed H ss tr k).2.2.2 = RqC.toRq (value a seed t.1 t.2 k.2) := congrArg RqC.toRq valueEq
    have wit := congrArg (fun ans : InteractiveGame.Transcript => ans.opening.w) (accept k).1
    change Protocols.stepOut1 pr (path a seed H ss tr k) = _ at wit
    refine Finset.mem_filter.mpr ⟨inside,(accept k).2.2,?_⟩
    change Protocols.stepOut1 pr (path a seed H ss tr k) = uv.1 + (path a seed H ss tr k).2.2.2 • uv.2
    rw [last]
    exact wit.trans atRow.2
  exact (div_le_div_of_nonneg_right (Nat.cast_le.mpr (Finset.card_le_card subset)) (Nat.cast_nonneg _)).trans (density pr)

def branches : (s : Schedule) → List (CheckpointTreePrefix.Branch s)
  | [] => [()]
  | _::ss => (branches ss).map (false,·) ++ (branches ss).map (true,·)

theorem branches_complete (s : Schedule) (b : CheckpointTreePrefix.Branch s) : b ∈ branches s := by
  induction s with
  | nil => cases b; exact List.mem_cons_self ..
  | cons x ss ih =>
    obtain ⟨d,b⟩ := b
    cases d
    · exact List.mem_append_left _ (List.mem_map.mpr ⟨b,ih b,rfl⟩)
    · exact List.mem_append_right _ (List.mem_map.mpr ⟨b,ih b,rfl⟩)

theorem branches_length (s : Schedule) : (branches s).length = 2^s.length := by
  induction s with
  | nil => rfl
  | cons x ss ih =>
    rw [branches]
    change @List.length (Bool × CheckpointTreePrefix.Branch ss) _ = _
    rw [List.length_append,List.length_map,List.length_map,ih,List.length_cons,pow_succ,Nat.mul_two]

theorem size_limit : (covered a seed H ss tr).card ≤ 3 * 2^ss.length := by
  classical
  let choices := [CheckpointTerminalRows.Choice.original,.firstRetry,.secondRetry]
  let all := (branches ss).flatMap fun b => choices.map fun c => path a seed H ss tr (b,c)
  have sub : covered a seed H ss tr ⊆ all.toFinset := by
    intro y hy
    obtain ⟨_,⟨⟨b,c⟩,rfl⟩⟩ := Finset.mem_filter.mp hy
    apply List.mem_toFinset.mpr
    apply List.mem_flatMap.mpr
    exact ⟨b,branches_complete ss b,List.mem_map.mpr ⟨c,by cases c <;> simp [choices],rfl⟩⟩
  have len (bs : List (CheckpointTreePrefix.Branch ss)) :
      (bs.flatMap (fun b => choices.map fun c => path a seed H ss tr (b,c))).length = 3*bs.length := by
    induction bs with
    | nil => rfl
    | cons b bs ih =>
      rw [List.flatMap_cons,List.length_append,List.length_map,ih]
      change 3 + 3*bs.length = 3*(bs.length+1)
      omega
  exact (Finset.card_le_card sub).trans ((List.toFinset_card_le all).trans (le_of_eq ((len _).trans (congrArg (3*·) (branches_length ss)))))

theorem insufficient (ord : ss.Pairwise (fun x y => x.1 < y.1)) :
    ((covered a seed H ss tr).card : ℚ) / paths.card < 3/(5^64) := by
  have ordered : (ss.map Prod.fst).Pairwise (· < ·) := List.pairwise_map.mpr ord
  have nodup := ordered.imp (fun h => ne_of_lt h)
  have length : ss.length ≤ 25 := by
    simpa only [List.length_map,Fintype.card_fin] using (List.Nodup.length_le_card (l := ss.map Prod.fst) nodup)
  have num := (size_limit a seed H ss tr).trans (Nat.mul_le_mul_left 3 (Nat.pow_le_pow_right (by decide : 0 < 2) length))
  have den : (5^64)^4 ≤ paths.card := by
    rw [← Fintype.card_coe,HistoryRawPath.path_card]
    let : Nonempty HistoryRawPath.FrontSample := Nonempty.map HistoryRawPath.frontOf paths_nonempty.to_subtype
    exact Nat.le_mul_of_pos_left _ Fintype.card_pos
  have pos : (0:ℚ) < paths.card := by exact_mod_cast (lt_of_lt_of_le (by decide : 0 < (5^64)^4) den)
  apply (div_lt_div_iff₀ pos (by norm_num : (0:ℚ) < 5^64)).mpr
  exact_mod_cast (calc
    (covered a seed H ss tr).card * 5^64 ≤ (3*2^25)*5^64 := Nat.mul_le_mul_right _ num
    _ < 3*((5^64)^4) := by decide
    _ ≤ 3*paths.card := Nat.mul_le_mul_left 3 den)

end ProtogaLattice.Exec.IVC.CheckpointTreeCoverage
