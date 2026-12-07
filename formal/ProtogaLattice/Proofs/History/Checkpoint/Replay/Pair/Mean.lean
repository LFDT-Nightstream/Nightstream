import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Fuel

/-! # Average primitive calls of the cached two-row extractor, including dirty traces -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairMean
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressPrefixes CheckpointBlockChosen CheckpointPermutation
  CheckpointBlockWork CheckpointBlockExposure CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockSampling
  CheckpointFinalBlock CheckpointNestedBlock CheckpointPairOracle CheckpointPairProgram
open RoK.SelectedCheckpoint (Program Site locate inspect)
open RoK.PermQuery (answer)
open OracleComp OracleSpec
local notation "Q" => Params.v1Modulus

open CheckpointUnusedSampler CheckpointPairCalls CheckpointSampledWork Finset Fintype
open scoped BigOperators Classical

alias stopped_cost := CheckpointPairOracle.first_stopped_cost
alias scan_stops := CheckpointPairCalls.scan_stops

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (N : ℕ)
local notation "P" => forward (checkedProgram a seed A)
local notation "MixedLimit" => MixedBound (guard a seed (verified a seed A)) N

theorem program_stops (p : World) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) (budget : MixedLimit) :
    ((CheckpointPairOpening.program a seed A slack n bits).trace p).length ≤
      3*N+1+(CheckpointPhysicalPair.counted a seed A slack n bits p).2*(2*N) := by
  rw [CheckpointPairOpening.trace]
  exact run_stops a seed A N p slack n bits budget

theorem site_trials {x : Block} {h : List (Block × Block)} (p : Completion h) (f : x ∉ h.map Prod.fst)
    (r : h.length < Q^5) (read : World → Option (Row a seed)) (slack n : ℕ) :
    (𝔼 bits, ((trial p f r read slack n bits).2 : ℝ)) ≤
      (𝔼 ys, ((attemptRun p f r read n ys).2 : ℝ)) + workBias n slack := by
  let b := key x h p
  let extra := padding b h slack
  have law := Fintype.expect_equiv (coinsEquiv b h r slack n)
    (fun coins => ((trial p f r read slack n coins).2 : ℝ))
    (fun bits => ((attemptRun p f r read n (mapTape (draw b h r extra) n bits)).2 : ℝ)) (fun _ => rfl)
  rw [law]
  have mono : workBias n extra ≤ workBias n slack := by
    unfold workBias
    exact mul_le_mul_of_nonneg_left (padBias b h slack) (by cases n with
      | zero => simp
      | succ n => simp only [Nat.cast_succ,add_sub_cancel_right]; positivity)
  exact (proposal_cost p f r read extra n).trans (add_le_add (le_refl _) mono)

theorem retries (p : World) (slack n : ℕ) :
    (𝔼 bits, ((CheckpointPhysicalPair.counted a seed A slack n bits p).2 : ℝ)) ≤
      (selected a seed A p n).2 + workBias n slack + (if escape a seed A p then (n:ℝ) else 0) := by
  have nonneg := workBias_nonneg n slack
  by_cases dirty : escape a seed A p
  · have worst := expect_le univ_nonempty fun bits _ => (show ((CheckpointPhysicalPair.counted a seed A slack n bits p).2:ℝ) ≤ (n:ℝ) by
      exact_mod_cast CheckpointPhysicalPair.retries_le a seed A slack n bits p)
    apply worst.trans
    rw [ite_eq_left dirty,add_assoc]
    unfold CheckpointBlockChosen.selected
    dsimp only
    rw [record_value]
    dsimp only
    change _ ≤ (match (P).run (answer p) with
      | none => ((0,0) : ℝ × ℝ)
      | some r => if escape a seed A p then (1,0) else
        match (inspect (finalInput a seed r.1 p) P []).run (answer p) with
        | .found s => siteStats a seed (finalInput a seed r.1 p) s p n | _ => (1,0)).2 + _
    cases (P).run (answer p) <;> simp [dirty] <;> linarith
  · simp only [ite_eq_right dirty,add_zero]
    unfold CheckpointPhysicalPair.counted CheckpointBlockChosen.selected
    dsimp only
    rw [record_value]
    dsimp only
    change _ ≤ (match (P).run (answer p) with
      | none => ((0,0):ℝ×ℝ)
      | some r => if escape a seed A p then (1,0) else
        match (inspect (finalInput a seed r.1 p) P []).run (answer p) with
        | .found s => siteStats a seed (finalInput a seed r.1 p) s p n | _ => (1,0)).2 + _
    cases raw : (P).run (answer p) with
    | none => simpa using nonneg
    | some row =>
      simp only [ite_eq_right dirty]
      cases (inspect (finalInput a seed row.1 p) P []).run (answer p) with
      | previous | inverse | absent => simpa using nonneg
      | found s =>
        by_cases live : RoK.Agrees p s.before ∧ finalInput a seed row.1 p ∉ s.before.map Prod.fst ∧ s.before.length < Q^5
        · simp only [siteStats,dite_eq_left live,CheckpointPhysicalPair.resume]
          exact site_trials a seed ⟨p,live.1⟩ live.2.1 live.2.2 _ slack n
        · simpa only [siteStats,dite_eq_right live,Nat.cast_zero,Fintype.expect_const,zero_add] using nonneg


noncomputable def meanLimit (N n slack : ℕ) : ℝ :=
  3*N+1 + (N + workBias n slack + n*capacityLoss N)*(2*N)

theorem calls (slack n : ℕ) (budget : MixedLimit) (room : N < Q^5) :
    (𝔼 p : World, 𝔼 bits, (((CheckpointPairOpening.program a seed A slack n bits).trace p).length : ℝ)) ≤
      meanLimit N n slack := by
  have bounded := mixed_bound a seed _ N budget
  have cap := cap_mean a seed A N bounded room
  let dirty := fun p : World => if escape a seed A p then (1:ℝ) else 0
  have law := Fintype.expect_equiv emptyCompletion (fun p => dirty p.val) dirty (fun _ => rfl)
  change (𝔼 p : Completion [], dirty p.val) ≤ capacityLoss N at cap
  rw [law] at cap
  have better (p : World) := retries a seed A p slack n
  have factor (p : World) : (if escape a seed A p then (n:ℝ) else 0) = n*dirty p := by
    by_cases h : escape a seed A p <;> simp [dirty,h]
  have retry := expect_le_expect (s := univ) fun p _ => better p
  simp_rw [factor,expect_add_distrib,Fintype.expect_const,←mul_expect] at retry
  have upper := (selected_retry a seed A N n budget room).2
  have spent := retry.trans (add_le_add (add_le_add upper (le_refl _)) (mul_le_mul_of_nonneg_left cap (Nat.cast_nonneg n)))
  have point (p : World) (bits : Retry.Tape (Coin slack) n) :
      (((CheckpointPairOpening.program a seed A slack n bits).trace p).length : ℝ) ≤
      3*(N:ℝ)+1+((CheckpointPhysicalPair.counted a seed A slack n bits p).2:ℝ)*(2*N) := by
    exact_mod_cast program_stops a seed A N p slack n bits budget
  have avg := expect_le_expect (s := univ) fun p _ => expect_le_expect (s := univ) fun bits _ => point p bits
  simp_rw [expect_add_distrib,Fintype.expect_const,←expect_mul] at avg
  exact avg.trans (add_le_add (le_refl _) (mul_le_mul_of_nonneg_right spent (by positivity)))

theorem cutoff_loss (slack n cap : ℕ) (budget : MixedLimit) (room : N < Q^5) :
    (𝔼 p : World, 𝔼 bits, let prog := CheckpointPairOpening.program a seed A slack n bits
      if (CheckpointPairFuel.cutoff cap prog).run p ≠ prog.run p then (1:ℝ) else 0) ≤ meanLimit N n slack / (cap+1) := by
  have positive : 0 < (cap:ℝ)+1 := by positivity
  have point (p : World) (bits : Retry.Tape (Coin slack) n) :
      let prog := CheckpointPairOpening.program a seed A slack n bits
      (if (CheckpointPairFuel.cutoff cap prog).run p ≠ prog.run p then (1:ℝ) else 0) ≤ ((prog.trace p).length:ℝ) * (1/((cap:ℝ)+1)) := by
    intro prog
    split
    next different =>
      have late := lt_of_not_ge (fun early => different (CheckpointPairFuel.cutoff_value p cap prog early))
      rw [←div_eq_mul_one_div,le_div_iff₀ positive,one_mul]
      exact_mod_cast late
    next => positivity
  have avg := expect_le_expect (s := univ) fun p _ => expect_le_expect (s := univ) fun bits _ => point p bits
  simp_rw [←expect_mul] at avg
  have limit := mul_le_mul_of_nonneg_right (calls a seed A N slack n budget room)
    (by positivity : 0 ≤ 1/((cap:ℝ)+1))
  rw [div_eq_mul_one_div]
  exact avg.trans limit

end ProtogaLattice.Exec.IVC.CheckpointPairMean
