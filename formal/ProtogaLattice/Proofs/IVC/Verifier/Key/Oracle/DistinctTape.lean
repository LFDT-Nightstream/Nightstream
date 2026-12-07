import ProtogaLattice.Proofs.Security.ModuleSIS.Coins

/-! # Random tape length from distinct addresses in the seeded Module-SIS reduction -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleTape
open OracleSpec OracleComp AnswerTape

variable {D R α : Type} [DecidableEq D] [Inhabited R] [SampleableType R]

private def unseen (cache : (D →ₒ R).QueryCache) (t : D → R) (B : OracleComp (D →ₒ R) α) :=
  ((runLog ⟨t⟩ B).map Sigma.fst).toFinset.filter (fun x => (cache x).isNone)

private def fits (cache : (D →ₒ R).QueryCache) (B : OracleComp (D →ₒ R) α) (q : ℕ) :=
  ∀ t : D → R, (∀ x r, cache x = some r → t x = r) → (unseen cache t B).card ≤ q

private theorem finite_distinct (B : OracleComp (D →ₒ R) α) (cache : (D →ₒ R).QueryCache)
    (tape : List R) (budget : fits cache B tape.length) :
    (simulateQ (tapeCachingImpl D R) B).run (cache,tape) =
      pure ((simulateQ finiteReply B).run (cache,tape)) := by
  induction B using OracleComp.inductionOn generalizing cache tape with
  | pure a => rfl
  | query_bind x k ih =>
    simp only [simulateQ_bind,simulateQ_spec_query,StateT.run_bind]
    cases h : cache x with
    | some r =>
      rw [tapeCachingImpl_run_some h,pure_bind]
      apply (ih r cache tape ?_).trans
      · simp [finiteReply,StateT.run,h,Bind.bind]
      · intro t agree
        have bound := budget t agree
        simpa [unseen,runLog_query_bind,agree x r h,Finset.filter_insert,h] using bound
    | none =>
      have next (r : R) (t : D → R) (agree : ∀ z v, (cache.cacheQuery x r) z = some v → t z = v) :
          (unseen (cache.cacheQuery x r) t (k r)).card + 1 ≤ tape.length := by
        have earlier (z v) (cached : cache z = some v) : t z = v := by
          by_cases same : z=x
          · subst z; simp [h] at cached
          · exact agree z v (by rwa [QueryCache.cacheQuery_of_ne _ _ same])
        have here := agree x r (QueryCache.cacheQuery_self ..)
        have seteq : unseen cache t (liftM ((D →ₒ R).query x) >>= k) =
            insert x (unseen (cache.cacheQuery x r) t (k r)) := by
          ext z
          by_cases same : z=x
          · subst z; simp [unseen,runLog_query_bind,h]
          · simp [unseen,runLog_query_bind,same,here]
        have absent : x ∉ unseen (cache.cacheQuery x r) t (k r) := by simp [unseen]
        simpa only [seteq,Finset.card_insert_of_notMem absent] using budget t earlier
      cases tape with
      | nil =>
        let c := cache.cacheQuery x default
        have no := next default (fun z => (c z).getD default) (fun z v hz => by change (c z).getD _ = v; simp [c,hz])
        simp at no
      | cons r rest =>
        rw [tapeCachingImpl_run_cons h,pure_bind]
        apply (ih r (cache.cacheQuery x r) rest ?_).trans
        · simp [finiteReply,StateT.run,h,Bind.bind]
        · intro t agree
          exact Nat.le_of_succ_le_succ (next r t agree)

open IdealDR011 IdealDR011.KeyOracleGame IdealDR011.KeyOracleProgramming IdealDR011.KeyOracleSimulator
open KeyOracleAuxiliary KeyOracleWordSolver SeededKernelCoverage KeyOracleSolution Protocols.IVC
open scoped BigOperators

theorem distinct_success (wire : Wire) (s : SetupSeed) (B : OracleComp Words (List Bool)) (q : ℕ)
    (budget : ∀ t : Table, ((runLog ⟨t⟩ B).map Sigma.fst).toFinset.card ≤ q) :
    (eventMass (uniformWin wire s (simulateQ (simulator s) B)) : ℝ) = 𝔼 key : KeyCoefficients,
      tapeProbability s key B q (wins wire s (ringMatrix key)) := by
  rw [cached]
  apply Finset.expect_congr rfl
  intro key _
  let _ := SampleableType.ofFintype Stream
  let C := simulateQ (cachedReply s key) B
  have onTape (v : Fin q → Stream) :=
    finite_distinct C ∅ (List.ofFn v) (by
      intro t _
      simpa [unseen,C,cached_queries] using budget (embed t s key))
  let _ : MeasurableSpace (List Bool × Words.QueryCache) := ⊤
  have law : 𝒟[(simulateQ randomOracle C).run ∅] =
      𝒟[(do let v ← answerTape Stream q
            let z := (simulateQ finiteReply C).run (∅,List.ofFn v)
            return (z.1,z.2.1) : ProbComp _)] := by
    rw [evalDist_run_randomOracle_eq_tapeList C ∅ q,tapeList_eq_map_answerTape,bind_map_left]
    simp only [onTape,pure_bind]
  have event := (evalDistEq_iff_evalDist_eq.mpr law).prEvent_eq
    (fun z => wins wire s (ringMatrix key) z.1)
  simpa only [lazyProbability,tapeProbability,tapeRun,C,StateT.run',StateT.run,prEvent_map,prEvent_norm] using
    congrArg ENNReal.toReal event

noncomputable def distinctReads {bits : ℕ → ℕ} (B : KeyOracleWordSolver.Family bits) :=
  Finset.univ.sup fun s : SetupSeed => Finset.univ.sup fun r : Tapes bits s =>
    Finset.univ.sup fun t : Table => ((runLog ⟨t⟩ (B s r)).map Sigma.fst).toFinset.card

theorem distinctReads_le_iff {bits : ℕ → ℕ} (B : KeyOracleWordSolver.Family bits) (q : ℕ) :
    distinctReads B ≤ q ↔ ∀ s r (t : Table), ((runLog ⟨t⟩ (B s r)).map Sigma.fst).toFinset.card ≤ q := by
  simp only [distinctReads,Finset.sup_le_iff,Finset.mem_univ,true_implies]

open Classical in
theorem tape_bits (s : SetupSeed) (key : KeyCoefficients) (B : KeyOracleWordSolver.Solver)
    (q : ℕ) (P : List Bool → Prop) :
    tapeProbability s key B q P = 𝔼 b : ModuleSISCoins.Bits (q*5376),
      (if P (tapeRun s key B (ModuleSISCoins.streams q b)) then (1 : ℝ) else 0) := by
  let _ := SampleableType.ofFintype Stream
  unfold tapeProbability
  rw [ModuleSISCoins.tape_average]
  exact Fintype.expect_equiv (ModuleSISCoins.streams q).symm _ _ (by intro v; simp)

theorem distinct_deployed (wire : Wire) {bits : ℕ → ℕ} (A : Run bits) (B : KeyOracleWordSolver.Family bits)
    (q : ℕ) (gap : ℚ) (same : represents B A) (shake : shakeGap wire B gap)
    (budget : ∀ s r (t : Table), ((runLog ⟨t⟩ (B s r)).map Sigma.fst).toFinset.card ≤ q) :
    (evidenceChance 32 A (solutionWins wire) : ℝ) ≤
      (𝔼 s : SetupSeed, 𝔼 r : Tapes bits s, 𝔼 key : KeyCoefficients,
        tapeProbability s key (B s r) q (wins wire s (ringMatrix key))) + 1/2^1132 + gap := by
  have bound := KeyOracleWordSolver.bounded wire A B same gap _ shake le_rfl
  have uniformLaw : (uniform wire (reduce B) : ℝ) =
      𝔼 s : SetupSeed, 𝔼 r : Tapes bits s, 𝔼 key : KeyCoefficients,
        tapeProbability s key (B s r) q (wins wire s (ringMatrix key)) := by
    unfold uniform average reduce
    have castMean {D : Type} [Fintype D] (f : D → ℚ) :
        ((𝔼 x, f x : ℚ) : ℝ) = 𝔼 x, (f x : ℝ) := by
      simp only [Fintype.expect_eq_sum_div_card,Rat.cast_div,Rat.cast_sum,Rat.cast_natCast]
    simp_rw [castMean,distinct_success wire _ _ q (budget _ _)]
  simpa only [Rat.cast_add,Rat.cast_div,Rat.cast_one,Rat.cast_pow,Rat.cast_ofNat,uniformLaw] using
    (Rat.cast_le (K := ℝ)).mpr bound

open Classical in
theorem derived_tape (wire : Wire) {bits : ℕ → ℕ} (A : Run bits) (B : KeyOracleWordSolver.Family bits)
    (gap : ℚ) (same : represents B A) (shake : shakeGap wire B gap) :
    (evidenceChance 32 A (solutionWins wire) : ℝ) ≤
      (𝔼 s : SetupSeed, 𝔼 r : Tapes bits s, 𝔼 key : KeyCoefficients,
        (𝔼 v : ModuleSISCoins.Bits (distinctReads B * 5376),
          if wins wire s (ringMatrix key) (tapeRun s key (B s r) (ModuleSISCoins.streams _ v)) then (1 : ℝ) else 0)) +
      1/2^1132 + gap := by
  simpa only [tape_bits] using distinct_deployed wire A B _ gap same shake ((distinctReads_le_iff B _).mp le_rfl)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleTape
