import ProtogaLattice.Implementation.IVC.Verifier.Key.Oracle.WordSolver

/-! # Sampling auxiliary DR-011 word responses on demand for the uniform Module-SIS solver
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleAuxiliary

open IdealDR011 IdealDR011.KeyOracleGame IdealDR011.KeyOracleProgramming IdealDR011.KeyOracleSimulator
  KeyOracleSolution KeyOracleWordSolver SeededKernelCoverage Protocols.IVC OracleComp
open scoped BigOperators

def cachedReply (s : SetupSeed) (key : KeyCoefficients) : QueryImpl Words (OracleComp Words) :=
  ⟨fun x => do
    let raw ← liftM (Words.query x)
    pure <| match decode s x with
      | some e => replaceWords raw (key e)
      | none => raw⟩

attribute [local irreducible] embed setupId

theorem cached_eq (s : SetupSeed) (t : Table) (key : KeyCoefficients) :
    (⟨fun x => evalWithAnswerFn ⟨t⟩ (cachedReply s key x)⟩ : QueryImpl Words Id) = ⟨embed t s key⟩ := by
  apply QueryImpl.ext
  intro x
  change evalWithAnswerFn ⟨t⟩ (cachedReply s key x) = embed t s key x
  rw [←reply s t key x]
  simp only [cachedReply,simulator,evalWithAnswerFn_bind,evalWithAnswerFn_liftM_query,answers,QueryImpl.add_apply_inl]
  cases decode s x <;> simp only [evalWithAnswerFn_pure,evalWithAnswerFn_bind,evalWithAnswerFn_liftM_query,QueryImpl.add_apply_inr]

theorem cached_run {α : Type} (s : SetupSeed) (t : Table) (key : KeyCoefficients) (B : OracleComp Words α) :
    evalWithAnswerFn ⟨t⟩ (simulateQ (cachedReply s key) B) = evalWithAnswerFn (answers t key) (simulateQ (simulator s) B) := by
  rw [evalWithAnswerFn_simulateQ,cached_eq,simulation]

theorem cached_queries {α : Type} (s : SetupSeed) (t : Table) (key : KeyCoefficients) (B : OracleComp Words α) :
    (runLog ⟨t⟩ (simulateQ (cachedReply s key) B)).map Sigma.fst =
      (runLog ⟨embed t s key⟩ B).map Sigma.fst := by
  rw [runLog_simulateQ,cached_eq]
  have one (x : OracleInput) : runLog ⟨t⟩ (cachedReply s key x) = [⟨x,t x⟩] := by
    unfold cachedReply
    rw [runLog_query_bind,runLog_pure]
  simp only [one]
  induction runLog ⟨embed t s key⟩ B with
  | nil => rfl
  | cons q qs ih => simp only [List.flatMap_cons,List.singleton_append,List.map_cons,ih]

open Classical in
theorem chance {T : Type} [Fintype T] (P : T → Prop) :
    eventMass P = 𝔼 t, (if P t then (1 : ℚ) else 0) := by
  simp only [eventMass,uniformMass,Fintype.expect_eq_sum_div_card,Finset.sum_boole]

theorem average_key {D K : Type} [Fintype D] [Fintype K] (P : D × K → Prop) :
    eventMass P = 𝔼 k, eventMass (fun t => P (t,k)) := by
  classical
  rw [chance]
  simp_rw [chance]
  calc
    _ = 𝔼 t, 𝔼 k, if P (t,k) then (1 : ℚ) else 0 := by
      simpa only [Finset.univ_product_univ] using Finset.expect_product (@Finset.univ D _) (@Finset.univ K _)
        (fun p => if P p then (1 : ℚ) else 0)
    _ = _ := Finset.expect_comm ..

attribute [local irreducible] ringMatrix wins eventMass

theorem cached (wire : Wire) (s : SetupSeed) (B : OracleComp Words (List Bool)) :
    (eventMass (uniformWin wire s (simulateQ (simulator s) B)) : ℝ) = 𝔼 key : KeyCoefficients,
      lazyProbability (simulateQ (cachedReply s key) B) (wins wire s (ringMatrix key)) := by
  rw [average_key]
  simp_rw [lazy_probability_eq,probability_eq,cached_run]
  unfold uniformWin
  simp only [Fintype.expect_eq_sum_div_card,Rat.cast_div,Rat.cast_sum,Rat.cast_natCast]

theorem cache_size {α : Type} (s : SetupSeed) (t : Table) (key : KeyCoefficients) (B : OracleComp Words α) :
    ((runLog ⟨t⟩ (simulateQ (cachedReply s key) B)).map Sigma.fst).toFinset.card ≤
      (runLog ⟨embed t s key⟩ B).length := by
  rw [cached_queries]
  simpa only [List.length_map] using List.toFinset_card_le ((runLog ⟨embed t s key⟩ B).map Sigma.fst)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleAuxiliary
