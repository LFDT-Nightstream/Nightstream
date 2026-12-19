import ProtogaLattice.Proofs.Compression.Game.ReachSumcheck
import ProtogaLattice.Proofs.Compression.Verifier.Regular
import ProtogaLattice.Proofs.Compression.Verifier.Complete

/-! # Honest play in the compressed verifier after the witness table -/

namespace ProtogaLattice.Compression.Verifier

open Finset Game Lib ProtogaLattice.Compression.Algebra
open scoped Classical

variable {F K : Type} [Field F] {P : Params F K}

theorem honestInverses_exist (W : ℕ → F) (τ : Fin P.lookups → F) (wf : WellFormed P) :
    ∃ V, HonestInverses P W V τ := by
  let width := 2 ^ P.spanVars
  refine ⟨fun x => if h : x / width < P.lookups then
    1 / (τ ⟨x / width, h⟩ - W (x % width)) else 0, ?_⟩
  intro c active k y hy
  have low : (P.shape c).witness.offset + y < width :=
    (Nat.add_lt_add_left hy _).trans_le (wf.span_fit c active).1
  rw [inverseOf, Nat.add_assoc, Nat.add_comm (k.val * 2 ^ P.spanVars)]
  have pos : 0 < width := pow_pos two_pos _
  unfold width at low pos ⊢
  simp only [Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt low, zero_add,
    Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt low, dite_eq_left k.isLt, Fin.eta]

variable [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] [Algebra F K]

theorem afterTables_reach (vf : VerifierData P) (st : Statement P) (W : ℕ → F)
    (wf : WellFormed P) (relation : Relation P st W) (shaped : Shaped P st)
    (counts : HonestCounts P W) (distinct : TablesDistinct P) (matrix : MatrixSpec vf)
    (rows : P.rows ≤ 2 ^ P.rowVars)
    (key_fits : ∀ c, (P.shape c).witness.vars - P.laneVars ≤ P.keyBlockVars)
    {δ : ℝ} (pos : 0 ≤ δ)
    (lookup : density (univ.filter fun τ => ¬ SafeLookup P τ) ≤ δ)
    (regular : density (univ.filter fun ch => ¬ RegularKey P ch) ≤ δ) :
    Reach δ (afterTables vf st W) (· = some (st, W))
      (P.witnessVars + (P.laneVars + P.keyBlockVars) + 3) 2 := by
  unfold afterTables
  refine Reach.except (SafeLookup P) lookup fun τ safe => ?_
  obtain ⟨V, inverses⟩ := honestInverses_exist W τ wf
  refine ⟨V, Reach.except (RegularKey P) regular fun ch good => ?_⟩
  have main := Reach.sumcheck_complete δ
    (combRound_truth P.witnessVars 3 (mainTables P st W V τ ch) mainComb mainComb_degree)
    P.witnessVars [] (by simp)
  rw [main_truth_nil, honest_sum st W V τ ch wf relation counts inverses distinct safe] at main
  refine Reach.bind (m := P.laneVars + P.keyBlockVars + 1) (l := 0) main pos _ ?_
  rintro _ ⟨ρ, rfl, len⟩
  let vals : Values K := (mle ρ (fun x => algebraMap F K (W x)), columnAt P V ρ, keyTrue P ch ρ)
  refine ⟨vals, Reach.draw fun col => ?_⟩
  have key := Reach.sumcheck_complete δ
    (combRound_truth (P.laneVars + P.keyBlockVars) 2 (keyTables ch ρ) productComb productComb_degree)
    (P.laneVars + P.keyBlockVars) [] (by simp)
  have fits (c : Fin P.claims) : (uses P ch ρ c).blocks ≤ 2 ^ P.keyBlockVars :=
    (shaped.blocks_le c).trans (Nat.pow_le_pow_right two_pos (key_fits c))
  have initial : combTruth (P.laneVars + P.keyBlockVars) (keyTables ch ρ) productComb [] =
      keyTrue P ch ρ := by
    rw [product_truth_nil, cubeSum_eq_sum_range, show 2 ^ (P.laneVars + P.keyBlockVars) =
      P.lanes * 2 ^ P.keyBlockVars by rw [pow_add]; rfl]
    exact key_sum P.lanes P.keyBlockVars _ _ _ fits (pow_pos two_pos _)
  rw [initial] at key
  refine Reach.bind (m := 0) (l := 0) key pos _ ?_
  rintro _ ⟨kp, rfl, kpLen⟩
  let kv := mle (kp ++ rowPoint P.rowVars ch.omega)
    (keyTable P.lanes P.keyBlockVars P.rows fun i j h => algebraMap F K (P.key i j h))
  have accept : Accepts vf st W V τ ch ρ
      (combTruth P.witnessVars (mainTables P st W V τ ch) mainComb ρ) vals col kp
      (combTruth (P.laneVars + P.keyBlockVars) (keyTables ch ρ) productComb kp) kv := by
    refine ⟨shaped, safe, good, ?_, main_check_honest vf st W V τ ch ρ wf shaped len matrix,
      rfl, rfl, (mle_V_opening V ρ wf len (List.ofFn col) vf.zeros).symm⟩
    rw [← kpLen, product_truth_final]
    exact key_check_honest ch ρ kp wf st shaped len kpLen rows good key_fits
  refine ⟨kv, ?_⟩
  dsimp only
  rw [ite_eq_left accept]
  rfl

end ProtogaLattice.Compression.Verifier
