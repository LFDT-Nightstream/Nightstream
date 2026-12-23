import ProtogaLattice.Spec.Parameters.Knowledge

/-! # Rank-16 balanced radix-7 parameters and ternary control -/

namespace ProtogaLattice.Params

def v2Key28 : Params :=
  { v1 with κ := 16, m := 2 ^ 18, ℓn := 18, B := 3, T := 27 }

def v2Key28Ternary : Params := { v2Key28 with B := 1 }

def gammaInf (p : Params) : ℕ := p.L * (p.N * p.BC) * p.B

def wholeL2MSIS (p : Params) : MSISInstance :=
  let scale := 2 ^ ((p.ncRounds + 1) / 2)
  let chain := scale * p.gammaInf + p.L * p.T * (scale * p.B)
  ⟨p.κ, p.m, p.N, p.q, 6 * p.T * chain⟩

set_option maxRecDepth 100000 in
theorem v2Key28_parameters :
    v2Key28.words = [v1Modulus, 64, 16, 2 ^ 18, 8, 1, 1, 2, 64, 3, 2, 27] ∧
    v2Key28Ternary.words = [v1Modulus, 64, 16, 2 ^ 18, 8, 1, 1, 2, 64, 1, 2, 27] ∧
    4096 ^ 2 = v2Key28.m * v2Key28.N ∧ v2Key28.gammaInf = 24576 ∧ v2Key28Ternary.gammaInf = 8192 ∧
    2 * v2Key28.gammaInf + 1 < 2 ^ 16 ∧
    v2Key28.wholeL2MSIS = ⟨16, 2 ^ 18, 64, v1Modulus, 19747307520⟩ ∧
    v2Key28Ternary.wholeL2MSIS = ⟨16, 2 ^ 18, 64, v1Modulus, 6582435840⟩ ∧
    v2Key28.bNC = 4 ∧ v2Key28.laneProofBits = 5824 * 8 ∧ v2Key28.laneAccElems = 1912 ∧
    RoK.treeSize (v2Key28.laneRoundList 18) = 2 ^ 37 * 3 * 9 ^ 24 := by
  decide

/-- Interactive rounds with uniform box draws, before conditioning on nonce acceptance. -/
theorem v2Key28_step_knowledgeError_lt :
    RoK.knowledgeError (v2Key28.laneRoundList 18) < 1 / 2 ^ 120 := by
  have hr : v2Key28.laneRoundList 18 = List.replicate 30 (2, v1Modulus ^ 2) ++
      [(3, v1Modulus ^ 2)] ++ List.replicate 24 (9, v1Modulus ^ 2) ++
      List.replicate 3 (2, v1Modulus ^ 2) ++ List.replicate 4 (2, 5 ^ 64) := by decide
  rw [hr]
  simp only [RoK.knowledgeError, List.map_append, List.map_replicate, List.prod_append,
    List.prod_replicate, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil]
  norm_num [v1Modulus]

end ProtogaLattice.Params
