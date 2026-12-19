import ProtogaLattice.Proofs.Compression.Batch.Terminal
import ProtogaLattice.Proofs.Compression.Akita.Registered.ExactRestoration

/-! # Key, witness and inverse evaluations for an honest terminal table -/

namespace ProtogaLattice.RoK.Batch.Profile

open Exec Compression Compression.Lib Compression.Verifier Compression.Game
open Compression.Algebra Finset
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

local notation "E" => Fq2 Params.v1Modulus 2

theorem choice_of_density {α : Type} [Fintype α] [Nonempty α] {good : α → Prop}
    (rare : density (univ.filter fun a => ¬good a) ≤ 1/2^48) : ∃ a, good a := by
  by_contra! empty
  have all : (univ.filter fun a => ¬good a) = univ := filter_true_of_mem fun a _ => empty a
  have pos : (0:ℝ) < Fintype.card α := by positivity
  rw [all,density,card_univ,div_self pos.ne'] at rare
  norm_num at rare

variable {P : Compression.Verifier.Params Base E}
  (vf : VerifierData P) (st : Statement P) (W V : ℕ → Base) (τ : Fin P.lookups → Base)

def IdealOpenings : Prop :=
  ∀ ch : Challenges P, RegularKey P ch →
    ∀ (ρ : Fin P.witnessVars → E) (col : Fin vf.columnVars → E)
      (ζ : Fin (P.laneVars+P.keyBlockVars) → E),
    let point := List.ofFn ρ
    let keyPoint := List.ofFn ζ
    let vals : Values E :=
      (mle point (fun x => algebraMap Base E (W x)), columnAt P V point, keyTrue P ch point)
    let key := mle (keyPoint ++ rowPoint P.rowVars ch.omega)
      (keyTable P.lanes P.keyBlockVars P.rows fun i j h => algebraMap Base E (P.key i j h))
    combTruth (P.laneVars+P.keyBlockVars) (keyTables ch point) productComb [] = keyTrue P ch point ∧
    Compression.Verifier.Accepts vf st W V τ ch point
      (combTruth P.witnessVars (mainTables P st W V τ ch) mainComb point) vals col keyPoint
      (combTruth (P.laneVars+P.keyBlockVars) (keyTables ch point) productComb keyPoint) key

theorem ideal_openings (wf : WellFormed P) (shaped : Shaped P st) (matrix : MatrixSpec vf)
    (safe : SafeLookup P τ) (rows : P.rows ≤ 2^P.rowVars)
    (fit : ∀ c, (P.shape c).witness.vars - P.laneVars ≤ P.keyBlockVars) :
    IdealOpenings vf st W V τ := by
  intro ch good ρ col ζ point kp vals key
  have len : point.length = P.witnessVars := List.length_ofFn
  have keyLen : kp.length = P.laneVars + P.keyBlockVars := List.length_ofFn
  constructor
  · have fits (c : Fin P.claims) : (uses P ch point c).blocks ≤ 2^P.keyBlockVars :=
      (shaped.blocks_le c).trans (Nat.pow_le_pow_right two_pos (fit c))
    rw [product_truth_nil,cubeSum_eq_sum_range,show 2^(P.laneVars + P.keyBlockVars) =
      P.lanes * 2^P.keyBlockVars by rw [pow_add]; rfl]
    exact key_sum P.lanes P.keyBlockVars _ _ _ fits (pow_pos two_pos _)
  · refine ⟨shaped,safe,good,?_,main_check_honest vf st W V τ ch point wf shaped len matrix,
      rfl,rfl,(mle_V_opening V point wf len (List.ofFn col) vf.zeros).symm⟩
    rw [← keyLen,product_truth_final]
    exact key_check_honest ch point kp wf st shaped len keyLen rows good fit

end
end ProtogaLattice.RoK.Batch.Profile
