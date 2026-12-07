import ProtogaLattice.Spec.Compression.Argument.Syntax

/-!
# Kind-15 terminal evaluations and the joint opening

`compress/verifier.rs::checks` opens the key, witness and inverse columns in that order.
The public weights come from the registered verifier and the draws from transcript replay.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument

open Compression.Verifier Compression.Lib Compression.Algebra
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Base := ZMod Params.v1Modulus

variable {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}

def Argument.values (a : Argument steps valid) : Values E :=
  (a.witnessValue, fun i => if h : i < 4 then a.inverseValues ⟨i,h⟩ else 0, a.keyPart)

def Argument.inverseValue (a : Argument steps valid) (col : Fin 2 → E) : E :=
  let x := col 0
  let y := col 1
  (1-x)*(1-y)*a.inverseValues 0 + x*(1-y)*a.inverseValues 1 +
    (1-x)*y*a.inverseValues 2 + x*y*a.inverseValues 3

theorem inverseValue_mle (a : Argument steps valid) (col : Fin 2 → E) :
    a.inverseValue col = mle (List.ofFn col) a.values.2.1 := by
  rw [List.ofFn_succ,List.ofFn_succ,List.ofFn_zero]
  simp only [Argument.inverseValue,mle,fold,bindLow,Argument.values,Fin.succ_zero_eq_one]
  change _ = (1-col 1)*((1-col 0)*a.inverseValues 0+col 0*a.inverseValues 1) +
    col 1*((1-col 0)*a.inverseValues 2+col 0*a.inverseValues 3)
  ring

structure OpeningRequest where
  commitment : Bytes
  point : List E
  value : E

/-- The caller supplies the registered key commitment and the selected row's dimensions. -/
def Argument.openings (a : Argument steps valid) (key : Bytes) (rowPoint ρ ζ : List E)
    (col : Fin 2 → E) (span zeros : ℕ) : Fin 3 → OpeningRequest :=
  ![⟨key, ζ ++ rowPoint, a.keyValue⟩,
    ⟨a.witnessCommitment.val.2.val, ρ, a.witnessValue⟩,
    ⟨a.inverseCommitment.val.2.val, ρ.take span ++ List.ofFn col ++ List.replicate zeros 0, a.inverseValue col⟩]

def Argument.mainFinal (a : Argument steps valid) (ψ τ : Fin 4 → E)
    (low check sum matrices closed : E) : E :=
  let inverse := low * ∑ i, ψ i * a.inverseValues i
  let scaled := low * ∑ i, ψ i * τ i * a.inverseValues i
  a.witnessValue * (a.keyPart + matrices + closed - check * inverse) + check * scaled + sum * inverse

variable {P : Compression.Verifier.Params Base E} (vf : VerifierData P)

abbrev Table := ℕ → Base

/-- These tables interpret the key, witness and inverse requests in the ideal opening game. -/
noncomputable def openingTable (W V : Table) : Fin 3 → ℕ → E :=
  ![keyTable P.lanes P.keyBlockVars P.rows (fun i j h => algebraMap Base E (P.key i j h)),
    (algebraMap Base E) ∘ W, (algebraMap Base E) ∘ V]

def ScalarChecks (a : Argument steps valid) (four : P.lookups = 4) (st : Statement P)
    (τ : Fin P.lookups → Base) (ch : Challenges P) (ρ ζ : List E) (main keyFinal : E) : Prop :=
  Shaped P st ∧
  (∀ c, (P.shape c).lookup = true → ∀ i, ∀ v < 2 * (P.shape c).bound + 1, τ i ≠ tableValue (P.shape c).bound v) ∧
  (∀ i < P.rowVars, 1 + ch.omega ^ 2 ^ i ≠ 0) ∧
  keyFinal = rowScale P.rowVars ch.omega * a.keyValue * weightAt P.lanes P.laneVars (laneForm P ch ρ) (uses P ch ρ) ζ ∧
  main = a.mainFinal (fun i => ch.psi (Fin.cast four.symm i)) (fun i => algebraMap Base E (τ (Fin.cast four.symm i)))
    (lowAt P ρ) (checkAt P ch ρ) (sumAt P ch ρ) (vf.matrixPart st ch ρ) (closedPart P st τ ch ρ)

/-- At the v1 dimensions the terminal verifier accepts exactly when the public checks pass
and all three requests agree with their respective tables. -/
theorem terminal_iff (a : Argument steps valid) (four : P.lookups = 4) (two : vf.columnVars = 2)
    (key : Bytes) (st : Statement P) (W V : Table) (τ : Fin P.lookups → Base) (ch : Challenges P)
    (ρ ζ : List E) (col : Fin 2 → E) (main keyFinal : E) :
    Accepts vf st W V τ ch ρ main a.values (fun i => col (Fin.cast two i)) ζ keyFinal a.keyValue ↔
      ScalarChecks vf a four st τ ch ρ ζ main keyFinal ∧
      ∀ i, let o := a.openings key (rowPoint P.rowVars ch.omega) ρ ζ col P.spanVars vf.zeros i
           o.value = mle o.point (openingTable (P := P) W V i) := by
  have column : List.ofFn (fun i => col (Fin.cast two i)) = List.ofFn col := (List.ofFn_congr two.symm col).symm
  have sums (f : Fin P.lookups → E) :
      (∑ i : Fin P.lookups, f i * a.values.2.1 i) =
      ∑ i : Fin 4, f (Fin.cast four.symm i) * a.inverseValues i := by
    rw [← Equiv.sum_comp (finCongr four.symm)]
    apply Finset.sum_congr rfl
    intro i _
    simp [Argument.values,finCongr, i.isLt]
  simp only [Accepts,ScalarChecks,column,sums,Argument.mainFinal]
  simp only [Fin.forall_fin_succ,Fin.forall_fin_zero, and_true,Argument.openings,openingTable,
    Matrix.cons_val_zero,Matrix.cons_val_succ, inverseValue_mle,Function.comp_def,and_assoc]
  rfl

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument
