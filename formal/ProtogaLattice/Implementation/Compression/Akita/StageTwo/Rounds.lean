import ProtogaLattice.Proofs.Compression.Argument.Rounds

/-!
# Cubic messages in Akita Stage 2

Akita d50f700 `proof_stream.rs::verify_sumcheck_rounds` calls Jolt 25d87ba
`compressed_univariate.rs::eval_from_hint`. The three wire elements give the
constant, quadratic and cubic coefficients. The running claim fixes the linear one.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoRounds

open CompressedArgument Compression Compression.Lib Polynomial
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Body := Fin 3 → E

def coefficients (claim : E) (b : Body) : Chunk 4 :=
  ![b 0, claim - b 0 - b 0 - b 1 - b 2, b 1, b 2]

def advance (claim : E) (b : Body) (r : E) := roundValue (coefficients claim b) r

theorem endpoints (claim : E) (b : Body) :
    (coeffPoly (coefficients claim b)).eval 0 + (coeffPoly (coefficients claim b)).eval 1 = claim := by
  rw [coeffPoly_check,Fin.sum_univ_four]
  simp [coefficients]
  ring

theorem evaluate (claim : E) (b : Body) (r : E) :
    advance claim b r = b 0 + r * (claim - b 0 - b 0 - b 1 - b 2) + b 1*r^2 + b 2*r^3 := by
  rw [advance,roundValue_eq,coeffPoly_eval,Fin.sum_univ_four]
  simp [coefficients]
  ring

theorem recover (p : Polynomial E) (degree : p.natDegree ≤ 3) :
    coeffPoly (coefficients (p.eval 0 + p.eval 1) ![p.coeff 0,p.coeff 2,p.coeff 3]) = p := by
  let full := fun i : Fin 4 => p.coeff i
  have same : coeffPoly full = p := coeffPoly_coeff p degree
  have hint : p.eval 0 + p.eval 1 = p.coeff 0 + (p.coeff 0 + p.coeff 1 + p.coeff 2 + p.coeff 3) := by
    calc _ = (coeffPoly full).eval 0 + (coeffPoly full).eval 1 := by rw [same]
         _ = _ := by rw [coeffPoly_check,Fin.sum_univ_four]; rfl
  apply Eq.trans _ same
  congr 1
  funext i
  fin_cases i <;> simp [coefficients,full,hint]
  ring

abbrev Step := Body × E

def finish : List Step → E → E
  | [], claim => claim
  | (body,r) :: rest, claim => finish rest (advance claim body r)

def Collision (honest : List E → Polynomial E) : List Step → List E → E → Prop
  | [], _, _ => False
  | (b,r) :: rest, p, claim =>
    r ∈ zeros (coeffPoly (coefficients claim b) - honest p) ∨
    Collision honest rest (p ++ [r]) (advance claim b r)

theorem trajectory {n : ℕ} {truth : List E → E} {honest : List E → Polynomial E}
    (model : RoundTruth 3 n truth honest) (steps : List Step) (p : List E) (claim : E)
    (fits : p.length + steps.length ≤ n) (wrong : claim ≠ truth p) :
    Collision honest steps p claim ∨ finish steps claim ≠ truth (p ++ steps.map Prod.snd) := by
  induction steps generalizing p claim with
  | nil => exact Or.inr (by simpa [finish] using wrong)
  | cons head rest ih =>
    obtain ⟨b,r⟩ := head
    have short : p.length < n := by simp only [List.length_cons] at fits; omega
    by_cases hit : r ∈ zeros (coeffPoly (coefficients claim b) - honest p)
    · exact Or.inl (Or.inl hit)
    have different : coeffPoly (coefficients claim b) ≠ honest p := by
      intro same
      apply wrong
      rw [← endpoints claim b,same,model.halves p short]
    have next : advance claim b r ≠ truth (p ++ [r]) := by
      rw [advance,roundValue_eq,← model.binds p r short]
      exact eval_ne_of_not_mem_zeros different hit
    have room : (p ++ [r]).length + rest.length ≤ n := by simpa [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using fits
    rcases ih _ _ room next with later | final
    · exact Or.inl (Or.inr later)
    · exact Or.inr (by simpa [finish,List.append_assoc] using final)

end ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoRounds
