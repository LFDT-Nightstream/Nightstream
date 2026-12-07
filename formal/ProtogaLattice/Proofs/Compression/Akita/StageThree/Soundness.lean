import ProtogaLattice.Spec.Compression.Akita.StageThree.Protocol
import ProtogaLattice.Proofs.Compression.Argument.Rounds
import ProtogaLattice.Proofs.Compression.Lib.Combination

/-!
# Soundness of the ordinary root setup product

Akita d50f700, `stages/stage3.rs::verify_setup_sumcheck`. The two tables are the
public setup prefix and its query weights. The endpoint multiplies their evaluations at the
same transcript point. The probability bound samples each round challenge uniformly.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageThreeSoundness

open CompressedArgument Compression.Lib Compression.Game Polynomial
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Tables := Fin 2 → ℕ → E

def coefficients (claim : E) (body : AkitaStageThree.Body) : Chunk 3 :=
  ![body 0, claim - 2 * body 0 - body 1, body 1]

theorem evaluate (claim : E) (body : AkitaStageThree.Body) (r : E) :
    (coeffPoly (coefficients claim body)).eval r =
      AkitaStageThree.advance claim body r := by
  rw [coeffPoly_eval,Fin.sum_univ_three]
  simp [coefficients,AkitaStageThree.advance]
  ring

/-- A replayed challenge hits a root of a nonzero difference between the sent and honest round. -/
def Repairs (table : Tables) (n : ℕ) :
    List AkitaStageThree.Step → List E → E → Prop
  | [], _, _ => False
  | (body,r) :: rest, path, claim =>
    let sent := coeffPoly (coefficients claim body)
    let honest := combRound n table productComb path
    (sent ≠ honest ∧ r ∈ zeros (sent - honest)) ∨
      Repairs table n rest (path ++ [r]) (sent.eval r)

theorem propagate (table : Tables) (n : ℕ) (steps : List AkitaStageThree.Step) (path : List E)
    (claim : E) (fits : path.length + steps.length ≤ n)
    (wrong : claim ≠ combTruth n table productComb path) :
    Repairs table n steps path claim ∨
      AkitaStageThree.finish steps claim ≠
        combTruth n table productComb (path ++ steps.map Prod.snd) := by
  have model := combRound_truth n 2 table productComb productComb_degree
  induction steps generalizing path claim with
  | nil => exact Or.inr (by simpa [AkitaStageThree.finish] using wrong)
  | cons h t ih =>
    obtain ⟨body,r⟩ := h
    have short : path.length < n := by simp only [List.length_cons] at fits; omega
    let sent := coeffPoly (coefficients claim body)
    let honest := combRound n table productComb path
    have different : sent ≠ honest := by
      intro eq
      apply wrong
      rw [← AkitaStageThree.endpoints claim body,← model.halves path short,← evaluate,← evaluate]
      exact congrArg (fun p : Polynomial E => p.eval 0 + p.eval 1) eq
    by_cases hit : r ∈ zeros (sent - honest)
    · exact Or.inl (Or.inl ⟨different,hit⟩)
    have next : sent.eval r ≠ combTruth n table productComb (path ++ [r]) := by
      rw [← model.binds path r short]
      exact eval_ne_of_not_mem_zeros different hit
    have room : (path ++ [r]).length + t.length ≤ n := by
      simp only [List.length_append,List.length_cons,List.length_nil] at *
      omega
    rcases ih _ _ room next with later | mismatch
    · exact Or.inl (Or.inr later)
    · exact Or.inr (by simpa [sent,AkitaStageThree.finish,evaluate,List.append_assoc] using mismatch)

def Checks (table : Tables) (n : ℕ) (out : Option (List E × E)) : Prop :=
  ∃ point value, out = some (point,value) ∧ point.length = n ∧
    value = mle point (table 0) * mle point (table 1)

theorem uniform_loss (table : Tables) (n : ℕ) (claim : E)
    (wrong : claim ≠ cubeSum n fun i => table 0 i * table 1 i)
    (s : Strategy (Option (List E × E))) :
    prob s (sumcheck 2 (combRound n table productComb) n [] claim) (Checks table n) ≤
      n * (2 / (Fintype.card E : ℝ)) := by
  have model := combRound_truth n 2 table productComb productComb_degree
  have fits : ([] : List E).length + n ≤ n := by simp
  have outside := sumcheck_avoids 2 n _ _ model n [] claim fits
  have avoids : (sumcheck 2 (combRound n table productComb) n [] claim).Avoids
      (fun out => ¬ Checks table n out) := by
    apply outside.mono
    rintro out off ⟨point,value,accepted,len,eq⟩
    apply off point value accepted (by simpa only [product_truth_nil] using wrong)
    rwa [← len, product_truth_final]
  simpa only [not_not,Nat.cast_ofNat] using
    prob_not_le s _ _ _ avoids (sumcheck_costLe 2 n _ model.degree n [] claim fits)

theorem checked_claim (table : Tables) (weight : List E → Option E) (key : CompressedTranscript.Key)
    (row : ℕ × ℕ) (two : AkitaStageTwoReplay.Checkpoint) (c : AkitaStageThree.Checkpoint)
    (checked : AkitaStageThree.checked weight key row two = some c)
    (wrong : c.setupClaim ≠ cubeSum c.selected.slot.rounds fun i => table 0 i * table 1 i) :
    Repairs table c.selected.slot.rounds c.steps [] c.setupClaim ∨
      c.prefixEval ≠ mle c.point (table 0) ∨ weight c.point ≠ some (mle c.point (table 1)) := by
  obtain ⟨read,w,query,eq⟩ := (AkitaStageThree.checked_iff ..).mp checked
  obtain ⟨len,point,_⟩ := AkitaStageThree.verified _ _ _ _ read
  obtain hit | mismatch := propagate table c.selected.slot.rounds c.steps [] c.setupClaim
    (by simp [len]) (by simpa only [product_truth_nil] using wrong)
  · exact Or.inl hit
  · have width : c.point.length = c.selected.slot.rounds := by rw [← point,List.length_map,len]
    rw [List.nil_append,point,← width,product_truth_final,eq] at mismatch
    by_cases correct : c.prefixEval = mle c.point (table 0)
    · exact Or.inr (Or.inr fun h => mismatch (congrArg₂ (· * ·) correct (Option.some.inj (query.symm.trans h))))
    · exact Or.inr (Or.inl correct)

theorem registered_loss (table : Tables) (slot : AkitaStageThree.Slot) (claim : E)
    (wrong : claim ≠ cubeSum slot.rounds fun i => table 0 i * table 1 i)
    (s : Strategy (Option (List E × E))) :
    prob s (sumcheck 2 (combRound slot.rounds table productComb) slot.rounds [] claim)
      (Checks table slot.rounds) ≤ 48 / (Params.v1Modulus : ℝ)^2 := by
  apply (uniform_loss table slot.rounds claim wrong s).trans
  simp only [E,Fq2.card,Nat.cast_pow]
  cases slot <;> norm_num [AkitaStageThree.Slot.rounds,Params.v1Modulus]

end ProtogaLattice.Exec.IVC.Lane.AkitaStageThreeSoundness
