import ProtogaLattice.Proofs.Compression.Akita.Digits.Rounds
import tests.Whiteout.NativeRange

/-! # Honest quartic and cubic messages under arbitrary challenges -/

namespace Whiteout.RefRounds
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

open AkitaStageTwoRounds

private def high (p : Polynomial E) : Fin 4 → E := fun i => p.coeff (i.val+1)
private def body (p : Polynomial E) : Fin 3 → E := ![p.coeff 0,p.coeff 2,p.coeff 3]

private theorem quartic (a : E) (s : Vec slices) (m : RangeHint) :
    m.q s a m.r = AkitaFactored.advance a m.tau (m.clear s) m.r := by
  simp [RangeHint.q,Fin.sum_univ_four,AkitaFactored.advance,List.ofFn_succ,AkitaFactored.horner]
  ring

private theorem range {terminal : List E → E} {poly : List E → Polynomial E}
    (s : Vec slices) (ms : List RangeHint) (p : List E)
    (model : AkitaFactored.Models 4 terminal poly (ms.map RangeHint.tau) p)
    (fresh : ∀ j (h : j < ms.length),
      ms[j].clear s = high (poly (p ++ (ms.take j).map RangeHint.r))) :
    runRange s ms (AkitaFactored.truth terminal (ms.map RangeHint.tau) p) =
      terminal (p ++ ms.map RangeHint.r) := by
  induction ms generalizing p with
  | nil => delta runRange; simp [AkitaFactored.truth]
  | cons m ms ih =>
    have first : m.clear s = high (poly p) := by
      have e := fresh 0 (by simp)
      simp only [List.take_zero,List.map_nil,List.append_nil] at e
      exact e
    rw [List.map_cons] at model
    have rest := ih (p ++ [m.r]) (model.2.2 m.r) fun j hj => by
      have e := fresh (j+1) (by simp [hj])
      rw [List.append_assoc]
      exact e
    have unfoldRange (hs : List RangeHint) (z : E) :
        runRange s hs z = hs.foldl (fun b h => h.q s b h.r) z := rfl
    rw [unfoldRange] at rest ⊢
    rw [List.map_cons,AkitaFactored.truth,List.foldl_cons,quartic,first]
    delta high
    rw [AkitaFactored.advance_eq,← model.2.1 0,← model.2.1 1,
      AkitaFactored.recover_polynomial _ model.1,model.2.1 m.r]
    simpa only [List.append_assoc,List.singleton_append,List.map_cons] using rest

private theorem cubic {terminal : List E → E} {poly : List E → Polynomial E} {n : ℕ}
    (model : RoundTruth 3 n terminal poly)
    (s : Vec slices) (ms : List Hint) (p : List E) (fits : p.length + ms.length = n)
    (fresh : ∀ j (h : j < ms.length),
      (Hint.clear s ms[j]).1 = body (poly (p ++ (ms.take j).map Hint.r))) :
    finish (ms.map (Hint.clear s)) (terminal p) = terminal (p ++ ms.map Hint.r) := by
  induction ms generalizing p with
  | nil => simp [finish]
  | cons m ms ih =>
    have short : p.length < n := by rw [List.length_cons] at fits; omega
    have first : (Hint.clear s m).1 = body (poly p) := by
      have e := fresh 0 (by simp)
      simp only [List.take_zero,List.map_nil,List.append_nil] at e
      exact e
    have len : (p ++ [m.r]).length + ms.length = n := by
      rw [List.length_cons] at fits
      simp only [List.length_append,List.length_singleton]
      omega
    have rest := ih (p ++ [m.r]) len fun j hj => by
      have e := fresh (j+1) (by simp [hj])
      rw [List.append_assoc]
      exact e
    rw [List.map_cons,finish,first,advance,roundValue_eq,← model.halves p short]
    delta body
    rw [recover _ (model.degree p short),model.binds p _ short]
    rw [List.map_cons]
    rw [List.append_assoc,List.singleton_append] at rest
    exact rest

end
end Whiteout.RefRounds
