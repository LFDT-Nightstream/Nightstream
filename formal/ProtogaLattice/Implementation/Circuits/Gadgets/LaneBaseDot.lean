import ProtogaLattice.Proofs.Circuits.Stack.Claims
import ProtogaLattice.Proofs.Circuits.Gadgets.GadgetSize

/-!
# Inner products of extension-field and base-field coordinates
-/

namespace ProtogaLattice.Exec.Circuit

open FormalCircuit

variable {q : ℕ} [NeZero q]

/-- Inner product of extension-field weights and base-field scalars. -/
def baseDotFC : List (ELin q × Lin q) → FormalCircuit q (ELin q)
  | [] => pureFC ELin.zero
  | (a, b) :: ps => (eScaleFC b a).andThen fun p => (baseDotFC ps).mapOut p.add

theorem baseDotFC_sound {r : ℕ} [Fact (Odd q)] :
    ∀ (ps : List (ELin q × Lin q)) {n : ℕ} {env : Env q}, (baseDotFC ps).Spec n env →
      (((baseDotFC ps).main.output n).eval env : Fq2 q r) =
        (ps.map fun p => p.1.eval env * Fq2.ofBase (p.2.eval env)).sum
  | [], _, env, _ => ELin.eval_zero env
  | (a, b) :: ps, n, env, h => by
    obtain ⟨hp, htail⟩ := h
    rw [baseDotFC, andThen_output, mapOut_output, ELin.eval_add,
      eScaleFC_sound b a hp, baseDotFC_sound ps htail, List.map_cons, List.sum_cons]
    congr 1
    change Fq2.scale _ _ = Fq2.mul _ (Fq2.ofBase _)
    simp [Fq2.scale, Fq2.mul, Fq2.ofBase, mul_comm]

theorem baseDotFC_assumptions : ∀ (ps : List (ELin q × Lin q)) {n : ℕ},
    (∀ p ∈ ps, p.1.DependsBelow n ∧ p.2.DependsBelow n) →
      (baseDotFC ps).Assumptions n ∧
        ((baseDotFC ps).main.output n).DependsBelow ((baseDotFC ps).main.next n)
  | [], n, _ => ⟨trivial, ELin.dependsBelow_zero n⟩
  | (a, b) :: ps, n, h => by
    have hab := h _ (List.mem_cons_self ..)
    have ⟨hA, hD⟩ := eScaleFC_assumptions hab.2 hab.1
    have le := (eScaleFC b a).le_next n
    have ⟨hB, hE⟩ := baseDotFC_assumptions ps (n := (eScaleFC b a).main.next n) fun p hp =>
      let u := h p (List.mem_cons_of_mem _ hp)
      ⟨u.1.mono le, u.2.mono le⟩
    exact ⟨⟨hA, hB⟩, (hD.mono ((baseDotFC ps).le_next _)).add hE⟩

theorem baseDotFC_noPre : ∀ ps : List (ELin q × Lin q), (baseDotFC ps).NoPre
  | [] => fun _ _ => trivial
  | (a, b) :: ps => andThen_noPre (eScaleFC_noPre b a) fun _ => baseDotFC_noPre ps

theorem baseDotFC_sized : ∀ ps : List (ELin q × Lin q),
    (baseDotFC ps).Sized (2 * ps.length) (2 * ps.length)
  | [] => fun _ => ⟨rfl, rfl⟩
  | (a, b) :: ps => ((eScaleFC_sized b a).andThen fun _ => (baseDotFC_sized ps).mapOut _).congr
      (by simp; omega) (by simp; omega)

end ProtogaLattice.Exec.Circuit
