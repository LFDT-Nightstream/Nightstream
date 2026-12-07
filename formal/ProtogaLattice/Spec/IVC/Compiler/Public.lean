import ProtogaLattice.Spec.IVC.Compiler.Model

/-!
# HyperNova Definition 12 public-instance encoding for four-word state transitions
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel

def packPublic (xy : Public) : Fin 8 → F := Fin.append xy.1 xy.2

def readPublic (v : Fin 8 → F) : Option Public :=
  some (fun i => v (i.castAdd 4), fun i => v (Fin.natAdd 4 i))

theorem readPublic_packPublic (xy : Public) : readPublic (packPublic xy) = some xy := by
  simp only [readPublic, packPublic, Fin.append_left, Fin.append_right, Prod.mk.eta]

theorem packPublic_bytes (xy : Public) : bits (fieldWords (packPublic xy)) = publicBytes xy := by
  unfold publicBytes fieldWords packPublic
  change bits ((List.ofFn (n := 4 + 4) (Fin.append xy.1 xy.2)).map Fin.val) = _
  rw [List.ofFn_fin_append, List.map_append]

theorem readPublic_bytes (v : Fin 8 → F) :
    optionalBytes publicBytes (readPublic v) = 1 :: bits (fieldWords v) := by
  change 1 :: publicBytes _ = _
  rw [← packPublic_bytes]
  exact congrArg (fun z => 1 :: bits (fieldWords z))
    (Fin.append_castAdd_natAdd (m := 4) (n := 4) (f := v))

theorem packPublic_polytime : polytime publicBytes (fun v => bits (fieldWords v)) packPublic := by
  refine ⟨{ tm := Turing.idComputer UInt8
            inputAlphabet := Equiv.refl _
            outputAlphabet := Equiv.refl _
            time := 1
            outputsFun := fun xy => ?_ }, fun _ => (inferInstance : Finite UInt8)⟩
  rw [packPublic_bytes]
  exact { steps := 1, evals_in_steps := rfl, steps_le_m := by simp }

private def tagMachine : Turing.FinTM2 :=
  { Turing.idComputer UInt8 with m := fun _ => .push () (fun _ => (1 : UInt8)) .halt }

theorem readPublic_polytime : polytime (fun v => bits (fieldWords v)) (optionalBytes publicBytes)
    readPublic := by
  refine ⟨{ tm := tagMachine
            inputAlphabet := Equiv.refl _
            outputAlphabet := Equiv.refl _
            time := 1
            outputsFun := fun v => ?_ }, fun _ => (inferInstance : Finite UInt8)⟩
  rw [readPublic_bytes]
  exact { steps := 1, evals_in_steps := rfl, steps_le_m := by simp }

end ProtogaLattice.Exec.IVC.CompilerModel
