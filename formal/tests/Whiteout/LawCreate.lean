import tests.Whiteout.LawSchedule
import tests.Whiteout.LawGeometry

/-! # The twelve salt draws of the direct create profile -/

namespace Whiteout.LawCreate
open Whiteout.Privacy
noncomputable section

run_cmd do
  for m in [`LawSchedule,`LawGeometry,`LawSalt] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] finiteRing
variable {K X A Y S : Type}

private structure Draw (K X A Y : Type) where
  key : K → A
  shift : K → X → Y
  update : K → X → Y → Game X

private def drawStep [Fintype S] [Nonempty S] [Fintype Y] [AddCommGroup Y]
    (hash : A → S → Y) (d : Draw K X A Y) : Step K X :=
  imageStep hash d.key d.shift d.update

private structure SaltLayout (K X : Type) where
  outer : Fin 10 → Draw K X (Key 1 23 128) (Out 128)
  residual : Draw K X (Key 5 81 256) (Out 1280)
  pad : Draw K X (Key 7 89 256) (Out 1408)

private def rounds (p : SaltLayout K X) : List (Step K X) :=
  ((List.finRange 10).map fun i => drawStep outerHash (p.outer i)) ++
    [drawStep residualHash p.residual]

private def path (p : SaltLayout K X) :=
  (rounds p).take 4 ++ [drawStep padHash p.pad] ++ (rounds p).drop 4

private theorem charges {I : Type} (f : I → ℝ) (l : List I) (ε : ℝ) (h : ∀ i, f i ≤ ε) :
    (l.map f).sum ≤ l.length * ε := by
  induction l with
  | nil => simp
  | cons i t ih =>
    rw [List.map_cons,List.sum_cons,List.length_cons,Nat.cast_add,Nat.cast_one,
      add_mul,one_mul,add_comm]
    exact add_le_add ih (h i)

private theorem create (setup : Game K) (p : SaltLayout K X)
    (outer : ∀ i, Marginal setup (p.outer i).key)
    (residual : Marginal setup p.residual.key) (pad : Marginal setup p.pad.key) :
    setup.mean (loss (path p)) ≤ 1 / (2 : ℝ)^317 := by
  have h := charges (fun i => setup.mean (Step.cost (drawStep outerHash (p.outer i))))
    (List.finRange 10) (1 / (2 : ℝ)^321) fun i =>
      charge (ε := 1 / (2 : ℝ)^321) setup outerHash (p.outer i).key (p.outer i).shift (p.outer i).update
        (outer i) outerBound
  have r : setup.mean (Step.cost (drawStep residualHash p.residual)) ≤ 1 / (2 : ℝ)^513 :=
    charge setup residualHash p.residual.key p.residual.shift p.residual.update residual residualBound
  have t : setup.mean (Step.cost (drawStep padHash p.pad)) ≤ 1 / (2 : ℝ)^513 :=
    charge setup padHash p.pad.key p.pad.shift p.pad.update pad padBound
  rw [List.length_finRange] at h
  rw [meanLoss,path,List.map_append,List.map_append,List.sum_append,List.sum_append,
    add_right_comm,← List.sum_append,← List.map_append,List.take_append_drop,rounds,
    List.map_append,List.sum_append,List.map_map,add_assoc]
  simp only [Function.comp_def,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,add_zero]
  refine (add_le_add h (add_le_add r t)).trans ?_
  have smaller : 1 / (2 : ℝ)^513 ≤ 1 / (2 : ℝ)^321 :=
    one_div_le_one_div_of_le (by positivity) (pow_le_pow_right₀ (by norm_num) (by decide))
  refine (add_le_add le_rfl (add_le_add smaller smaller)).trans ?_
  rw [show 321 = 317 + 4 from rfl, pow_add]
  generalize hx : (2 : ℝ)^317 = x
  have xpos : 0 < x := hx ▸ (by positivity : 0 < (2 : ℝ)^317)
  field_simp
  norm_num

end
end Whiteout.LawCreate
