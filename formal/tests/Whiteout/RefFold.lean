import tests.Whiteout.RefCut

/-! # The live cut suffix folds to one element in transcript order -/

namespace Whiteout.RefFold
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`RefCut,`RefRes,`BindingMasked] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private structure Active where
  count : ℕ
  atIndex : Fin count → E

private def read (a : Active) (i : ℕ) : E :=
  if hi : i < a.count then a.atIndex ⟨i,hi⟩ else 0

private def initial (d : CutDigits) : Active :=
  ⟨976256, fun i => (CutDigits.digitAt d i.val : E)⟩

private theorem initial_eq (d : CutDigits) : read (initial d) = digits d := by
  funext i
  delta read digits
  by_cases h : i < 976256
  · rw [dite_eq_left (show i < (initial d).count from h),ite_eq_left h,map_intCast]
    rfl
  · rw [dite_eq_right (show ¬i < (initial d).count from h),ite_eq_right h]

private def pair (r left right : E) := left + r * (right - left)

private def advance (a : Active) (r : E) : Active :=
  ⟨(a.count+1)/2, fun j => pair r (read a (2*j.val)) (read a (2*j.val+1))⟩

private theorem next_eq (a : Active) (r : E) :
    read (advance a r) = bindLow r (read a) := by
  funext i
  delta bindLow
  by_cases h : i < (a.count+1)/2
  · have atPair : read (advance a r) i = pair r (read a (2*i)) (read a (2*i+1)) := by
      delta read
      rw [dite_eq_left (show i < (advance a r).count from h)]
      rfl
    rw [atPair]
    delta pair
    ring
  · have miss : ¬ i < (advance a r).count := h
    delta read
    rw [dite_eq_right miss,dite_eq_right (show ¬ 2*i < a.count by omega),
      dite_eq_right (show ¬ 2*i+1 < a.count by omega),mul_zero,mul_zero,add_zero]

private theorem odd_tail (a : Active) (r : E) (j : ℕ) (last : a.count = 2*j+1) :
    read (advance a r) j = (1-r) * read a (2*j) := by
  have pad : read a (2*j+1) = 0 := by
    delta read
    rw [dite_eq_right (by omega)]
  rw [next_eq,bindLow,pad,mul_zero,add_zero]

private def run (pt : List E) (a : Active) := pt.foldl advance a

private theorem run_eq (pt : List E) (a : Active) :
    read (run pt a) = reduce pt (read a) := by
  induction pt generalizing a with
  | nil => rfl
  | cons r pt ih =>
    change read (run pt (advance a r)) = reduce pt (bindLow r (read a))
    rw [ih,next_eq]

private def quadEntry (t : ℕ → E) (x y : E) (j : ℕ) :=
  (1-x)*(1-y)*t (4*j) + x*(1-y)*t (4*j+1) +
  (1-x)*y*t (4*j+2) + x*y*t (4*j+3)

private theorem quad_eq (t : ℕ → E) (x y : E) :
    quadEntry t x y = bindLow y (bindLow x t) := by
  funext j
  delta quadEntry bindLow
  rw [show 2*(2*j) = 4*j by omega,show 2*(2*j+1) = 4*j+2 by omega]
  ring

private theorem reduce_fold (pt : List E) (t : ℕ → E) :
    reduce pt t = ProtogaLattice.Compression.Lib.fold pt t := by
  induction pt generalizing t with
  | nil => rfl
  | cons r pt ih => exact ih (bindLow r t)

private def grouped (d : CutDigits) (x y : E) (p : List E) : Active :=
  ⟨(976256/4)/2^p.length, fun j => ∑ i ∈ Finset.range (2^p.length),
    eqAt p i * quadEntry (digits d) x y (i + 2^p.length*j.val)⟩

private def shrink (k : ℕ) := (k+1)/2

private theorem count_eq (pt : List E) (a : Active) :
    (run pt a).count = shrink^[pt.length] a.count := by
  induction pt generalizing a with
  | nil => rfl
  | cons x pt ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    exact ih (advance a x)

private theorem active_eq {a b : Active} (len : a.count = b.count)
    (cells : ∀ j : Fin a.count, a.atIndex j = read b j.val) : a = b := by
  obtain ⟨n,v⟩ := a
  obtain ⟨m,u⟩ := b
  change n = m at len
  subst m
  have h : v = u := by
    funext i
    specialize cells i
    delta read at cells
    rw [dite_eq_left (show i.val < (Active.mk n u).count from i.isLt)] at cells
    exact cells
  rw [h]

private theorem group_eq (d : CutDigits) (x y : E) (p : List E) (hp : p.length ≤ 3) :
    grouped d x y p = run (x::y::p) (initial d) := by
  apply active_eq
  · rw [count_eq,List.length_cons,List.length_cons]
    change (976256/4)/2^p.length = shrink^[p.length+1+1] 976256
    generalize p.length = n at *
    interval_cases n <;> decide
  · intro j
    rw [run_eq,initial_eq]
    change (∑ i ∈ Finset.range (2^p.length), eqAt p i * quadEntry (digits d) x y
      (i + 2^p.length*j.val)) = reduce p (bindLow y (bindLow x (digits d))) j.val
    rw [reduce_fold,fold_shift,mle_eq_cubeSum,cubeSum_eq_sum_range,quad_eq]

private def compact (d : CutDigits) (pt : List E) :=
  match pt with
  | x::y::p => run (p.drop 3) (grouped d x y (p.take 3))
  | _ => run pt (initial d)

private theorem compact_eq (d : CutDigits) (pt : List E) :
    compact d pt = run pt (initial d) := by
  match pt with
  | [] => rfl
  | [_] => rfl
  | x::y::p =>
    change run (p.drop 3) (grouped d x y (p.take 3)) = _
    rw [group_eq _ _ _ _ (by rw [List.length_take]; omega)]
    dsimp only [run,List.foldl_cons]
    rw [← List.foldl_append,List.take_append_drop]

private theorem singleton (pt : List E) (a : Active) (pos : 0 < a.count)
    (fits : a.count ≤ 2^pt.length) : (run pt a).count = 1 := by
  induction pt generalizing a with
  | nil =>
    change a.count = 1
    rw [List.length_nil,pow_zero] at fits
    omega
  | cons r pt ih =>
    rw [List.length_cons,pow_succ] at fits
    apply ih (advance a r)
    · dsimp only [advance]; omega
    · dsimp only [advance]; omega

private def finish (a : Active) : Option E :=
  if a.count = 1 then some (read a 0) else none

private def cpu (d : CutDigits) (pt : Fin 20 → E) := finish (compact d (List.ofFn pt))

private theorem final_w_eval (d : CutDigits) (pt : Fin 20 → E) :
    cpu d pt = some (reduce (List.ofFn pt) (digits d) 0) := by
  have endSize := singleton (List.ofFn pt) (initial d)
    (by change 0 < 976256; decide)
    (by rw [List.length_ofFn]; change 976256 ≤ 2^20; decide)
  delta cpu finish
  rw [compact_eq,ite_eq_left endSize,run_eq,initial_eq]

private def result (d : CutDigits) (pt : Fin 20 → E) := (cpu d pt).get (by rw [final_w_eval]; rfl)

private theorem exact_result (d : CutDigits) (pt : Fin 20 → E) :
    result d pt = reduce (List.ofFn pt) (digits d) 0 := by
  delta result
  exact Option.some.inj ((Option.some_get _).trans (final_w_eval d pt))

private theorem close_eq (l : LayerWire 20) (d : CutDigits) :
    writeLast l (result d (LayerWire.evalPoint l)) = close l d := by
  rw [exact_result]
  rfl

end
end Whiteout.RefFold
