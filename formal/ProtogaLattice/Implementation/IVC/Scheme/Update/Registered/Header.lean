import ProtogaLattice.Proofs.IVC.Scheme.Update.Registered.Time
import ProtogaLattice.Implementation.Folding.Lane.Prover.Input.Index

/-!
# Computing the next recursive request header from the serialized fields

The v1 block step takes its next four public state words from the start of the advice.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.RegisteredUpdateHeader

open CompilerModel RegisteredUpdateTime BytePolynomial CompilerCCS
open Protocols.IVC

def nextHeader (u : Update) :=
  bits ([u.2.i + 1] ++ fieldWords u.2.z0 ++ fieldWords (u.1.lane.F u.2.zi u.2.advice))

theorem drop_words {α : Type} (n : ℕ) (words : α → List ℕ) (tail : α → List UInt8)
    (width : ∀ x, (words x).length = n) :
    Computes (fun x => bits (words x) ++ tail x) tail := by
  refine ⟨⟨UpdateCount.Header.program n⟩,Polynomial.X+1,fun x => ?_⟩
  obtain ⟨r⟩ := UpdateCount.Header.time _ (width x) (tail x)
  exact ⟨{r with steps_le_m := r.steps_le_m.trans (by simp)}⟩

theorem copy_words {α : Type} (n : ℕ) (words : α → List ℕ) (tail : α → List UInt8)
    (width : ∀ x, (words x).length = n) :
    Computes (fun x => bits (words x) ++ tail x) (fun x => bits (words x)) := by
  induction n generalizing words with
  | zero =>
    have empty (x : α) : words x = [] := List.length_eq_zero_iff.mp (width x)
    refine ⟨⟨DimensionWriter.constant []⟩,Polynomial.X+3,fun x => ?_⟩
    change Nonempty (Turing.TM2OutputsInTime (DimensionWriter.constant []).tm (bits (words x) ++ tail x)
      (some (bits (words x))) ((Polynomial.X+3).eval (bits (words x) ++ tail x).length))
    simpa only [empty,show bits [] = [] from rfl,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_ofNat] using
      DimensionWriter.constant_time [] (bits [] ++ tail x)
  | succ n ih =>
    let first (x : α) := (words x).headD 0
    let rest (x : α) := (words x).tail
    have split (x : α) : words x = first x :: rest x := by
      have nonempty := width x
      cases h : words x with
      | nil => simp [h] at nonempty
      | cons a as => simp [first,rest,h]
    have frame (x : α) : bits [first x] ++ (bits (rest x) ++ tail x) = bits (words x) ++ tail x := by
      conv_rhs => rw [split x]
      simp only [ShapeMatrix.bits_cons,show bits [] = [] from rfl,List.append_nil,List.append_assoc]
    have head := (FoldProverInput.read_index 0).on (fun x => (first x,bits (rest x) ++ tail x))
    have skip := drop_words 1 (fun x => [first x]) (fun x => bits (rest x) ++ tail x) (fun _ => rfl)
    have suffix := ih rest (fun x => by have h := width x; rw [split x,List.length_cons] at h; omega)
    have both := head.append (skip.follow suffix)
    have out (x : α) : bits [first x] ++ bits (rest x) = bits (words x) := by
      rw [← ShapeMatrix.bits_append]
      exact congrArg bits (split x).symm
    simpa only [Fin.val_zero,Nat.add_zero,frame,out] using both

theorem header : Computes UpdateInput.dynamic nextHeader := by
  let i (r : Update) := r.2.i
  let z₀ (r : Update) := fieldWords r.2.z0
  let z (r : Update) := fieldWords r.2.zi
  let next (r : Update) := fieldWords (r.1.lane.F r.2.zi r.2.advice)
  let more (r : Update) := fieldWords (fun j : Fin r.1.block.k => r.2.advice (Fin.natAdd 4 j))
  let tail (r : Update) := UpdateInput.prior r
  have layout (r : Update) : fieldWords r.2.advice = next r ++ more r := by
    simp only [next,more,fieldWords]
    rw [← List.map_append]
    exact congrArg (List.map Fin.val) (List.ofFn_add (n := 4) (m := r.1.block.k) (f := r.2.advice))
  let extra (r : Update) := bits (more r) ++ tail r
  let advice (r : Update) := bits (next r) ++ extra r
  let current (r : Update) := bits (z r) ++ advice r
  let initial (r : Update) := bits (z₀ r) ++ current r
  have field (r : Update) : bits [i r] ++ initial r = UpdateInput.dynamic r := by
    change _ = bits ([r.2.i] ++ z₀ r ++ z r ++ fieldWords r.2.advice) ++ tail r
    rw [layout]; simp only [initial,current,advice,extra,i,ShapeMatrix.bits_append,List.append_assoc]
  have successor := (FoldProverInput.read_index 1).on (fun r => (i r,initial r))
  have skip := drop_words 1 (fun r => [i r]) initial (fun _ => rfl)
  have four (xs : Fin 4 → F) : (fieldWords xs).length = 4 := by simp [fieldWords]
  have start := skip.follow (copy_words 4 z₀ current (fun r => four r.2.z0))
  have rest := (skip.follow (drop_words 4 z₀ current (fun r => four r.2.z0))).follow
    (drop_words 4 z advice (fun r => four r.2.zi))
  have finish := rest.follow (copy_words 4 next extra (fun r => four _))
  have machine := (successor.append start).append finish
  change Computes UpdateInput.dynamic (fun r => bits ([r.2.i+1] ++ z₀ r ++ next r))
  simpa only [field,Fin.val_one,ShapeMatrix.bits_append,List.append_assoc,i,z₀,next] using machine

end ProtogaLattice.Exec.IVC.LaneCost.RegisteredUpdateHeader
