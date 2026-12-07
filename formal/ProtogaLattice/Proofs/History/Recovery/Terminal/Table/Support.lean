import ProtogaLattice.Implementation.Machines.Tapes.TapeTable
import ProtogaLattice.Proofs.History.Recovery.Evidence.Tapes

/-!
# Finite support of terminal reports with a fixed setup seed width
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalTable

open Protocols.IVC Turing
open TapeTable (Prefix take)

noncomputable def profile (limit m : ℕ) (p : Polynomial ℕ) : MachineProfile :=
  ⟨11+(m+5)*Fintype.card (Prefix (limit+1)),p,Polynomial.X + p + Polynomial.C 2⟩

theorem same_input {a : ℕ → ℕ} {x y : List Bool} (r : Coins (a x.length)) (s : Coins (a y.length))
    (same : machineInput x (List.ofFn r) = machineInput y (List.ofFn s)) (f : Run a) : f x r = f y s := by
  have front := (TapeTable.read_frame x (List.ofFn r)).1.symm.trans
    ((congrArg (List.takeWhile Option.isSome) same).trans (TapeTable.read_frame y (List.ofFn s)).1)
  have eq : x=y := List.map_injective_iff.mpr (fun _ _ => Option.some.inj) front
  subst y
  exact congrArg (f x) (TapeTable.input_injective same).2

noncomputable def entries {a : ℕ → ℕ} (f : Run a) (limit : ℕ) (p : Prefix (limit+1)) : List Bool := by
  classical
  exact if h : ∃ x, ∃ r : Coins (a x.length), machineInput x (List.ofFn r) = p.val ∧ p.val.length ≤ limit then
    f h.choose h.choose_spec.choose else []

theorem entry {a : ℕ → ℕ} (f : Run a) (limit : ℕ)
    (off : ∀ x r, limit < (machineInput x (List.ofFn r)).length → f x r = []) (x : List Bool) (r : Coins (a x.length)) :
    entries f limit (take (limit+1) (machineInput x (List.ofFn r))) = f x r := by
  classical
  let src := machineInput x (List.ofFn r)
  let key := take (limit+1) src
  change entries f limit key = f x r
  unfold entries
  by_cases short : src.length ≤ limit
  · have exactKey : key.val = src := List.take_of_length_le (by omega)
    have hit : ∃ y, ∃ s : Coins (a y.length), machineInput y (List.ofFn s) = key.val ∧ key.val.length ≤ limit :=
      ⟨x,r,exactKey.symm,exactKey ▸ short⟩
    rw [dite_eq_left hit]
    exact same_input _ _ (hit.choose_spec.choose_spec.1.trans exactKey) f
  · have large : key.val.length = limit+1 := List.length_take.trans (Nat.min_eq_left (by omega))
    have miss : ¬∃ y, ∃ s : Coins (a y.length), machineInput y (List.ofFn s) = key.val ∧ key.val.length ≤ limit := by
      rintro ⟨_,_,_,h⟩; omega
    rw [dite_eq_right miss]
    exact (off x r (Nat.lt_of_not_ge short)).symm

theorem admits {a : ℕ → ℕ} (f : Run a) (limit m : ℕ) (p : Polynomial ℕ) (tape : ∀ n, a n ≤ p.eval n)
    (cap : ∀ x r, (f x r).length ≤ m)
    (off : ∀ x r, limit < (machineInput x (List.ofFn r)).length → f x r = []) :
    (profile limit m p).Admits a f := by
  classical
  let table := entries f limit
  have bounded (key : Prefix (limit+1)) : (table key).length ≤ m := by
    unfold table entries; split
    · exact cap _ _
    · exact Nat.zero_le _
  refine ⟨tape,⟨{ machine := ⟨TapeTable.machine table,Equiv.refl _,Equiv.refl _⟩
                  finiteAlphabet := fun j => ?_
                  steps := fun x _ => x.length+a x.length+2
                  computes := fun x r => ?_
                  expected := fun x => ?_ },TapeTable.control_bound table m bounded⟩⟩
  · cases j
    · exact (inferInstance : Finite (Option Bool))
    · exact (inferInstance : Finite Bool)
  · let src := machineInput x (List.ofFn r)
    have initial : initList (TapeTable.machine table) src = TapeTable.cfg table (take (limit+1) []) none src := by
      unfold initList TapeTable.cfg
      congr 1
      funext j; cases j <;> rfl
    refine ⟨{steps:=src.length+1,steps_le_m:=?_,evals_in_steps:=?_}⟩
    · change (flip bind (TapeTable.machine table).step)^[src.length+1]
        (some (initList (TapeTable.machine table) (src.map id))) =
          some (haltList (TapeTable.machine table) ((f x r).map id))
      erw [List.map_id,List.map_id,initial]
      rw [← entry f limit off x r]
      simpa only [List.nil_append] using TapeTable.run table [] src none
    · simp only [src,machineInput,List.length_append,List.length_map,List.length_singleton,List.length_ofFn]
      omega
  · simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,
      nsmul_eq_mul,profile,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_C]
    rw [Nat.mul_comm]
    exact Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.add_le_add_left (tape x.length) _) _)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TerminalTable
