import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Advance

/-!
# A bounded table over binary inputs and fixed-width random tapes
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TapeTable

open Protocols.IVC Turing
open FiniteStageAdvance (Alphabet memory updateIn updateOut)

abbrev Prefix (n : ℕ) := {xs : List (Option Bool) // xs.length ≤ n}

def take (n : ℕ) (xs : List (Option Bool)) : Prefix n := ⟨xs.take n, by simp⟩

noncomputable instance (n : ℕ) : Fintype (Prefix n) :=
  Fintype.ofInjective (fun p : Prefix n =>
    (⟨⟨p.val.length, by omega⟩, ⟨p.val, rfl⟩⟩ : (i : Fin (n+1)) × List.Vector (Option Bool) i.val))
    (by intro x y h; exact Subtype.ext (congrArg (fun w => w.2.val) h))

abbrev Code (n : ℕ) := TM2.Stmt Alphabet (Prefix n) (Option (Option Bool))

def push {n : ℕ} (out : List Bool) (k : Code n) : Code n :=
  out.foldl (fun rest b => .push true (fun _ => b) rest) k

noncomputable def machine {n : ℕ} (table : Prefix n → List Bool) : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := true
  Γ := Alphabet
  Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
  Λ := Prefix n
  main := take n []
  σ := Option (Option Bool)
  initialState := none
  m p := .pop false (fun _ b => b) (.branch Option.isSome
    (.goto fun b => take n (p.val ++ [b.getD none]))
    (push (table p) .halt))

theorem push_step {n : ℕ} (out : List Bool) (k : Code n) (v : Option (Option Bool))
    (xs : List (Option Bool)) (tail : List Bool) :
    TM2.stepAux (push out k) v (memory xs tail) = TM2.stepAux k v (memory xs (out ++ tail)) := by
  induction out generalizing k tail with
  | nil => rfl
  | cons b bs ih =>
    rw [push, List.foldl_cons, ← push, ih]
    change TM2.stepAux k v (Function.update _ true _) = _
    rw [updateOut]; rfl

def cfg {n : ℕ} (table : Prefix n → List Bool) (p : Prefix n)
    (v : Option (Option Bool)) (xs : List (Option Bool)) : (machine table).Cfg :=
  ⟨some p,v,memory xs []⟩

theorem step_read {n : ℕ} (table : Prefix n → List Bool) (p : Prefix n)
    (v : Option (Option Bool)) (b : Option Bool) (rest : List (Option Bool)) :
    (machine table).step (cfg table p v (b :: rest)) =
      some (cfg table (take n (p.val ++ [b])) (some b) rest) := by
  change some (TM2.stepAux (.goto fun z => take n (p.val ++ [z.getD none]))
    (some b) (Function.update (memory _ []) false rest)) = _
  rw [updateIn]
  rfl

theorem step_finish {n : ℕ} (table : Prefix n → List Bool) (p : Prefix n) (v : Option (Option Bool)) :
    (machine table).step (cfg table p v []) = some (haltList (machine table) (table p)) := by
  change some (TM2.stepAux (push (table p) .halt) none
    (Function.update (memory _ []) false [])) = _
  rw [updateIn, push_step, List.append_nil]
  change some (⟨none,none,memory [] (table p)⟩ : (machine table).Cfg) = _
  unfold haltList
  congr 2
  funext k; cases k <;> rfl

theorem extend (n : ℕ) (xs ys : List (Option Bool)) :
    take n ((take n xs).val ++ ys) = take n (xs ++ ys) := by
  apply Subtype.ext
  by_cases h : xs.length ≤ n
  · simp [take, List.take_of_length_le h]
  · have he : n ≤ xs.length := by omega
    simp only [take, List.take_append_of_le_length he]
    rw [List.take_append_of_le_length (by simp [List.length_take, Nat.min_eq_left he])]
    simp

theorem run {n : ℕ} (table : Prefix n → List Bool) (xs ys : List (Option Bool)) (v : Option (Option Bool)) :
    (flip bind (machine table).step)^[ys.length+1]
      (some (cfg table (take n xs) v ys)) =
        some (haltList (machine table) (table (take n (xs++ys)))) := by
  induction ys generalizing xs v with
  | nil =>
    rw [List.append_nil]
    change (machine table).step (cfg table (take n xs) v []) = _
    exact step_finish table (take n xs) v
  | cons b bs ih =>
    rw [List.length_cons, Function.iterate_succ_apply]
    change (flip bind (machine table).step)^[bs.length+1]
      ((machine table).step (cfg table (take n xs) v (b :: bs))) = _
    rw [step_read, extend]
    simpa only [List.append_assoc, List.singleton_append] using ih (xs++[b]) (some b)

theorem push_size {n : ℕ} (table : Prefix n → List Bool) (out : List Bool) (k : Code n) :
    statementSize (machine table) (push out k) = out.length + statementSize (machine table) k := by
  induction out generalizing k with
  | nil => simp [push]
  | cons b bs ih =>
    rw [push,List.foldl_cons,← push,ih]
    simp only [statementSize,List.length_cons]
    omega

theorem control_bound {n : ℕ} (table : Prefix n → List Bool) (m : ℕ)
    (bound : ∀ p, (table p).length ≤ m) :
    controlSize (machine table) ≤ 11+(m+5)*Fintype.card (Prefix n) := by
  have sizes (p : Prefix n) : statementSize (machine table) ((machine table).m p) = (table p).length+4 := by
    change 1 + (1 + 1 + statementSize (machine table) (push (table p) .halt)) = _
    rw [push_size]
    simp only [statementSize]
    omega
  change Nat.card (Option (Option Bool)) + Nat.card (Prefix n) + Nat.card Bool +
    (∑ k : Bool, Nat.card (Alphabet k)) +
    (∑ p : Prefix n, statementSize (machine table) ((machine table).m p)) ≤ _
  simp only [Nat.card_eq_fintype_card, Fintype.sum_bool, sizes]
  have each (p : Prefix n) : (table p).length+4 ≤ m+4 := Nat.add_le_add_right (bound p) _
  have sum : (∑ p : Prefix n, ((table p).length+4)) ≤ (m+4)*Fintype.card (Prefix n) := by
    calc
      _ ≤ ∑ (_ : Prefix n), (m+4) := Finset.sum_le_sum fun p _ => each p
      _ = _ := by simp [Nat.mul_comm]
  have byte : Nat.card (Alphabet false) = 3 := by
    change Nat.card (Option Bool) = 3
    simp
  have bit : Nat.card (Alphabet true) = 2 := by
    change Nat.card Bool = 2
    simp
  simp only [byte,bit,Fintype.card_option,Fintype.card_bool] at *
  rw [show (m+5)*Fintype.card (Prefix n) = (m+4)*Fintype.card (Prefix n) + Fintype.card (Prefix n) by
    rw [show m+5=m+4+1 by omega,Nat.add_mul,Nat.one_mul]]
  omega

noncomputable def profile (n m k : ℕ) : MachineProfile :=
  ⟨11+(m+5)*Fintype.card (Prefix (n+1+k)),Polynomial.C k,Polynomial.X+Polynomial.C (k+2)⟩

theorem table_admitted (n m k : ℕ) (table : Prefix (n+1+k) → List Bool)
    (bounded : ∀ p, (table p).length ≤ m) :
    (profile n m k).Admits (fun _ => k) (fun x r => table (take (n+1+k) (machineInput x (List.ofFn r)))) := by
  refine ⟨fun _ => by simp [profile], ?_⟩
  refine ⟨{ machine := ⟨machine table,Equiv.refl _,Equiv.refl _⟩
            finiteAlphabet := fun j => ?_
            steps := fun x _ => x.length+k+2
            computes := fun x r => ?_
            expected := fun x => ?_ },control_bound table m bounded⟩
  · cases j
    · exact (inferInstance : Finite (Option Bool))
    · exact (inferInstance : Finite Bool)
  · let src := machineInput x (List.ofFn r)
    have initial : initList (machine table) src = cfg table (take (n+1+k) []) none src := by
      unfold initList cfg
      congr 1
      funext j; cases j <;> rfl
    refine ⟨{steps:=src.length+1,steps_le_m:=?_,evals_in_steps:=?_}⟩
    · change (flip bind (machine table).step)^[src.length+1]
        (some (initList (machine table) (src.map id))) =
          some (haltList (machine table) ((table (take (n+1+k) src)).map id))
      erw [List.map_id,List.map_id,initial]
      simpa only [List.nil_append] using run table [] src none
    · simp only [src,machineInput,List.length_append,List.length_map,List.length_singleton,List.length_ofFn]
      omega
  · simp [profile,Nat.add_assoc,Nat.mul_comm]

theorem read_frame (x y : List Bool) :
    (machineInput x y).takeWhile Option.isSome = x.map some ∧
      (machineInput x y).dropWhile Option.isSome = none :: y.map some := by
  induction x with
  | nil => simp [machineInput]
  | cons b bs ih =>
    simp only [machineInput,List.map_cons,List.cons_append,List.takeWhile_cons,Option.isSome_some,
      ite_true,List.dropWhile_cons] at *
    exact ⟨congrArg (some b :: ·) ih.1,ih.2⟩

theorem input_injective {k : ℕ} {x y : List Bool} {r s : Fin k → Bool}
    (same : machineInput x (List.ofFn r) = machineInput y (List.ofFn s)) : x=y ∧ r=s := by
  have front := (read_frame x (List.ofFn r)).1.symm.trans
    ((congrArg (List.takeWhile Option.isSome) same).trans (read_frame y (List.ofFn s)).1)
  have back := (read_frame x (List.ofFn r)).2.symm.trans
    ((congrArg (List.dropWhile Option.isSome) same).trans (read_frame y (List.ofFn s)).2)
  have inj : Function.Injective (List.map (some : Bool → Option Bool)) :=
    List.map_injective_iff.mpr (fun _ _ => Option.some.inj)
  exact ⟨inj front,List.ofFn_injective (inj (List.cons.inj back).2)⟩

abbrev Request (n k : ℕ) := {x : List Bool // x.length ≤ n} × (Fin k → Bool)

def frame {n k : ℕ} (q : Request n k) := machineInput q.1.val (List.ofFn q.2)

noncomputable def entries (n k : ℕ) (f : List Bool → (Fin k → Bool) → List Bool)
    (p : Prefix (n+1+k)) : List Bool := by
  classical
  exact if h : ∃ q : Request n k, frame q = p.val then f h.choose.1.val h.choose.2 else []

theorem agrees (n m k : ℕ) (f : List Bool → (Fin k → Bool) → List Bool)
    (bounded : ∀ x r, x.length ≤ n → (f x r).length ≤ m) :
    ∃ run : Run (fun _ => k), (profile n m k).Admits (fun _ => k) run ∧
      ∀ x r, x.length ≤ n → run x r = f x r := by
  classical
  let table := entries n k f
  have cap (p : Prefix (n+1+k)) : (table p).length ≤ m := by
    unfold table entries
    split
    · rename_i h
      exact bounded _ _ h.choose.1.property
    · exact Nat.zero_le _
  refine ⟨_,table_admitted n m k table cap,fun x r h => ?_⟩
  let q : Request n k := (⟨x,h⟩,r)
  have size : (frame q).length ≤ n+1+k := by
    simp only [frame,machineInput,List.length_append,List.length_map,List.length_singleton,List.length_ofFn]
    exact Nat.add_le_add_right (Nat.add_le_add_right h 1) k
  have key : (take (n+1+k) (frame q)).val = frame q := List.take_of_length_le size
  have has : ∃ q' : Request n k, frame q' = (take (n+1+k) (frame q)).val := ⟨q,key.symm⟩
  change entries n k f (take (n+1+k) (frame q)) = f x r
  rw [entries,dite_eq_left has]
  obtain ⟨a,b⟩ := input_injective (has.choose_spec.trans key)
  rw [a,b]
end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TapeTable
