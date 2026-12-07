import ProtogaLattice.Proofs.History.Extraction.Stage.Projection
import Mathlib.Data.Fintype.Vector

/-!
# Finite-tape realization of an individual recursive stage
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteStageAdvance

open Protocols.IVC Turing

abbrev Prefix (n : ℕ) := {xs : List Bool // xs.length ≤ n}

def take (n : ℕ) (xs : List Bool) : Prefix n := ⟨xs.take n, by simp⟩

noncomputable instance (n : ℕ) : Fintype (Prefix n) :=
  Fintype.ofInjective (fun p : Prefix n =>
    (⟨⟨p.val.length, by omega⟩, ⟨p.val, rfl⟩⟩ : (i : Fin (n+1)) × List.Vector Bool i.val))
    (by intro x y h; exact Subtype.ext (congrArg (fun w => w.2.val) h))

abbrev Alphabet (b : Bool) : Type := bif b then Bool else Option Bool
abbrev Code (n : ℕ) := TM2.Stmt Alphabet (Prefix n) (Option Bool)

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
  σ := Option Bool
  initialState := none
  m p := .pop false (fun _ b => b.join) (.branch Option.isSome
    (.goto fun b => take n (p.val ++ [b.getD false]))
    (push (table p) .halt))

def memory (xs : List (Option Bool)) (out : List Bool) : ∀ k, List (Alphabet k)
  | false => xs
  | true => out

theorem updateIn (xs ys : List (Option Bool)) (out : List Bool) :
    Function.update (memory xs out) false ys = memory ys out := by
  funext k; cases k <;> rfl

theorem updateOut (xs : List (Option Bool)) (a b : List Bool) :
    Function.update (memory xs a) true b = memory xs b := by
  funext k; cases k <;> rfl

theorem push_step {n : ℕ} (out : List Bool) (k : Code n) (v : Option Bool)
    (xs : List (Option Bool)) (tail : List Bool) :
    TM2.stepAux (push out k) v (memory xs tail) = TM2.stepAux k v (memory xs (out ++ tail)) := by
  induction out generalizing k tail with
  | nil => rfl
  | cons b bs ih =>
    rw [push, List.foldl_cons, ← push, ih]
    change TM2.stepAux k v (Function.update _ true _) = _
    rw [updateOut]; rfl

def cfg {n : ℕ} (table : Prefix n → List Bool) (p : Prefix n)
    (v : Option Bool) (xs : List (Option Bool)) : (machine table).Cfg :=
  ⟨some p,v,memory xs []⟩

theorem step_read {n : ℕ} (table : Prefix n → List Bool) (p : Prefix n)
    (v : Option Bool) (b : Bool) (rest : List (Option Bool)) :
    (machine table).step (cfg table p v (some b :: rest)) =
      some (cfg table (take n (p.val ++ [b])) (some b) rest) := by
  change some (TM2.stepAux (.goto fun z => take n (p.val ++ [z.getD false]))
    (some b) (Function.update (memory _ []) false rest)) = _
  rw [updateIn]
  rfl

theorem step_finish {n : ℕ} (table : Prefix n → List Bool) (p : Prefix n) (v : Option Bool) :
    (machine table).step (cfg table p v [none]) = some (haltList (machine table) (table p)) := by
  change some (TM2.stepAux (push (table p) .halt) none
    (Function.update (memory _ []) false [])) = _
  rw [updateIn, push_step, List.append_nil]
  change some (⟨none,none,memory [] (table p)⟩ : (machine table).Cfg) = _
  unfold haltList
  congr 2
  funext k; cases k <;> rfl

theorem extend (n : ℕ) (xs ys : List Bool) :
    take n ((take n xs).val ++ ys) = take n (xs ++ ys) := by
  apply Subtype.ext
  by_cases h : xs.length ≤ n
  · simp [take, List.take_of_length_le h]
  · have he : n ≤ xs.length := by omega
    simp only [take, List.take_append_of_le_length he]
    rw [List.take_append_of_le_length (by simp [List.length_take, Nat.min_eq_left he])]
    simp

theorem run {n : ℕ} (table : Prefix n → List Bool) (xs ys : List Bool) (v : Option Bool) :
    (flip bind (machine table).step)^[ys.length+1]
      (some (cfg table (take n xs) v (ys.map some ++ [none]))) =
        some (haltList (machine table) (table (take n (xs++ys)))) := by
  induction ys generalizing xs v with
  | nil =>
    rw [List.append_nil]
    change (machine table).step (cfg table (take n xs) v [none]) = _
    exact step_finish table (take n xs) v
  | cons b bs ih =>
    rw [List.length_cons, Function.iterate_succ_apply]
    change (flip bind (machine table).step)^[bs.length+1]
      ((machine table).step (cfg table (take n xs) v (some b :: (bs.map some ++ [none])))) = _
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
    controlSize (machine table) ≤ 10+(m+5)*Fintype.card (Prefix n) := by
  have sizes (p : Prefix n) : statementSize (machine table) ((machine table).m p) = (table p).length+4 := by
    change 1 + (1 + 1 + statementSize (machine table) (push (table p) .halt)) = _
    rw [push_size]
    simp only [statementSize]
    omega
  change Nat.card (Option Bool) + Nat.card (Prefix n) + Nat.card Bool +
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

noncomputable def profile {n : ℕ} (table : Prefix n → List Bool) : MachineProfile :=
  ⟨controlSize (machine table),0,Polynomial.X+1⟩

theorem table_admitted {n : ℕ} (table : Prefix n → List Bool) :
    (profile table).Admits (fun _ => 0) (fun xs _ => table (take n xs)) := by
  refine ⟨fun _ => Nat.zero_le _, ?_⟩
  refine ⟨{ machine := ⟨machine table,Equiv.refl _,Equiv.refl _⟩
            finiteAlphabet := fun k => ?_
            steps := fun x _ => x.length+1
            computes := fun x r => ?_
            expected := fun x => ?_ },le_rfl⟩
  · cases k
    · exact (inferInstance : Finite (Option Bool))
    · exact (inferInstance : Finite Bool)
  · let src := x.map some ++ [none]
    have initial : initList (machine table) src = cfg table (take n []) none src := by
      unfold initList cfg
      congr 1
      funext k; cases k <;> rfl
    refine ⟨{steps:=x.length+1,steps_le_m:=le_rfl,evals_in_steps:=?_}⟩
    change (flip bind (machine table).step)^[x.length+1]
      (some (initList (machine table) ((machineInput x (List.ofFn r)).map id))) =
        some (haltList (machine table) ((table (take n x)).map id))
    erw [List.map_id,List.map_id]
    have tape : machineInput x (List.ofFn r) = src := by simp [machineInput,src]
    rw [tape,initial]
    simpa only [List.nil_append] using run table [] x none
  · simp [profile,Polynomial.eval_add]

noncomputable def tableFor {α β : Type} (enc : Encoding α) (out : Encoding β)
    (f : α → β) {n : ℕ} (p : Prefix n) : List Bool :=
  ((enc.decode p.val).map (out.encode ∘ f)).getD []

theorem realizes_of_bound {α β : Type} (enc : Encoding α) (out : Encoding β)
    (f : α → β) (n : ℕ) (bound : ∀ x, (enc.encode x).length ≤ n) :
    realizes (profile (tableFor enc out f (n:=n))) enc out f := by
  refine ⟨_,table_admitted _,fun x => ?_⟩
  simp only [tableFor,take,List.take_of_length_le (bound x),(enc.canonical _ _).mpr rfl,
    Option.map_some,Function.comp_apply,Option.getD_some]

noncomputable def boundedProfile (n m : ℕ) : MachineProfile :=
  ⟨10+(m+5)*Fintype.card (Prefix n),0,Polynomial.X+1⟩

theorem realizes_with_bounds {α β : Type} (enc : Encoding α) (out : Encoding β)
    (f : α → β) (n m : ℕ) (inputBound : ∀ x, (enc.encode x).length ≤ n)
    (outputBound : ∀ x, (out.encode (f x)).length ≤ m) :
    realizes (boundedProfile n m) enc out f := by
  have bound (p : Prefix n) : (tableFor enc out f p).length ≤ m := by
    unfold tableFor
    cases h : enc.decode p.val with
    | none => simp
    | some x => simpa only [h,Option.map_some,Option.getD_some,Function.comp_apply] using outputBound x
  obtain ⟨output,⟨tape,cert,cost⟩,agree⟩ := realizes_of_bound enc out f n inputBound
  exact ⟨output,⟨tape,cert,cost.trans (control_bound _ _ bound)⟩,agree⟩

theorem next_bounded {T : Types} (S : Scheme T) (R : Relations T)
    (wire : StageWire T) (st : Stage T T.RunningWitness) (E : NifsExtractor st.nifs) (n m : ℕ)
    (inputBound : ∀ t, ((wire.tape (st.next S R E).Tape).encode t).length ≤ n)
    (outputBound : ∀ (t : (st.next S R E).Tape),
      (wire.stage.encode ((st.next S R E).claim t,(st.next S R E).pending t)).length ≤ m) :
    stageAdmitted (boundedProfile n m) wire (st.next S R E) :=
  realizes_with_bounds _ _ _ n m inputBound outputBound

theorem next_stage {T : Types} (S : Scheme T) (R : Relations T)
    (wire : StageWire T) (st : Stage T T.RunningWitness) (E : NifsExtractor st.nifs) :
    ∃ control : ℕ,
      stageAdmitted ⟨control,0,Polynomial.X+1⟩ wire (st.next S R E) := by
  classical
  let enc := wire.tape (st.next S R E).Tape
  let f (x : (st.next S R E).Tape) := ((st.next S R E).claim x, (st.next S R E).pending x)
  let bound := ∑ x, (enc.encode x).length
  have size (x : (st.next S R E).Tape) : (enc.encode x).length ≤ bound :=
    Finset.single_le_sum (fun y _ => Nat.zero_le (enc.encode y).length) (Finset.mem_univ x)
  exact ⟨_,realizes_of_bound enc wire.stage f bound size⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteStageAdvance
