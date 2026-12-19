import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Advance
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ProducerCost

/-! # A charged machine selecting its output by the first reply bit -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer

open Protocols.IVC Turing TabulatedControl

noncomputable def bitProfile : MachineProfile := ⟨2^70,0,Polynomial.X+1⟩

theorem bit_cost : cost bitProfile 1 < 2^100 := by
  simp only [cost,price,reserve,bitProfile,Polynomial.eval_add,Polynomial.eval_zero,
    Polynomial.eval_X,Polynomial.eval_one]
  decide

namespace ReplyBit

open FiniteStageAdvance (Alphabet memory updateIn updateOut)

abbrev Label := Fin 257 × Option Bool

def advance (p : Label) (b : Bool) : Label :=
  if p.1.val = 0 then (0,p.2.or (some b)) else (⟨p.1.val-1,by omega⟩,none)

theorem skip (seed : List Bool) (n : Fin 257) (len : seed.length = n.val) :
    seed.foldl advance (n,none) = (0,none) := by
  induction seed generalizing n with
  | nil => have : n = 0 := Fin.ext len.symm
           rw [this]; rfl
  | cons b bs ih =>
    rw [List.length_cons] at len
    simp only [List.foldl_cons,advance,ite_eq_right (show n.val ≠ 0 by omega)]
    exact ih _ (by simp [← len])

theorem keep (b : Bool) (bs : List Bool) :
    bs.foldl advance (0,some b) = (0,some b) := by
  induction bs with
  | nil => rfl
  | cons _ _ ih => exact ih

variable (table : Label → List Bool)

abbrev Code := TM2.Stmt Alphabet Label (Option Bool)

def push (out : List Bool) (k : Code) : Code :=
  out.foldl (fun rest b => .push true (fun _ => b) rest) k

noncomputable def machine (table : Label → List Bool) : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := true
  Γ := Alphabet
  Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
  Λ := Label
  main := (256,none)
  σ := Option Bool
  initialState := none
  m p := .pop false (fun _ b => b.join) (.branch Option.isSome
    (.goto fun b => advance p (b.getD false))
    (push (table p) .halt))

theorem push_step (out : List Bool) (k : Code) (v : Option Bool)
    (xs : List (Option Bool)) (tail : List Bool) :
    TM2.stepAux (push out k) v (memory xs tail) = TM2.stepAux k v (memory xs (out ++ tail)) := by
  induction out generalizing k tail with
  | nil => rfl
  | cons b bs ih =>
    rw [push, List.foldl_cons, ← push, ih]
    change TM2.stepAux k v (Function.update _ true _) = _
    rw [updateOut]; rfl

def cfg (p : Label)
    (v : Option Bool) (xs : List (Option Bool)) : (machine table).Cfg :=
  ⟨some p,v,memory xs []⟩

theorem step_read (p : Label)
    (v : Option Bool) (b : Bool) (rest : List (Option Bool)) :
    (machine table).step (cfg table p v (some b :: rest)) =
      some (cfg table (advance p b) (some b) rest) := by
  change some (TM2.stepAux (.goto fun z => advance p (z.getD false))
    (some b) (Function.update (memory _ []) false rest)) = _
  rw [updateIn]
  rfl

theorem step_finish (p : Label) (v : Option Bool) :
    (machine table).step (cfg table p v [none]) = some (haltList (machine table) (table p)) := by
  change some (TM2.stepAux (push (table p) .halt) none
    (Function.update (memory _ []) false [])) = _
  rw [updateIn, push_step, List.append_nil]
  change some (⟨none,none,memory [] (table p)⟩ : (machine table).Cfg) = _
  unfold haltList
  congr 2
  funext k; cases k <;> rfl

theorem run (p : Label) (ys : List Bool) (v : Option Bool) :
    (flip bind (machine table).step)^[ys.length+1]
      (some (cfg table p v (ys.map some ++ [none]))) =
        some (haltList (machine table) (table (ys.foldl advance p))) := by
  induction ys generalizing p v with
  | nil => exact step_finish table p v
  | cons b bs ih =>
    rw [List.length_cons, Function.iterate_succ_apply]
    change (flip bind (machine table).step)^[bs.length+1]
      ((machine table).step (cfg table p v (some b :: (bs.map some ++ [none])))) = _
    rw [step_read]
    exact ih _ _

theorem push_size (out : List Bool) (k : Code) :
    statementSize (machine table) (push out k) = out.length + statementSize (machine table) k := by
  induction out generalizing k with
  | nil => simp [push]
  | cons b bs ih =>
    rw [push,List.foldl_cons,← push,ih]
    simp only [statementSize,List.length_cons]
    omega

theorem size_bound (bound : ∀ p, (table p).length ≤ 8205993688) :
    TabulatedControl.size (machine table) ≤ 2^70 := by
  have sizes (p : Label) : statementSize (machine table) ((machine table).m p) ≤ 8205993692 := by
    change 1 + (1 + 1 + statementSize (machine table) (push (table p) .halt)) ≤ _
    rw [push_size]
    simp only [statementSize]
    have := bound p
    omega
  have labels : Nat.card Label = 771 := by simp [Label]
  have states : Nat.card (Option Bool) = 3 := by simp
  have byte : Nat.card (Alphabet false) = 3 := states
  have bit : Nat.card (Alphabet true) = 2 := by change Nat.card Bool = 2; simp
  have alphabet (k : Bool) : Nat.card (Alphabet k) ≤ 1024 := by cases k <;> omega
  have tables (p : Label) : statementBits (machine table) ((machine table).m p) ≤
      8205993692 * maxTableBits 1024 :=
    (statement_bound _ 1024 _ (show Nat.card (Option Bool) ≤ 1024 by omega)
      (show Nat.card Label ≤ 1024 by omega) alphabet).trans (Nat.mul_le_mul_right _ (sizes p))
  have total (f : Label → ℕ) (m : ℕ) (h : ∀ p, f p ≤ m) : (∑ p, f p) ≤ 771 * m := by
    refine (Finset.sum_le_sum (s := Finset.univ) (fun p _ => h p)).trans ?_
    simp only [Finset.sum_const,Finset.card_univ,smul_eq_mul,← Nat.card_eq_fintype_card,labels,le_refl]
  have a := total _ _ sizes
  have b := total _ _ tables
  change Nat.card (Option Bool) + Nat.card Label + Nat.card Bool +
    (∑ k : Bool, Nat.card (Alphabet k)) +
    (∑ p : Label, statementSize (machine table) ((machine table).m p)) +
    (∑ p : Label, statementBits (machine table) ((machine table).m p)) + 8 ≤ _
  rw [Fintype.sum_bool,byte,bit,show Nat.card Bool = 2 by simp]
  rw [show maxTableBits 1024 = 11556875 by decide] at b
  omega

theorem table_admitted (bound : ∀ p, (table p).length ≤ 8205993688) :
    TabulatedControl.Admits bitProfile (fun _ => 0) (fun x _ => table (x.foldl advance (256,none))) := by
  refine ⟨fun _ => Nat.zero_le _, ?_⟩
  refine ⟨{ machine := ⟨machine table,Equiv.refl _,Equiv.refl _⟩
            finiteAlphabet := fun k => ?_
            steps := fun x _ => x.length+1
            computes := fun x r => ?_
            expected := fun x => ?_ },size_bound table bound⟩
  · cases k
    · exact (inferInstance : Finite (Option Bool))
    · exact (inferInstance : Finite Bool)
  · let src := x.map some ++ [none]
    have initial : initList (machine table) src = cfg table (256,none) none src := by
      unfold initList cfg
      congr 1
      funext k; cases k <;> rfl
    refine ⟨{steps:=x.length+1,steps_le_m:=le_rfl,evals_in_steps:=?_}⟩
    change (flip bind (machine table).step)^[x.length+1]
      (some (initList (machine table) ((machineInput x (List.ofFn r)).map id))) =
        some (haltList (machine table) ((table (x.foldl advance (256,none))).map id))
    erw [List.map_id,List.map_id]
    have tape : machineInput x (List.ofFn r) = src := by simp [machineInput,src]
    rw [tape,initial]
    exact run table (256,none) x none
  · simp [bitProfile,Polynomial.eval_add]

end ReplyBit

theorem reply_bit (ask : List Bool) (f : Bool → List Bool) (request : ask.length = 1024)
    (fits : ∀ b, (f b).length ≤ 8205993688) :
    ∃ run : Run (fun _ => 0), TabulatedControl.Admits bitProfile (fun _ => 0) run ∧
      ∀ seed : List Bool, seed.length = 256 → ∀ tape : Fin 0 → Bool, run seed tape = ask ∧
        ∀ (b : Bool) (bs : List Bool), run (seed ++ b :: bs) tape = f b := by
  let table (p : ReplyBit.Label) := (p.2.map f).getD ask
  have bound (p : ReplyBit.Label) : (table p).length ≤ 8205993688 := by
    unfold table
    cases p.2 with
    | none => exact request.le.trans (by decide)
    | some b => exact fits b
  refine ⟨_,ReplyBit.table_admitted table bound,?_⟩
  intro seed len tape
  have skip := ReplyBit.skip seed 256 len
  constructor
  · rw [skip]; rfl
  intro b bs
  rw [List.foldl_append,skip,List.foldl_cons]
  change table (bs.foldl ReplyBit.advance (0,some b)) = _
  rw [ReplyBit.keep]
  rfl

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer
