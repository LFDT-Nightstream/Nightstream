import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Advance
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.AnswerMachine

/-! # A finite control reads one bit per transition and pays for every terminal output bit -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

namespace Scanner
open Turing
open FiniteStageAdvance (Alphabet memory updateIn updateOut)
variable {Q : Type} [Fintype Q] (start : Q) (step : Q → Bool → Q) (emit : Q → List Bool)

abbrev Code (Q : Type) := TM2.Stmt Alphabet Q (Option Bool)

def push (out : List Bool) (k : Code Q) : Code Q :=
  out.foldl (fun rest b => .push true (fun _ => b) rest) k

abbrev machine : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := true
  Γ := Alphabet
  Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
  Λ := Q
  main := start
  σ := Option Bool
  initialState := none
  m q := .pop false (fun _ b => b.join) (.branch Option.isSome
    (.goto fun b => step q (b.getD false))
    (push (emit q) .halt))

omit [Fintype Q] in
theorem push_step (out : List Bool) (k : Code Q) (v : Option Bool)
    (xs : List (Option Bool)) (tail : List Bool) :
    TM2.stepAux (push out k) v (memory xs tail) = TM2.stepAux k v (memory xs (out ++ tail)) := by
  induction out generalizing k tail with
  | nil => rfl
  | cons b bs ih =>
    rw [push,List.foldl_cons,← push,ih]
    change TM2.stepAux k v (Function.update _ true _) = _
    rw [updateOut]; rfl

local notation "M" => machine start step emit

def cfg (q : Q) (v : Option Bool) (xs : List (Option Bool)) : (M).Cfg :=
  ⟨some q,v,memory xs []⟩

theorem read_step (q : Q) (v : Option Bool) (b : Bool) (rest : List (Option Bool)) :
    (M).step (cfg start step emit q v (some b :: rest)) =
      some (cfg start step emit (step q b) (some b) rest) := by
  change some (TM2.stepAux (.goto fun z => step q (z.getD false))
    (some b) (Function.update (memory _ []) false rest)) = _
  rw [updateIn]
  rfl

theorem run (q : Q) (xs : List Bool) (v : Option Bool) :
    (flip bind (M).step)^[xs.length+1]
      (some (cfg start step emit q v (xs.map some ++ [none]))) =
      some (haltList M (emit (xs.foldl step q))) := by
  induction xs generalizing q v with
  | nil =>
    change some (TM2.stepAux (push (emit q) .halt) none
      (Function.update (memory _ []) false [])) = _
    rw [updateIn,push_step,List.append_nil]
    change some (⟨none,none,memory [] (emit q)⟩ : (M).Cfg) = _
    unfold haltList
    congr 2
    funext k; cases k <;> rfl
  | cons b bs ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    change (flip bind (M).step)^[bs.length+1]
      ((M).step (cfg start step emit q v (some b :: (bs.map some ++ [none])))) = _
    rw [read_step]
    exact ih _ _

theorem push_size (out : List Bool) (k : Code Q) :
    statementSize M (push out k) = out.length + statementSize M k := by
  induction out generalizing k with
  | nil => simp only [push,List.foldl_nil,List.length_nil,Nat.zero_add]
  | cons b bs ih =>
    change statementSize M (push bs (.push true (fun _ => b) k)) = _
    rw [ih]
    simp only [statementSize,List.length_cons]
    omega

def price := 10 + 5*Fintype.card Q + ∑ q, (emit q).length

theorem control : controlSize M = price emit := by
  have sizes (q : Q) : statementSize M ((M).m q) = (emit q).length+4 := by
    change 1 + (1 + 1 + statementSize M (push (emit q) .halt)) = _
    rw [push_size]
    simp only [statementSize]
    omega
  change Nat.card (Option Bool) + Nat.card Q + Nat.card Bool +
    (∑ k : Bool, Nat.card (Alphabet k)) + (∑ q : Q, statementSize M ((M).m q)) = _
  rw [Fintype.sum_bool]
  change Nat.card (Option Bool) + Nat.card Q + Nat.card Bool +
    (Nat.card Bool + Nat.card (Option Bool)) + _ = _
  simp only [price,Nat.card_eq_fintype_card,Fintype.card_bool,Fintype.card_option,sizes,
    sum_add_distrib,sum_const,card_univ,smul_eq_mul]
  omega

theorem observed {τ : Type} [Fintype τ] [Nonempty τ] (xs : τ → List Bool) (U : ℕ)
    (mean : (𝔼 t, ((xs t).length:ℝ)) ≤ U) :
    Nonempty (ObservedMachine ⟨price emit,U+1⟩ xs (fun t => emit ((xs t).foldl step start))) := by
  refine ⟨⟨⟨M,Equiv.refl _,Equiv.refl _⟩,?_,(control start step emit).le,
    fun t => (xs t).length + 1,?_,?_⟩⟩
  · intro k
    cases k
    · exact (inferInstance : Finite (Option Bool))
    · exact (inferInstance : Finite Bool)
  · intro t
    have init : initList M (machineInput (xs t) []) =
        cfg start step emit start none ((xs t).map some ++ [none]) := by
      unfold initList cfg
      congr 1
      funext j; cases j <;> simp [memory,machineInput]
    refine ⟨{steps := (xs t).length+1, steps_le_m := le_rfl, evals_in_steps := ?_}⟩
    change (flip bind (M).step)^[(xs t).length+1]
      (some (initList M ((machineInput (xs t) []).map id))) =
      some (haltList M ((emit ((xs t).foldl step start)).map id))
    erw [List.map_id,List.map_id,init]
    exact run start step emit _ _ _
  · simp only [sum_add_distrib,sum_const,card_univ,smul_eq_mul,Nat.add_mul,Nat.one_mul,Nat.mul_one]
    exact Nat.add_le_add_right (total_length mean) _

end Scanner
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
