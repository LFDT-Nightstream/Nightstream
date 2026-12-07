import ProtogaLattice.Proofs.History.Checkpoint.Replay.Nested.Block

/-! # Collecting successful marginal probes on a common tape -/

namespace ProtogaLattice.Exec.IVC.CheckpointProbeCollection
open CheckpointNestedBlock (win)
open Finset Fintype
open scoped BigOperators
variable {α β : Type}

def collect : (n : ℕ) → (Fin n → Option α × ℕ) → Option (Fin n → α) × ℕ
  | 0, _ => (some Fin.elim0,0)
  | n+1, probe =>
    let (first,price) := probe 0
    match first with
    | none => (none,price)
    | some value =>
      let (rest,total) := collect n (fun j => probe j.succ)
      (rest.map (Fin.cons value),price+total)

def run (child : Option β) (n : ℕ) (probe : Fin n → Option α × ℕ) :
    Option (β × (Fin n → α)) × ℕ :=
  match child with
  | none => (none,0)
  | some original =>
    let (result,cost) := collect n probe
    (result.map (fun values => (original,values)),cost)

theorem values (n : ℕ) (probe : Fin n → Option α × ℕ) (xs : Fin n → α) :
    (collect n probe).1 = some xs ↔ ∀ j, (probe j).1 = some (xs j) := by
  induction n with
  | zero =>
    have e : (Fin.elim0 : Fin 0 → α) = xs := funext (fun j => j.elim0)
    simp [collect,e]
  | succ n ih =>
    cases h : probe 0 with
    | mk result price =>
      cases result with
      | none =>
        refine ⟨fun bad => by simp [collect,h] at bad,fun all => ?_⟩
        have no := all 0
        simp [h] at no
      | some v =>
        simp only [collect,h]
        cases tail : collect n (fun j => probe j.succ) with
        | mk result total =>
          simp only [Option.map_eq_some_iff]
          constructor
          · rintro ⟨ys,hit,rfl⟩ j
            refine Fin.cases ?_ (fun i => ?_) j
            · simpa only [Fin.cons_zero] using congrArg Prod.fst h
            · have got : (collect n (fun j => probe j.succ)).1 = some ys := by rw [tail]; exact hit
              exact (ih _ ys).mp got i
          · intro all
            have head : v = xs 0 := Option.some.inj ((congrArg Prod.fst h).symm.trans (all 0))
            have sub := (ih (fun j => probe j.succ) (fun j => xs j.succ)).mpr (fun j => all j.succ)
            rw [tail] at sub
            refine ⟨fun j => xs j.succ,sub,?_⟩
            funext j
            exact Fin.cases head (fun _ => rfl) j

theorem run_values (child : Option β) (n : ℕ) (probe : Fin n → Option α × ℕ)
    (original : β) (xs : Fin n → α) :
    (run child n probe).1 = some (original,xs) ↔
      child = some original ∧ ∀ j, (probe j).1 = some (xs j) := by
  cases child with
  | none => simp [run]
  | some c =>
    simp only [run,Option.map_eq_some_iff,Prod.mk.injEq,Option.some.injEq]
    constructor
    · rintro ⟨ys,e,h,rfl⟩
      exact ⟨h,(values n probe ys).mp e⟩
    · rintro ⟨rfl,good⟩
      exact ⟨xs,(values n probe xs).mpr good,rfl,rfl⟩

theorem work (n : ℕ) (probe : Fin n → Option α × ℕ) :
    (collect n probe).2 ≤ ∑ j, (probe j).2 := by
  induction n with
  | zero => simp [collect]
  | succ n ih =>
    rw [Fin.sum_univ_succ]
    cases h : probe 0 with
    | mk result price =>
      cases result with
      | none => simp [collect,h]
      | some v =>
        simpa only [collect,h] using Nat.add_le_add_left (ih (fun j => probe j.succ)) price

theorem collect_loss (n : ℕ) (probe : Fin n → Option α × ℕ) :
    1 - win (collect n probe).1 ≤ ∑ j, (1 - win (probe j).1) := by
  induction n with
  | zero => norm_num [collect, win]
  | succ n ih =>
    rw [Fin.sum_univ_succ]
    cases h : probe 0 with
    | mk result price =>
      cases result with
      | none =>
        simp only [collect,h,win,Option.isSome_none,Bool.false_eq_true,ite_false,sub_zero]
        exact le_add_of_nonneg_right (sum_nonneg fun j _ => by cases (probe j.succ).1 <;> norm_num [win])
      | some v =>
        have mapWin (o : Option (Fin n → α)) : win (o.map (@Fin.cons n (fun _ => α) v)) = win o := by cases o <;> rfl
        have bound := ih (fun j => probe j.succ)
        change 1 - win (collect n (fun j => probe j.succ)).1 ≤ _ at bound
        simp only [collect,h,mapWin]
        change 1 - win (collect n (fun j => probe j.succ)).1 ≤ (1:ℝ) - 1 + _
        rw [sub_self,zero_add]
        exact bound

theorem loss (child : Option β) (n : ℕ) (probe : Fin n → Option α × ℕ)
    (common : ∀ j, (probe j).1.isSome → child.isSome) :
    win child - win (run child n probe).1 ≤ ∑ j, (win child - win (probe j).1) := by
  cases child with
  | none =>
    have no (j : Fin n) : (probe j).1 = none := by
      cases h : (probe j).1 with
      | none => rfl
      | some _ => exact (by simpa [h] using common j)
    simp [run,win,no]
  | some original =>
    have mapWin (o : Option (Fin n → α)) : win (o.map (fun xs => (original,xs))) = win o := by cases o <;> rfl
    change 1 - win ((collect n probe).1.map (fun xs => (original,xs))) ≤ _
    rw [mapWin]
    exact collect_loss n probe

theorem run_work (child : Option β) (n : ℕ) (probe : Fin n → Option α × ℕ) :
    ((run child n probe).2 : ℝ) ≤ ∑ j, ((probe j).2 : ℝ) := by
  cases child with
  | none => exact sum_nonneg fun j _ => Nat.cast_nonneg _
  | some original =>
    rw [← Nat.cast_sum,Nat.cast_le]
    exact work n probe

variable {S : Type} [Fintype S]

theorem mean_loss (child : S → Option β) (n : ℕ) (probe : S → Fin n → Option α × ℕ)
    (common : ∀ s j, (probe s j).1.isSome → (child s).isSome) :
    (𝔼 s, win (child s)) - (𝔼 s, win (run (child s) n (probe s)).1) ≤
      ∑ j, ((𝔼 s, win (child s)) - (𝔼 s, win (probe s j).1)) := by
  simp only [← expect_sub_distrib]
  rw [← expect_sum_comm]
  exact expect_le_expect fun s _ => loss (child s) n (probe s) (common s)

theorem mean_work (child : S → Option β) (n : ℕ) (probe : S → Fin n → Option α × ℕ) :
    (𝔼 s, ((run (child s) n (probe s)).2 : ℝ)) ≤ ∑ j, 𝔼 s, ((probe s j).2 : ℝ) := by
  rw [← expect_sum_comm]
  exact expect_le_expect fun s _ => run_work (child s) n (probe s)

theorem mean_count [Nonempty S] (child : S → Option β) (n : ℕ) (probe : S → Fin n → Option α) :
    (𝔼 s, ((run (child s) n (fun j => (probe s j,1))).2 : ℝ)) ≤ n := by
  simpa only [Nat.cast_one,Fintype.expect_const,Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,mul_one]
    using mean_work child n (fun s j => (probe s j,1))

end ProtogaLattice.Exec.IVC.CheckpointProbeCollection
