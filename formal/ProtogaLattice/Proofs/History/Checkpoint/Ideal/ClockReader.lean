import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowReserve

/-! # One clock for random bits and cache transactions -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Clock
variable {C D α X : Type} {u v w : ℕ}

abbrev Reader (α : Type) := (b : ℕ) → Word b → ℕ → Option (Option α)

def stop (x : α) : Reader α := fun _ _ _ => some (some x)

def debit (cost : ℕ) (next : Unit → Reader α) : Reader α :=
  fun b t ticks => if cost ≤ ticks then next () b t (ticks-cost) else none

def draw (code : Word w ≃ X) (next : X → Reader α) : Reader α :=
  fun b t ticks =>
    if ok : w ≤ b then
      if w ≤ ticks then
        let part := Source.pull code ok t
        next part.1 (b-w) part.2 (ticks-w)
      else none
    else some none

variable (cc : Word u ≃ C) (pc : Word v ≃ D)

def bitReserve (b : ℕ) := b + 5125*(b/1024)

def Agrees (run : Reader α) (s : Source C D α) (work : ℕ) : Prop :=
  ∀ b t, ∃ used ≤ work + bitReserve b, ∀ ticks,
    run b t ticks = if used ≤ ticks then some (s.consume cc pc b t) else none

theorem stop_agrees (x : α) (work : ℕ) : Agrees cc pc (stop x) (.finish x) work :=
  fun _ _ => ⟨0,Nat.zero_le _,fun _ => rfl⟩

theorem debit_agrees {run : Unit → Reader α} {s : Source C D α} {cost work : ℕ}
    (ok : cost ≤ work) (cont : Agrees cc pc (run ()) s (work-cost)) :
    Agrees cc pc (debit cost run) s work := by
  intro b t
  obtain ⟨used,limit,eq⟩ := cont b t
  refine ⟨cost+used,by omega,fun ticks => ?_⟩
  rw [debit,eq]
  split_ifs <;> first | rfl | omega

theorem coin_agrees {run : C → Reader α} {s : C → Source C D α} {work : ℕ}
    (cont : ∀ c, Agrees cc pc (run c) (s c) work) :
    Agrees cc pc (draw cc run) (.coin s) work := by
  intro b t
  by_cases ok : u ≤ b
  · let part := Source.pull cc ok t
    obtain ⟨used,limit,eq⟩ := cont part.1 _ part.2
    refine ⟨u+used,by unfold bitReserve at limit ⊢; omega,fun ticks => ?_⟩
    simp only [draw,Source.consume,dite_eq_left ok]
    rw [eq]
    split_ifs <;> first | rfl | omega
  · exact ⟨0,Nat.zero_le _,fun _ => by simp [draw,Source.consume,ok]⟩

theorem packet_agrees {extra : ℕ} (reserve : extra ≤ 5125*(v/1024))
    {run : D → Reader α} {s : D → Source C D α} {work : ℕ}
    (cont : ∀ bits, Agrees cc pc (run bits) (s bits) (work+extra)) :
    Agrees cc pc (draw pc run) (.packet s) work := by
  intro b t
  by_cases ok : v ≤ b
  · let part := Source.pull pc ok t
    obtain ⟨used,limit,eq⟩ := cont part.1 _ part.2
    refine ⟨v+used,by unfold bitReserve at limit ⊢; omega,fun ticks => ?_⟩
    simp only [draw,Source.consume,dite_eq_left ok]
    rw [eq]
    split_ifs <;> first | rfl | omega
  · exact ⟨0,Nat.zero_le _,fun _ => by simp [draw,Source.consume,ok]⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Clock
