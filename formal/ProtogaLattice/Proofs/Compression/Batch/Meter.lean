import ProtogaLattice.Proofs.Compression.Batch.Circuit

/-! # Separate budgets for local gates and adaptive oracle calls -/

namespace ProtogaLattice.RoK.Batch.Gates

inductive Meter (K : Type) : Wires K → {α : Type} → (World K → α) → ℕ → ℕ → Prop
  | wire {Γ : Wires K} {α : Type} {f : World K → α} :
      (⟨α,f⟩ ∈ Γ) → Meter K Γ f 0 0
  | fixed {Γ : Wires K} {α : Type} (v : α) : Meter K Γ (fun _ => v) 0 0
  | matrix {Γ : Wires K} : Meter K Γ Prod.fst 0 0
  | apply {Γ : Wires K} {α β : Type} {f : World K → α} {u : α → β} {a b q : ℕ} :
      Op u b → Meter K Γ f a q → Meter K Γ (fun ω => u (f ω)) (a+b) q
  | pair {Γ : Wires K} {α β : Type} {f : World K → α} {g : World K → β} {a b q r : ℕ} :
      Meter K Γ f a q → Meter K Γ g b r → Meter K Γ (fun ω => (f ω,g ω)) (a+b) (q+r)
  | tab {Γ : Wires K} {α ι : Type} [Fintype ι] {f : World K → ι → α} {a q : ℕ} :
      (∀ i, Meter K Γ (fun ω => f ω i) a q) →
        Meter K Γ f (Fintype.card ι * a) (Fintype.card ι * q)
  | query {Γ : Wires K} {key : World K → K} {a q : ℕ} :
      Meter K Γ key a q → Meter K Γ (fun ω => ω.2 (key ω)) a (q+1)
  | share {Γ : Wires K} {α β : Type} {f : World K → α} {g : World K → β} {a b q r : ℕ} :
      Meter K Γ f a q → Meter K (retain Γ f) g b r → Meter K Γ g (a+b) (q+r)
  | pad {Γ : Wires K} {α : Type} {f : World K → α} {a b q r : ℕ} :
      Meter K Γ f a q → a ≤ b → q ≤ r → Meter K Γ f b r

variable {K α : Type} {Γ : Wires K} {f : World K → α} {a q : ℕ}

theorem Meter.compile (h : Meter K Γ f a q) : Build id Γ f (a+q*fee) := by
  induction h with
  | wire hw => exact .wire hw
  | fixed v => exact .fixed v
  | matrix => exact .matrix
  | apply op _ ih => exact (Build.apply op ih).pad (by omega)
  | pair _ _ ih ig => exact (ih.pair ig).pad (by rw [Nat.add_mul]; omega)
  | tab _ ih =>
    rw [Nat.mul_assoc,← Nat.mul_add]
    exact .tab ih
  | query _ ih => exact (Build.query (encode := id) ih).pad (by rw [Nat.succ_mul]; omega)
  | share _ _ ih ig => exact (ih.share ig).pad (by rw [Nat.add_mul]; omega)
  | pad _ hs hq ih => exact ih.pad (Nat.add_le_add hs (Nat.mul_le_mul_right _ hq))

theorem Meter.no_calls (h : Build id Γ f a) (small : a < fee) : Meter K Γ f a 0 := by
  induction h with
  | wire hw => exact .wire hw
  | fixed v => exact .fixed v
  | matrix => exact .matrix
  | apply op _ ih => exact .apply op (ih (by omega))
  | pair _ _ ih ig => exact (ih (by omega)).pair (ig (by omega))
  | @tab _ _ ι _ _ n _ ih =>
    have each (i : ι) := ih i (lt_of_le_of_lt
      (Nat.le_mul_of_pos_left n (Fintype.card_pos_iff.mpr ⟨i⟩)) small)
    simpa only [Nat.mul_zero] using Meter.tab each
  | query => omega
  | share _ _ ih ig => exact (ih (by omega)).share (ig (by omega))
  | pad _ le ih => exact (ih (le.trans_lt small)).pad le le_rfl

end ProtogaLattice.RoK.Batch.Gates
