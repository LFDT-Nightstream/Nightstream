import ProtogaLattice.Proofs.Compression.Batch.Simulation

/-! # Composition of deterministic simulations with shared memory -/

namespace ProtogaLattice.RoK.Batch.Gates.Simulates

open Finset
open scoped BigOperators Classical

variable {K ρ α β : Type} [Fintype K] {a b : ℕ} {p : ρ → World K → Prop}
  {f : World K → α} {g : World K → β}

theorem pair (h : Simulates p f a) (k : Simulates p g b) :
    Simulates p (fun ω => (f ω,g ω)) (a+b) := by
  obtain ⟨T,fin,ne,c,d⟩ := h
  obtain ⟨U,fin',ne',e,l⟩ := k
  refine ⟨T × U,inferInstance,inferInstance,fun t => .pair (c t.1) (e t.2),?_⟩
  intro r M s good
  have entry (t : T) (J) := ((d r M s good).1 t J).1
  constructor
  · rintro ⟨t,u⟩ J
    have next := (l r M _ (entry t)).1 u J
    let z := Bank.fill ((e u).run r ((c t).run r s).2).2 J
    have eq := ((d r M s good).1 t z).2
    dsimp only [z] at eq
    rw [Bank.preserve] at eq
    exact ⟨next.1,Prod.ext eq next.2⟩
  · intro pay
    rw [← univ_product_univ,expect_product]
    refine Eq.trans ?_ ((d r M s good).2 (fun ω x => pay ω (x,g ω)))
    exact expect_congr rfl (fun t _ => (l r M _ (entry t)).2
      (fun ω y => pay ω (((c t).run r s).1,y)))

theorem share (h : Simulates p f a)
    (k : Simulates (fun r : ρ × α => fun ω => p r.1 ω ∧ r.2 = f ω) g b) :
    Simulates p g (a+b) := by
  obtain ⟨T,fin,ne,c,d⟩ := h
  obtain ⟨U,fin',ne',e,l⟩ := k
  refine ⟨T × U,inferInstance,inferInstance,fun t => .share (c t.1) (e t.2),?_⟩
  intro r M s good
  have next (t : T) := l (r,((c t).run r s).1) M _ ((d r M s good).1 t)
  constructor
  · rintro ⟨t,u⟩ J
    exact ⟨((next t).1 u J).1.1,((next t).1 u J).2⟩
  · intro pay
    rw [← univ_product_univ,expect_product]
    refine Eq.trans ?_ ((d r M s good).2 (fun ω _ => pay ω (g ω)))
    exact expect_congr rfl (fun t _ => (next t).2 pay)

theorem cell {key : World K → K} (h : Simulates p key a) :
    Simulates p (fun ω => ω.2 (key ω)) (a+fee) := by
  obtain ⟨T,fin,ne,c,d⟩ := h
  refine ⟨T × Coins,inferInstance,inferInstance,fun t => .cell t.2 (c t.1),?_⟩
  intro r M s good
  constructor
  · rintro ⟨t,w⟩ J
    let x := (c t).run r s
    have e := (d r M s good).1 t (Function.update J x.1 w)
    change p r (M,Bank.fill (Bank.store x.2 x.1 w) J) ∧
      Bank.load x.2 x.1 w = Bank.fill (Bank.store x.2 x.1 w) J
        (key (M,Bank.fill (Bank.store x.2 x.1 w) J))
    rw [Bank.fill_store]
    refine ⟨e.1,?_⟩
    rw [← e.2]
    simp only [x,Bank.fill,Function.update_self,Bank.load]
  · intro pay
    rw [← univ_product_univ,expect_product]
    refine Eq.trans ?_ ((d r M s good).2 (fun ω i => pay ω (ω.2 i)))
    exact expect_congr rfl fun t _ => Bank.cell ((c t).run r s).2 ((c t).run r s).1
      (fun J w => pay (M,J) w)

end ProtogaLattice.RoK.Batch.Gates.Simulates
