import ProtogaLattice.Proofs.Compression.Batch.Deferred

/-! # A finite mixture of deterministic circuits preserving every completion of memory -/

namespace ProtogaLattice.RoK.Batch.Gates

open Finset
open scoped BigOperators Classical

variable {K ρ α β : Type} [Fintype K]

def Simulates (p : ρ → World K → Prop) (f : World K → α) (a : ℕ) : Prop :=
  ∃ (T : Type) (_ : Fintype T) (_ : Nonempty T) (c : T → Local K ρ α a),
    ∀ r M s, (∀ J, p r (M,Bank.fill s J)) →
    (∀ t J, let v := (c t).run r s
            let ω := (M,Bank.fill v.2 J)
            p r ω ∧ v.1 = f ω) ∧
    ∀ pay : World K → α → ℝ,
      (𝔼 t, let v := (c t).run r s
            𝔼 J, pay (M,Bank.fill v.2 J) v.1) =
      𝔼 J, let ω := (M,Bank.fill s J)
           pay ω (f ω)

namespace Simulates

variable {p : ρ → World K → Prop} {f : World K → α} {a b : ℕ}

theorem wire {u : ρ → α} (read : Wire u) (value : ∀ r ω, p r ω → u r = f ω) :
    Simulates p f 0 := by
  refine ⟨Unit,inferInstance,inferInstance,fun _ => .wire read,fun r M s good => ⟨?_,?_⟩⟩
  · exact fun _ J => ⟨good J,value r _ (good J)⟩
  · intro pay
    simp only [Local.run,Fintype.expect_const]
    exact expect_congr rfl (fun J _ => congrArg (pay _) (value r _ (good J)))

theorem fixed (v : α) : Simulates p (fun _ => v) 0 := by
  refine ⟨Unit,inferInstance,inferInstance,fun _ => .fixed v,fun r M s good => ⟨?_,?_⟩⟩
  · exact fun _ J => ⟨good J,rfl⟩
  · intro pay
    simp only [Local.run,Fintype.expect_const]

theorem pad (h : Simulates p f a) (le : a ≤ b) : Simulates p f b := by
  obtain ⟨T,fin,ne,c,d⟩ := h
  exact ⟨T,fin,ne,fun t => (c t).pad le,d⟩

theorem apply {u : α → β} (h : Simulates p f a) (gate : Op u b) :
    Simulates p (fun ω => u (f ω)) (a+b) := by
  obtain ⟨T,fin,ne,c,d⟩ := h
  refine ⟨T,fin,ne,fun t => .apply gate (c t),fun r M s good => ⟨?_,?_⟩⟩
  · intro t J
    exact ⟨(d r M s good).1 t J |>.1,congrArg u ((d r M s good).1 t J).2⟩
  · intro pay
    exact (d r M s good).2 (fun ω x => pay ω (u x))

theorem set {ι : Type} {g : World K → α × (ι → α)} (i : ι)
    (h : Simulates p g a) :
    Simulates p (fun ω => Function.update (g ω).2 i (g ω).1) a := by
  obtain ⟨T,fin,ne,c,d⟩ := h
  let u (x : α × (ι → α)) := Function.update x.2 i x.1
  refine ⟨T,fin,ne,fun t => .set i (c t),fun r M s good => ⟨?_,?_⟩⟩
  · intro t J
    exact ⟨((d r M s good).1 t J).1,congrArg u ((d r M s good).1 t J).2⟩
  · intro pay
    exact (d r M s good).2 (fun ω x => pay ω (u x))

end Simulates
end ProtogaLattice.RoK.Batch.Gates
