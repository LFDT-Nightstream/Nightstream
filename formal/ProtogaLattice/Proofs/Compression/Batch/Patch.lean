import ProtogaLattice.Proofs.Compression.Batch.Circuit

/-! # Cost of a private copy with one programmed oracle address -/

namespace ProtogaLattice.RoK.Batch.Gates

open scoped Classical

theorem coins_width : Width Coins 1152 := by
  simpa using (Width.array (ι := Fin 9) (Width.index (n := 128)))

variable {K Z α : Type} [DecidableEq K] {encode : K → Z} {Γ Δ : Wires K}
  (addr : World K → K) (b : Coins)

def patch (ω : World K) : World K := (ω.1, Function.update ω.2 (addr ω) b)

theorem patch_query (inj : Function.Injective encode) (size : Width Z (2^52))
    (target : Build encode Γ (fun ω => encode (addr ω)) 0)
    (key : World K → K) (wire : Build encode Γ (fun ω => encode (key ω)) 0) :
    Build encode Γ (fun ω => (patch addr b ω).2 (key ω)) (2*fee) := by
  have eq : (fun ω => (patch addr b ω).2 (key ω)) =
      fun ω => if encode (key ω) = encode (addr ω) then b else ω.2 (key ω) := by
    funext ω
    simp [patch,Function.update_apply,inj.eq_iff]
  rw [eq]
  exact ((wire.same target size).branch (.fixed b) (Build.query wire) coins_width).pad (by decide)

theorem patched_cost (inj : Function.Injective encode) (size : Width Z (2^52))
    {f : World K → α} {a : ℕ} (raw : Build encode Γ f a)
    (target : Build encode Δ (fun ω => encode (addr ω)) 0)
    (ready : ∀ {β} (x : World K → β), (⟨β,x⟩ ∈ Γ) → Build encode Δ (x ∘ patch addr b) 0) :
    Build encode Δ (f ∘ patch addr b) (2*a) := by
  induction raw generalizing Δ with
  | wire hw => exact ready _ hw
  | fixed v => exact .fixed v
  | matrix => exact .matrix
  | apply op _ ih =>
    rw [Nat.mul_add]
    exact (Build.apply op (ih target ready)).pad (by omega)
  | pair _ _ ih ig =>
    rw [Nat.mul_add]
    exact .pair (ih target ready) (ig target ready)
  | @tab Γ α ι inst f a _ ih =>
    rw [Nat.mul_left_comm]
    exact Build.tab (f := f ∘ patch addr b) fun i => ih i target ready
  | @query Γ key a _ ih =>
    rw [Nat.mul_add]
    refine (ih target ready).save fun Δ' le wire => ?_
    exact patch_query addr b inj size (target.keep le) (key ∘ patch addr b) wire
  | @share Γ α β f g a c _ _ ih ig =>
    rw [Nat.mul_add]
    refine (ih target ready).share (ig (target.prior _) ?_)
    intro γ x hx
    rcases Set.mem_insert_iff.mp hx with eq | hx
    · cases eq
      exact .retained
    · exact (ready x hx).prior _
  | pad _ le ih => exact (ih target ready).pad (Nat.mul_le_mul_left 2 le)

theorem private_copy (inj : Function.Injective encode) (size : Width Z (2^52))
    {f : World K → α} {a : ℕ} (raw : Build encode ∅ f a)
    (target : Build encode Γ (fun ω => encode (addr ω)) 0) :
    Build encode Γ (f ∘ patch addr b) (2*a) :=
  patched_cost addr b inj size raw target (fun _ h => False.elim h)

end ProtogaLattice.RoK.Batch.Gates
