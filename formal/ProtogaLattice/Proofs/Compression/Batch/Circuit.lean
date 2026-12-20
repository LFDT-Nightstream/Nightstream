import ProtogaLattice.Proofs.Compression.Batch.Words

/-! # Nonuniform circuits over a fresh matrix and an independent public oracle -/

namespace ProtogaLattice.RoK.Batch.Gates

open scoped Classical

abbrev World (K : Type) := Key × (K → Coins)
abbrev Wires (K : Type) := Set ((α : Type) × (World K → α))
abbrev fee : ℕ := 2^53

variable {K Z α β ι : Type} {encode : K → Z} {Γ Δ : Wires K} {a b : ℕ}

def retain (Γ : Wires K) (f : World K → α) : Wires K := insert ⟨α,f⟩ Γ

inductive Build (encode : K → Z) : Wires K → {α : Type} → (World K → α) → ℕ → Prop
  | wire {Γ : Wires K} {α : Type} {f : World K → α} :
      (⟨α,f⟩ ∈ Γ) → Build encode Γ f 0
  | fixed {Γ : Wires K} {α : Type} (v : α) : Build encode Γ (fun _ => v) 0
  | matrix {Γ : Wires K} : Build encode Γ Prod.fst 0
  | apply {Γ : Wires K} {α β : Type} {f : World K → α} {u : α → β} {a b : ℕ} :
      Op u b → Build encode Γ f a → Build encode Γ (fun ω => u (f ω)) (a+b)
  | pair {Γ : Wires K} {α β : Type} {f : World K → α} {g : World K → β} {a b : ℕ} :
      Build encode Γ f a → Build encode Γ g b → Build encode Γ (fun ω => (f ω,g ω)) (a+b)
  | tab {Γ : Wires K} {α ι : Type} [Fintype ι] {f : World K → ι → α} {a : ℕ} :
      (∀ i, Build encode Γ (fun ω => f ω i) a) → Build encode Γ f (Fintype.card ι * a)
  | query {Γ : Wires K} {key : World K → K} {a : ℕ} :
      Build encode Γ (fun ω => encode (key ω)) a →
        Build encode Γ (fun ω => ω.2 (key ω)) (a+fee)
  | share {Γ : Wires K} {α β : Type} {f : World K → α} {g : World K → β} {a b : ℕ} :
      Build encode Γ f a → Build encode (retain Γ f) g b → Build encode Γ g (a+b)
  | pad {Γ : Wires K} {α : Type} {f : World K → α} {a b : ℕ} :
      Build encode Γ f a → a ≤ b → Build encode Γ f b

namespace Build

variable {f : World K → α} {g : World K → β}

theorem retained : Build encode (retain Γ f) f 0 := .wire (Set.mem_insert _ _)

theorem keep (h : Build encode Γ f a) (le : Γ ⊆ Δ) : Build encode Δ f a := by
  induction h generalizing Δ with
  | wire hw => exact .wire (le hw)
  | fixed v => exact .fixed v
  | matrix => exact .matrix
  | apply op _ ih => exact .apply op (ih le)
  | pair _ _ ih ig => exact .pair (ih le) (ig le)
  | tab _ ih => exact .tab (fun i => ih i le)
  | query _ ih => exact .query (ih le)
  | share _ _ ih ig => exact .share (ih le) (ig (Set.insert_subset_insert le))
  | pad _ cost ih => exact .pad (ih le) cost

theorem prior (h : Build encode Γ f a) (g : World K → β) : Build encode (retain Γ g) f a :=
  h.keep (Set.subset_insert _ _)

theorem save (h : Build encode Γ f a)
    (k : ∀ Δ, Γ ⊆ Δ → Build encode Δ f 0 → Build encode Δ g b) :
    Build encode Γ g (a+b) :=
  h.share (k _ (Set.subset_insert _ _) retained)

theorem pair0 (h : Build encode Γ f 0) (k : Build encode Γ g 0) :
    Build encode Γ (fun ω => (f ω,g ω)) 0 := h.pair k

theorem get {f : World K → ι → α} (h : Build encode Γ f a) (i : ι) :
    Build encode Γ (fun ω => f ω i) a := .apply (.get i) h

theorem fst {f : World K → α × β} (h : Build encode Γ f a) :
    Build encode Γ (fun ω => (f ω).1) a := .apply .fst h

theorem snd {f : World K → α × β} (h : Build encode Γ f a) :
    Build encode Γ (fun ω => (f ω).2) a := .apply .snd h

theorem same {g : World K → α} {c : ℕ} (h : Build encode Γ f a) (k : Build encode Γ g b)
    (size : Width α c) :
    Build encode Γ (fun ω => f ω = g ω) (a+b+c) := .apply (.equal size) (h.pair k)

theorem branch {test : World K → Prop} {g : World K → α} {c d : ℕ}
    (h : Build encode Γ test a) (yes : Build encode Γ f b) (no : Build encode Γ g c)
    (size : Width α d) :
    Build encode Γ (fun ω => if test ω then f ω else g ω) (a+(b+c)+d) :=
  .apply (.select size) (h.pair (yes.pair no))

end Build

end ProtogaLattice.RoK.Batch.Gates
