import tests.Whiteout.AdaptiveFork

/-! # Searching a finite replay schedule for two fresh labels -/

namespace Whiteout.Forking

open Finset Function ProtogaLattice.RoK ProtogaLattice.Compression.Game
open scoped BigOperators Classical

variable {L K A Out : Type} [DecidableEq L] {n : ℕ}

def fresh (original other reply : Option L) : Bool :=
  decide (reply ≠ none ∧ reply ≠ original ∧ reply ≠ other)

def scan (original : Option L) (xs : Fin n → Option L) : Option (Fin n × Fin n) := do
  let i ← (List.finRange n).find? fun j => fresh original none (xs j)
  let j ← (List.finRange n).find? fun j => fresh original (xs i) (xs j)
  return (i,j)

theorem scan_some {original : Option L} {xs : Fin n → Option L} {i j : Fin n}
    (ok : scan original xs = some (i,j)) :
    xs i ≠ none ∧ xs j ≠ none ∧ original ≠ xs i ∧ original ≠ xs j ∧ xs i ≠ xs j := by
  obtain ⟨a,ha,rest⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨b,hb,last⟩ := Option.bind_eq_some_iff.mp rest
  cases Option.some.inj last
  have first := List.find?_some ha
  have second := List.find?_some hb
  simp only [fresh,decide_eq_true_eq] at first second
  exact ⟨first.1,second.1,first.2.1.symm,second.2.1.symm,second.2.2.symm⟩

theorem scan_none {original : Option L} {xs : Fin n → Option L}
    (miss : scan original xs = none) :
    ∃ b, ∀ j, xs j ≠ none → xs j = original ∨ xs j = b := by
  unfold scan at miss
  cases h : (List.finRange n).find? (fun j => fresh original none (xs j)) with
  | none =>
    refine ⟨none,fun j hj => Or.inl ?_⟩
    by_contra ne
    exact List.find?_eq_none.mp h j (List.mem_finRange _) (decide_eq_true ⟨hj,ne,hj⟩)
  | some i =>
    rw [h,Option.bind_eq_bind,Option.bind_some] at miss
    cases g : (List.finRange n).find? (fun j => fresh original (xs i) (xs j)) with
    | some j => rw [g] at miss; contradiction
    | none =>
      refine ⟨xs i,fun j hj => ?_⟩
      by_contra! bad
      exact List.find?_eq_none.mp g j (List.mem_finRange _) (decide_eq_true ⟨hj,bad.1,bad.2⟩)

variable [DecidableEq K] (run : (K → A) → K → Option L)

def search (k : K) (ω : K → A) (xs : Fin n → A) :=
  scan (run ω k) (fun i => run (update ω k (xs i)) k)

theorem search_failed (k : K) (ω : K → A) (xs : Fin n → A)
    (ok : run ω k ≠ none) (miss : search run k ω xs = none) :
    FailedAt run k (ω,xs) := by
  obtain ⟨b,h⟩ := scan_none miss
  refine ⟨ok,le_trans (card_le_card ?_) (card_le_two (a := run ω k) (b := b))⟩
  intro l hl
  obtain ⟨ne,j,_,eq⟩ := seen_mem.mp hl
  rw [mem_insert,mem_singleton]
  cases j using Fin.cases with
  | zero =>
    simp only [sectionAt,answers_zero,update_eq_self] at eq
    exact Or.inl eq.symm
  | succ i =>
    change run (update ω k (xs i)) k = l at eq
    subst l
    exact h i ne

variable [Fintype K] [Fintype A] [Nonempty A]

theorem search_bound (t : OracleComp K A Out) {q : ℕ} (n : ℕ) {μ : ℝ} (pos : 0 ≤ μ)
    (limit : ∀ ω, (visited t ω).card ≤ q)
    (touch : ∀ ω k, run ω k ≠ none → k ∈ visited t ω)
    (light : ∀ ω k, Light (sectionAt run ω k) μ) :
    chance (fun p : (K → A) × (Fin n → A) =>
      ∃ k, run p.1 k ≠ none ∧ search run k p.1 p.2 = none) ≤ q * loss n μ := by
  apply le_trans _ (adaptive_bound run t n pos limit touch light)
  apply expect_le_expect
  intro p _
  apply flag_mono
  rintro ⟨k,ok,miss⟩
  exact ⟨k,search_failed run k p.1 p.2 ok miss⟩

end Whiteout.Forking
