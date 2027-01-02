import tests.Research.CycloRefresh.ReplayPath

/-! # The two-refresh replay schedule and its finite error and work bounds -/

namespace ProtogaLattice.Research.CycloRefresh.Nested
open Replay Finset Classical

noncomputable section
abbrev Site (t : ℕ) := Fin 11 ⊕ Unit ⊕ Fin t
abbrev Slot (t : ℕ) := Option (Fin 11) × Bool × Option (Fin t)

variable {t : ℕ}

def reset (i : Fin 11) : Site t := .inl i
def hard : Site t := .inr (.inl ())
def light (j : Fin t) : Site t := .inr (.inr j)

def path (s : Slot t) : List (Site t) :=
  let first := match s.1 with
    | none => []
    | some i => [reset i]
  let second := if s.2.1 then hard :: first else first
  match s.2.2 with
  | none => second
  | some j => light j :: second

def edges (t : ℕ) := (univ : Finset (Slot t)).erase (none, false, none)

theorem slots_count (t : ℕ) : Fintype.card (Slot t) = 24 * (t + 1) := by
  simp only [Slot, Fintype.card_prod, Fintype.card_option, Fintype.card_fin, Fintype.card_bool]
  ring

theorem edge_count (t : ℕ) : #(edges t) = 23 + 24 * t := by
  rw [edges, card_erase_of_mem (mem_univ _), card_univ, slots_count]
  omega

variable {X : Type} (D : Finset X) (accept : (Site t → X) → Prop)
abbrev Trial (t : ℕ) (D : Finset X) := Window (Site t) X (#D)

def covered (w : Trial t D) := ∀ s : Slot t, live D accept (path s) w

def lostEdge (w : Trial t D) := ∃ s ∈ edges t, missed D accept (path s) w

theorem all_live {w : Trial t D} (ok : accept w.1) (success : ¬lostEdge D accept w) :
    covered D accept w := by
  have first (a : Option (Fin 11)) : live D accept (path (a, false, none)) w := by
    cases a with
    | none => exact ok
    | some i =>
      by_contra miss
      exact success ⟨(some i, false, none), by simp [edges], ok, miss⟩
  have second (a : Option (Fin 11)) (b : Bool) : live D accept (path (a, b, none)) w := by
    cases b with
    | false => exact first a
    | true =>
      by_contra miss
      exact success ⟨(a, true, none), by simp [edges], first a, miss⟩
  rintro ⟨a, b, _ | j⟩
  · exact second a b
  · by_contra miss
    exact success ⟨(a, b, some j), by simp [edges], second a b, miss⟩

theorem lost_count :
    let Ω := trials D (Site t)
    #{w ∈ Ω | lostEdge D accept w} * #D ≤ #Ω * (23 + 24 * t) := by
  intro Ω
  let E := fun s : Slot t => {w ∈ Ω | missed D accept (path s) w}
  have incl : {w ∈ Ω | lostEdge D accept w} ⊆ (edges t).biUnion E := by
    intro w hw
    obtain ⟨mem, s, edge, miss⟩ := mem_filter.mp hw
    exact mem_biUnion.mpr ⟨s, edge, mem_filter.mpr ⟨mem, miss⟩⟩
  refine (Nat.mul_le_mul_right _ ((card_le_card incl).trans card_biUnion_le)).trans ?_
  rw [sum_mul]
  refine (sum_le_sum fun s _ => edge_loss D accept (path s)).trans ?_
  rw [sum_const, smul_eq_mul, edge_count, mul_comm]

def probes (w : Trial t D) := 1 + ∑ s ∈ edges t, price D accept (path s) w

theorem expected (pos : 0 < #D) :
    let Ω := trials D (Site t)
    ∑ w ∈ Ω, probes D accept w ≤ #Ω * (47 + 48 * t) := by
  intro Ω
  simp only [probes, sum_add_distrib, sum_const, smul_eq_mul, mul_one]
  rw [sum_comm]
  have h : (∑ s ∈ edges t, ∑ w ∈ Ω, price D accept (path s) w) ≤
      ∑ _ ∈ edges t, #Ω * 2 := sum_le_sum fun s _ => edge_cost D accept (path s) pos
  rw [sum_const, smul_eq_mul, edge_count] at h
  exact (Nat.add_le_add le_rfl h).trans (le_of_eq (by ring))

def result (w : Trial t D) (s : Slot t) := (node D accept (path s) w).1

def defect (bad : (Site t → X) → Prop) (w : Trial t D) :=
  ∃ s : Slot t, live D accept (path s) w ∧ bad (result D accept w s)

theorem terminal_count (bad : (Site t → X) → Prop) :
    let Ω := trials D (Site t)
    #{w ∈ Ω | defect D accept bad w} ≤
      24 * (t + 1) * #{w ∈ Ω | accept w.1 ∧ bad w.1} := by
  intro Ω
  let E := fun s : Slot t => {w ∈ Ω | live D accept (path s) w ∧ bad (result D accept w s)}
  have incl : {w ∈ Ω | defect D accept bad w} ⊆ univ.biUnion E := by
    intro w hw
    obtain ⟨mem, s, h⟩ := mem_filter.mp hw
    exact mem_biUnion.mpr ⟨s, mem_univ _, mem_filter.mpr ⟨mem, h⟩⟩
  have h : (∑ s, #(E s)) ≤ ∑ _ : Slot t, #{w ∈ Ω | accept w.1 ∧ bad w.1} :=
    sum_le_sum fun s _ => node_count D accept (path s) (fun v => bad v.1)
  rw [sum_const, smul_eq_mul, card_univ, slots_count] at h
  exact (card_le_card incl).trans (card_biUnion_le.trans h)

def expense (cost : Window (Site t) X (#D) → ℕ) (w : Trial t D) :=
  ∑ s : Slot t, if live D accept (path s) w then cost (node D accept (path s) w) else 0

theorem terminal_work (cost : Window (Site t) X (#D) → ℕ) :
    let Ω := trials D (Site t)
    ∑ w ∈ Ω, expense D accept cost w ≤ 24 * (t + 1) * ∑ w ∈ Ω, cost w := by
  intro Ω
  unfold expense
  rw [sum_comm]
  refine (sum_le_sum fun s _ => node_cost D accept (path s) cost).trans ?_
  rw [sum_const, smul_eq_mul, card_univ, slots_count]

end
end ProtogaLattice.Research.CycloRefresh.Nested
