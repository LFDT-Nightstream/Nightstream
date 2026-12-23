import ProtogaLattice.Proofs.Security.Oracle.Trace

/-!
# A sponge state's call entered the trace as a fresh forward query

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1, the permutation
step. Chiesa and Orrù (ePrint 2025/536, section 5.6, Lemma 5.14) argue that an inverse query
cannot land on a state the sponge reaches. This module states that for a trace of forward and
backward queries with no capacity collision (`capEsc`, `Proofs.Transcript.Duplex.Capacity`), for
every state that has a backtracking chain (`BTChain`, `Proofs.Security.Oracle.Trace`) to a root.

* `not_btChain_cons_newIn`: a pair whose input capacity is new has no chain to its input.
* `forward_fresh_of_btChain`: on a trace with no escape of sets that contain `capEsc`, a known
  pair whose input has a chain to a root was revealed by a forward query at that input which the
  earlier pairs did not answer, its answer was outside its escape set, and the chain was already
  among the earlier pairs.
* `mem_or_fresh_of_btChain`: the same for a trace in two parts: such a pair is known after the
  first part, or its answer was outside its escape set at pairs that hold the first part's.
-/

namespace ProtogaLattice.RoK

open Finset Equiv PermQuery

section

variable {R C : Type*} {roots : Finset C}

/-- A pair whose input capacity is new, no root, not its output's and no capacity of `P`'s pairs,
has no chain to its input among `p :: P`. -/
theorem not_btChain_cons_newIn {P : List ((R × C) × (R × C))} {p : (R × C) × (R × C)}
    (hroot : p.1.2 ∉ roots) (hself : p.1.2 ≠ p.2.2)
    (hP : ∀ q ∈ P, q.1.2 ≠ p.1.2 ∧ q.2.2 ≠ p.1.2) (ch : List ((R × C) × (R × C))) :
    ¬ BTChain roots (p :: P) p.1 ch := by
  intro hch
  have hold := btChain_cons_newIn hroot hself hP hch
  cases ch with
  | nil => exact hroot hold
  | cons q ch => exact (hP q hold.1).2 hold.2.1

variable [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C]

/-- **A sponge state's call is a fresh forward query.** Let `tr` be a trace of forward and
backward queries to `σ` with no escape of `esc`, whose sets contain those of a capacity collision.
A known pair whose input has a backtracking chain to a root was revealed by a forward query at
that input which the pairs before it did not answer. Its answer was outside its escape set, and
the chain was among the pairs before it. -/
theorem forward_fresh_of_btChain {σ : Perm (R × C)}
    {esc : List ((R × C) × (R × C)) → PermQuery (R × C) → Finset (R × C)}
    (hcap : ∀ h t, capEsc roots h t ⊆ esc h t) :
    ∀ tr : List (PermQuery (R × C) × (R × C)), (∀ e ∈ tr, e.2 = answer σ e.1) →
      ¬ TraceEscapes esc [] tr → ∀ p ∈ known [] tr, ∀ ch, BTChain roots (known [] tr) p.1 ch →
        ∃ tr₀ tr₁, tr = tr₀ ++ (.inl p.1, p.2) :: tr₁ ∧ ¬ Known (known [] tr₀) (.inl p.1) ∧
          p.2 ∉ esc (known [] tr₀) (.inl p.1) ∧ BTChain roots (known [] tr₀) p.1 ch := by
  intro tr
  induction tr using List.reverseRecOn with
  | nil => exact fun _ _ p hp => absurd hp List.not_mem_nil
  | append_singleton tr e ih =>
    obtain ⟨t, u⟩ := e
    intro htr hE p hp ch hch
    have htr' : ∀ e ∈ tr, e.2 = answer σ e.1 := fun e he => htr e (List.mem_append_left _ he)
    obtain rfl : u = answer σ t := htr (t, u) (List.mem_append_right _ (List.mem_singleton_self _))
    rw [traceEscapes_append, not_or] at hE
    obtain ⟨hE₁, hE₂⟩ := hE
    have hE₂ : ¬ (¬ Known (known [] tr) t ∧ answer σ t ∈ esc (known [] tr) t) := fun h =>
      hE₂ (Or.inl h)
    have hkn : known [] (tr ++ [(t, answer σ t)]) = reveal t (answer σ t) :: known [] tr := by
      rw [known_append]
      rfl
    rw [hkn] at hp hch
    have hh : Agrees σ (known [] tr) := agrees_known htr' (by simp [Agrees])
    have hold : p ∈ known [] tr → BTChain roots (known [] tr) p.1 ch →
        ∃ tr₀ tr₁, tr ++ [(t, answer σ t)] = tr₀ ++ (.inl p.1, p.2) :: tr₁ ∧
          ¬ Known (known [] tr₀) (.inl p.1) ∧ p.2 ∉ esc (known [] tr₀) (.inl p.1) ∧
            BTChain roots (known [] tr₀) p.1 ch := by
      intro hp' hch'
      obtain ⟨tr₀, tr₁, rfl, h₁, h₂, h₃⟩ := ih htr' hE₁ p hp' ch hch'
      exact ⟨tr₀, tr₁ ++ [(t, answer σ t)], by simp, h₁, h₂, h₃⟩
    by_cases hk : Known (known [] tr) t
    · have hmem := reveal_mem_of_known hh hk
      have hsub : ∀ q ∈ reveal t (answer σ t) :: known [] tr, q ∈ known [] tr := fun q hq => by
        rcases List.mem_cons.mp hq with rfl | hq
        · exact hmem
        · exact hq
      exact hold (hsub p hp) (btChain_mono hsub hch)
    · have hnot : answer σ t ∉ esc (known [] tr) t := fun hm => hE₂ ⟨hk, hm⟩
      have hc : (answer σ t).2 ∉ knownCaps roots (known [] tr) t := fun hm =>
        hnot (hcap _ t (by simp [capEsc, hm]))
      obtain ⟨hr, hcp, hP⟩ := not_mem_knownCaps hh hc
      cases t with
      | inl x =>
        have key := btChain_cons_newOut (p := (x, σ x)) hr (Ne.symm hcp) hP hch
        rcases List.mem_cons.mp hp with rfl | hp'
        · exact ⟨tr, [], rfl, hk, hnot, key.1 (Ne.symm hcp)⟩
        · exact hold hp' (key.1 (hP p hp').1)
      | inr y =>
        rcases List.mem_cons.mp hp with rfl | hp'
        · exact absurd hch (not_btChain_cons_newIn (p := (σ.symm y, y)) hr hcp hP ch)
        · exact hold hp' (btChain_cons_newIn (p := (σ.symm y, y)) hr hcp hP hch)

/-- **A late sponge call.** Let `tr₁ ++ tr₂` be a trace of `σ` with no escape of `esc`, whose
sets contain those of a capacity collision. A known pair whose input has a backtracking chain to
a root is known after `tr₁`, or its answer was outside its escape set at pairs that agree with
`σ` and hold those known after `tr₁`. -/
theorem mem_or_fresh_of_btChain {σ : Perm (R × C)}
    {esc : List ((R × C) × (R × C)) → PermQuery (R × C) → Finset (R × C)}
    (hcap : ∀ h t, capEsc roots h t ⊆ esc h t) {tr₁ tr₂ : List (PermQuery (R × C) × (R × C))}
    (htr : ∀ e ∈ tr₁ ++ tr₂, e.2 = answer σ e.1) (hE : ¬ TraceEscapes esc [] (tr₁ ++ tr₂))
    {p : (R × C) × (R × C)} (hp : p ∈ known [] (tr₁ ++ tr₂))
    {ch : List ((R × C) × (R × C))} (hch : BTChain roots (known [] (tr₁ ++ tr₂)) p.1 ch) :
    p ∈ known [] tr₁ ∨ ∃ h', (∀ q ∈ known [] tr₁, q ∈ h') ∧ Agrees σ h' ∧
      p.2 ∉ esc h' (.inl p.1) := by
  obtain ⟨tr₀, tr₃, hsplit, -, hout, -⟩ := forward_fresh_of_btChain hcap _ htr hE p hp ch hch
  have hag : Agrees σ (known [] tr₀) := agrees_known
    (fun e he => htr e (by rw [hsplit]; exact List.mem_append_left _ he)) (by simp [Agrees])
  rcases List.append_eq_append_iff.mp hsplit with ⟨a', rfl, -⟩ | ⟨c', rfl, hc'⟩
  · exact Or.inr ⟨_, fun q hq => mem_known_append hq, hag, hout⟩
  · cases c' with
    | nil => exact Or.inr ⟨_, fun q hq => by simpa using hq, hag, hout⟩
    | cons y c'' =>
      obtain rfl : (.inl p.1, p.2) = y := (List.cons.inj hc').1
      exact Or.inl (mem_known.mpr (Or.inr ⟨(.inl p.1, p.2), by simp, rfl⟩))

end

end ProtogaLattice.RoK
