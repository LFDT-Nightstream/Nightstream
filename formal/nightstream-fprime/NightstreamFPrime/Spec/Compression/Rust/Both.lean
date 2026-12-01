import NightstreamFPrime.Spec.Compression.Rust.Soundness

/-! The layout of Rust `Layout::new` for the production claims of both circuits under the key of
`2^19` blocks (SPEC.md Algorithm 10, step 5; `crates/ns-compress/src/layout.rs`).

- `placeAll_tight`, `tableSlices_end`: the slices of requests in descending order have no gap, so
  the end of the witness slices of the claims with a table is the sum of their cells.
- `layoutNew_both`: `layoutNew` accepts the production claims for block counts from 1 to `2^19` and
  each depth up to the cap of the light folds, with the row of 26 or 27 variables.
- `layoutNew_shipped`: for the block counts of the shipped packages, the row has 26 variables when
  the fresh instance is of circuit 1 and 27 variables when it is of circuit 2. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Rust

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Folding.Schedule (productionLightFoldCap)

theorem nextMultiple_le {cursor size limit : ℕ} (positive : 0 < size) (whole : size ∣ limit)
    (below : cursor ≤ limit) : nextMultiple cursor size ≤ limit := by
  obtain ⟨k, rfl⟩ := whole
  unfold nextMultiple
  have quotient : (cursor + size - 1) / size ≤ k := by
    refine Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul positive).mpr ?_)
    rw [Nat.succ_mul, Nat.mul_comm k size]
    omega
  calc _ ≤ k * size := Nat.mul_le_mul_right _ quotient
    _ = size * k := Nat.mul_comm _ _

/-- The slices of requests in descending order have no gap, from a cursor that is a multiple of the
size of the first slice. -/
theorem placeAll_tight : ∀ (requests : List (ℕ × ℕ)) (cursor : ℕ),
    requests.Pairwise (fun a b => b.2 ≤ a.2) →
      (∀ r, requests.head? = some r → 2 ^ r.2 ∣ cursor) →
        (placeAll cursor requests).2 = cursor + (requests.map fun r => 2 ^ r.2).sum
  | [], cursor, _, _ => by simp [placeAll]
  | (claim, vars) :: rest, cursor, sorted, aligned => by
      have here : 2 ^ vars ∣ cursor := aligned (claim, vars) rfl
      obtain ⟨above, tail⟩ := List.pairwise_cons.mp sorted
      have next := placeAll_tight rest (cursor + 2 ^ vars) tail fun r head => by
        have smaller : 2 ^ r.2 ∣ 2 ^ vars :=
          pow_dvd_pow 2 (above r (List.mem_of_mem_head? head))
        exact dvd_add (smaller.trans here) smaller
      simp only [placeAll, place, nextMultiple_self (pow_pos two_pos vars) here, next,
        List.map_cons, List.sum_cons]
      omega

theorem groupOrder_sorted (claims : List Claim) (table? : Bool) :
    ((groupOrder claims table?).map fun i => (i, witnessVarsOf claims i)).Pairwise
      fun a b => b.2 ≤ a.2 := by
  rw [List.pairwise_map]
  refine (List.pairwise_mergeSort (fun a b c => ?_) (fun a b => ?_) _).imp fun {a b} h => ?_
  · simp only [decide_eq_true_eq]
    exact fun ab bc => bc.trans ab
  · simp only [Bool.or_eq_true, decide_eq_true_eq]
    exact (Nat.le_total _ _).symm
  · exact Nat.add_le_add_right (of_decide_eq_true h) _

/-- The cells of the witness slices of the claims with a table have no gap. -/
theorem tableSlices_end (claims : List Claim) : (tableSlices claims).2 =
    (((List.range claims.length).filter fun i =>
      (claims.getD i default).table.isSome == true).map
        fun i => 2 ^ witnessVarsOf claims i).sum := by
  unfold tableSlices
  rw [placeAll_tight _ _ (groupOrder_sorted claims true) (fun _ _ => dvd_zero _), zero_add,
    List.map_map]
  exact ((List.mergeSort_perm _ _).map _).sum_eq

section Both

variable {b₀ b₁ : ℕ} (pc : Fin 2) (depths : Fin 2 → ℕ)

abbrev bothClaims (b₀ b₁ : ℕ) (pc : Fin 2) (depths : Fin 2 → ℕ) : List Claim :=
  productionClaims ![b₀, b₁] pc depths

theorem bothClaims_eq : bothClaims b₀ b₁ pc depths =
    [⟨b₀, some (productionGlobalParams.accumulatorBound (depths 0))⟩,
      ⟨b₁, some (productionGlobalParams.accumulatorBound (depths 1))⟩,
      ⟨(![b₀, b₁] : Fin 2 → ℕ) pc, none⟩] := rfl

theorem both_span : (tableSlices (bothClaims b₀ b₁ pc depths)).2 =
    2 ^ (varsFor b₀ + 6) + 2 ^ (varsFor b₁ + 6) := by
  rw [tableSlices_end]
  simp [bothClaims_eq, List.range_succ, witnessVarsOf, laneVars]

theorem both_others : (otherSlices (bothClaims b₀ b₁ pc depths)).2 =
    nextMultiple (2 ^ (varsFor b₀ + 6) + 2 ^ (varsFor b₁ + 6))
      (2 ^ (varsFor ((![b₀, b₁] : Fin 2 → ℕ) pc) + 6)) +
        2 ^ (varsFor ((![b₀, b₁] : Fin 2 → ℕ) pc) + 6) := by
  have order : groupOrder (bothClaims b₀ b₁ pc depths) false = [2] := by
    simp [groupOrder, bothClaims_eq, List.range_succ]
  have vars : witnessVarsOf (bothClaims b₀ b₁ pc depths) 2 =
      varsFor ((![b₀, b₁] : Fin 2 → ℕ) pc) + 6 := by
    simp [witnessVarsOf, bothClaims_eq, laneVars]
  simp only [otherSlices, order, List.map_cons, List.map_nil, vars, placeAll, place, both_span]

theorem both_counts_lt (depths_le : ∀ s, depths s ≤ productionLightFoldCap) :
    (countSlices (bothClaims b₀ b₁ pc depths)).2 ≤
      (otherSlices (bothClaims b₀ b₁ pc depths)).2 + 2 ^ 17 := by
  have table := fun s => Spec.Compression.Production.slot_table_le (depths_le s)
  have requests : countRequests (bothClaims b₀ b₁ pc depths) =
      [(0, varsFor (2 * productionGlobalParams.accumulatorBound (depths 0) + 1)),
        (1, varsFor (2 * productionGlobalParams.accumulatorBound (depths 1) + 1))] := by
    simp [countRequests, bothClaims_eq, List.range_succ]
  have small : ∀ s, 2 ^ varsFor (2 * productionGlobalParams.accumulatorBound (depths s) + 1) ≤
      2 ^ 15 := fun s => Nat.pow_le_pow_right two_pos
    (Nat.clog_le_of_le_pow ((table s).trans (by norm_num)))
  have s₀ := small 0
  have s₁ := small 1
  simp only [countSlices, requests, placeAll, place]
  have one := nextMultiple_lt (otherSlices (bothClaims b₀ b₁ pc depths)).2
    (pow_pos two_pos (varsFor (2 * productionGlobalParams.accumulatorBound (depths 0) + 1)))
  have two := nextMultiple_lt (nextMultiple (otherSlices (bothClaims b₀ b₁ pc depths)).2
      (2 ^ varsFor (2 * productionGlobalParams.accumulatorBound (depths 0) + 1)) +
    2 ^ varsFor (2 * productionGlobalParams.accumulatorBound (depths 0) + 1))
    (pow_pos two_pos (varsFor (2 * productionGlobalParams.accumulatorBound (depths 1) + 1)))
  omega

/-- `layoutNew` accepts the production claims under the key of `2^19` blocks, with the first row of
the file that has room. -/
theorem layoutNew_both (p₀ : 0 < b₀) (p₁ : 0 < b₁) (f₀ : b₀ ≤ 2 ^ 19) (f₁ : b₁ ≤ 2 ^ 19)
    (depths_le : ∀ s, depths s ≤ productionLightFoldCap) :
    ∃ l, layoutNew (bothClaims b₀ b₁ pc depths) (2 ^ 19) = .ok l ∧
      l.witnessVars = if rowFits (bothClaims b₀ b₁ pc depths) (26, 26) then 26 else 27 := by
  have v₀ : varsFor b₀ ≤ 19 := Nat.clog_le_of_le_pow f₀
  have v₁ : varsFor b₁ ≤ 19 := Nat.clog_le_of_le_pow f₁
  have p : 0 < (![b₀, b₁] : Fin 2 → ℕ) pc := by fin_cases pc <;> assumption
  have f : (![b₀, b₁] : Fin 2 → ℕ) pc ≤ 2 ^ 19 := by fin_cases pc <;> assumption
  have v : varsFor ((![b₀, b₁] : Fin 2 → ℕ) pc) ≤ 19 := Nat.clog_le_of_le_pow f
  have pow : ∀ {n : ℕ}, n ≤ 19 → 2 ^ (n + 6) ≤ 2 ^ 25 := fun le =>
    Nat.pow_le_pow_right two_pos (by omega)
  have w₀ := pow v₀
  have w₁ := pow v₁
  have w := pow v
  have span := both_span (b₀ := b₀) (b₁ := b₁) pc depths
  have others := both_others (b₀ := b₀) (b₁ := b₁) pc depths
  have aligned := nextMultiple_le (limit := 2 ^ 26) (pow_pos two_pos _)
    (pow_dvd_pow 2 (show varsFor ((![b₀, b₁] : Fin 2 → ℕ) pc) + 6 ≤ 26 by omega))
    (show 2 ^ (varsFor b₀ + 6) + 2 ^ (varsFor b₁ + 6) ≤ 2 ^ 26 by omega)
  have counts := both_counts_lt (b₀ := b₀) (b₁ := b₁) pc depths depths_le
  have last : rowFits (bothClaims b₀ b₁ pc depths) (27, 26) = true := by
    have cells : varsFor (countSlices (bothClaims b₀ b₁ pc depths)).2 ≤ 27 :=
      Nat.clog_le_of_le_pow (by omega)
    have spanVars : varsFor (tableSlices (bothClaims b₀ b₁ pc depths)).2 ≤ 26 :=
      Nat.clog_le_of_le_pow (by omega)
    simp only [rowFits, cells, spanVars, decide_true, Bool.and_self]
  have table := fun s => Spec.Compression.Production.slot_table_le (depths_le s)
  have t₀ := table 0
  have t₁ := table 1
  refine ⟨assemble (bothClaims b₀ b₁ pc depths) ⟨30, [(26, 26), (27, 26)]⟩
    (if rowFits (bothClaims b₀ b₁ pc depths) (26, 26) then (26, 26) else (27, 26)), ?_, ?_⟩
  · have found : ([(26, 26), (27, 26)] : List (ℕ × ℕ)).find?
        (rowFits (bothClaims b₀ b₁ pc depths)) =
        some (if rowFits (bothClaims b₀ b₁ pc depths) (26, 26) then (26, 26) else (27, 26)) := by
      by_cases fits : rowFits (bothClaims b₀ b₁ pc depths) (26, 26) = true
      · simp [List.find?, fits]
      · simp [List.find?, fits, last]
    have wide₀ : ¬ 65535 ≤ 2 * productionGlobalParams.accumulatorBound (depths 0) := by omega
    have wide₁ : ¬ 65535 ≤ 2 * productionGlobalParams.accumulatorBound (depths 1) := by omega
    have above₀ : ¬ 524288 < b₀ := by omega
    have above₁ : ¬ 524288 < b₁ := by omega
    have above : ¬ 524288 < (![b₀, b₁] : Fin 2 → ℕ) pc := by omega
    have e₀ := p₀.ne'
    have e₁ := p₁.ne'
    have e := p.ne'
    unfold layoutNew
    simp only [show schedules.find? (fun s => s.blocks == 2 ^ 19) =
      some ⟨30, [(26, 26), (27, 26)]⟩ from rfl, found]
    simp [bothClaims_eq, wide₀, wide₁, above₀, above₁, above, e₀, e₁, e]
  · split <;> rfl

/-- The row of the shipped claims: the row of 26 variables for the fresh instance of circuit 1, and
the row of 27 variables for the fresh instance of circuit 2. -/
theorem layoutNew_shipped (l₀ : 2 ^ 16 < b₀) (u₀ : b₀ ≤ 2 ^ 17) (l₁ : 2 ^ 18 < b₁)
    (u₁ : b₁ ≤ 2 ^ 19) (depths_le : ∀ s, depths s ≤ productionLightFoldCap) :
    ∃ l, layoutNew (bothClaims b₀ b₁ pc depths) (2 ^ 19) = .ok l ∧
      l.witnessVars = ![26, 27] pc := by
  obtain ⟨l, ok, vars⟩ := layoutNew_both pc depths (by omega) (by omega)
    (u₀.trans (by norm_num)) u₁ depths_le
  refine ⟨l, ok, vars.trans ?_⟩
  have v₀ : varsFor b₀ = 17 := le_antisymm (Nat.clog_le_of_le_pow u₀)
    (Nat.succ_le_of_lt ((Nat.lt_clog_iff_pow_lt one_lt_two).mpr l₀))
  have v₁ : varsFor b₁ = 19 := le_antisymm (Nat.clog_le_of_le_pow u₁)
    (Nat.succ_le_of_lt ((Nat.lt_clog_iff_pow_lt one_lt_two).mpr l₁))
  have span := both_span (b₀ := b₀) (b₁ := b₁) pc depths
  have others := both_others (b₀ := b₀) (b₁ := b₁) pc depths
  have counts := both_counts_lt (b₀ := b₀) (b₁ := b₁) pc depths depths_le
  rw [v₀, v₁] at span others
  obtain rfl | rfl : pc = 0 ∨ pc = 1 := by fin_cases pc <;> simp
  · have vars : varsFor ((![b₀, b₁] : Fin 2 → ℕ) 0) = 17 := v₀
    have fits : rowFits (bothClaims b₀ b₁ 0 depths) (26, 26) = true := by
      rw [vars, nextMultiple_self (by norm_num) (by norm_num)] at others
      have cells : varsFor (countSlices (bothClaims b₀ b₁ 0 depths)).2 ≤ 26 :=
        Nat.clog_le_of_le_pow (by norm_num at others counts ⊢; omega)
      have spanVars : varsFor (tableSlices (bothClaims b₀ b₁ 0 depths)).2 ≤ 26 :=
        Nat.clog_le_of_le_pow (by norm_num at span ⊢; omega)
      simp only [rowFits, cells, spanVars, decide_true, Bool.and_self]
    rw [ite_eq_left fits]
    rfl
  · have vars : varsFor ((![b₀, b₁] : Fin 2 → ℕ) 1) = 19 := v₁
    have fits : ¬ rowFits (bothClaims b₀ b₁ 1 depths) (26, 26) = true := by
      intro fits
      simp only [rowFits, Bool.and_eq_true, decide_eq_true_eq] at fits
      rw [vars] at others
      have after := (nextMultiple_spec (2 ^ (17 + 6) + 2 ^ (19 + 6)) (2 ^ (19 + 6))
        (by norm_num)).2
      have grows := others_le_counts (bothClaims b₀ b₁ 1 depths)
      have within := (Nat.le_pow_clog one_lt_two
        (countSlices (bothClaims b₀ b₁ 1 depths)).2).trans
        (Nat.pow_le_pow_right two_pos fits.1)
      norm_num at others after within
      omega
    rw [ite_eq_right fits]
    rfl

end Both

end NightstreamFPrime.Spec.Compression.Rust
