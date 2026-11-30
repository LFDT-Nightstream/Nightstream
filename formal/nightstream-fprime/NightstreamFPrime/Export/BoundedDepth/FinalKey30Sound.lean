import NightstreamFPrime.Export.BoundedDepth.FinalKey30Join

/-! The law of the joined table of the final verifier over
`crates/ns-compress/artifacts/key30.aks` and the byte verifier of its Akita opening (SPEC.md
Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47, the paragraph
"Simulation").

- `overlayOn R g T V` is the table `T` with the answers `V` at the points `g d` for `d ∈ R`.
  `extendOn R fill V` is the table `V` on `R` and `fill` outside `R`. `expect_extendOn`: for a
  function that reads a uniform table only on `R`, the table on `R` is a uniform table of `R`.
- `expect_graft`: for a uniform table `T`, a value `P T` that reads `T` only on a set `A`, a map
  `g c` that is injective on a set `R c` and maps `R c` into the complement of `A`, and a
  function `F c` that reads a table only on `R c`: the table `T ∘ g (P T)` is a uniform table,
  independent of `P T`. With `P` the prefix of the stages before the batching root, `g` the
  addresses of the stages of the byte verifier after this prefix and `R` the addresses of the
  pages of the byte verifier, a byte table of the recording prover is the final table at these
  addresses. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open scoped BigOperators
open NightstreamFPrime.Spec.RandomOracle (expect_lens)

attribute [local instance low] Classical.propDecidable

section Graft

variable {Point Part Answer Value : Type}

/-- The table `T` with the answers `V` at the points `g d` for `d ∈ R`. -/
noncomputable def overlayOn (R : Set Part) (g : Part → Point) (T : Point → Answer)
    (V : R → Answer) : Point → Answer :=
  fun x => if found : ∃ d : R, g d = x then V (Classical.choose found) else T x

/-- The table `V` on `R` and `fill` outside `R`. -/
noncomputable def extendOn (R : Set Part) (fill : Answer) (V : R → Answer) : Part → Answer :=
  fun d => if inside : d ∈ R then V ⟨d, inside⟩ else fill

theorem overlayOn_at {R : Set Part} {g : Part → Point} (injective : Set.InjOn g R)
    (T : Point → Answer) (V : R → Answer) (d : R) : overlayOn R g T V (g d) = V d := by
  have found : ∃ d' : R, g d' = g d := ⟨d, rfl⟩
  unfold overlayOn
  rw [dite_eq_left found]
  exact congrArg V (Subtype.ext
    (injective (Classical.choose found).2 d.2 (Classical.choose_spec found)))

theorem overlayOn_outside {R : Set Part} {g : Part → Point} (T : Point → Answer)
    (V : R → Answer) {x : Point} (outside : ∀ d : R, g d ≠ x) : overlayOn R g T V x = T x := by
  unfold overlayOn
  rw [dite_eq_right fun found => outside _ (Classical.choose_spec found)]

variable [Fintype Part] [DecidableEq Part] [Fintype Answer] [Nonempty Answer]

/-- For a function that reads a uniform table only on `R`, the table on `R` is a uniform table
of `R`. -/
theorem expect_extendOn (R : Set Part) (fill : Answer) (F : (Part → Answer) → ℝ)
    (local_ : ∀ U U' : Part → Answer, (∀ d ∈ R, U d = U' d) → F U = F U') :
    𝔼 U : Part → Answer, F U = 𝔼 V : R → Answer, F (extendOn R fill V) := by
  let put : (Part → Answer) → (R → Answer) → Part → Answer :=
    fun U V d => if inside : d ∈ R then V ⟨d, inside⟩ else U d
  rw [expect_lens (fun U (r : R) => U r) put
    (fun U V => funext fun r => by simp [put, r.2])
    (fun U => funext fun d => by by_cases inside : d ∈ R <;> simp [put, inside])
    (fun U V V' => funext fun d => by by_cases inside : d ∈ R <;> simp [put, inside]) F]
  have same : ∀ (U : Part → Answer) (V : R → Answer), F (put U V) = F (extendOn R fill V) :=
    fun U V => local_ _ _ fun d inside => by simp [put, extendOn, inside]
  simp only [same]
  exact Fintype.expect_const _

variable [Fintype Point] [DecidableEq Point] [Fintype Value]

/-- For a uniform table `T`, a value `P T` that reads `T` only on the set `A`, a map `g c` that is
injective on `R c` and maps `R c` into the complement of `A`, and a function `F c` that reads a
table only on `R c`: the expectation of `F (P T)` at the table `T ∘ g (P T)` is its expectation
at an independent uniform table. -/
theorem expect_graft (P : (Point → Answer) → Value) (A : Set Point)
    (reads : ∀ T T' : Point → Answer, (∀ x ∈ A, T x = T' x) → P T = P T')
    (g : Value → Part → Point) (R : Value → Set Part)
    (injective : ∀ c, Set.InjOn (g c) (R c)) (outside : ∀ c, ∀ d ∈ R c, g c d ∉ A)
    (F : Value → (Part → Answer) → ℝ)
    (local_ : ∀ c (U U' : Part → Answer), (∀ d ∈ R c, U d = U' d) → F c U = F c U') :
    𝔼 T : Point → Answer, F (P T) (fun d => T (g (P T) d)) =
      𝔼 T : Point → Answer, 𝔼 U : Part → Answer, F (P T) U := by
  obtain ⟨fill⟩ := (inferInstance : Nonempty Answer)
  have each : ∀ c, 𝔼 T : Point → Answer,
      (if P T = c then F c (fun d => T (g c d)) else 0) =
      𝔼 T : Point → Answer, (if P T = c then 𝔼 U : Part → Answer, F c U else 0) := by
    intro c
    have kept : ∀ T (V : R c → Answer), P (overlayOn (R c) (g c) T V) = P T := fun T V =>
      reads _ _ fun x inside => overlayOn_outside T V fun d at_ =>
        outside c d d.2 (at_ ▸ inside)
    have reading : ∀ T : Point → Answer, F c (fun d => T (g c d)) =
        F c (extendOn (R c) fill fun r => T (g c r)) := fun T =>
      local_ c _ _ fun d inside => by simp [extendOn, inside]
    rw [expect_lens (fun T (r : R c) => T (g c r)) (overlayOn (R c) (g c))
      (fun T V => funext fun r => overlayOn_at (injective c) T V r)
      (fun T => funext fun x => by
        by_cases found : ∃ d : R c, g c d = x
        · obtain ⟨d, rfl⟩ := found
          exact overlayOn_at (injective c) T _ d
        · exact overlayOn_outside T _ fun d at_ => found ⟨d, at_⟩)
      (fun T V V' => funext fun x => by
        by_cases found : ∃ d : R c, g c d = x
        · obtain ⟨d, rfl⟩ := found
          rw [overlayOn_at (injective c), overlayOn_at (injective c)]
        · have away : ∀ d : R c, g c d ≠ x := fun d at_ => found ⟨d, at_⟩
          rw [overlayOn_outside _ _ away, overlayOn_outside _ _ away,
            overlayOn_outside _ _ away])]
    refine Finset.expect_congr rfl fun T _ => ?_
    rw [expect_extendOn (R c) fill (F c) (local_ c)]
    by_cases at_ : P T = c
    · simp only [kept, at_, ↓reduceIte, reading]
      refine Finset.expect_congr rfl fun V _ => ?_
      rw [show (fun r : R c => overlayOn (R c) (g c) T V (g c r)) = V from
        funext fun r => overlayOn_at (injective c) T V r]
    · simp only [kept, at_, ↓reduceIte, Finset.expect_const_zero]
  calc 𝔼 T : Point → Answer, F (P T) (fun d => T (g (P T) d))
      = 𝔼 T : Point → Answer, ∑ c, (if P T = c then F c (fun d => T (g c d)) else 0) := by
        refine Finset.expect_congr rfl fun T _ => ?_
        rw [Finset.sum_ite_eq]
        simp only [Finset.mem_univ, ↓reduceIte]
    _ = ∑ c, 𝔼 T : Point → Answer, (if P T = c then F c (fun d => T (g c d)) else 0) :=
        Finset.expect_sum_comm _ _ _
    _ = ∑ c, 𝔼 T : Point → Answer, (if P T = c then 𝔼 U : Part → Answer, F c U else 0) :=
        Finset.sum_congr rfl fun c _ => each c
    _ = 𝔼 T : Point → Answer, 𝔼 U : Part → Answer, F (P T) U := by
        rw [← Finset.expect_sum_comm]
        refine Finset.expect_congr rfl fun T _ => ?_
        rw [Finset.sum_ite_eq]
        simp only [Finset.mem_univ, ↓reduceIte]

end Graft

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
