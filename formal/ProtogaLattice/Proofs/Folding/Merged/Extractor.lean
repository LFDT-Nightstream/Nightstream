import ProtogaLattice.Spec.Folding.V1.Step
import ProtogaLattice.Proofs.Folding.SlackFold.Count
import ProtogaLattice.Proofs.Security.Oracle.Collision
import Mathlib.Tactic.FieldSimp
import Mathlib.Algebra.Order.Field.Basic

/-!
# The binding route's extractor for a step whose accepted outputs are affine openings

DR-002's binding route for a step at `k = 1` given by any acceptance predicate `Acc` on the tuples
`(τ, δ, α, c) ∈ G × C × C × C` and a `StepProver` `P` whose output at a tuple is `stepOut1 P`.
v1's step, DR-027's (`Proofs.Folding.Stack.Bind`), reads `StackStepAccepts`, whose fold's rows depend
on the path. The proofs read only two facts about the step, which are hypotheses here:

* `haff`: every accepted output opens `cm_0 + c cm_1` with norm at most `γ`, the commitments
  `cms` the same on every path;
* `hcount`: for every opening `o` of `cms` that is not valid (`Valid`), at most `bc` accepted
  tuples are on `o`'s line, with `|G||C|² ≤ bc`.

* `stepTuples`, `card_filter_stepTuples_le`, `exists_pair_of_card_lt`: the tuples
  `G × C × C × C`, counted by triples. `card_ones_eq`: the ones of the acceptance matrix on
  `(G × C × C) × C` are the accepted tuples.
* `stepOut1`, `OnLine`, `bindExtract`, `bindCollision`: a `StepProver`'s output at a tuple, the
  line of an opening `o = (w̄_0, w̄_1)`, the openings extracted from the outputs at `c ≠ c'`, and
  the collision against them, which is `0` exactly on their line (`bindCollision_eq_zero_iff`).
  `bindCount` and `bindError`: the binding route's count and its fraction (`bindCount_div`).
  `StepTreeLeaf`: the leaves `(τ, δ, α, c)` of a step's tree, `τ ∈ Γ`, `δ ∈ Sδ τ`, `α ∈ Sα τ δ`
  and `c ∈ Sc τ δ α`.
* `aff_collision_spec`, `mulVec_affExtract`: the collision of an accepted tuple against openings
  extracted from two accepted values of `c` is `0` or a solution of `MSIS_{6Tγ}`, and the openings
  open `cms` (`rewindCollision_one_spec`, `mulVec_rewindExtract`).
* `aff_bind_extract`: the binding route's finite searches.
* `aff_bind_extractor`, `aff_bind_extractor_frac`, `aff_bind_extractor_any`: the expected-time
  extractor (ACK21's collision game, then a capped search), its probabilities with
  `Δ = ε − bc/|X|`, and its cost for every prover.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

/-! ## Counting over the challenge tuples -/

section Counting

variable {α β : Type*}

/-- The challenge tuples `(ρ, δ, α, c) ∈ G × C × C × C` of the step at `k = 1`. -/
def stepTuples (G : Finset α) (C : Finset β) : Finset (α × β × β × β) :=
  G ×ˢ C ×ˢ C ×ˢ C

theorem card_stepTuples (G : Finset α) (C : Finset β) :
    #(stepTuples G C) = #G * #C ^ 3 := by
  simp only [stepTuples, card_product]
  ring

/-- The tuples where `p` holds, by triples: at most `d` per triple `(ρ, δ, a)`, or all `|C|` on
the triples with more than `d`. -/
theorem card_filter_stepTuples_le (G : Finset α) (C : Finset β) (p : α × β × β × β → Prop)
    [DecidablePred p] (d : ℕ) :
    #{x ∈ stepTuples G C | p x} ≤
      d * #G * #C ^ 2 + #C * ∑ ρ ∈ G, ∑ δ ∈ C, #{a ∈ C | d < #{c ∈ C | p (ρ, δ, a, c)}} := by
  have hsplit : #{x ∈ stepTuples G C | p x} =
      ∑ ρ ∈ G, ∑ δ ∈ C, ∑ a ∈ C, #{c ∈ C | p (ρ, δ, a, c)} := by
    rw [stepTuples, card_filter_product]
    refine sum_congr rfl fun ρ _ => ?_
    rw [card_filter_product]
    refine sum_congr rfl fun δ _ => ?_
    rw [card_filter_product]
  rw [hsplit]
  calc ∑ ρ ∈ G, ∑ δ ∈ C, ∑ a ∈ C, #{c ∈ C | p (ρ, δ, a, c)}
      ≤ ∑ ρ ∈ G, ∑ δ ∈ C, (#{a ∈ C | d < #{c ∈ C | p (ρ, δ, a, c)}} * #C + #C * d) :=
        sum_le_sum fun ρ _ => sum_le_sum fun δ _ =>
          sum_le_card_filter_mul_add C _ _ (fun _ _ _ => card_filter_le _ _)
            fun _ _ h => le_of_not_gt h
    _ = d * #G * #C ^ 2 + #C * ∑ ρ ∈ G, ∑ δ ∈ C, #{a ∈ C | d < #{c ∈ C | p (ρ, δ, a, c)}} := by
        simp only [sum_add_distrib, sum_const, smul_eq_mul, ← sum_mul]
        ring

/-- If more than `|G||C|²` tuples satisfy `p`, some triple has two values of `c` that do. -/
theorem exists_pair_of_card_lt (G : Finset α) (C : Finset β) (p : α × β × β × β → Prop)
    [DecidablePred p] (h : #G * #C ^ 2 < #{x ∈ stepTuples G C | p x}) :
    ∃ ρ ∈ G, ∃ δ ∈ C, ∃ a ∈ C, ∃ c ∈ C, ∃ c' ∈ C, c ≠ c' ∧ p (ρ, δ, a, c) ∧ p (ρ, δ, a, c') := by
  by_contra hno
  have hzero : ∀ ρ ∈ G, ∀ δ ∈ C, #{a ∈ C | 1 < #{c ∈ C | p (ρ, δ, a, c)}} = 0 :=
    fun ρ hρ δ hδ => Finset.card_eq_zero.mpr (filter_eq_empty_iff.mpr fun a ha h1 => hno (by
      obtain ⟨c, hc, c', hc', hne⟩ := one_lt_card.mp h1
      rw [mem_filter] at hc hc'
      exact ⟨ρ, hρ, δ, hδ, a, ha, c, hc.1, c', hc'.1, hne, hc.2, hc'.2⟩))
  have hle := card_filter_stepTuples_le G C p 1
  rw [Finset.sum_eq_zero fun ρ hρ => Finset.sum_eq_zero fun δ hδ => hzero ρ hρ δ hδ] at hle
  simp only [one_mul, mul_zero, add_zero] at hle
  omega

end Counting

/-! ## The openings and collisions of a step at `k = 1` -/

section Openings

variable {R : Type*} [CommRing R] {N : NormModel R} {κ m mRP nRP nG t : ℕ}
  {A : Matrix (Fin κ) (Fin m) R} {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R}
  {Tgt : (Fin κ → R) → (Fin m → R) → Prop} {Path Prover : Type*}

/-- The output witness at `x = (ρ, δ, α, c)`. -/
def stepOut1 (P : StepProver R m t 1 Path Prover) (x : Path × R × R × R) : Fin m → R :=
  ((P.fold fun _ => x.1).out x.2.1 x.2.2.1 fun _ => x.2.2.2).w

/-- The output at `x = (ρ, δ, α, c)` is on the line of the opening `o = (w̄_0, w̄_1)`:
`w*(x) = w̄_0 + c w̄_1`. -/
def OnLine (P : StepProver R m t 1 Path Prover) (o : Fin (1 + 1) → Fin m → R)
    (x : Path × R × R × R) : Prop :=
  stepOut1 P x = o 0 + x.2.2.2 • o 1

/-- The openings extracted at `(ρ_0, δ_0, α_0)` from the outputs at `c ≠ c'`:
`w̄_1 = (c − c')⁻¹ (w*(c) − w*(c'))` and `w̄_0 = w*(c) − c w̄_1`. -/
noncomputable def bindExtract (P : StepProver R m t 1 Path Prover) (ρ₀ : Path) (δ₀ α₀ c c' : R) :
    Fin (1 + 1) → Fin m → R :=
  hfoldExtract (P.fold fun _ => ρ₀) δ₀ α₀ (fun _ => c) fun _ => c'

/-- The binding break at the tuple `x` against `bindExtract P ρ_0 δ_0 α_0 c c'`:
`(c − c')(w*(x) − w̄_0 − c_x w̄_1)`. -/
noncomputable def bindCollision (P : StepProver R m t 1 Path Prover) (ρ₀ : Path)
    (δ₀ α₀ c c' : R) (x : Path × R × R × R) : Fin m → R :=
  stepCollision P (fun _ => ρ₀) δ₀ α₀ (fun _ => c) (fun _ => c') (fun _ => x.1) x.2.1 x.2.2.1
    fun _ => x.2.2.2

/-- The count of the binding route: `d|G||C|² + |C|((n' − 1 + t)|C||G| + E|C|²)`. -/
def bindCount (d rows t E g c : ℕ) : ℕ :=
  d * g * c ^ 2 + c * ((rows - 1 + t) * c * g + E * c ^ 2)

/-- The binding route's knowledge error `ε_bind = (d + n' − 1 + t)/|C| + E/|G|`. -/
def bindError (d rows t E g c : ℕ) : ℚ :=
  ((d + (rows - 1) + t : ℕ) : ℚ) / c + (E : ℚ) / g

theorem bindCount_div {d rows t E g c : ℕ} (hg : 0 < g) (hc : 0 < c) :
    (bindCount d rows t E g c : ℚ) / (g * c ^ 3) = bindError d rows t E g c := by
  have hg' : (g : ℚ) ≠ 0 := by exact_mod_cast hg.ne'
  have hc' : (c : ℚ) ≠ 0 := by exact_mod_cast hc.ne'
  simp only [bindCount, bindError]
  push_cast
  field_simp
  ring

/-- The collision against the extracted openings vanishes exactly when the output is on their
line. -/
theorem bindCollision_eq_zero_iff {P : StepProver R m t 1 Path Prover} {ρ₀ : Path}
    {δ₀ α₀ c c' : R} (hz : IsUnit (c - c')) (x : Path × R × R × R) :
    bindCollision P ρ₀ δ₀ α₀ c c' x = 0 ↔ OnLine P (bindExtract P ρ₀ δ₀ α₀ c c') x := by
  rw [bindCollision, stepCollision, rewindCollision_eq_zero_iff fun _ => hz, Fin.sum_univ_one]
  exact Iff.rfl

/-- The leaves of a step's tree: `ρ ∈ Γ`, `δ ∈ Sδ ρ`, `α ∈ Sα ρ δ` and `c ∈ Sc ρ δ α`. -/
def StepTreeLeaf (Γ : Set Path) (Sδ : Path → Finset R) (Sα : Path → R → Finset R)
    (Sc : Path → R → R → Finset R) (x : Path × R × R × R) : Prop :=
  x.1 ∈ Γ ∧ x.2.1 ∈ Sδ x.1 ∧ x.2.2.1 ∈ Sα x.1 x.2.1 ∧ x.2.2.2 ∈ Sc x.1 x.2.1 x.2.2.1

end Openings

/-! ## The extractor -/

open Fintype

universe uR uP uQ

variable {R : Type uR} [CommRing R] {N : NormModel R} {κ m t : ℕ} {A : Matrix (Fin κ) (Fin m) R}
  {Path : Type uP} {Prover : Type uQ}

omit [CommRing R] in
/-- The ones of the acceptance matrix are the accepted tuples. -/
theorem card_ones_eq {G : Finset Path} {C : Finset R} (p : Path × R × R × R → Prop)
    [DecidablePred p] :
    #{q ∈ (G ×ˢ C ×ˢ C) ×ˢ C | p (q.1.1, q.1.2.1, q.1.2.2, q.2)} = #{x ∈ stepTuples G C | p x} := by
  refine card_nbij' (fun q => (q.1.1, q.1.2.1, q.1.2.2, q.2)) (fun x => ((x.1, x.2.1, x.2.2.1), x.2.2.2))
    (fun q hq => ?_) (fun x hx => ?_) (fun q _ => rfl) (fun x _ => rfl)
  · simp only [mem_coe, mem_filter, mem_product, stepTuples] at hq ⊢
    exact ⟨⟨hq.1.1.1, hq.1.1.2.1, hq.1.1.2.2, hq.1.2⟩, hq.2⟩
  · simp only [mem_coe, mem_filter, mem_product, stepTuples] at hx ⊢
    exact ⟨⟨⟨hx.1.1, hx.1.2.1, hx.1.2.2.1⟩, hx.1.2.2.2⟩, hx.2⟩

/-- The collision of an accepted tuple against the openings extracted from two accepted values
`c ≠ c'` of `C` at one `(τ, δ, α)` is `0` or a solution of `MSIS_{6Tγ}`. -/
theorem aff_collision_spec (Ch : ChallengeSet N) {P : StepProver R m t 1 Path Prover}
    {Acc : Path × R × R × R → Prop} {cms : Fin (1 + 1) → Fin κ → R} {γ : ℕ}
    (haff : ∀ x, Acc x → IsAffOpening N A γ cms (fun _ => x.2.2.2) (stepOut1 P x)) {ρ₀ : Path}
    {δ₀ α₀ c c' : R} (hc : c ∈ Ch.C) (hc' : c' ∈ Ch.C) (hne : c ≠ c') (h₁ : Acc (ρ₀, δ₀, α₀, c))
    (h₂ : Acc (ρ₀, δ₀, α₀, c')) {x : Path × R × R × R} (hx : x.2.2.2 ∈ Ch.C) (hxacc : Acc x) :
    bindCollision P ρ₀ δ₀ α₀ c c' x = 0 ∨
      IsMSISSolution N A (6 * Ch.T * γ) (bindCollision P ρ₀ δ₀ α₀ c c' x) :=
  rewindCollision_one_spec (w := fun c => ((P.fold fun _ => ρ₀).out δ₀ α₀ c).w)
    (c := fun _ => c) (c' := fun _ => c') (c'' := fun _ => x.2.2.2) Ch hc hc' hx hne
    (haff _ h₁) (haff _ h₂) (haff _ hxacc)

/-- The openings extracted from two accepted values `c ≠ c'` open the commitments. -/
theorem mulVec_affExtract {P : StepProver R m t 1 Path Prover} {Acc : Path × R × R × R → Prop}
    {cms : Fin (1 + 1) → Fin κ → R} {γ : ℕ}
    (haff : ∀ x, Acc x → IsAffOpening N A γ cms (fun _ => x.2.2.2) (stepOut1 P x)) {ρ : Path}
    {δ α c c' : R} (hz : IsUnit (c - c')) (h₁ : Acc (ρ, δ, α, c)) (h₂ : Acc (ρ, δ, α, c')) :
    A *ᵥ bindExtract P ρ δ α c c' 0 = cms 0 ∧ A *ᵥ bindExtract P ρ δ α c c' 1 = cms 1 := by
  have hwj : ∀ j, IsAffOpening N A γ cms (Function.update (fun _ => c) j ((fun _ => c') j))
      ((P.fold fun _ => ρ).out δ α (Function.update (fun _ => c) j ((fun _ => c') j))).w :=
    fun j => by
      simp only [update_const_fin_one]
      exact haff _ h₂
  have h := mulVec_rewindExtract (w := fun c => ((P.fold fun _ => ρ).out δ α c).w)
    (fun _ => hz) (haff _ h₁) hwj
  exact ⟨h 0, h 1⟩

open Classical in
/-- The binding route's extraction by finite searches, for any step whose
accepted outputs are affine openings of `cms` and whose invalid openings carry at most `bc`
accepted tuples on their lines. If more than `bc` tuples are accepted:

1. some `(ρ_0, δ_0, α_0)` has two accepted values `c ≠ c'`;
2. for every such pair, the collision of every accepted tuple against `bindExtract P ρ_0 δ_0 α_0 c c'`
   is `0` or a solution of `MSIS_{6Tγ}`;
3. if every collision is `0`, the extracted openings are valid;
4. if they are not valid, at least `#accepted − bc` accepted tuples have a nonzero collision. -/
theorem aff_bind_extract (Ch : ChallengeSet N) {G : Finset Path}
    (P : StepProver R m t 1 Path Prover) {Acc : Path × R × R × R → Prop}
    {cms : Fin (1 + 1) → Fin κ → R} {γ : ℕ}
    (haff : ∀ x, Acc x → IsAffOpening N A γ cms (fun _ => x.2.2.2) (stepOut1 P x))
    {Valid : (Fin (1 + 1) → Fin m → R) → Prop} {bc : ℕ}
    (hcount : ∀ o : Fin (1 + 1) → Fin m → R, A *ᵥ o 0 = cms 0 → A *ᵥ o 1 = cms 1 → ¬ Valid o →
      #{x ∈ stepTuples G Ch.C | Acc x ∧ OnLine P o x} ≤ bc)
    (hpairs : #G * #Ch.C ^ 2 ≤ bc) (hgt : bc < #{x ∈ stepTuples G Ch.C | Acc x}) :
    (∃ ρ₀ ∈ G, ∃ δ₀ ∈ Ch.C, ∃ α₀ ∈ Ch.C, ∃ c ∈ Ch.C, ∃ c' ∈ Ch.C, c ≠ c' ∧
        Acc (ρ₀, δ₀, α₀, c) ∧ Acc (ρ₀, δ₀, α₀, c')) ∧
      ∀ (ρ₀ : Path) (δ₀ α₀ c c' : R), c ∈ Ch.C → c' ∈ Ch.C → c ≠ c' →
        Acc (ρ₀, δ₀, α₀, c) → Acc (ρ₀, δ₀, α₀, c') →
        (∀ x ∈ stepTuples G Ch.C, Acc x →
          bindCollision P ρ₀ δ₀ α₀ c c' x = 0 ∨
            IsMSISSolution N A (6 * Ch.T * γ) (bindCollision P ρ₀ δ₀ α₀ c c' x)) ∧
        ((∀ x ∈ stepTuples G Ch.C, Acc x → bindCollision P ρ₀ δ₀ α₀ c c' x = 0) →
          Valid (bindExtract P ρ₀ δ₀ α₀ c c')) ∧
        (¬ Valid (bindExtract P ρ₀ δ₀ α₀ c c') →
          #{x ∈ stepTuples G Ch.C | Acc x} - bc ≤
            #{x ∈ stepTuples G Ch.C | Acc x ∧ bindCollision P ρ₀ δ₀ α₀ c c' x ≠ 0}) := by
  have hmemC : ∀ x ∈ stepTuples G Ch.C, x.2.2.2 ∈ Ch.C := fun x hx => by
    simp only [stepTuples, mem_product] at hx
    exact hx.2.2.2
  refine ⟨exists_pair_of_card_lt G Ch.C _ (lt_of_le_of_lt hpairs hgt), fun ρ₀ δ₀ α₀ c c' hc hc'
    hne h₁ h₂ => ?_⟩
  have hz : IsUnit (c - c') := Ch.isUnit_sub _ hc _ hc' hne
  obtain ⟨ho0, ho1⟩ := mulVec_affExtract haff hz h₁ h₂
  have hcount' : ¬ Valid (bindExtract P ρ₀ δ₀ α₀ c c') →
      #{x ∈ stepTuples G Ch.C | Acc x ∧ OnLine P (bindExtract P ρ₀ δ₀ α₀ c c') x} ≤ bc :=
    fun hinv => hcount _ ho0 ho1 hinv
  refine ⟨fun x hx hxa => aff_collision_spec Ch haff hc hc' hne h₁ h₂ (hmemC x hx) hxa,
    fun hzero => ?_, fun hinv => ?_⟩
  · by_contra hinv
    refine absurd ((card_le_card fun x hx => ?_).trans (hcount' hinv)) (not_le.mpr hgt)
    rw [mem_filter] at hx ⊢
    exact ⟨hx.1, hx.2, (bindCollision_eq_zero_iff hz x).mp (hzero x hx.1 hx.2)⟩
  · have hsplit : #{x ∈ stepTuples G Ch.C | Acc x} ≤
        #{x ∈ stepTuples G Ch.C | Acc x ∧ OnLine P (bindExtract P ρ₀ δ₀ α₀ c c') x} +
        #{x ∈ stepTuples G Ch.C | Acc x ∧ bindCollision P ρ₀ δ₀ α₀ c c' x ≠ 0} := by
      refine (card_le_card fun x hx => ?_).trans (card_union_le _ _)
      rw [mem_filter] at hx
      rw [mem_union, mem_filter, mem_filter]
      by_cases h0 : bindCollision P ρ₀ δ₀ α₀ c c' x = 0
      · exact Or.inl ⟨hx.1, hx.2, (bindCollision_eq_zero_iff hz x).mp h0⟩
      · exact Or.inr ⟨hx.1, hx.2, h0⟩
    have := hcount' hinv
    omega

open Classical in
/-- The binding route's expected-time extractor for a step whose accepted
outputs are affine openings and whose invalid openings carry at most `bc` accepted tuples. With
more than `bc` accepted tuples, `acc` the accepted tuples, `K` the number of column orders and
`b = acc − bc`:

1. every coin on which the extractor wins gives valid openings or an `MSIS_{6Tγ}` solution among
   the search's samples;
2. it wins on at least `(acc − |G||C|²) K (|X|^M − (|X| − b)^M)` coins;
3. by ACK21 Lemma 4 (`sum_gameCost_le`), its numbers of prover calls sum to at most
   `2|Ω₁||X|^M + acc K M |X|^M`, and `b` times that sum is at most
   `2b|Ω₁||X|^M + acc K |X|^{M+1}`. -/
theorem aff_bind_extractor (Ch : ChallengeSet N) {G : Finset Path}
    (P : StepProver R m t 1 Path Prover) {Acc : Path × R × R × R → Prop}
    {cms : Fin (1 + 1) → Fin κ → R} {γ : ℕ}
    (haff : ∀ x, Acc x → IsAffOpening N A γ cms (fun _ => x.2.2.2) (stepOut1 P x))
    {Valid : (Fin (1 + 1) → Fin m → R) → Prop} {bc : ℕ}
    (hcount : ∀ o : Fin (1 + 1) → Fin m → R, A *ᵥ o 0 = cms 0 → A *ᵥ o 1 = cms 1 → ¬ Valid o →
      #{x ∈ stepTuples G Ch.C | Acc x ∧ OnLine P o x} ≤ bc)
    (hpairs : #G * #Ch.C ^ 2 ≤ bc) (M : ℕ) (hgt : bc < #{x ∈ stepTuples G Ch.C | Acc x}) :
    let H : Path × R × R → R → Prop := fun τ c => Acc (τ.1, τ.2.1, τ.2.2, c)
    let Ω₁ := gameCoins (G ×ˢ Ch.C ×ˢ Ch.C) Ch.C
    let X := stepTuples G Ch.C
    let Good : (Path × R × R) × R × (Fin #Ch.C → R) → Prop := fun ω₁ =>
      Valid (bindExtract P ω₁.1.1 ω₁.1.2.1 ω₁.1.2.2 ω₁.2.1 (gameSecond H ω₁))
    let Bad : (Path × R × R) × R × (Fin #Ch.C → R) → Path × R × R × R → Prop := fun ω₁ x =>
      Acc x ∧ bindCollision P ω₁.1.1 ω₁.1.2.1 ω₁.1.2.2 ω₁.2.1 (gameSecond H ω₁) x ≠ 0
    let acc := #{x ∈ X | Acc x}
    let b := acc - bc
    let Ω := Ω₁ ×ˢ piFinset fun _ : Fin M => X
    (∀ ω ∈ Ω, ExtractWins (GameWins H) Good Bad ω →
      Good ω.1 ∨ ∃ i, IsMSISSolution N A (6 * Ch.T * γ)
        (bindCollision P ω.1.1.1 ω.1.1.2.1 ω.1.1.2.2 ω.1.2.1 (gameSecond H ω.1) (ω.2 i))) ∧
      (acc - #G * #Ch.C ^ 2) * #(colOrders Ch.C) * (#X ^ M - (#X - b) ^ M) ≤
        #{ω ∈ Ω | ExtractWins (GameWins H) Good Bad ω} ∧
      ∑ ω ∈ Ω, extractCost (GameWins H) (gameCost H) Good Bad ω ≤
        2 * #Ω₁ * #X ^ M + acc * #(colOrders Ch.C) * (M * #X ^ M) ∧
      b * ∑ ω ∈ Ω, extractCost (GameWins H) (gameCost H) Good Bad ω ≤
        b * (2 * #Ω₁) * #X ^ M + acc * #(colOrders Ch.C) * #X ^ (M + 1) := by
  intro H Ω₁ X Good Bad acc b Ω
  have hcoins : ∀ ω₁ ∈ Ω₁, ω₁.1 ∈ G ×ˢ Ch.C ×ˢ Ch.C ∧ ω₁.2.1 ∈ Ch.C := fun ω₁ hω₁ => by
    simp only [Ω₁, gameCoins, mem_product] at hω₁
    exact ⟨mem_product.mpr ⟨hω₁.1.1, mem_product.mpr hω₁.1.2⟩, hω₁.2.1⟩
  have hpair : ∀ ω₁ ∈ Ω₁, GameWins H ω₁ →
      ω₁.2.1 ∈ Ch.C ∧ gameSecond H ω₁ ∈ Ch.C ∧ ω₁.2.1 ≠ gameSecond H ω₁ ∧
        Acc (ω₁.1.1, ω₁.1.2.1, ω₁.1.2.2, ω₁.2.1) ∧
        Acc (ω₁.1.1, ω₁.1.2.1, ω₁.1.2.2, gameSecond H ω₁) :=
    fun ω₁ hω₁ hw => by
      obtain ⟨h1, h2, h3⟩ := gameSecond_spec H hω₁ hw
      exact ⟨(hcoins ω₁ hω₁).2, h1, fun h => h2 h.symm, hw.1, h3⟩
  have hext := (aff_bind_extract Ch P haff hcount hpairs hgt).2
  have hb : ∀ ω₁ ∈ Ω₁, GameWins H ω₁ → ¬ Good ω₁ → b ≤ #{x ∈ X | Bad ω₁ x} :=
    fun ω₁ hω₁ hw hg => by
      obtain ⟨hc₁, hc₂, hne, h₁, h₂⟩ := hpair ω₁ hω₁ hw
      exact (hext _ _ _ _ _ hc₁ hc₂ hne h₁ h₂).2.2 hg
  have hones : #{q ∈ (G ×ˢ Ch.C ×ˢ Ch.C) ×ˢ Ch.C | H q.1 q.2} = acc :=
    card_ones_eq (C := Ch.C) (G := G) Acc
  have hT : #(G ×ˢ Ch.C ×ˢ Ch.C) = #G * #Ch.C ^ 2 := by
    rw [card_product, card_product, sq]
  have hWle : #{ω₁ ∈ Ω₁ | GameWins H ω₁} ≤ acc * #(colOrders Ch.C) := by
    have h := card_gameWins_le H (G ×ˢ Ch.C ×ˢ Ch.C) Ch.C
    rwa [hones] at h
  have hWge : acc * #(colOrders Ch.C) ≤
      #{ω₁ ∈ Ω₁ | GameWins H ω₁} + #G * #Ch.C ^ 2 * #(colOrders Ch.C) := by
    have h := card_gameWins_ge H (G ×ˢ Ch.C ×ˢ Ch.C) Ch.C
    rwa [hones, hT] at h
  have hcost₁ := sum_gameCost_le H (G ×ˢ Ch.C ×ˢ Ch.C) Ch.C
  refine ⟨fun ω hω hwin => ?_, ?_, ?_, ?_⟩
  · rcases hwin.2 with hg | ⟨i, hi⟩
    · exact Or.inl hg
    · refine Or.inr ⟨i, ?_⟩
      have hω₁ : ω.1 ∈ Ω₁ := (mem_product.mp hω).1
      have hxi : ω.2 i ∈ X := mem_piFinset.mp (mem_product.mp hω).2 i
      obtain ⟨hc₁, hc₂, hne, h₁, h₂⟩ := hpair ω.1 hω₁ hwin.1
      have hxC : (ω.2 i).2.2.2 ∈ Ch.C := by
        simp only [X, stepTuples, mem_product] at hxi
        exact hxi.2.2.2
      rcases aff_collision_spec Ch haff hc₁ hc₂ hne h₁ h₂ hxC hi.1 with h | h
      · exact absurd h hi.2
      · exact h
  · have hsucc := card_extractWins_ge (GameWins H) Good Bad Ω₁ X M b hb
    have h1 : (acc - #G * #Ch.C ^ 2) * #(colOrders Ch.C) ≤ #{ω₁ ∈ Ω₁ | GameWins H ω₁} := by
      rw [Nat.sub_mul]
      exact tsub_le_iff_right.mpr hWge
    calc (acc - #G * #Ch.C ^ 2) * #(colOrders Ch.C) * (#X ^ M - (#X - b) ^ M)
        ≤ #{ω₁ ∈ Ω₁ | GameWins H ω₁} * (#X ^ M - (#X - b) ^ M) := Nat.mul_le_mul_right _ h1
      _ = #{ω₁ ∈ Ω₁ | GameWins H ω₁} * #X ^ M - #{ω₁ ∈ Ω₁ | GameWins H ω₁} * (#X - b) ^ M :=
          Nat.mul_sub _ _ _
      _ ≤ _ := tsub_le_iff_right.mpr hsucc
  · refine (sum_extractCost_le (GameWins H) (gameCost H) Good Bad Ω₁ X M).trans ?_
    exact Nat.add_le_add (Nat.mul_le_mul_right _ hcost₁) (Nat.mul_le_mul_right _ hWle)
  · refine (mul_sum_extractCost_le (GameWins H) (gameCost H) Good Bad Ω₁ X M b hb).trans ?_
    exact Nat.add_le_add (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ hcost₁))
      (Nat.mul_le_mul_right _ hWle)

open Classical in
/-- `aff_bind_extractor` in probabilities. With `ε` the accepted fraction of the tuples
`X = G × C × C × C` and `Δ = ε − bc/|X|`, the coins `Ω` uniform:

1. every win outputs valid openings or an `MSIS_{6Tγ}` solution;
2. the extractor wins with probability at least `(ε − 1/|C|)(1 − (1 − Δ)^M)`;
3. by ACK21 Lemma 4 it makes an expected number of at most `2 + εM` prover calls, and at most
   `2 + ε/Δ`. -/
theorem aff_bind_extractor_frac (Ch : ChallengeSet N) {G : Finset Path}
    (P : StepProver R m t 1 Path Prover) {Acc : Path × R × R × R → Prop}
    {cms : Fin (1 + 1) → Fin κ → R} {γ : ℕ}
    (haff : ∀ x, Acc x → IsAffOpening N A γ cms (fun _ => x.2.2.2) (stepOut1 P x))
    {Valid : (Fin (1 + 1) → Fin m → R) → Prop} {bc : ℕ}
    (hcount : ∀ o : Fin (1 + 1) → Fin m → R, A *ᵥ o 0 = cms 0 → A *ᵥ o 1 = cms 1 → ¬ Valid o →
      #{x ∈ stepTuples G Ch.C | Acc x ∧ OnLine P o x} ≤ bc)
    (hpairs : #G * #Ch.C ^ 2 ≤ bc) (M : ℕ) (hgt : bc < #{x ∈ stepTuples G Ch.C | Acc x}) :
    let H : Path × R × R → R → Prop := fun τ c => Acc (τ.1, τ.2.1, τ.2.2, c)
    let Ω₁ := gameCoins (G ×ˢ Ch.C ×ˢ Ch.C) Ch.C
    let X := stepTuples G Ch.C
    let Good : (Path × R × R) × R × (Fin #Ch.C → R) → Prop := fun ω₁ =>
      Valid (bindExtract P ω₁.1.1 ω₁.1.2.1 ω₁.1.2.2 ω₁.2.1 (gameSecond H ω₁))
    let Bad : (Path × R × R) × R × (Fin #Ch.C → R) → Path × R × R × R → Prop := fun ω₁ x =>
      Acc x ∧ bindCollision P ω₁.1.1 ω₁.1.2.1 ω₁.1.2.2 ω₁.2.1 (gameSecond H ω₁) x ≠ 0
    let Ω := Ω₁ ×ˢ piFinset fun _ : Fin M => X
    let ε : ℚ := (#{x ∈ X | Acc x} : ℚ) / #X
    let Δ : ℚ := ε - (bc : ℚ) / #X
    (∀ ω ∈ Ω, ExtractWins (GameWins H) Good Bad ω →
      Good ω.1 ∨ ∃ i, IsMSISSolution N A (6 * Ch.T * γ)
        (bindCollision P ω.1.1.1 ω.1.1.2.1 ω.1.1.2.2 ω.1.2.1 (gameSecond H ω.1) (ω.2 i))) ∧
      (ε - 1 / #Ch.C) * (1 - (1 - Δ) ^ M) ≤
        (#{ω ∈ Ω | ExtractWins (GameWins H) Good Bad ω} : ℚ) / #Ω ∧
      ((∑ ω ∈ Ω, extractCost (GameWins H) (gameCost H) Good Bad ω : ℕ) : ℚ) / #Ω ≤
        2 + ε * M ∧
      ((∑ ω ∈ Ω, extractCost (GameWins H) (gameCost H) Good Bad ω : ℕ) : ℚ) / #Ω ≤ 2 + ε / Δ := by
  intro H Ω₁ X Good Bad Ω ε Δ
  obtain ⟨hout, hsucc, hcost, hcostb⟩ :=
    aff_bind_extractor Ch P haff hcount hpairs M hgt
  set acc := #{x ∈ X | Acc x} with hacc_def
  set K := #(colOrders Ch.C)
  set W' := #{ω ∈ Ω | ExtractWins (GameWins H) Good Bad ω}
  set S := ∑ ω ∈ Ω, extractCost (GameWins H) (gameCost H) Good Bad ω
  have hX : #X = #G * #Ch.C ^ 3 := card_stepTuples G Ch.C
  have haccX : acc ≤ #X := card_filter_le _ _
  have hXpos : 0 < #X := by omega
  have hGC : 0 < #G ∧ 0 < #Ch.C := by
    rw [hX] at hXpos
    exact ⟨Nat.pos_of_mul_pos_right hXpos, Nat.pos_of_ne_zero fun h => by simp [h] at hXpos⟩
  have hK : 0 < K := card_pos.mpr (colOrders_nonempty Ch.C)
  have hΩ₁ : #Ω₁ = #X * K := by
    rw [card_gameCoins, card_product, card_product, hX]
    ring
  have hΩ : #Ω = #Ω₁ * #X ^ M := by
    rw [card_product, card_piFinset, prod_const, card_univ, Fintype.card_fin]
  have hXq : (0 : ℚ) < #X := by exact_mod_cast hXpos
  have hKq : (0 : ℚ) < K := by exact_mod_cast hK
  have hΩq : (0 : ℚ) < #Ω := by
    rw [hΩ, hΩ₁]
    push_cast
    positivity
  have hb : (↑(acc - bc) : ℚ) = acc - bc := Nat.cast_sub hgt.le
  have hΔ : Δ = ((acc - bc : ℕ) : ℚ) / #X := by
    show (acc : ℚ) / #X - (bc : ℚ) / #X = _
    rw [hb, sub_div]
  have hbX : acc - bc ≤ #X := (Nat.sub_le _ _).trans haccX
  refine ⟨hout, ?_, ?_, ?_⟩
  · have hΔ1 : 0 ≤ 1 - Δ := by
      rw [hΔ, sub_nonneg, div_le_one hXq]
      exact_mod_cast hbX
    have hΔ0 : 1 - Δ ≤ 1 := by
      rw [hΔ, sub_le_self_iff]
      positivity
    have hpow : 0 ≤ 1 - (1 - Δ) ^ M := sub_nonneg.mpr (pow_le_one₀ hΔ1 hΔ0)
    by_cases hlow : ε - 1 / #Ch.C ≤ 0
    · exact (mul_nonpos_of_nonpos_of_nonneg hlow hpow).trans (by positivity)
    · push Not at hlow
      have hT : #G * #Ch.C ^ 2 ≤ acc := by
        have hlow' : (1 : ℚ) / #Ch.C < (acc : ℚ) / #X := by linarith
        have hCq : (0 : ℚ) < #Ch.C := by exact_mod_cast hGC.2
        rw [div_lt_div_iff₀ hCq hXq, one_mul, hX] at hlow'
        push_cast at hlow'
        have : ((#G * #Ch.C ^ 2 : ℕ) : ℚ) * #Ch.C < (acc : ℚ) * #Ch.C := by
          push_cast
          nlinarith
        exact_mod_cast (lt_of_mul_lt_mul_right this (Nat.cast_nonneg _)).le
      have hpowle : (#X - (acc - bc)) ^ M ≤ #X ^ M := Nat.pow_le_pow_left (Nat.sub_le _ _) M
      have hsuccq : ((acc - #G * #Ch.C ^ 2 : ℕ) : ℚ) * K *
          ((#X ^ M - (#X - (acc - bc)) ^ M : ℕ) : ℚ) ≤ W' := by exact_mod_cast hsucc
      rw [Nat.cast_sub hT, Nat.cast_sub hpowle, Nat.cast_pow, Nat.cast_pow,
        Nat.cast_sub hbX] at hsuccq
      rw [le_div_iff₀ hΩq, hΩ, hΩ₁]
      have hε : ε - 1 / #Ch.C = ((acc : ℚ) - #G * #Ch.C ^ 2) / #X := by
        show (acc : ℚ) / #X - 1 / #Ch.C = _
        have hCq : (0 : ℚ) < #Ch.C := by exact_mod_cast hGC.2
        have hGq : (0 : ℚ) < #G := by exact_mod_cast hGC.1
        rw [hX]
        push_cast
        field_simp
      have h1Δ : 1 - Δ = ((#X : ℚ) - (acc - bc : ℕ)) / #X := by
        rw [hΔ]
        field_simp
      rw [hε, h1Δ, div_pow, Nat.cast_sub hgt.le]
      push_cast
      rw [Nat.cast_sub hgt.le] at hsuccq
      push_cast at hsuccq
      have hXM : (0 : ℚ) < (#X : ℚ) ^ M := by positivity
      calc ((acc : ℚ) - #G * #Ch.C ^ 2) / #X * (1 - ((#X : ℚ) - (acc - bc)) ^ M / (#X : ℚ) ^ M) *
            ((#X : ℚ) * K * (#X : ℚ) ^ M)
          = ((acc : ℚ) - #G * #Ch.C ^ 2) * K * ((#X : ℚ) ^ M - ((#X : ℚ) - (acc - bc)) ^ M) := by
            field_simp
        _ ≤ (W' : ℚ) := hsuccq
  · rw [div_le_iff₀ hΩq, hΩ, hΩ₁]
    have hcostq : (S : ℚ) ≤ 2 * (#X * K) * #X ^ M + acc * K * (M * #X ^ M) := by
      have := hcost
      rw [hΩ₁] at this
      exact_mod_cast this
    calc (S : ℚ) ≤ 2 * (#X * K) * #X ^ M + acc * K * (M * #X ^ M) := hcostq
      _ = (2 + (acc : ℚ) / #X * M) * ↑(#X * K * #X ^ M) := by
        push_cast
        field_simp
  · have hbpos : 0 < acc - bc := Nat.sub_pos_of_lt hgt
    have hbq : (0 : ℚ) < (acc - bc : ℕ) := by exact_mod_cast hbpos
    rw [div_le_iff₀ hΩq, hΩ, hΩ₁, hΔ]
    have hcostq : ((acc - bc : ℕ) : ℚ) * S ≤
        ((acc - bc : ℕ) : ℚ) * (2 * (#X * K)) * #X ^ M + acc * K * #X ^ (M + 1) := by
      have := hcostb
      rw [hΩ₁] at this
      exact_mod_cast this
    have hε0 : ε = (acc : ℚ) / #X := rfl
    rw [hε0]
    refine le_of_mul_le_mul_left ?_ hbq
    calc ((acc - bc : ℕ) : ℚ) * S
        ≤ ((acc - bc : ℕ) : ℚ) * (2 * (#X * K)) * #X ^ M + acc * K * #X ^ (M + 1) := hcostq
      _ = ((acc - bc : ℕ) : ℚ) * ((2 + (acc : ℚ) / #X / (((acc - bc : ℕ) : ℚ) / #X)) *
            ↑(#X * K * #X ^ M)) := by
        push_cast
        field_simp
        ring

open Classical in
/-- The extractor for every prover, above the threshold or not: every win outputs valid openings
or an `MSIS_{6Tγ}` solution, and by ACK21 Lemma 4 the expected number of prover calls is at most
`2 + εM`, with `ε` the accepted fraction. -/
theorem aff_bind_extractor_any (Ch : ChallengeSet N) {G : Finset Path}
    (P : StepProver R m t 1 Path Prover) {Acc : Path × R × R × R → Prop}
    {cms : Fin (1 + 1) → Fin κ → R} {γ : ℕ}
    (haff : ∀ x, Acc x → IsAffOpening N A γ cms (fun _ => x.2.2.2) (stepOut1 P x))
    {Valid : (Fin (1 + 1) → Fin m → R) → Prop} (M : ℕ) :
    let H : Path × R × R → R → Prop := fun τ c => Acc (τ.1, τ.2.1, τ.2.2, c)
    let Ω₁ := gameCoins (G ×ˢ Ch.C ×ˢ Ch.C) Ch.C
    let X := stepTuples G Ch.C
    let Good : (Path × R × R) × R × (Fin #Ch.C → R) → Prop := fun ω₁ =>
      Valid (bindExtract P ω₁.1.1 ω₁.1.2.1 ω₁.1.2.2 ω₁.2.1 (gameSecond H ω₁))
    let Bad : (Path × R × R) × R × (Fin #Ch.C → R) → Path × R × R × R → Prop := fun ω₁ x =>
      Acc x ∧ bindCollision P ω₁.1.1 ω₁.1.2.1 ω₁.1.2.2 ω₁.2.1 (gameSecond H ω₁) x ≠ 0
    let Ω := Ω₁ ×ˢ piFinset fun _ : Fin M => X
    let ε : ℚ := (#{x ∈ X | Acc x} : ℚ) / #X
    (∀ ω ∈ Ω, ExtractWins (GameWins H) Good Bad ω →
      Good ω.1 ∨ ∃ i, IsMSISSolution N A (6 * Ch.T * γ)
        (bindCollision P ω.1.1.1 ω.1.1.2.1 ω.1.1.2.2 ω.1.2.1 (gameSecond H ω.1) (ω.2 i))) ∧
      ((∑ ω ∈ Ω, extractCost (GameWins H) (gameCost H) Good Bad ω : ℕ) : ℚ) / #Ω ≤
        2 + ε * M := by
  intro H Ω₁ X Good Bad Ω ε
  set acc := #{x ∈ X | Acc x}
  set K := #(colOrders Ch.C)
  set S := ∑ ω ∈ Ω, extractCost (GameWins H) (gameCost H) Good Bad ω
  have hcoins : ∀ ω₁ ∈ Ω₁, ω₁.2.1 ∈ Ch.C := fun ω₁ hω₁ => by
    simp only [Ω₁, gameCoins, mem_product] at hω₁
    exact hω₁.2.1
  refine ⟨fun ω hω hwin => ?_, ?_⟩
  · rcases hwin.2 with hg | ⟨i, hi⟩
    · exact Or.inl hg
    · refine Or.inr ⟨i, ?_⟩
      have hω₁ : ω.1 ∈ Ω₁ := (mem_product.mp hω).1
      have hxi : ω.2 i ∈ X := mem_piFinset.mp (mem_product.mp hω).2 i
      obtain ⟨h1, h2, h3⟩ := gameSecond_spec H hω₁ hwin.1
      have hxC : (ω.2 i).2.2.2 ∈ Ch.C := by
        simp only [X, stepTuples, mem_product] at hxi
        exact hxi.2.2.2
      rcases aff_collision_spec Ch haff (hcoins _ hω₁) h1 (fun h => h2 h.symm) hwin.1.1 h3 hxC
          hi.1 with h | h
      · exact absurd h hi.2
      · exact h
  · have hones : #{q ∈ (G ×ˢ Ch.C ×ˢ Ch.C) ×ˢ Ch.C | H q.1 q.2} = acc :=
      card_ones_eq (C := Ch.C) (G := G) Acc
    have hWle : #{ω₁ ∈ Ω₁ | GameWins H ω₁} ≤ acc * K := by
      have h := card_gameWins_le H (G ×ˢ Ch.C ×ˢ Ch.C) Ch.C
      rwa [hones] at h
    have hcost₁ := sum_gameCost_le H (G ×ˢ Ch.C ×ˢ Ch.C) Ch.C
    have hcost : S ≤ 2 * #Ω₁ * #X ^ M + acc * K * (M * #X ^ M) :=
      (sum_extractCost_le (GameWins H) (gameCost H) Good Bad Ω₁ X M).trans
        (Nat.add_le_add (Nat.mul_le_mul_right _ hcost₁) (Nat.mul_le_mul_right _ hWle))
    have hX : #X = #G * #Ch.C ^ 3 := card_stepTuples G Ch.C
    have hΩ₁ : #Ω₁ = #X * K := by
      rw [card_gameCoins, card_product, card_product, hX]
      ring
    have hΩ : #Ω = #Ω₁ * #X ^ M := by
      rw [card_product, card_piFinset, prod_const, card_univ, Fintype.card_fin]
    rcases Nat.eq_zero_or_pos #Ω with h0 | hpos
    · rw [h0, Nat.cast_zero, div_zero]
      have hε : 0 ≤ ε := div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)
      positivity
    have hΩq : (0 : ℚ) < #Ω := by exact_mod_cast hpos
    have hXpos : 0 < #X := by
      rw [hΩ, hΩ₁] at hpos
      exact Nat.pos_of_ne_zero fun h => by simp [h] at hpos
    have hXq : (0 : ℚ) < #X := by exact_mod_cast hXpos
    rw [div_le_iff₀ hΩq, hΩ, hΩ₁]
    have hcostq : (S : ℚ) ≤ 2 * (#X * K) * #X ^ M + acc * K * (M * #X ^ M) := by
      rw [hΩ₁] at hcost
      exact_mod_cast hcost
    calc (S : ℚ) ≤ 2 * (#X * K) * #X ^ M + acc * K * (M * #X ^ M) := hcostq
      _ = (2 + (acc : ℚ) / #X * M) * ↑(#X * K * #X ^ M) := by
        push_cast
        field_simp

end ProtogaLattice.Protocols
