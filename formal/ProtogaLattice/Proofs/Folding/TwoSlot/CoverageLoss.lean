import ProtogaLattice.Proofs.Folding.TwoSlot.Comparison
import ProtogaLattice.Proofs.Folding.TwoSlot.Coverage
import ProtogaLattice.Proofs.Folding.TwoSlot.Uniform

/-!
# The reverse walk's loss under trace coverage

The seed, the prover's tape and the extractor's coins of the adaptive experiment form one finite
draw. Under the product of their uniform laws, the mass of an event is the experiment's
`advantage`. Trace coverage therefore bounds the global exception of
`LocalWalk.closure_by_comparison` by its error.
-/

namespace ProtogaLattice.Exec.TwoSlot.Coverage
open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.TwoSlot.LocalWalk
  ProtogaLattice.Protocols.TwoSlot.ReverseStages
open scoped BigOperators ENNReal

/-- A seed of 32 bytes, a prover tape for it and extractor coins for both. -/
abbrev Draw (aBits eBits : ℕ → ℕ) : Type :=
  Σ z : Fin 32 → UInt8, Σ r : Fin (aBits (seedBits (List.ofFn z)).length) → Bool,
    Fin (eBits (extractorInput (seedBits (List.ofFn z)) (List.ofFn r)).length) → Bool

variable {aBits eBits : ℕ → ℕ}

noncomputable def experiment (aBits eBits : ℕ → ℕ) : PMF (Draw aBits eBits) :=
  (uniform (Fin 32 → UInt8)).bind fun z =>
    (uniform (Fin (aBits (seedBits (List.ofFn z)).length) → Bool)).bind fun r =>
      (uniform (Fin (eBits (extractorInput (seedBits (List.ofFn z)) (List.ofFn r)).length) → Bool)).map
        fun coins => ⟨z, r, coins⟩

/-- The draws on which the prover's and the extractor's outputs meet `event`. -/
def outcome (event : List UInt8 → List Bool → List Bool → Prop) (A : Run aBits) (E : Run eBits) :
    Set (Draw aBits eBits) :=
  {t | event (List.ofFn t.1) (A (seedBits (List.ofFn t.1)) t.2.1)
    (E (extractorInput (seedBits (List.ofFn t.1)) (List.ofFn t.2.1)) t.2.2)}

theorem average {α : Type} [Fintype α] [Nonempty α] (f : α → ℝ) (nonneg : ∀ a, 0 ≤ f a) :
    ∑ a, uniform α a * ENNReal.ofReal (f a) = ENNReal.ofReal ((∑ a, f a) / Fintype.card α) := by
  have positive : (0 : ℝ) < Fintype.card α := by exact_mod_cast Fintype.card_pos
  simp only [uniform_apply]
  rw [← Finset.mul_sum, ← ENNReal.ofReal_sum_of_nonneg fun a _ => nonneg a, div_eq_inv_mul,
    ENNReal.ofReal_mul (inv_nonneg.mpr positive.le), ENNReal.ofReal_inv_of_pos positive,
    ENNReal.ofReal_natCast]

theorem experiment_mass (event : List UInt8 → List Bool → List Bool → Prop)
    (A : Run aBits) (E : Run eBits) :
    (experiment aBits eBits).toOuterMeasure (outcome event A E) =
      ENNReal.ofReal ((advantage 32 event A E : ℚ) : ℝ) := by
  classical
  have nonneg (z : Fin 32 → UInt8) (r : Fin (aBits (seedBits (List.ofFn z)).length) → Bool) :
      (0 : ℚ) ≤ IVC.AdaptiveFoldGame.loss event A E (List.ofFn z) r := by
    simp only [IVC.AdaptiveFoldGame.loss]
    positivity
  have inner (z : Fin 32 → UInt8) (r : Fin (aBits (seedBits (List.ofFn z)).length) → Bool) :
      ((uniform (Fin (eBits (extractorInput (seedBits (List.ofFn z)) (List.ofFn r)).length) → Bool)).map
        fun coins => (⟨z, r, coins⟩ : Draw aBits eBits)).toOuterMeasure (outcome event A E) =
        ENNReal.ofReal ((loss event A E (List.ofFn z) r : ℚ) : ℝ) := by
    rw [PMF.toOuterMeasure_map_apply, uniform_measure]
    simp only [IVC.AdaptiveFoldGame.loss, outcome, Set.mem_preimage, Set.mem_ofPred_eq,
      Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]
    push_cast
    rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_natCast,
      ENNReal.ofReal_pow (by positivity), ENNReal.ofReal_ofNat]
  have middle (z : Fin 32 → UInt8) :
      ((uniform (Fin (aBits (seedBits (List.ofFn z)).length) → Bool)).bind fun r =>
        (uniform (Fin (eBits (extractorInput (seedBits (List.ofFn z)) (List.ofFn r)).length) → Bool)).map
          fun coins => (⟨z, r, coins⟩ : Draw aBits eBits)).toOuterMeasure (outcome event A E) =
        ENNReal.ofReal (((∑ r, IVC.AdaptiveFoldGame.loss event A E (List.ofFn z) r) /
          2 ^ aBits (seedBits (List.ofFn z)).length : ℚ) : ℝ) := by
    rw [PMF.toOuterMeasure_bind_apply, tsum_fintype]
    simp only [inner]
    rw [average _ fun r => by exact_mod_cast nonneg z r]
    simp only [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]
    push_cast
    rfl
  rw [experiment, PMF.toOuterMeasure_bind_apply, tsum_fintype]
  simp only [middle]
  rw [average _ fun z => by
    exact_mod_cast div_nonneg (Finset.sum_nonneg fun r _ => nonneg z r) (by positivity)]
  simp only [advantage]
  push_cast
  rfl

variable {κ m : ℕ}

/-- The draws on which the verifier accepts the prover's claim and the reader rejects the
extractor's stream. -/
abbrev missing (wire : Wire κ m) (verifier : Verifier κ m) (cap depth : ℕ)
    (A : Run aBits) (E : Run eBits) : Set (Draw aBits eBits) :=
  outcome (missingTrace wire verifier cap depth) A E

/-- Under trace coverage with error `ε`, every admitted prover has an admitted extractor for which
the reverse walk over the experiment's draws returns a bad history with probability at most `ε`
plus the stage comparisons, whenever the coverage and reference hypotheses of
`closure_by_comparison` hold outside the missed draws. -/
theorem walk_loss (wire : Wire κ m) (verifier : Verifier κ m) (cap depth : ℕ)
    (attackCost extractCost : MachineProfile) (ε : ℚ)
    (covered : two_slot_trace_coverage wire verifier cap depth attackCost extractCost ε)
    (A : Run aBits) (admitted : attackCost.Admits aBits A) :
    ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
      ∀ {V Ans X View : Type} (back : V → Ans → V) (read : View → V → Ans × ℕ)
        (attempt : V → Option X) (works : X → Prop) (ok : X → Ans → Prop)
        (collision : V → Prop) (bad : V → List Ans → Prop) (n : ℕ)
        (start : Draw aBits eBits → V) (view : Draw aBits eBits → View)
        (opens : X → Ans → Prop) (_valid : ∀ x a, ok x a → opens x a)
        (ref : Fin n → PMF (Draw aBits eBits × Ans))
        (_same : ∀ i, (ref i).map Prod.fst = experiment aBits eBits)
        (_cover : ∀ t ∈ (experiment aBits eBits).support,
          t ∉ missing wire verifier cap depth A E →
          ∀ xs : List Ans, xs.length = n → bad (start t) xs → ∃ j < xs.length,
            collision (visitAfter back (start t) (xs.take j)) ∨
            StageFails attempt back works ok (start t) xs j),
        (experiment aBits eBits).toOuterMeasure
            {t | bad (start t) (scan back read (view t) n (start t)).1} ≤
          ENNReal.ofReal ε + ∑ i : Fin n, compareStage read attempt works ok collision
            (experiment aBits eBits) (fun t => atStep back read (view t) (start t) i) view
            (missing wire verifier cap depth A E) opens (ref i) := by
  obtain ⟨eBits, E, efficient, bound⟩ := covered.2.2 aBits A admitted
  refine ⟨eBits, E, efficient, fun back read attempt works ok collision bad n start view opens
    valid ref same cover => ?_⟩
  refine (closure_by_comparison back read attempt works ok collision bad n _ start view _ opens
    valid ref same cover).trans (add_le_add ?_ le_rfl)
  rw [experiment_mass]
  exact ENNReal.ofReal_le_ofReal (by exact_mod_cast bound)

end ProtogaLattice.Exec.TwoSlot.Coverage
