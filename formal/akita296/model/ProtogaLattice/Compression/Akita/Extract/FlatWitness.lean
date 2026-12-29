import ProtogaLattice.Compression.Akita.FoldComplete
import ProtogaLattice.Compression.Akita.Extract.FlatSource

set_option autoImplicit false

namespace ProtogaLattice.Compression.Akita

open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game

section Cells

variable {d m : ℕ} [NeZero d]

theorem Digits.sequence {lo hi : ℤ} {v : Fin m → Rq d} (digits : Digits lo hi v) (low : lo ≤ 0)
    (high : 0 ≤ hi) (x : ℕ) :
    lo ≤ (Akita.sequence v x).valMinAbs ∧ (Akita.sequence v x).valMinAbs ≤ hi := by
  unfold Akita.sequence
  split
  · exact digits _ _ (Nat.mod_lt x (NeZero.pos d))
  · rw [ZMod.valMinAbs_zero]
    exact ⟨low, high⟩

theorem PathDigits.Binary.firstTable : {chain : Option ChainShape} → {digits : PathDigits chain} →
    PathDigits.Binary chain digits → ∀ x,
      -1 ≤ (PathDigits.firstTable chain digits x).valMinAbs ∧
        (PathDigits.firstTable chain digits x).valMinAbs ≤ 0
  | none, _, _, _ => by
      rw [show PathDigits.firstTable none _ _ = 0 from rfl, ZMod.valMinAbs_zero]
      exact ⟨by decide, le_rfl⟩
  | some _, _, binary, x => Digits.sequence binary.1 (by decide) le_rfl x

theorem PathDigits.Binary.secondTable : {chain : Option ChainShape} →
    {digits : PathDigits chain} → PathDigits.Binary chain digits → ∀ x,
      -1 ≤ (PathDigits.secondTable chain digits x).valMinAbs ∧
        (PathDigits.secondTable chain digits x).valMinAbs ≤ 0
  | none, _, _, _ => by
      rw [show PathDigits.secondTable none _ _ = 0 from rfl, ZMod.valMinAbs_zero]
      exact ⟨by decide, le_rfl⟩
  | some _, _, binary, x => Digits.sequence binary.2 (by decide) le_rfl x

end Cells

section Flat

variable {S : Shape} {O : OpeningShape S} {fold : Descriptor} {w : Witness O fold}

/-- Each cell of the flat witness of digit vectors with the certified alphabets is in `A_{b⋆}`,
and each cell from the first digit of `F_1` is in `{−1, 0}` (Akita (76) and Remark 6.2), for
`b⋆ ≥ 2`. -/
theorem Witness.Alphabets.flat_cell (alphabets : w.Alphabets) (two : 2 ≤ S.certifiedBase)
    (x : ℕ) :
    (-((S.certifiedBase / 2 : ℕ) : ℤ) ≤ (w.flat x).valMinAbs ∧
      (w.flat x).valMinAbs ≤ ((S.certifiedBase / 2 : ℕ) : ℤ) - 1) ∧
      (O.chainStart fold ≤ x → -1 ≤ (w.flat x).valMinAbs ∧ (w.flat x).valMinAbs ≤ 0) := by
  have low : -((S.certifiedBase / 2 : ℕ) : ℤ) ≤ 0 := by omega
  have high : (0 : ℤ) ≤ ((S.certifiedBase / 2 : ℕ) : ℤ) - 1 := by omega
  have binary : ∀ (z : Zq) (late : Prop), -1 ≤ z.valMinAbs ∧ z.valMinAbs ≤ 0 →
      (-((S.certifiedBase / 2 : ℕ) : ℤ) ≤ z.valMinAbs ∧
        z.valMinAbs ≤ ((S.certifiedBase / 2 : ℕ) : ℤ) - 1) ∧
        (late → -1 ≤ z.valMinAbs ∧ z.valMinAbs ≤ 0) :=
    fun z _ range => ⟨⟨by omega, by omega⟩, fun _ => range⟩
  by_cases response : x < S.responseCells fold
  · rw [Witness.flat_response _ response]
    exact ⟨Digits.sequence (fun j => alphabets.responseDigits _) low high x, fun start => by
      unfold OpeningShape.chainStart OpeningShape.innerStart at start
      omega⟩
  obtain ⟨x, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt response)
  by_cases partials : x < O.partialCells
  · rw [Witness.flat_partial _ partials]
    exact ⟨Digits.sequence (fun j => alphabets.partialDigits _) low high x, fun start => by
      unfold OpeningShape.chainStart OpeningShape.innerStart at start
      omega⟩
  obtain ⟨x, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt partials)
  rw [← Nat.add_assoc, ← show O.innerStart fold = S.responseCells fold + O.partialCells from rfl]
  by_cases inner : x < S.innerCells
  · rw [Witness.flat_inner _ inner]
    refine ⟨Digits.sequence (fun entry k small => ?_) low high x, fun start => by
      unfold OpeningShape.chainStart at start
      omega⟩
    show _ ≤ (coeff (ofCoeffs _) k).valMinAbs ∧ (coeff (ofCoeffs _) k).valMinAbs ≤ _
    rw [coeff_ofCoeffs _ small]
    exact alphabets.innerDigits _ _ _ (S.address_lt _ small)
  obtain ⟨x, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt inner)
  rw [← Nat.add_assoc, ← show O.chainStart fold = O.innerStart fold + S.innerCells from rfl]
  by_cases first : x < firstCells S.chain
  · rw [Witness.flat_first _ first]
    exact binary _ _ (alphabets.chainDigits.firstTable x)
  obtain ⟨x, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt first)
  rw [← Nat.add_assoc,
    ← show O.openFirstStart fold = O.chainStart fold + firstCells S.chain from rfl]
  by_cases openFirst : x < firstCells O.chain
  · rw [Witness.flat_openFirst _ openFirst]
    exact binary _ _ (alphabets.openDigits.firstTable x)
  obtain ⟨x, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt openFirst)
  rw [← Nat.add_assoc,
    ← show O.secondStart fold = O.openFirstStart fold + firstCells O.chain from rfl]
  by_cases second : x < secondCells S.chain
  · rw [Witness.flat_second _ second]
    exact binary _ _ (alphabets.chainDigits.secondTable x)
  obtain ⟨x, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt second)
  rw [← Nat.add_assoc,
    ← show O.openSecondStart fold = O.secondStart fold + secondCells S.chain from rfl]
  by_cases openSecond : x < secondCells O.chain
  · rw [Witness.flat_openSecond _ openSecond]
    exact binary _ _ (alphabets.openDigits.secondTable x)
  · rw [Witness.flat_of_le _ (show O.cells fold ≤ O.openSecondStart fold + x by
      unfold OpeningShape.cells
      omega), ZMod.valMinAbs_zero]
    exact ⟨⟨low, high⟩, fun _ => ⟨by decide, le_rfl⟩⟩

/-- The digit range statement of Akita Section 6.1 for the flat witness of digit vectors with
the certified alphabets. -/
theorem Witness.Alphabets.rangeHolds (alphabets : w.Alphabets) (two : 2 ≤ S.certifiedBase)
    (small : S.certifiedBase < fieldModulus) (μ : ℕ) : RangeHolds S.certifiedBase μ w.flat :=
  (rangeHolds_iff small μ _).mpr fun x _ => (alphabets.flat_cell two x).1

/-- The binary statement of Akita Remark 6.2 for the flat witness of digit vectors with the
certified alphabets. -/
theorem Witness.Alphabets.binaryOn (alphabets : w.Alphabets) (two : 2 ≤ S.certifiedBase)
    (μ : ℕ) : BinaryOn (O.binarySupport fold) μ w.flat :=
  fun x _ member => (mul_add_one_eq_zero_iff _).mpr ((alphabets.flat_cell two x).2 member.1)

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E]
  {β : Module.Basis (Fin O.planes) Zq E} {st : Statement O E}
  {challenge : Fin S.blocks → Rq O.carrierDegree} {μ : ℕ} {cells : O.cells fold ≤ 2 ^ μ}

variable (fits : Type → Prop)

/-- The completeness of the checks of a last packing fold (Akita Lemma 10.7 with Theorem 10.9):
for digit vectors with the exact branch relation, the prover has a message for each draw
sequence, and the checks end in the claim `(r_2, w̃(r_2))` for the flat witness. -/
theorem flatFold_winsTo (scalar : fits E) (range : ∀ n, n ≤ rangeWidth S.certifiedBase → fits (Fin n → E))
    (cubic : fits (Fin (3 + 1) → E)) (two : 2 ≤ S.certifiedBase)
    (small : S.certifiedBase < fieldModulus) (batch : ℕ) (rowsFit : O.rowCount + 1 ≤ 2 ^ batch)
    (satisfies : w.Satisfies β st challenge) :
    WinsTo fits (foldCheck (flatReduction β st challenge μ cells batch rowsFit) S.certifiedBase
      (O.binarySupport fold) (O.compressed fold) w.flat) (foldDraws μ S.certifiedBase (O.compressed
        fold)) true fun result _ _ =>
        ∃ r2 : List E, r2.length = μ ∧ result = some (r2, mle r2 (lifted E w.flat)) :=
  foldCheck_winsTo fits (flatReduction β st challenge μ cells batch rowsFit) S.certifiedBase
    scalar range cubic _ (satisfies.flat μ cells) (satisfies.alphabets.rangeHolds two small μ)
    (satisfies.alphabets.binaryOn two μ)

end Flat

end ProtogaLattice.Compression.Akita
