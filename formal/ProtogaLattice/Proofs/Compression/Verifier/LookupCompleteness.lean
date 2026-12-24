import ProtogaLattice.Proofs.Compression.Verifier.LookupTable
import ProtogaLattice.Proofs.Compression.Verifier.MainLane
import ProtogaLattice.Proofs.Compression.Verifier.MainRounds

/-!
# From lookup-table batched inverses to main sum-check completeness

Connects the lookup-table codes and batched inverses (`lookupCode`, `tableInverses`, `inverseAt`
in `Compression.Verifier.LookupTable`) into the compression verifier's completeness and deferred
main sum-check theorems (`Compression.Verifier.HonestInverses`, `LookupTail.Candidate`, and
`MainRounds.prover_honest`, which internally relies on `Compression.Verifier.honest_sum`).

When every lookup slice is isolated (`LookupTail.Isolated`), `tableInverses` succeeds on each
lookup slice's bound (no pole), and the committed inverse table `V` is populated by `codedInverses`
via `codeOf` and `inverseAt`, then on any witness satisfying `Relation` and `HonestCounts`:

* `codedInverses_honestInverses`: `V` satisfies `HonestInverses P W V τ`;
* `codedInverses_candidate`: `V` satisfies `LookupTail.Candidate` on every isolated lookup slice;
* `codedInverses_prover_honest`: the main cubic sum-check prover (`MainRounds.prover` with
  deferred zero chunks) passes `MainRounds.replay` at `claimedSum` with the exact final value
  `combTruth`.

Scope note: Lean uses natural-number codes with sentinel `2 * bound + 1` and per-claim
dictionaries `inv c`, whereas Rust uses `u16::MAX` for `OUTSIDE` (bounded by `layout.rs`'s
`2 * bound < u16::MAX` check) and shifts narrower slices into the widest dictionary in
`prover.rs`. Both yield identical inverse values on every in-range witness cell and zero outside
the table.
-/

namespace ProtogaLattice.Compression.Verifier.LookupTable

open Finset ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane.CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Verifier
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "q" => ProtogaLattice.Params.v1Modulus

/-- Total code lookup for a slice: returns the table index when in range, and `2 * bound + 1`
(representing `OUTSIDE`) otherwise. -/
def codeOf (bound : ℕ) (x : Base) : ℕ :=
  (lookupCode bound x).getD (2 * bound + 1)

theorem codeOf_of_tableValue {bound : ℕ} (small : 2 * bound < q) {v : ℕ}
    (below : v < 2 * bound + 1) :
    codeOf bound (tableValue bound v) = v := by
  unfold codeOf
  rw [(lookupCode_eq_some_iff small).mpr ⟨below, rfl⟩, Option.getD_some]

theorem codeOf_zero {bound : ℕ} (small : 2 * bound < q) :
    codeOf bound 0 = bound := by
  have zero_eq : (0 : Base) = tableValue bound bound := by
    rw [tableValue, sub_self]
  rw [zero_eq]
  exact codeOf_of_tableValue small (by omega)

/-- The committed inverse table `V` built directly by `LookupTable.tableInverses`, `lookupCode`,
and `inverseAt` across all lookup claims of `P` (with `P.lookups = 4`). -/
def codedInverses (P : Params Base E) (h4 : P.lookups = 4)
    (inv : Fin P.claims → Fin 4 → List Base) (codes : Fin P.claims → ℕ → ℕ) (i : ℕ) : Base :=
  let span := 2 ^ P.spanVars
  let row := i % span
  if h : i / span < P.lookups then
    ∑ c : Fin P.claims,
      if (P.shape c).lookup = true ∧ (P.shape c).witness.offset ≤ row ∧
          row < (P.shape c).witness.offset + 2 ^ (P.shape c).witness.vars then
        inverseAt (inv c) (Fin.cast h4 ⟨i / span, h⟩) (codes c row)
      else 0
  else 0

theorem inverseOf_codedInverses {P : Params Base E} (wf : WellFormed P) (h4 : P.lookups = 4)
    (inv : Fin P.claims → Fin 4 → List Base) (codes : Fin P.claims → ℕ → ℕ)
    {c : Fin P.claims} (tab : (P.shape c).lookup = true) (iso : LookupTail.Isolated P c)
    (k : Fin P.lookups) {y : ℕ} (hy : y < 2 ^ (P.shape c).witness.vars) :
    inverseOf P (codedInverses P h4 inv codes) c k y =
      inverseAt (inv c) (Fin.cast h4 k) (codes c ((P.shape c).witness.offset + y)) := by
  let row := (P.shape c).witness.offset + y
  have small : row < 2 ^ P.spanVars := by
    have := (wf.span_fit c tab).1
    unfold row
    omega
  unfold inverseOf codedInverses
  dsimp only
  rw [add_assoc, Nat.add_comm _ row, Nat.add_mul_div_right _ _ (by positivity),
    Nat.div_eq_of_lt small, zero_add, dite_eq_left k.isLt,
    Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt small]
  rw [Finset.sum_eq_single_of_mem c (Finset.mem_univ c)]
  · exact ite_eq_left ⟨tab, Nat.le_add_right .., Nat.add_lt_add_left hy _⟩
  · intro d _ ne
    by_cases dtab : (P.shape d).lookup = true
    · have sep := iso d ne dtab
      have out : ¬ ((P.shape d).lookup = true ∧ (P.shape d).witness.offset ≤ row ∧
          row < (P.shape d).witness.offset + 2 ^ (P.shape d).witness.vars) := by
        unfold row
        omega
      exact ite_eq_right out
    · exact ite_eq_right fun h => dtab h.1

theorem codedInverses_fromCode {P : Params Base E} (wf : WellFormed P) (h4 : P.lookups = 4)
    (small : ∀ c, (P.shape c).lookup = true → 2 * (P.shape c).bound < q)
    (τ : Fin P.lookups → Base) (inv : Fin P.claims → Fin 4 → List Base)
    (built : ∀ c, (P.shape c).lookup = true →
      tableInverses (P.shape c).bound (fun k => τ (Fin.cast h4.symm k)) = some (inv c))
    (codes : Fin P.claims → ℕ → ℕ)
    {c : Fin P.claims} (tab : (P.shape c).lookup = true) (iso : LookupTail.Isolated P c)
    (k : Fin P.lookups) {y : ℕ} (hy : y < 2 ^ (P.shape c).witness.vars) :
    inverseOf P (codedInverses P h4 inv codes) c k y =
      LookupTail.fromCode (τ k) (P.shape c).bound (codes c ((P.shape c).witness.offset + y)) := by
  rw [inverseOf_codedInverses wf h4 inv codes tab iso k hy,
    inverseAt_eq_fromCode (small c tab) (built c tab)]
  have hk : Fin.cast h4.symm (Fin.cast h4 k) = k := Fin.ext rfl
  rw [hk]

theorem codedInverses_honestInverses {P : Params Base E} (wf : WellFormed P) (h4 : P.lookups = 4)
    (small : ∀ c, (P.shape c).lookup = true → 2 * (P.shape c).bound < q)
    (isolated : ∀ c, (P.shape c).lookup = true → LookupTail.Isolated P c)
    (st : Statement P) (W : ℕ → Base) (relation : Relation P st W)
    (τ : Fin P.lookups → Base) (inv : Fin P.claims → Fin 4 → List Base)
    (built : ∀ c, (P.shape c).lookup = true →
      tableInverses (P.shape c).bound (fun k => τ (Fin.cast h4.symm k)) = some (inv c)) :
    HonestInverses P W (codedInverses P h4 inv (fun c row => codeOf (P.shape c).bound (W row))) τ := by
  intro c tab k y hy
  obtain ⟨_, _, bounded⟩ := relation c
  obtain ⟨v, below, eqVal⟩ := bounded tab y hy
  rw [codedInverses_fromCode wf h4 small τ inv built _ tab (isolated c tab) k hy,
    eqVal, codeOf_of_tableValue (small c tab) below]
  simp only [LookupTail.fromCode, show v ≤ 2 * (P.shape c).bound by omega, ↓reduceIte]

theorem codedInverses_candidate {P : Params Base E} (wf : WellFormed P) (h4 : P.lookups = 4)
    (small : ∀ c, (P.shape c).lookup = true → 2 * (P.shape c).bound < q)
    (τ : Fin P.lookups → Base) (inv : Fin P.claims → Fin 4 → List Base)
    (built : ∀ c, (P.shape c).lookup = true →
      tableInverses (P.shape c).bound (fun k => τ (Fin.cast h4.symm k)) = some (inv c))
    (codes : Fin P.claims → ℕ → ℕ)
    {c : Fin P.claims} (tab : (P.shape c).lookup = true) (iso : LookupTail.Isolated P c)
    (w : LookupTail.Window)
    (width : w.bits ≤ (P.shape c).witness.vars)
    (fits : (w.first + w.count) * 2 ^ w.bits ≤ 2 ^ (P.shape c).witness.vars) :
    LookupTail.Candidate P c w (codedInverses P h4 inv codes) τ (codes c) where
  layout := wf
  lookup := tab
  disjoint := iso
  width := width
  fits := fits
  encoded := fun k _ hy => codedInverses_fromCode wf h4 small τ inv built codes tab iso k hy

theorem codedInverses_noPoles {P : Params Base E} (h4 : P.lookups = 4)
    (small : ∀ c, (P.shape c).lookup = true → 2 * (P.shape c).bound < q)
    (τ : Fin P.lookups → Base) (inv : Fin P.claims → Fin 4 → List Base)
    (built : ∀ c, (P.shape c).lookup = true →
      tableInverses (P.shape c).bound (fun k => τ (Fin.cast h4.symm k)) = some (inv c)) :
    ∀ c, (P.shape c).lookup = true → ∀ k : Fin P.lookups, ∀ v < 2 * (P.shape c).bound + 1,
      τ k ≠ tableValue (P.shape c).bound v := by
  intro c tab k v below
  have ok := (tableInverses_isSome_iff (small c tab) (fun j => τ (Fin.cast h4.symm j))).mp
    (by rw [built c tab]; rfl)
  have hk : Fin.cast h4.symm (Fin.cast h4 k) = k := Fin.ext rfl
  simpa only [hk] using ok (Fin.cast h4 k) v below

/-- End-to-end completeness bridge: populating `V` from `LookupTable.tableInverses` and
`lookupCode` makes the deferred main cubic sum-check prover (`MainRounds.prover`) pass
`MainRounds.replay` at `claimedSum` with the exact final value `combTruth`. -/
theorem codedInverses_prover_honest {P : Params Base E} (wf : WellFormed P) (h4 : P.lookups = 4)
    (small : ∀ c, (P.shape c).lookup = true → 2 * (P.shape c).bound < q)
    (isolated : ∀ c, (P.shape c).lookup = true → LookupTail.Isolated P c)
    (st : Statement P) (W : ℕ → Base) (ch : Challenges P)
    (τ : Fin P.lookups → Base) (inv : Fin P.claims → Fin 4 → List Base)
    (built : ∀ c, (P.shape c).lookup = true →
      tableInverses (P.shape c).bound (fun k => τ (Fin.cast h4.symm k)) = some (inv c))
    (relation : Relation P st W) (counts : HonestCounts P W)
    {c : Fin P.claims} (tab : (P.shape c).lookup = true)
    (w : LookupTail.Window)
    (width : w.bits ≤ (P.shape c).witness.vars)
    (fits : (w.first + w.count) * 2 ^ w.bits ≤ 2 ^ (P.shape c).witness.vars)
    (split : ℕ) (draws : Fin P.witnessVars → E) :
    let codes := fun d row => codeOf (P.shape d).bound (W row)
    let V := codedInverses P h4 inv codes
    MainRounds.replay P st W V τ ch c w (codes c) split draws =
      some (combTruth P.witnessVars (mainTables P st W V τ ch) mainComb (List.ofFn draws)) :=
  MainRounds.prover_honest
    (codedInverses_candidate wf h4 small τ inv built _ tab (isolated c tab) w width fits)
    st ch split draws relation counts
    (codedInverses_honestInverses wf h4 small isolated st W relation τ inv built)
    (MainLane.tables_distinct small)
    (codedInverses_noPoles h4 small τ inv built)

end ProtogaLattice.Compression.Verifier.LookupTable
