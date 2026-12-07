import ProtogaLattice.Implementation.Compression.Akita.StageThree.Slot
import ProtogaLattice.Proofs.Compression.Lib.Cube

/-!
# The public setup table opened at Akita Stage 3

Akita d50f700, `akita-cpu-backend/src/opaque/owned_prefix/streaming.rs::commit_streamed_prefix`
and `opaque/sumcheck/stage3/mod.rs`. The prefix commitment covers the entire
power-of-two setup source. Beyond the natural length the source continues the seed-derived
field stream. The sumcheck weight may be zero there.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSetupPrefixTable

open AkitaStageThree AkitaSetupPage CompressedArgument Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

def slotWidth (s : Slot) : ℕ := 2 ^ s.rounds

def pageCount (s : Slot) : ℕ := 2 ^ (s.rounds - 12)

theorem slot_page_extent (s : Slot) : pageCount s * pageSize = slotWidth s := by
  cases s <;> decide

theorem natural_within_width (s : Slot) : s.naturalLength ≤ slotWidth s := by
  cases s <;> decide

theorem proper_padding_iff (s : Slot) : s.naturalLength < slotWidth s ↔ s = .v30 := by
  cases s <;> decide

abbrev Pages (s : Slot) := Vector (Vector Coefficient pageSize) (pageCount s)

/-- Every page uses its own SHAKE stream. A finite budget witnesses that each
stream yielded enough canonical field words to fill its page. -/
def derive (s : Slot) (budget : ℕ) : Option (Pages s) :=
  collect (Vector.ofFn fun i : Fin (pageCount s) =>
    page fixedSeed i.val.toUInt64 budget ⟨pageSize,by omega⟩)

theorem derived_iff (s : Slot) (budget : ℕ) (ps : Pages s) :
    derive s budget = some ps ↔ ∀ i : Fin (pageCount s),
      page fixedSeed i.val.toUInt64 budget ⟨pageSize,by omega⟩ = some ps[i] := by
  simp only [derive,collect_iff,Fin.getElem_fin,Vector.getElem_ofFn]

theorem page_values_of_derived {s : Slot} {budget : ℕ} {ps : Pages s}
    (h : derive s budget = some ps) (i : Fin (pageCount s)) :
    ps[i].toList.map Fin.val =
      ((wordWindow fixedSeed i.val.toUInt64 budget).filter (· < Params.v1Modulus)).take pageSize :=
  page_values ((derived_iff s budget ps).mp h i)

def coefficient {s : Slot} (ps : Pages s) (i : Fin (slotWidth s)) : Coefficient :=
  let chunk : Fin (pageCount s) :=
    ⟨i.val / pageSize, by
      apply (Nat.div_lt_iff_lt_mul (by decide : 0 < pageSize)).2
      exact i.isLt.trans_le (slot_page_extent s).ge⟩
  (ps.get chunk).get ⟨i.val % pageSize,Nat.mod_lt _ (by decide)⟩

theorem coefficient_page {s : Slot} (ps : Pages s) (i : Fin (pageCount s)) (j : Fin pageSize)
    (h : i.val * pageSize + j.val < slotWidth s) :
    coefficient ps ⟨i.val * pageSize + j.val,h⟩ = ps[i][j] := by
  simp only [coefficient]
  have hi : (i.val * pageSize + j.val) / pageSize = i.val := by
    rw [Nat.mul_comm i.val, Nat.mul_add_div (by decide), Nat.div_eq_of_lt j.isLt, Nat.add_zero]
  have hj : (i.val * pageSize + j.val) % pageSize = j.val := by
    simp [Nat.add_mod,Nat.mod_eq_of_lt j.isLt]
  have hi' : (⟨(i.val * pageSize + j.val) / pageSize,
      (Nat.div_lt_iff_lt_mul (by decide : 0 < pageSize)).2 (h.trans_le (slot_page_extent s).ge)⟩
      : Fin (pageCount s)) = i := Fin.ext hi
  have hj' : (⟨(i.val * pageSize + j.val) % pageSize, Nat.mod_lt _ (by decide)⟩ :
      Fin pageSize) = j := Fin.ext hj
  exact congrArg₂ (fun p k => (ps.get p).get k) hi' hj'

def table {s : Slot} (ps : Pages s) (i : ℕ) : E :=
  if h : i < slotWidth s then ⟨coefficient ps ⟨i,h⟩,0⟩ else 0

theorem table_page {s : Slot} (ps : Pages s) (i : Fin (pageCount s)) (j : Fin pageSize) :
    table ps (i.val * pageSize + j.val) = ⟨ps[i][j],0⟩ := by
  have hi : i.val * pageSize + j.val < slotWidth s := by
    rw [← slot_page_extent s]
    have lower := Nat.mul_le_mul_right pageSize i.isLt
    exact lt_of_lt_of_le (Nat.add_lt_add_left j.isLt _) (by simpa [Nat.add_mul] using lower)
  simp [table,hi,coefficient_page]

theorem first_padding_word (ps : Pages .v30) :
    table ps Slot.v30.naturalLength = ⟨ps[3840][0],0⟩ := by
  let p : Fin (pageCount .v30) := ⟨3840, by decide⟩
  let j : Fin pageSize := ⟨0, by decide⟩
  have loc : p.val * pageSize + j.val = Slot.v30.naturalLength := by decide
  simpa only [loc, p, j, Fin.getElem_fin] using table_page ps p j

/-- The base field supplies the real coordinate. Coordinate zero of the Stage 3
point contracts adjacent flat coefficients, and successive coordinates pair
successive folds. The resulting value is defined only at the slot's arity. -/
def evaluate (s : Slot) (budget : ℕ) (point : List E) : Option E := do
  guard (point.length = s.rounds)
  let ps ← derive s budget
  return mle point (table ps)

theorem evaluated_iff (s : Slot) (budget : ℕ) (point : List E) (v : E) :
    evaluate s budget point = some v ↔ point.length = s.rounds ∧
      ∃ ps : Pages s, derive s budget = some ps ∧ mle point (table ps) = v := by
  by_cases h : point.length = s.rounds
  · simp [evaluate,guard,h,Option.bind_eq_some_iff]
  · simp [evaluate,guard,h]

theorem evaluation_weights {s : Slot} {budget : ℕ} {point : List E} {v : E}
    (h : evaluate s budget point = some v) :
    ∃ ps : Pages s, derive s budget = some ps ∧ v =
      cubeSum s.rounds (fun i => eqAt point i * table ps i) := by
  obtain ⟨length,ps,derived,rfl⟩ := (evaluated_iff s budget point v).mp h
  exact ⟨ps,derived,by rw [mle_eq_cubeSum,length]⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaSetupPrefixTable
