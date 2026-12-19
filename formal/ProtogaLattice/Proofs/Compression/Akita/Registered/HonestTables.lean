import ProtogaLattice.Proofs.Compression.Akita.Registered.Layout
import ProtogaLattice.Proofs.Compression.Verifier.Complete

/-! # Placing the honest witness and lookup counts on the registered layout -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Circuit CompressedSchedule Compression.Verifier Compression.Algebra Finset
attribute [local instance] fact_nonSquare_v1

variable {k : ℕ} (steps : Fin k → ℕ)

theorem counts_order {i j : Fin (claimCount steps)} (hr : (claimAt steps i).2 = true)
    (lt : i.val < j.val) :
    ((layout steps).counts i).offset + 2^((layout steps).counts i).vars ≤
      ((layout steps).counts j).offset := by
  let ns := longRuns (List.ofFn steps)
  obtain ⟨hi,eq⟩ := running_index steps i hr
  have h : i.val < (ns.take j.val).length := by
    rw [List.length_take]
    exact lt_min lt hi
  have placed := table_at _ (claimCount steps * 2^25) _ h
  rw [List.take_take, min_eq_left lt.le, List.getElem_take, eq] at placed
  exact placed.trans (Nat.le_add_right _ _)

abbrev CountCell := {p : Fin (claimCount steps) × ℕ //
  (claimAt steps p.1).2 = true ∧ p.2 < 2^((layout steps).counts p.1).vars}

def countIndex (p : CountCell steps) : ℕ := ((layout steps).counts p.val.1).offset + p.val.2

theorem countIndex_injective : Function.Injective (countIndex steps) := by
  rintro ⟨⟨i,v⟩,hi,hv⟩ ⟨⟨j,w⟩,hj,hw⟩ eq
  change ((layout steps).counts i).offset + v = ((layout steps).counts j).offset + w at eq
  change v < 2^((layout steps).counts i).vars at hv
  change w < 2^((layout steps).counts j).vars at hw
  rcases lt_trichotomy i.val j.val with lt|same|gt
  · have := counts_order steps (i:=i) (j:=j) hi lt
    omega
  · obtain rfl := Fin.ext same
    obtain rfl := Nat.add_left_cancel eq
    rfl
  · have := counts_order steps (i:=j) (j:=i) hj gt
    omega

theorem countIndex_lower (p : CountCell steps) :
    claimCount steps * 2^25 ≤ countIndex steps p :=
  ((end_ge _ _).trans (Nat.le_add_right _ _)).trans (Nat.le_add_right _ _)

theorem exists_honest_table {e : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
    (spans : Fin k → List Span) (cells : Fin (claimCount steps) → ℕ → ZMod Params.v1Modulus) :
    ∃ W : ℕ → ZMod Params.v1Modulus,
      (∀ i y, y < 2^((layout steps).witness i).vars →
        W (((layout steps).witness i).offset + y) = cells i y) ∧
      HonestCounts ((setup h8 B spans).argParams steps) W := by
  let P := (setup h8 B spans).argParams steps
  let count (p : CountCell steps) : ZMod Params.v1Modulus :=
    ((Finset.range (2^25)).filter fun y =>
      cells p.val.1 y = tableValue (P.shape p.val.1).bound p.val.2).card
  let W (n : ℕ) := if h : n < claimCount steps * 2^25 then
      cells ⟨n / 2^25, (Nat.div_lt_iff_lt_mul (by decide)).mpr h⟩ (n % 2^25)
    else Function.extend (countIndex steps) count (fun _ => 0) n
  have atCell (i : Fin (claimCount steps)) (y : ℕ) (hy : y < 2^25) :
      W (i.val * 2^25 + y) = cells i y := by
    have small : i.val * 2^25 + y < claimCount steps * 2^25 := by omega
    have quo : (i.val * 2^25 + y) / 2^25 = i.val := by omega
    have rem : (i.val * 2^25 + y) % 2^25 = y := by omega
    simp only [W, dite_eq_left small, quo, rem, Fin.eta]
  refine ⟨W,atCell,?_⟩
  intro i hi v hv
  let p : CountCell steps := ⟨(i,v),hi,hv.trans_le ((well_formed h8 B spans steps).table_fit i hi)⟩
  have atCount : W (countIndex steps p) = count p := by
    unfold W
    rw [dite_eq_right (not_lt.mpr (countIndex_lower steps p))]
    exact (countIndex_injective steps).extend_apply count (fun _ => 0) p
  refine atCount.trans ?_
  unfold count
  apply congrArg (Nat.cast : ℕ → ZMod Params.v1Modulus)
  apply congrArg Finset.card
  refine Finset.filter_congr fun y hy => ?_
  exact iff_of_eq (congrArg (· = tableValue (P.shape i).bound v) (atCell i y (mem_range.mp hy)).symm)

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
