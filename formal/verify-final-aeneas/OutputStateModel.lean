import NightstreamFPrime.Export.BoundedDepth.ReferenceBlock
import NightstreamFPrime.Spec.Compression.Production

open scoped NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec NightstreamFPrime.Layout NightstreamFPrime.Export.Generic
open NightstreamFPrime.Layout.ProductionRelation NightstreamFPrime.Export.BoundedDepth
open NightstreamFPrime.Gadgets.Poseidon2

namespace Nightstream.OutputStateModel

def coefficient (lane i : Nat) : Nat :=
  (if i % 4 = lane % 4 then 2 else if i % 4 = (lane + 1) % 4 then 3 else 1) *
    (if i / 4 = lane / 4 then 2 else 1)

private theorem basis :
    ∀ lane i : Fin 16, Layer.externalF (fun j => ReferenceSbox.unit j.val i.val) lane =
      (coefficient lane.val i.val : F) := by decide +kernel

private theorem zeroState : ∀ lane : Fin 16, Layer.externalF (fun _ => 0) lane = 0 := by decide +kernel

private theorem nonzero : ∀ lane i : Fin 16, (coefficient lane.val i.val : F) ≠ 0 := by decide +kernel

private theorem read {width start block : Nat} (lane : Fin 16)
    (fits : start + block * 150 + 134 + 16 ≤ width) (column : Nat) :
    let first := start + block * 150 + 134
    let form := CircuitRelation.outputStateAt (width := width) start block lane
    ReferenceSbox.dot (ReferenceBlock.terms (CircuitRelation.toCombination form))
      (fun j => if j = column then 1 else 0) =
      if first ≤ column ∧ column < first + 16 then (coefficient lane.val (column - first) : F) else 0 := by
  let first := start + block * 150 + 134
  let w := fun j => ReferenceSbox.unit j column
  let form := CircuitRelation.outputStateAt (width := width) start block lane
  change ReferenceSbox.dot (ReferenceBlock.terms (CircuitRelation.toCombination form)) w = _
  have eval : ReferenceSbox.dot (ReferenceBlock.terms (CircuitRelation.toCombination form)) w =
      (CircuitRelation.toCombination form).eval w := by
    simp [ReferenceBlock.terms, ReferenceSbox.dot, CircuitRelation.toCombination, R1CS.LinearCombination.eval]
  rw [eval, CircuitRelation.toCombination_eval]
  change (SparseLayer.external _ lane).eval _ = _
  rw [SparseLayer.eval_external]
  have words : SparseLayer.evalState (fun j : Fin width => w j.val)
      (fun i : Fin 16 => CircuitRelation.formOf (R1CS.LinearCombination.ofVar
        (CircuitRelation.sboxColumn start block (PoseidonRetainedSlots.finalRow i).val))) =
      (fun i => w (first + i.val)) := by
    funext i
    unfold SparseLayer.evalState
    rw [CircuitRelation.formOf_ofVar_eval _ _ (by
      simp only [CircuitRelation.sboxColumn, PoseidonRetainedSlots.finalRow_val]
      omega)]
    change w (start + (block * 150 + (134 + i.val))) = w (first + i.val)
    simp only [first, Nat.add_assoc]
  rw [words]
  by_cases inside : first ≤ column ∧ column < first + 16
  · let i : Fin 16 := ⟨column - first, by omega⟩
    have same : (fun k : Fin 16 => w (first + k.val)) = (fun k => ReferenceSbox.unit k.val i.val) := by
      funext k
      unfold w ReferenceSbox.unit
      have iff : first + k.val = column ↔ k.val = i.val := by dsimp [i]; omega
      simp only [iff]
    rw [same, basis, ite_eq_left inside]
  · have empty : (fun k : Fin 16 => w (first + k.val)) = fun _ => 0 := by
      funext k
      have ne : first + k.val ≠ column := by omega
      simp [w, ReferenceSbox.unit, ne]
    rw [empty, zeroState, ite_eq_right inside]

theorem normalized {width start block : Nat} (lane : Fin 16)
    (fits : start + block * 150 + 134 + 16 ≤ width) :
    ReferenceBlock.normalize (ReferenceBlock.terms (CircuitRelation.toCombination
      (CircuitRelation.outputStateAt (width := width) start block lane))) =
      (List.range 16).map (fun i => (start + block * 150 + 134 + i, (coefficient lane.val i : F))) := by
  let first := start + block * 150 + 134
  let entries := (List.range 16).map (fun i => (first + i, (coefficient lane.val i : F)))
  have ordered : entries.Pairwise (fun a b => a.1 < b.1) := by
    apply List.Pairwise.map (R := (· < ·))
    · intro a b h
      exact Nat.add_lt_add_left h first
    · exact List.pairwise_lt_range
  have unique {xs : ReferenceBlock.Form} (h : xs.Pairwise fun a b => a.1 < b.1) : xs.Nodup :=
    h.imp fun {a b} lt eq => (Nat.ne_of_lt lt) (congrArg Prod.fst eq)
  have source := ReferenceBlock.normalize_sorted (ReferenceBlock.terms (CircuitRelation.toCombination
    (CircuitRelation.outputStateAt (width := width) start block lane)))
  apply List.Perm.eq_of_pairwise (fun a b _ _ h k => (Nat.lt_asymm h k).elim) source ordered
  apply (List.perm_ext_iff_of_nodup (unique source) (unique ordered)).2
  rintro ⟨column,v⟩
  rw [ReferenceBlock.normalize_mem, read lane fits]
  dsimp only [entries]
  simp only [List.mem_map, List.mem_range, Prod.mk.injEq]
  by_cases inside : first ≤ column ∧ column < first + 16
  · rw [ite_eq_left inside]
    constructor
    · rintro ⟨_,rfl⟩
      exact ⟨column - first, by omega, by omega, rfl⟩
    · rintro ⟨i,hi,eq,rfl⟩
      have ix : column - first = i := by change first + i = column at eq; omega
      rw [ix]
      exact ⟨nonzero lane ⟨i,hi⟩, rfl⟩
  · rw [ite_eq_right inside]
    constructor
    · rintro ⟨nz,rfl⟩
      exact (nz rfl).elim
    · rintro ⟨i,hi,eq,_⟩
      change first + i = column at eq
      omega

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``normalized
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let extra := deps.toList.filter fun d => !allowed.contains d
  unless extra.isEmpty do throwError "unexpected assumptions in output-state normalization {extra}"

end Nightstream.OutputStateModel
