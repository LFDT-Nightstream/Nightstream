import tests.Meta.AxiomAudit
import scripts.Create.JointRouting

namespace CreateHistory.JointCircuit.Routing

open ProtogaLattice.Exec.Memory

private def checkUses (available used : List ℕ) : Bool :=
  let usedSet := Std.HashSet.ofList used
  let unused := available.filter (!usedSet.contains ·)
  available.mergeSort (· ≤ ·) == (used ++ unused).mergeSort (· ≤ ·)

private theorem checkUses_sound (available used : List ℕ) (ok : checkUses available used) :
    (used : Multiset ℕ) ≤ available := by
  unfold checkUses at ok
  let extra := available.filter (!(Std.HashSet.ofList used).contains ·)
  have eq : available.mergeSort (· ≤ ·) = (used ++ extra).mergeSort (· ≤ ·) :=
    eq_of_beq ok
  have h := List.mergeSort_perm available (· ≤ ·)
  rw [eq] at h
  have e := h.symm.trans (List.mergeSort_perm (used ++ extra) (· ≤ ·))
  exact Multiset.le_iff_exists_add.mpr ⟨extra, Multiset.coe_eq_coe.mpr e⟩

private theorem pairwise_perm {α β : Type} (l : List α) (a b : α → List β)
    (perm : ∀ i, (a i).Perm (b i)) : (l.flatMap a).Perm (l.flatMap b) := by
  induction l with
  | nil => exact .nil
  | cons h t ih => exact (perm h).append ih

private def created (n : ℕ) (r : Routing) (i : Fin r.switches.size) :=
  [n+2*i.val,n+2*i.val+1]

private def consumed (r : Routing) (i : Fin r.switches.size) :=
  [r.switches[i].first,r.switches[i].second]

def validate (r : Routing) (n m : ℕ) : Bool :=
  let ids := List.finRange r.switches.size
  (r.outputs.size == m) &&
    (ids.all fun i => r.switches[i].first < n+2*i.val && r.switches[i].second < n+2*i.val) &&
    (r.outputs.toList.all fun j => j < n+2*r.switches.size) &&
    checkUses (List.range n ++ ids.flatMap (created n r))
      (r.outputs.toList ++ ids.flatMap (consumed r))

theorem covers {r : Routing} {sources targets : List F}
    (ok : r.validate sources.length targets.length)
    (routed :
      (∀ i : Fin r.switches.size, r.switches[i].first < sources.length + 2*i.val ∧
        r.switches[i].second < sources.length + 2*i.val) →
      r.outputs.size = targets.length →
      (∀ i ∈ r.outputs.toList, i < sources.length + 2*r.switches.size) →
      ∃ wire : ℕ → F, (List.range sources.length).map wire = sources ∧
        (∀ i : Fin r.switches.size,
          [wire (sources.length+2*i.val),wire (sources.length+2*i.val+1)].Perm
            [wire r.switches[i].first, wire r.switches[i].second]) ∧
        r.outputs.toList.map wire = targets) :
    (targets : Multiset F) ≤ sources := by
  simp only [validate, Bool.and_eq_true, beq_iff_eq, List.all_eq_true,
    List.mem_finRange, forall_const, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨count,bounds⟩,indices⟩,uses⟩ := ok
  obtain ⟨wire,src,perm,dst⟩ := routed bounds count indices
  let ids := List.finRange r.switches.size
  let left := ids.flatMap (consumed r)
  let right := ids.flatMap (created sources.length r)
  have same : (right.map wire : Multiset F) = left.map wire := by
    apply Multiset.coe_eq_coe.mpr
    unfold left right
    rw [List.map_flatMap,List.map_flatMap]
    exact pairwise_perm _ _ _ perm
  have le := Multiset.map_le_map (f := wire) (checkUses_sound _ _ uses)
  change (((r.outputs.toList ++ left).map wire : List F) : Multiset F) ≤
    ((List.range sources.length ++ right).map wire : List F) at le
  rw [List.map_append, List.map_append, ← Multiset.coe_add, ← Multiset.coe_add, same, src, dst] at le
  exact (add_le_add_iff_right _).mp le

end CreateHistory.JointCircuit.Routing

#audit_axioms CreateHistory.JointCircuit.Routing.covers
