import ProtogaLattice.Proofs.Nebula.Fingerprint.Fingerprint
import ProtogaLattice.Proofs.Nebula.Memory.Consistency

/-!
# Replay with a partial terminal snapshot

DR-038. Every read and requested terminal record must consume a distinct source
occurrence. Only RAM needs terminal records because ROM values cannot change.
-/

namespace ProtogaLattice.Protocols.Memory.Unified

theorem rom_unchanged {p : Geometry} {l : List PortAccess} {m n : Machine} (run : accessAll p m l = some n)
    {i : ℕ} (rom : i < p.romSize) : (n.memory i).value = (m.memory i).value := by
  induction l generalizing m with
  | nil =>
    rw [accessAll_nil, Option.some.injEq] at run
    rw [run]
  | cons op rest ih =>
    change (access p m op).bind (fun mid => accessAll p mid rest) = some n at run
    obtain ⟨mid,first,tail⟩ := Option.bind_eq_some_iff.mp run
    rw [ih tail]
    unfold access at first
    split at first
    · next h =>
      cases first
      by_cases addr : i = op.globalIndex p
      · subst i
        have bank : op.isRam = false := by
          cases e : op.isRam
          · rfl
          · simp [PortAccess.globalIndex,e] at rom
        have read : op.isWrite = false := by
          cases e : op.isWrite
          · rfl
          · exact Bool.noConfusion (bank.symm.trans (h.1.2.2.2.2 e))
        simp only [Machine.apply,Function.update_self]
        exact (h.1.2.2.2.1 read).trans h.2.symm
      · simp [Machine.apply,Function.update_of_ne addr]
    · contradiction

theorem partial_run (p : Geometry) {start : Machine} {final : Multiset Tuple} {ops : List MemOp}
    (stamps : ∀ k (hk : k < ops.length), (ops.get ⟨k, hk⟩).wt = start.ts + k + 1)
    (fresh : ∀ o ∈ ops, o.rt < o.wt) (valid : ∀ o ∈ ops, o.access.Valid p)
    (cover : ((ops.map (MemOp.read p) : List Tuple) : Multiset Tuple) + final ≤
      snapshot p start.memory + ((ops.map (MemOp.write p) : List Tuple) : Multiset Tuple)) :
    ∃ m, accessAll p start (ops.map MemOp.access) = some m ∧ final ≤ snapshot p m.memory := by
  induction ops generalizing start with
  | nil => exact ⟨start, accessAll_nil _ _, by simpa using cover⟩
  | cons o rest ih =>
    have first : o.wt = start.ts + 1 := by simpa using stamps 0 (by simp)
    have later : ∀ k (hk : k < rest.length), (rest.get ⟨k,hk⟩).wt =
        (start.apply p o.access).ts + k + 1 := by
      intro k hk
      have h := stamps (k+1) (by simpa using hk)
      simp only [List.get_eq_getElem, List.getElem_cons_succ, Machine.apply] at h ⊢
      omega
    have present : MemOp.read p o ∈ snapshot p start.memory := by
      have h := Multiset.mem_of_le cover (show MemOp.read p o ∈ _ from by simp)
      rcases Multiset.mem_add.mp h with found | made
      · exact found
      rw [Multiset.mem_coe, List.mem_map] at made
      obtain ⟨v,hv,e⟩ := made
      obtain ⟨⟨i,hi⟩,rfl⟩ := List.get_of_mem hv
      have t := stamps i hi
      have lt := fresh o (by simp)
      have eq := congrArg Prod.fst e
      simp only [MemOp.read, MemOp.write] at eq
      omega
    rw [snapshot_eq, Multiset.mem_map] at present
    obtain ⟨g,_,eq⟩ := present
    simp only [MemOp.read, Prod.mk.injEq] at eq
    obtain ⟨stamp,rfl,value⟩ := eq
    have ok := valid o (by simp)
    have swap : snapshot p (start.apply p o.access).memory + {MemOp.read p o} =
        snapshot p start.memory + {MemOp.write p o} := by
      have h := snapshot_update p start.memory ok.globalIndex_lt ⟨o.access.vw, start.ts+1⟩
      rw [stamp,value,← first] at h
      simpa only [Machine.apply, MemOp.read, MemOp.write, first] using h
    have tail : ((rest.map (MemOp.read p) : List Tuple) : Multiset Tuple) + final ≤
        snapshot p (start.apply p o.access).memory +
          ((rest.map (MemOp.write p) : List Tuple) : Multiset Tuple) := by
      change (MemOp.read p o ::ₘ (rest.map (MemOp.read p) : Multiset Tuple)) + final ≤
        snapshot p start.memory + (MemOp.write p o ::ₘ (rest.map (MemOp.write p) : Multiset Tuple)) at cover
      rw [← Multiset.singleton_add, ← Multiset.singleton_add] at cover
      apply le_of_add_le_add_left (a := ({MemOp.read p o} : Multiset Tuple))
      rw [← add_assoc _ (snapshot _ _) _, add_comm _ (snapshot _ _), swap]
      simpa only [add_comm, add_left_comm, add_assoc] using cover
    obtain ⟨m,run,done⟩ := ih later (fun x h => fresh x (by simp [h]))
      (fun x h => valid x (by simp [h])) tail
    refine ⟨m,?_,done⟩
    change (access p start o.access).bind (fun mid => accessAll p mid (rest.map MemOp.access)) = _
    simp [access, ok, value, run]

theorem agree_required (p : Geometry) {m : Machine} {final : Multiset Tuple}
    (included : final ≤ snapshot p m.memory) {i v t : ℕ} (entry : (t,i,v) ∈ final) :
    (m.memory i).value = v ∧ (m.memory i).stamp = t := by
  have h := Multiset.mem_of_le included entry
  rw [snapshot_eq, Multiset.mem_map] at h
  obtain ⟨g,_,e⟩ := h
  simp only [Prod.mk.injEq] at e
  obtain ⟨stamp,rfl,value⟩ := e
  exact ⟨value,stamp⟩

theorem padded_cover {K : Type} [CommRing K] {q : ℕ} [CharP K q] {p : Geometry}
    (fits : p.FitsWord q) (A B : Multiset Tuple) (pads : Multiset K)
    (small : ∀ τ ∈ A + B, τ.Small p) :
    pads + A.map (fun τ => (τ.word p : K)) ≤ pads + B.map (fun τ => (τ.word p : K)) ↔
      A ≤ B := by
  constructor
  · intro h
    have same := le_of_add_le_add_left h
    have smallA : ∀ τ ∈ A, τ.Small p := fun τ member => small τ (Multiset.mem_add.mpr (Or.inl member))
    have smallB : ∀ τ ∈ B, τ.Small p := fun τ member => small τ (Multiset.mem_add.mpr (Or.inr member))
    have injective : Function.Injective fun τ : {τ : Tuple // τ.Small p} => (τ.1.word p : K) := by
      intro τ σ equal
      have below (ρ : {τ : Tuple // τ.Small p}) : ρ.1.word p < q :=
        lt_of_lt_of_le (Tuple.word_lt ρ.2) fits
      exact Subtype.ext (Tuple.word_injective τ.2 σ.2
        (CharP.natCast_injOn_Iio K q (below τ) (below σ) equal))
    have lift (D : Multiset Tuple) (smallD : ∀ τ ∈ D, τ.Small p) :
        (D.pmap Subtype.mk smallD).map Subtype.val = D := by
      simp [Multiset.map_pmap, Multiset.pmap_eq_map]
    have liftWord (D : Multiset Tuple) (smallD : ∀ τ ∈ D, τ.Small p) :
        (D.pmap Subtype.mk smallD).map (fun τ => (τ.1.word p : K)) =
          D.map fun τ => (τ.word p : K) := by
      simp [Multiset.map_pmap, Multiset.pmap_eq_map]
    have lifted : A.pmap Subtype.mk smallA ≤ B.pmap Subtype.mk smallB := by
      rw [← Multiset.map_le_map_iff injective, liftWord, liftWord]
      exact same
    simpa only [lift] using (Multiset.map_le_map (f := Subtype.val) lifted)
  · exact fun h => add_le_add_right (Multiset.map_le_map h) _

end ProtogaLattice.Protocols.Memory.Unified
