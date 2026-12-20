import W24CausalCells

/-! Adapted from SuperNeo #296, 68b0b0d, Replay/CausalCells.lean and
Replay/CausalSegments.lean (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Canonical

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Akita.Extract (Same)
open Replayer
open Work (index state)

noncomputable section


private theorem increasing :
    (List.range' 75 492).all (fun k => decide (index k < index (k+1))) = true := by decide +kernel

theorem indexMono {j k : ℕ} (lo : 75 ≤ j) (le : j ≤ k) (hi : k < 568) : index j ≤ index k := by
  induction le with
  | refl => exact Nat.le_refl _
  | @step k prev ih =>
    have low := Nat.le_trans lo prev
    have step : index k < index (k+1) :=
      of_decide_eq_true (List.all_eq_true.mp increasing k (List.mem_range'.mpr
        ⟨k - 75, by omega, by omega⟩))
    exact Nat.le_trans (ih (by omega)) step.le

variable {pub : Public} {proof : ByteArray} {messages : Array Message}

theorem needHolds {ops : Array Op} (erased : ops.toList.map Op.erase = skeleton (layout24 0 0))
    {k₀ L : ℕ}
    (ok : (runFrom pub proof messages (ops.zipIdx.toList.take L) (channelStart pub)).1 = .ok ())
    {x : Need} (checked : checkNeed k₀ L x = true) {j : ℕ} (lo : 75 ≤ k₀) (inside : k₀ + j < 568)
    (le : Work.index (k₀ + j) ≤ L) :
    x.Holds j (stateBefore pub proof messages ops (Work.index (k₀ + j)))
      (stateBefore pub proof messages ops L) := by
  cases x with
  | values from_ key =>
      show from_ ≤ j → _ ∧ _ ∧ _
      intro before
      have mono := indexMono (j := k₀ + from_) (by omega) (Nat.add_le_add_left before k₀) inside
      have held_ : held (Work.index (k₀ + from_)) L [key] = true := checked
      unfold held at held_
      simp only [Bool.and_eq_true, decide_eq_true_eq] at held_
      have free := joined_frees erased _ _ _ _ held_.2
      have same := same_between pub proof messages ops le ok fun y member =>
        frees_writes free List.mem_cons_self y (mem_drop_of_le mono member)
      exact ⟨same.1.symm, same.2.1.symm, same.2.2.symm⟩
  | value from_ key index =>
      show from_ ≤ j → _
      intro before
      have mono := indexMono (j := k₀ + from_) (by omega) (Nat.add_le_add_left before k₀) inside
      have counted : (drawnCount key (sk.take (Work.index (k₀ + from_)))).any
          (fun count => decide (index + 1 ≤ count)) = true := checked
      cases found : drawnCount key (sk.take (Work.index (k₀ + from_))) with
      | none =>
          rw [found] at counted
          cases counted
      | some count =>
          rw [found] at counted
          have enough : index + 1 ≤ count := of_decide_eq_true counted
          have okFrom := (stateBefore_le pub proof messages ops (Nat.le_trans mono le) ok).1
          have size := size_drawnCount pub proof messages key _ (channelStart pub)
            (joined_drawnCount erased _ key found) okFrom
          have sized : (recordedIn (stateBefore pub proof messages ops
              (Work.index (k₀ + from_))) key).size = count := by
            simpa [stateBefore, channelStart_fresh] using size
          have okStage := (stateBefore_le pub proof messages ops le ok).1
          obtain ⟨front, grown⟩ := prefix_between pub proof messages ops mono okStage key
          obtain ⟨tail, later⟩ := prefix_between pub proof messages ops le ok key
          have long : index < (recordedIn (stateBefore pub proof messages ops
              (Work.index (k₀ + j))) key).toList.length := by
            rw [← grown, List.length_append, Array.length_toList, sized]
            omega
          have front_ : ∀ a b : List Ext, index < a.length →
              a.getD index Ext.zero = (a ++ b).getD index Ext.zero := fun a b lt => by
            rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD,
              List.getElem?_append_left lt]
          rw [← later]
          exact front_ _ _ long

theorem roundsIn_of_checked {ops : Array Op}
    (erased : ops.toList.map Op.erase = skeleton (layout24 0 0)) {key : Key} {n c L : ℕ}
    (checked : checkRounds key n c L = true)
    (ok : (runFrom pub proof messages (ops.zipIdx.toList.take L) (channelStart pub)).1 = .ok ()) :
    roundsIn (stateBefore pub proof messages ops c) key =
      roundsFrom (stateBefore pub proof messages ops L) key n := by
  unfold checkRounds at checked
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at checked
  obtain ⟨⟨⟨⟨⟨found, lt⟩, le⟩, noEnd⟩, held⟩, count⟩ := checked
  obtain ⟨op, op', isEnd, at_, same⟩ := erased_at erased found
  obtain ⟨before, rfl⟩ := isEndOf_sound isEnd
  rw [Op.erase_ended same] at at_
  have okc := (stateBefore_le pub proof messages ops le ok).1
  have okE := (stateBefore_le pub proof messages ops (Nat.le_trans (Nat.le_of_lt lt) le) ok).1
  rw [rounds_of_end pub proof messages ops lt at_ okc
    (frees_ends (joined_frees_take erased _ _ _ noEnd) List.mem_cons_self)]
  have size := size_drawnCount pub proof messages _ _ (channelStart pub)
    (joined_drawnCount erased _ _ count) okE
  have sized : (recordedIn (stateBefore pub proof messages ops (endAt key n))
      ⟨key.level, key.site ++ ".point", none⟩).size = n := by
    simpa [stateBefore, channelStart_fresh] using size
  unfold Canonical.held at held
  simp only [Bool.and_eq_true, decide_eq_true_eq] at held
  have free := joined_frees erased _ _ _ _ held.2
  have kept : ∀ k ∈ (⟨key.level, key.site ++ ".point", none⟩ : Key) ::
      (List.range n).map (fun r => (⟨key.level, key.site ++ ".round", some r⟩ : Key)),
      recordedIn (stateBefore pub proof messages ops L) k =
        recordedIn (stateBefore pub proof messages ops (endAt key n)) k := fun k inside =>
    (same_between pub proof messages ops held.1 ok (frees_writes free inside)).1
  unfold endRoundsIn roundsFrom
  rw [kept _ List.mem_cons_self,
    zip_range_getD _ _ Ext.zero (by rw [Array.length_toList]; exact sized)]
  refine List.map_congr_left fun r member => ?_
  rw [kept _ (List.mem_cons_of_mem _ (List.mem_map_of_mem member))]


#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.indexMono
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.needHolds
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Canonical.roundsIn_of_checked

end
end ProtogaLattice.Akita.Fresh24.W24Link.Canonical
