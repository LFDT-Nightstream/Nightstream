import ProtogaLattice.Proofs.History.Extraction.Stage.Indexed.ClosureLimit
import Mathlib.Data.Finset.Powerset

/-!
# Distinct stage behaviors required by the extractor's private coin equivalence

DR-018 A4 and HyperNova Appendix H.3. `extractorEfficient` permits an arbitrary equivalence
from physical private bits to typed coins. `Stage.next` exposes the original typed coins
on its product tape. The conclusions below hold for the same wire and the same two reports.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinClosureLimit

open Protocols.IVC

abbrev Bits (k : ℕ) := Fin k → Bool

def lastFiber (k : ℕ) (b : Bool) : {r : Bits (k+1) // r (Fin.last k) = b} ≃ Bits k where
  toFun r := Fin.init r.val
  invFun r := ⟨Fin.snoc r b, by simp⟩
  left_inv r := by ext i; exact Fin.lastCases (by simp [r.property]) (fun j => by simp [Fin.init]) i
  right_inv r := by ext i; simp

theorem permute (k : ℕ) (s : Finset (Bits (k+1))) (balanced : s.card = 2^k) :
    ∃ e : Equiv.Perm (Bits (k+1)), ∀ r, e r ∈ s ↔ r (Fin.last k) = true := by
  classical
  let p := fun r : Bits (k+1) => r (Fin.last k) = true
  let q := fun r : Bits (k+1) => r ∈ s
  have cardP : Fintype.card (Subtype p) = 2^k := by
    simpa [Bits] using Fintype.card_congr (lastFiber k true)
  have cardQ : Fintype.card (Subtype q) = 2^k := by simpa [q] using balanced
  let yes : Subtype p ≃ Subtype q := Fintype.equivOfCardEq (cardP.trans cardQ.symm)
  let no : {r // ¬p r} ≃ {r // ¬q r} := Fintype.equivOfCardEq (by
    rw [Fintype.card_subtype_compl,Fintype.card_subtype_compl,cardP,cardQ])
  let e := ((Equiv.sumCompl p).symm.trans (yes.sumCongr no)).trans (Equiv.sumCompl q)
  refine ⟨e, fun r => ?_⟩
  change q (e r) ↔ p r
  by_cases h : p r
  · have h' : q (e r) := by
      simpa [e,Equiv.sumCompl_symm_apply_of_pos h] using (yes ⟨r,h⟩).property
    exact iff_of_true h' h
  · have h' : ¬q (e r) := by
      simpa [e,Equiv.sumCompl_symm_apply_of_neg h] using (no ⟨r,h⟩).property
    exact iff_of_false h' h

variable {T : Types}

def reporter (st : Stage T T.RunningWitness) (k : ℕ) (s : Finset (Bits (k+1)))
    (low high : T.Break) : NifsExtractor st.nifs where
  Coins := Bits (k+1)
  run _ r := .inr (if r ∈ s then high else low)

/-- The single charged machine returns one of two fixed reports using its last physical coin. -/
def LastBitReports (wire : StageWire T) (p : MachineProfile) (k : ℕ) (low high : T.Break) : Prop :=
  p.Admits (fun _ => k+1) (fun _ r =>
    if r (Fin.last k) then wire.opening.encode (.inr high) else wire.opening.encode (.inr low))

theorem efficient (wire : StageWire T) (p : MachineProfile) (st : Stage T T.RunningWitness)
    (k : ℕ) (s : Finset (Bits (k+1))) (low high : T.Break)
    (machine : LastBitReports wire p k low high) (balanced : s.card = 2^k) :
    extractorEfficient p wire st.nifs (reporter st k s low high) := by
  obtain ⟨e,he⟩ := permute k s balanced
  refine ⟨k+1,e,_,machine,fun _ r => ?_⟩
  change (if r (Fin.last k) then _ else _) = wire.opening.encode (.inr (if e r ∈ s then high else low))
  by_cases h : e r ∈ s
  · simp [h,(he r).mp h]
  · simp [h,mt (he r).mpr h]

open Classical in
/-- The subsets recognized by deterministic stage machines on the same typed product inputs.
Membership means that the machine returned the particular encoded high report. -/
noncomputable def behaviors (wire : StageWire T) (p : MachineProfile) (k : ℕ)
    (c : Claim T T.RunningWitness) (high : T.Break) : Finset (Finset (Bits (k+1))) :=
  Finset.univ.filter fun s => ∃ run : Run (fun _ => 0), p.Admits (fun _ => 0) run ∧
    ∀ r, r ∈ s ↔ run ((wire.tape (Unit × Bits (k+1))).encode ((),r)) Fin.elim0 =
      wire.stage.encode (c,.done (.broken high))

theorem balanced_mem (S : Scheme T) (R : Relations T) (wire : StageWire T)
    (stage fold extract : MachineProfile) (c : Claim T T.RunningWitness) (f : FoldClaim T)
    (k : ℕ) (s : Finset (Bits (k+1))) (low high : T.Break) (different : low ≠ high)
    (before : stageAdmitted stage wire (StageIndexedClosureLimit.singleton c f))
    (machine : LastBitReports wire extract k low high)
    (closed : Closed S R (foldAdmitted fold wire) (stageAdmitted stage wire) (extractorEfficient extract wire))
    (balanced : s.card = 2^k) : s ∈ behaviors wire stage k c high := by
  classical
  let st := StageIndexedClosureLimit.singleton c f
  let E := reporter st k s low high
  obtain ⟨run,adm,output⟩ := closed.next st E before (efficient wire extract st k s low high machine balanced)
  apply Finset.mem_filter.mpr
  refine ⟨Finset.mem_univ _,run,adm,fun r => ?_⟩
  have h := output ((),r)
  change run _ Fin.elim0 = wire.stage.encode (c,.done (.broken (if r ∈ s then high else low))) at h
  have eqF : (Stage.next S R st E).fintype = (inferInstance : Fintype (Unit × Bits (k+1))) := Subsingleton.elim _ _
  change run ((@StageWire.tape T wire (Unit × Bits (k+1)) (Stage.next S R st E).fintype).encode ((),r)) _ = _ at h
  rw [eqF] at h
  rw [h]
  by_cases hr : r ∈ s
  · simp [hr]
  · simp only [hr,ite_false,false_iff]
    intro eq
    exact different (Extraction.broken.inj (Pending.done.inj (Prod.mk.inj (StageTapeExtent.encode_injective wire.stage eq)).2))

theorem behavior_count (S : Scheme T) (R : Relations T) (wire : StageWire T)
    (stage fold extract : MachineProfile) (c : Claim T T.RunningWitness) (f : FoldClaim T)
    (k : ℕ) (low high : T.Break) (different : low ≠ high)
    (before : stageAdmitted stage wire (StageIndexedClosureLimit.singleton c f))
    (machine : LastBitReports wire extract k low high)
    (closed : Closed S R (foldAdmitted fold wire) (stageAdmitted stage wire) (extractorEfficient extract wire)) :
    (2^(k+1)).choose (2^k) ≤ (behaviors wire stage k c high).card := by
  classical
  let half := (Finset.univ : Finset (Bits (k+1))).powersetCard (2^k)
  have sub : half ⊆ behaviors wire stage k c high := fun _ hs =>
    balanced_mem S R wire stage fold extract c f k _ low high different before machine closed
      (Finset.mem_powersetCard.mp hs).2
  simpa [half, Finset.card_powersetCard,Bits] using Finset.card_le_card sub

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinClosureLimit
