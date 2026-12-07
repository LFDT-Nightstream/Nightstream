import ProtogaLattice.Proofs.History.Extraction.Stage.Closure.CoinLimit.Machine

/-! # Upper bound on deterministic child-stage behaviors

DR-018 A4, HyperNova Lemma 18. For one fixed stage wire and profile, each admitted tape partition is recognized by a member of the finite program catalog at the same control bound.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinClosureLimit

open Protocols.IVC

open Classical in
noncomputable def recognized {T : Types} (wire : StageWire T) (p : MachineProfile) (k : ℕ)
    (c : Claim T T.RunningWitness) (high : T.Break) (M : Code.Program p.control) :
    Finset (Bits (k+1)) :=
  Finset.univ.filter fun r =>
    let x := (wire.tape (Unit × Bits (k+1))).encode ((),r)
    M.outputStackAt x (p.time.eval x.length) = (wire.stage.encode (c,.done (.broken high))).map M.output

theorem machine_bound {T : Types} (wire : StageWire T) (p : MachineProfile) (k : ℕ)
    (c : Claim T T.RunningWitness) (high : T.Break) :
    (behaviors wire p k c high).card ≤ Fintype.card (Code.Program p.control) := by
  classical
  let codes := (Finset.univ : Finset (Code.Program p.control)).image (recognized wire p k c high)
  have sub : behaviors wire p k c high ⊆ codes := by
    intro s hs
    obtain ⟨_,run,⟨_,cert,bounded⟩,output⟩ := Finset.mem_filter.mp hs
    let n := Code.names cert.machine.tm p.control cert.finiteAlphabet bounded
    let P := Code.compile cert.machine n
    refine Finset.mem_image.mpr ⟨P,Finset.mem_univ _,?_⟩
    ext r
    simp only [recognized,Finset.mem_filter,Finset.mem_univ,true_and,output r]
    rw [Code.output_stack (p := p) cert bounded n]
    exact List.map_inj_right (fun _ _ h => cert.machine.outputAlphabet.symm.injective ((n.symbol _).injective h))
  exact (Finset.card_le_card sub).trans (Finset.card_image_le.trans_eq (Finset.card_univ))

theorem impossible {T : Types} (S : Scheme T) (R : Relations T) (wire : StageWire T)
    (stage fold extract : MachineProfile) (c : Claim T T.RunningWitness) (f : FoldClaim T)
    (k : ℕ) (low high : T.Break) (different : low ≠ high)
    (before : stageAdmitted stage wire (StageIndexedClosureLimit.singleton c f))
    (machine : LastBitReports wire extract k low high)
    (tooMany : Fintype.card (Code.Program stage.control) < (2^(k+1)).choose (2^k)) :
    ¬ Closed S R (foldAdmitted fold wire) (stageAdmitted stage wire) (extractorEfficient extract wire) :=
  fun h => tooMany.not_ge ((behavior_count S R wire stage fold extract c f k low high different before machine h).trans
    (machine_bound wire stage k c high))

theorem enough_coins (N : ℕ) : N < (2^(N+1)).choose (2^N) := by
  have h := Nat.choose_le_middle 1 (2^(N+1))
  rw [Nat.choose_one_right,pow_succ,Nat.mul_div_cancel _ (by decide : 0 < 2)] at h
  exact (lt_of_lt_of_le (Nat.lt_two_pow_self : N < 2^N) (Nat.le_mul_of_pos_right _ (by decide))).trans_le h

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinClosureLimit
