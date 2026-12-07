import ProtogaLattice.Proofs.History.Recovery.Reporter.Machine
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length

/-!
# Primitive evidence with compact framing for attacks deterministic on the setup input
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter

open Protocols.IVC

def setupFrame : List Bool := List.replicate 256 true ++ [false]

theorem width : setupFrame.length = 257 := by
  simp only [setupFrame,List.length_append,List.length_replicate,List.length_singleton]

theorem input {x : List Bool} (seed : x.length=256) : extractorInput x [] = setupFrame++x := by
  simp only [extractorInput,List.append_nil,seed,setupFrame]

theorem filter_coins {e : ℕ → ℕ} (E : Run e) (head x : List Bool) (P : List Bool → Prop)
    [DecidablePred P] :
    (Finset.univ.filter (fun r => P (rerun head E x r))).card =
      (Finset.univ.filter (fun r => P (E (head++x) r))).card := by
  classical
  let h := Fintype.card_congr ((coins (e:=e) head x).subtypeEquiv
    (p:=fun r => P (rerun head E x r)) (q:=fun r => P (E (head++x) r)) fun _ => Iff.rfl)
  simpa only [Fintype.card_subtype] using h

open Classical in
noncomputable def share {e : ℕ → ℕ} (E : Run e) (P : List Bool → Prop) (x : List Bool) : ℚ :=
  ((Finset.univ.filter fun r => P (E x r)).card : ℚ) / 2^e x.length

theorem rerun_share {e : ℕ → ℕ} (E : Run e) (P : List Bool → Prop) (x head : List Bool) :
    share (rerun head E) P x = share E P (head++x) := by
  classical
  unfold share
  rw [filter_coins E head x P]
  exact congrArg (fun n => _ / (2 : ℚ)^e n) List.length_append.symm

open Classical in
/-- At a fixed 32-byte setup and original attack tape, the reporter has the extractor's exact
evidence probability. Only the attack tape at this input length must be empty. -/
theorem setup_share {a e : ℕ → ℕ} (A : Run a) (E : Run e) (event : List UInt8 → List Bool → Prop)
    (seed : List UInt8) (length : seed.length=32) (empty : a 256=0) (r : Coins (a (seedBits seed).length)) :
    loss (fun s _ out => event s out) A E seed r =
      ((Finset.univ.filter (fun v => event seed (rerun setupFrame E (seedBits seed) v))).card : ℚ) /
        2^(e (setupFrame.length+(seedBits seed).length)) := by
  classical
  have hx : (seedBits seed).length=256 := by rw [seedBits_length,length]
  have hr : List.ofFn r=[] := List.length_eq_zero_iff.mp (List.length_ofFn.trans (hx ▸ empty))
  change share E (event seed) (extractorInput (seedBits seed) (List.ofFn r)) = share (rerun setupFrame E) (event seed) (seedBits seed)
  rw [hr,input hx,rerun_share]

attribute [local irreducible] setupFrame

set_option maxRecDepth 6000 in
theorem same_chance {a e : ℕ → ℕ} (A : Run a) (E : Run e) (event : List UInt8 → List Bool → Prop) (empty : a 256=0) :
    evidenceChance 32 (rerun setupFrame E) event = evidenceChance 32 (jointOutput A E reportEvidence) event := by
  classical
  rw [joint_output_chance]
  unfold evidenceChance advantage
  congr 1
  apply Finset.sum_congr rfl
  intro z _
  have n : (seedBits (List.ofFn z)).length = 256 := by rw [seedBits_length,List.length_ofFn]
  change _ = (∑ r, loss (fun s _ out => event s out) A E (List.ofFn z) r) / _
  simp only [setup_share A E event _ List.length_ofFn empty,Finset.sum_const,Finset.card_univ,Fintype.card_fun,
    Fintype.card_bool,Fintype.card_fin,n,empty,pow_zero,one_smul,div_one]

/-- An extractor with terminal residual loss η gives a witness-history bound of η plus
the same two primitive evidence probabilities at the compact reporter budget. -/
theorem history_bound {a e : ℕ → ℕ} (depth : ℕ) (wire : Wire) (A : Run a) (E : Run e) (empty : a 256=0) :
    advantage 32 (missingHistory wire depth) A E ≤ advantage 32 (residualMiss wire depth reportEvidence reportEvidence) A E +
      evidenceChance 32 (rerun setupFrame E) (collisionWins wire) + evidenceChance 32 (rerun setupFrame E) (solutionWins wire) := by
  rw [same_chance A E _ empty,same_chance A E _ empty]
  exact shared_tape_bound 32 depth wire A E reportEvidence reportEvidence

/-- If the attack profile grants zero private bits on 256-bit seeds, an admitted extractor
meeting the terminal residual bound yields the original adaptive evidence reduction. -/
theorem reduction (depth : ℕ) (wire : Wire) (attack ext : MachineProfile) (ε : ℚ) (empty : attack.tape.eval 256=0)
    (machines : ∀ (a : ℕ → ℕ) (A : Run a), attack.Admits a A → ∃ (e : ℕ → ℕ) (E : Run e), ext.Admits e E ∧
      advantage 32 (residualMiss wire depth reportEvidence reportEvidence) A E ≤ depth * ε) :
    EvidenceReduction depth wire attack ext (profile ext 257) (profile ext 257) ε := by
  intro a A allowed
  obtain ⟨e,E,ok,loss⟩ := machines a A allowed
  have emptyTape := Nat.le_zero.mp ((allowed.1 256).trans empty.le)
  have report := admitted ok setupFrame
  rw [congrArg (profile ext) width] at report
  refine ⟨e,(fun n => e (setupFrame.length+n)),(fun n => e (setupFrame.length+n)),E,rerun setupFrame E,
    rerun setupFrame E,ok,report,report,(history_bound depth wire A E emptyTape).trans (add_le_add_left (add_le_add_left loss _) _)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter
