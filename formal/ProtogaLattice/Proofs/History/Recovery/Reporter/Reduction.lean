import ProtogaLattice.Proofs.History.Recovery.Reporter.Joint

/-!
# Adaptive terminal reporting with the original attacker and extractor randomness
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter.Repack

open Protocols.IVC

open Classical in
theorem local_share {e : ℕ → ℕ} (head x : List Bool) (k : ℕ) (E : Run e) (P : List Bool → Prop) :
    CompactReporter.share (run head k E) P x = (∑ r : Coins k, CompactReporter.share E P (frame head x r)) / 2^k := by
  classical
  let j := e (head.length+x.length+k)
  let win := fun (r : Coins k) (v : Coins j) => P (E (frame head x r) (privateTape e head x r v))
  change ((Finset.univ.filter fun t : Coins (k+j) => win ((splitCoins k j t).1) ((splitCoins k j t).2)).card : ℚ) / 2^(k+j) = _
  rw [tape_share k j win]
  congr 1
  apply Finset.sum_congr rfl
  intro r _
  have eq := Fintype.card_congr ((privateTape e head x r).subtypeEquiv
    (p:=win r) (q:=fun v => P (E (frame head x r) v)) (fun _ => Iff.rfl))
  simp only [Fintype.card_subtype] at eq
  unfold CompactReporter.share
  rw [eq]
  exact congrArg (fun n => _ / (2 : ℚ)^e n) (size head x r).symm

/-- Conditioned on a particular 32-byte setup, sampling the reporter's tape has the exact
joint distribution of the original attacker and extractor for every output evidence event. -/
theorem setup_share {a e : ℕ → ℕ} (A : Run a) (E : Run e) (event : List UInt8 → List Bool → Prop)
    (seed : List UInt8) (length : seed.length=32) :
    CompactReporter.share (run setupFrame (a 256) E) (event seed) (seedBits seed) =
      (∑ r, loss (fun s _ out => event s out) A E seed r) / 2^(a (seedBits seed).length) := by
  classical
  have hx : (seedBits seed).length=256 := by rw [seedBits_length,length]
  rw [←hx,local_share]
  congr 1
  apply Finset.sum_congr rfl
  intro r _
  change CompactReporter.share E (event seed) _ = CompactReporter.share E (event seed) _
  apply congrArg
  simp only [frame,extractorInput,hx,setupFrame]

attribute [local irreducible] setupFrame

set_option maxRecDepth 6000 in
theorem same_chance {a e : ℕ → ℕ} (A : Run a) (E : Run e) (event : List UInt8 → List Bool → Prop) :
    evidenceChance 32 (run setupFrame (a 256) E) event = evidenceChance 32 (jointOutput A E reportEvidence) event := by
  rw [joint_output_chance]
  unfold advantage evidenceChance
  congr 1
  apply Finset.sum_congr rfl
  intro z _
  exact setup_share A E event (List.ofFn z) List.length_ofFn

/-- From an admitted extractor meeting the terminal residual bound, construct both primitive
reporters for the full adaptive game. Only the attacker's private tape budget at 256 bits
enters the framing cost; the original proof of the extractor's own cost is retained. -/
theorem reduction (depth : ℕ) (wire : Wire) (attack ext : MachineProfile) (ε : ℚ)
    (machines : ∀ (a : ℕ → ℕ) (A : Run a), attack.Admits a A → ∃ (e : ℕ → ℕ) (E : Run e), ext.Admits e E ∧
      advantage 32 (residualMiss wire depth reportEvidence reportEvidence) A E ≤ depth * ε) :
    EvidenceReduction depth wire attack ext (profile ext 257 (attack.tape.eval 256)) (profile ext 257 (attack.tape.eval 256)) ε := by
  intro a A allowed
  obtain ⟨e,E,ok,loss⟩ := machines a A allowed
  have report := admitted ok setupFrame (a 256) (attack.tape.eval 256) (allowed.1 256)
  rw [congrArg (fun n => profile ext n (attack.tape.eval 256)) width] at report
  have bound := shared_tape_bound 32 depth wire A E reportEvidence reportEvidence
  rw [←same_chance A E (collisionWins wire),←same_chance A E (solutionWins wire)] at bound
  exact ⟨e,_,_,E,run setupFrame (a 256) E,run setupFrame (a 256) E,ok,report,report,
    bound.trans (add_le_add_left (add_le_add_left loss _) _)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter.Repack
