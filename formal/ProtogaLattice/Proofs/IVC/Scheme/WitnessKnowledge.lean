import ProtogaLattice.Proofs.IVC.Scheme.Complete
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game
import ProtogaLattice.Proofs.IVC.Scheme.ExtractionEvents

/-!
# Recovering histories accepted by the clear v1 verifier

HyperNova Definition 29 and Appendix H.3, Lemma 18. DR-018 charges each failed fold
extraction and the final probability of producing a valid break.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Circuit Protocols.IVC

attribute [local instance] fact_nonSquare_v1

def clearAccepts (a : Application) (seed : List UInt8)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) : Prop :=
  (a.lane seed).verify c.steps c.z0 c.zn c.proof = .ok ()

theorem clearWitnessBound (a : Application) (seed : List UInt8)
    (wire : StageWire (a.lane seed).types) (stageCost foldCost extractCost : MachineProfile)
    (ε : ℝ)
    (fold : Assumption1 (a.scheme seed) (a.relation seed) (foldAdmitted foldCost wire)
      (extractorEfficient extractCost wire) ε)
    (closed : Closed (a.scheme seed) (a.relation seed) (foldAdmitted foldCost wire)
      (stageAdmitted stageCost wire) (extractorEfficient extractCost wire))
    (A : Adversary (a.lane seed).types (a.lane seed).types.RunningWitness) (n : ℕ)
    (initial : stageAdmitted stageCost wire (A.stage (a.scheme seed) fun _ _ w => w))
    (depth : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) n,
      ch.Efficient (extractorEfficient extractCost wire) ∧
      ((ch.last.missingWitness (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card : ℝ) ≤
        n * ε * Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card := by
  obtain ⟨ch, eff, bound⟩ := v1Lane_knowledgeSound a.room seed a.block a.spans a.fits fold closed A n initial depth
  refine ⟨ch, eff, ?_⟩
  have eqn : clearAccepts a seed = (a.scheme seed).Accepts (a.lane seed).finalCheck :=
    funext fun c => propext ((a.lane seed).verifyAccepts c.steps c.z0 c.zn c.proof)
  rw [eqn]
  let adv : ℝ := (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card / (Fintype.card ch.last.Tape : ℝ)
  have size : (Fintype.card ch.last.Tape : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have paid : adv * Fintype.card ch.last.Tape = (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card :=
    div_mul_cancel₀ _ size
  have h := witnesses_only (a.scheme seed) (a.relation seed) _ ch.last (err := n * ε)
    (adv := adv) bound paid.ge
  rwa [add_mul, paid] at h

/-- A pre-setup extractor and two evidence producers for the same attacker. The bound charges
each recursive fold at ε, plus the success probabilities of the two reductions on uniform seeds. -/
def EvidenceReduction (depth : ℕ) (wire : Wire)
    (attack extract collide solve : MachineProfile) (ε : ℚ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), attack.Admits bits A →
    ∃ (eb cb sb : ℕ → ℕ) (E : Run eb) (C : Run cb) (S : Run sb),
      extract.Admits eb E ∧ collide.Admits cb C ∧ solve.Admits sb S ∧
      advantage 32 (missingHistory wire depth) A E ≤
        depth * ε + evidenceChance 32 C (collisionWins wire) + evidenceChance 32 S (solutionWins wire)

set_option maxRecDepth 100000 in
theorem history_of_reduction (depth : ℕ) (wire : Wire) (attack extract collide solve : MachineProfile)
    (ε δhash δmsis : ℚ) (reduce : EvidenceReduction depth wire attack extract collide solve ε)
    (hash : ∀ (b : ℕ → ℕ) (C : Run b), collide.Admits b C → evidenceChance 32 C (collisionWins wire) ≤ δhash)
    (msis : ∀ (b : ℕ → ℕ) (S : Run b), solve.Admits b S → evidenceChance 32 S (solutionWins wire) ≤ δmsis) :
    ∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A → ∃ (eb : ℕ → ℕ) (E : Run eb),
      extract.Admits eb E ∧ advantage 32 (missingHistory wire depth) A E ≤ depth * ε + δhash + δmsis := by
  intro b A admitted
  obtain ⟨eb, cb, sb, E, C, S, efficient, hC, hS, loss⟩ := reduce b A admitted
  exact ⟨eb, E, efficient, loss.trans (add_le_add (add_le_add_right (hash cb C hC) _) (msis sb S hS))⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
