import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.History.Extraction.Physical.RecursiveKnowledge

/-! # Clear history and fixed-setup evidence -/

namespace ProtogaLattice.Claims.Security

open ProtogaLattice.Protocols.IVC

/-- Under a failure bound err and an advantage bound adv for actual collision or break evidence,
the chance of acceptance without extracting a valid witness history is at most err + adv. -/
theorem witnesses_only {T : Types} {P : Type} (S : Scheme T) (R : Relations T)
    (accepts : Claim T P → Prop) (st : Stage T P) {err adv : ℝ}
    (loss : ((st.failuresOf S R accepts).card : ℝ) ≤ err * Fintype.card st.Tape)
    (hard : ((st.validBreaks S R).card : ℝ) ≤ adv * Fintype.card st.Tape) :
    ((st.missingWitness S R accepts).card : ℝ) ≤ (err + adv) * Fintype.card st.Tape :=
  ProtogaLattice.Protocols.IVC.witnesses_only S R accepts st loss hard

open ProtogaLattice.Exec.IVC.AdaptiveFoldGame

/-- The extractor's tagged byte output decodes to a pair of openings or a single break exactly
when it uses their canonical ring-vector representation. Both fold experiments use this codec. -/
theorem opening_bytes {n : ℕ} (bs : List UInt8) (o : Opening n) :
    readOpening bs = some o ↔ openingBytes o = bs :=
  readOpening_canonical bs o

/-- Valid extraction steps preserve the counter range needed for the state-hash collision game.
Tapes with an unsuccessful fold extraction require a separate probability charge. -/
theorem reached_counter_range (a : Application) (seed : List UInt8)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (depth : c.steps < Params.v1Modulus) {p : Pending (a.lane seed).types}
    (reached : Reached a seed c p) : counterSafe p :=
  reachedCounterSafe a seed c depth reached

open PhysicalRecursiveStage PhysicalRecursiveKnowledge in
/-- Reverse extraction at fixed v1 setup, following HyperNova Lemma 18. Each stage carries its inherited input encoding,
its machine profile and the extractor chosen at its projected adversary budget. -/
theorem clear_history (a : Application) (seed : List UInt8)
    (wire : StageWire (a.lane seed).types) (project : MachineProfile → MachineProfile)
    (advance : MachineProfile → MachineProfile → MachineProfile) (ε : ℝ)
    (fold : FoldKnowledge (a.scheme seed) (a.relation seed) wire ε)
    (closed : OpenSecurity.recursive_closure seed a wire project advance)
    (A : Adversary (a.lane seed).types (a.lane seed).types.RunningWitness)
    (root : MachineProfile) (tape : Encoding A.Tape) (n : ℕ)
    (initial : StageAt root wire (A.stage (a.scheme seed) fun _ _ w => w) tape)
    (depth : ∀ t, clearAccepts a seed (A.claim t) → (A.claim t).steps ≤ n) :
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) n,
      Realized (a.scheme seed) (a.relation seed) wire advance ch root tape ∧
      ((ch.last.missingWitness (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card : ℝ) ≤
        n * ε * Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card :=
  clearHistory a seed wire fold closed A root tape n initial depth

/-- At fixed setup, the physical fold-knowledge premise holds at zero error for every stage wire.
The extractor can hardwire a valid Module-SIS break for the fixed key and choose the budget that
pays for its encoded output. -/
theorem fixed_setup_physical_fold_evidence (a : Application) (seed : List UInt8)
    (wire : StageWire (a.lane seed).types) :
    PhysicalRecursiveKnowledge.FoldKnowledge (a.scheme seed) (a.relation seed) wire 0 :=
  PhysicalRecursiveKnowledge.fixed_setup_evidence a seed wire

end ProtogaLattice.Claims.Security
