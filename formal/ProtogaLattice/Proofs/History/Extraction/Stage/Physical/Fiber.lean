import ProtogaLattice.Proofs.History.Extraction.Stage.Decoded.Closure
import ProtogaLattice.Proofs.History.Extraction.Stage.Physical.CoinsHistory

/-!
# Physical private bits in the adaptive clear-history experiment

HyperNova Lemma 18. Each nonempty fiber keeps the original attack tapes that
decoded to its application and passed the registered clear verifier.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StagePhysicalCoins

open Protocols.IVC OutputSupport DecodedStageClosure
open AdaptiveScopedClosure (Wires Indexed)

attribute [local irreducible] AdaptiveScopedClosure.setups DecodedStageClosure.tapes

theorem fiber (wire : Wire) (depth : ℕ) {bits : ℕ → ℕ} (A : Run bits) (z : Seed) (a : Application)
    (attack ext : MachineProfile) (sw : Wires) (ε : ℝ)
    (fold : AdaptiveScopedClosure.Knowledge wire attack (min depth 64) sw ext ε)
    (adm : attack.Admits bits A) (active : (tapes wire depth A z a).Nonempty) :
    ∃ ch : Chain (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))
        ((adversary wire depth A z a active).stage (a.scheme (List.ofFn z)) fun _ _ w => w) (min depth 64),
      ch.Efficient (Efficient ext (Indexed sw z a)) ∧
      ((ch.last.missingWitness (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) (clearAccepts a (List.ofFn z))).card : ℝ) ≤
        (min depth 64) * ε * Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))).card := by
  let P := adversary wire depth A z a active
  let scope := AdaptiveScopedClosure.scope wire attack (min depth 64) z a
  have roots (t : P.Tape) : (z,a) ∈ AdaptiveScopedClosure.setups wire attack (min depth 64) ∧
      AdaptiveScopedClosure.initial z a (P.claim t) ∈ scope.initial := by
    have ok := claim_ok wire depth A z a active t
    exact AdaptiveScopedClosure.actual_support wire attack (min depth 64) adm z t.val ok.1
      (le_min ok.2.1 (ClearVerifierDepth.accepted_steps a (List.ofFn z) _ ok.2.2))
  have inside : (z,a) ∈ AdaptiveScopedClosure.setups wire attack (min depth 64) := And.left (roots (Classical.choice P.nonempty))
  apply history a (List.ofFn z) (sw z a) ext scope.initial (attack.tape.eval 256) depth P ε
  · intro adversary localCost
    exact fold z a inside adversary (AdaptiveScopedClosure.realizes_uniform wire attack (min depth 64)
      sw ext inside _ _ _ localCost)
  · exact (Fintype.card_le_of_injective Subtype.val Subtype.val_injective).trans
      (AdaptiveScopedClosure.actual_tapes attack adm z)
  · exact fun t => (roots t).2
  · exact fun t _ => (claim_ok wire depth A z a active t).2.1

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StagePhysicalCoins
