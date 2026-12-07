import ProtogaLattice.Proofs.History.Extraction.Adaptive.ScopedClosure
import ProtogaLattice.Proofs.IVC.Verifier.Clear.VerifierDepth

/-!
# Recursive extraction on an attacker's accepted tapes for one application

HyperNova Lemma 18 and `ClearVerifierDepth.accepted_steps`. Each accepted tape occurs
in the fiber of its decoded application, even when several tapes produce the same claim.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.DecodedStageClosure

open Protocols.IVC OutputSupport
open AdaptiveScopedClosure (ClaimAt Indexed Wires)

abbrev Tape (bits : ℕ → ℕ) (z : Seed) := Fin (bits (seedBits (List.ofFn z)).length) → Bool

variable (wire : Wire) (d : ℕ) {bits : ℕ → ℕ} (A : Run bits) (z : Seed)

def reads (r : Tape bits z) (a : Application) (c : ClaimAt z a) : Prop :=
  (wire.statement (List.ofFn z)).decode (A (seedBits (List.ofFn z)) r) = some ⟨a,c⟩

def accepted (r : Tape bits z) (a : Application) (c : ClaimAt z a) : Prop :=
  reads wire A z r a c ∧ c.steps ≤ d ∧ clearAccepts a (List.ofFn z) c

open Classical in
noncomputable def tapes (a : Application) : Finset (Tape bits z) :=
  Finset.univ.filter fun r => ∃ c, accepted wire d A z r a c

theorem mem_tapes (a : Application) (r : Tape bits z) :
    r ∈ tapes wire d A z a ↔ ∃ c, accepted wire d A z r a c := by
  classical
  simp only [tapes,Finset.mem_filter,Finset.mem_univ,true_and]

theorem same_application {r : Tape bits z} {a b : Application}
    (ha : r ∈ tapes wire d A z a) (hb : r ∈ tapes wire d A z b) : a = b := by
  obtain ⟨c,left,_,_⟩ := (mem_tapes wire d A z a r).mp ha
  obtain ⟨c',right,_,_⟩ := (mem_tapes wire d A z b r).mp hb
  exact congrArg Sigma.fst (Option.some.inj (left.symm.trans right))

/-- Exactly the tapes that decode and pass the depth and verifier checks belong to
one application's fiber. -/
theorem partition (r : Tape bits z) :
    (∃ a c, accepted wire d A z r a c) ↔ ∃! a, r ∈ tapes wire d A z a := by
  constructor
  · rintro ⟨a,c,ok⟩
    have member := (mem_tapes wire d A z a r).mpr ⟨c,ok⟩
    exact ⟨a,member,fun b h => same_application wire d A z h member⟩
  · rintro ⟨a,h,_⟩
    exact ⟨a,(mem_tapes wire d A z a r).mp h⟩

variable (a : Application)

noncomputable def adversary (active : (tapes wire d A z a).Nonempty) :
    Adversary (a.lane (List.ofFn z)).types (a.lane (List.ofFn z)).types.RunningWitness where
  Tape := ↥(tapes wire d A z a)
  nonempty := active.to_subtype
  claim r := ((mem_tapes wire d A z a r.val).mp r.property).choose

theorem claim_ok (active : (tapes wire d A z a).Nonempty) (r : (adversary wire d A z a active).Tape) :
    accepted wire d A z r.val a ((adversary wire d A z a active).claim r) :=
  ((mem_tapes wire d A z a r.val).mp r.property).choose_spec

/-- One chain for each nonempty application fiber, conditional on the original
uniform tape being in that fiber. The terminal bound charges its valid break evidence. -/
theorem history (attack ext : MachineProfile) (sw : Wires) (ε : ℝ)
    (fold : AdaptiveScopedClosure.Knowledge wire attack (min d 64) sw ext ε)
    (adm : attack.Admits bits A) (active : (tapes wire d A z a).Nonempty) :
    ∃ ch : Chain (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))
        ((adversary wire d A z a active).stage (a.scheme (List.ofFn z)) fun _ _ w => w) (min d 64),
      ch.Efficient (extractorEfficient ext (Indexed sw z a)) ∧
      ((ch.last.missingWitness (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) (clearAccepts a (List.ofFn z))).card : ℝ) ≤
        (min d 64) * ε * Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))).card := by
  apply AdaptiveScopedClosure.history wire attack (min d 64) sw ext ε fold z a
  · exact (Fintype.card_le_of_injective Subtype.val Subtype.val_injective).trans
      (AdaptiveScopedClosure.actual_tapes attack adm z)
  · intro r
    exact decoded_output adm z r.val _ (claim_ok wire d A z a active r).1
  · intro r
    have h := claim_ok wire d A z a active r
    exact le_min h.2.1 (ClearVerifierDepth.accepted_steps a (List.ofFn z) _ h.2.2)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.DecodedStageClosure
