import W24LinkData

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section


open NightstreamFPrime.Spec.RandomOracle (OracleComp expect_pos)
open scoped BigOperators

attribute [local instance low] Classical.propDecidable

variable {Wire Slot Setup : Type} [Nonempty Slot] {n : ℕ}

def replyTable (p : Prefix Wire Slot n) (key : Address Wire n) : Slot :=
  (p.reply key.rest.length).getD (Classical.arbitrary Slot)

theorem final_eq (accept : Prefix Wire Slot n → Prop) (p : Prefix Wire Slot n)
    (whole : p.rest.length = n) :
    (transcript n accept).final (.done p.wire) (replyTable p) = p := by
  rw [final_done]
  have step (i : ℕ) (le : i ≤ n) :
      pointPath n accept p.wire (fun t => replyTable p t.address) i = p.take i := by
    induction i with
    | zero => rfl
    | succ i ih =>
      have inside : i < p.rest.length := by omega
      have len : (p.take i).rest.length = i := by
        simp [Prefix.take, Nat.le_of_lt inside]
      rw [pointPath, ih (by omega), transcript_step _ _ _ (by omega)]
      refine Prefix.ext rfl ?_
      change (p.take i).rest ++ [(replyTable p (p.take i).address, p.wire ((p.take i).rest.length + 1))] =
        p.rest.take (i + 1)
      rw [List.take_succ_eq_append_getElem inside, replyTable, Prefix.length_address, len]
      simp only [Prefix.wire, Prefix.reply, List.getElem?_eq_getElem inside, Option.map_some,
        Option.getD_some, Prod.mk.eta]
      rfl
  rw [step n le_rfl]
  exact Prefix.ext rfl (by simp [Prefix.take, ← whole])

variable [Finite Wire] [Fintype Slot] [Fintype Setup]

theorem positiveAt (accept : Prefix Wire Slot n → Prop) (p : Prefix Wire Slot n)
    (whole : p.rest.length = n) (ok : accept p) :
    0 < 𝔼 table : Address Wire n → Slot,
      if accept ((transcript n accept).final (.done p.wire) table) then (1 : ℝ) else 0 := by
  refine expect_pos (fun _ => by split <;> norm_num) (item := replyTable p) ?_
  simp [final_eq accept p whole, ok]

/-- One accepting complete transcript at one setup gives positive mass in the
uniform setup and random-oracle experiment, even for a zero-query proof. -/
theorem positive (accept : Setup → Prefix Wire Slot n → Prop) (s : Setup) (p : Prefix Wire Slot n)
    (whole : p.rest.length = n) (ok : accept s p) :
    ∃ prover : OracleComp (Address Wire n) Slot (ℕ → Wire), prover.QueryBound 0 ∧
      0 < 𝔼 setup, 𝔼 table : Address Wire n → Slot,
        if accept setup ((transcript n (accept setup)).final prover table)
        then (1 : ℝ) else 0 := by
  refine ⟨.done p.wire, .done _ _, expect_pos ?_ (item := s) (positiveAt (accept s) p whole ok)⟩
  exact fun _ => Finset.expect_nonneg fun _ _ => by split <;> norm_num

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.positiveAt
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.positive
end
end ProtogaLattice.Akita.Fresh24.W24Link
