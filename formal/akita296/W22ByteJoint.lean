import W22BytePadding
import W22ByteReceipt
import W22ByteRecovery
import W22ByteModes

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.ROM

open Exec Exec.IVC Exec.IVC.Lane
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W22 W22.Native
open Fresh24.W24Terminal (Last)
open Fresh24.Factored.Small.Ideal.Short (tag_array)
local notation "digestTag" => Fresh24.Factored.Small.Ideal.Short.tag
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
local notation "K" => BodyCodec.E
noncomputable section

open Ledger
open W22.BodyCodec (reader)
attribute [local instance low] Classical.propDecidable

variable (d : Authorized.Setup) {Tape : Type} (p : Producers d Tape)
local notation "reg" => registry d

open scoped BigOperators

variable (pad : Padding (registry d) BodyCodec.width)
    [Fintype Tape] [Nonempty Tape]

private theorem widen (test : Test) {a : Seed} {s : W22.Supply} {v : Option Result}
    (h : observed d test a s v) : observed d allResults a s v := by
  obtain ⟨x, eq, ok, _⟩ := h
  exact ⟨x, eq, ok, trivial⟩

omit [Nonempty Tape] in
theorem failure_le (test : Test) :
    failure d p pad test ≤ failure d p pad allResults := by
  refine add_le_add ?_ (Automatic.mono reg ?_)
  · unfold Submitted.uncleanAccepted
    refine Finset.expect_le_expect fun a _ => Finset.expect_le_expect fun s _ =>
      Finset.expect_le_expect fun z _ => Finset.expect_le_expect fun h _ =>
      Finset.expect_le_expect fun fs _ => ?_
    split
    · rename_i yes
      rw [ite_eq_left ⟨yes.1, widen d test yes.2⟩]
    · split <;> norm_num
  · intro a s t b bad
    exact ⟨⟨bad.1.1, widen d test bad.1.2⟩, bad.2⟩

theorem joint (lim : Bounded d p)
    (akita : directAdvantage reg reader (family d p (padding d)) (padding d) ≤ 1 / 2 ^ 12)
    (hash : chance reg (directCollision reg reader (family d p (padding d)) (padding d)) ≤ 1 / 2 ^ 13) :
    (∀ test, probability d p test = chance reg (recovered d p (padding d) test) + failure d p (padding d) test) ∧
    probability d p (falseOutput d) ≤ failure d p (padding d) allResults ∧
    failure d p (padding d) allResults ≤ 1 / 2 ^ 200 + 1 / 2 ^ 35 + 1 / 2 ^ 12 + 1 / 2 ^ 13 ∧
    (1 : ℝ) / 2 ^ 200 + 1 / 2 ^ 35 + 1 / 2 ^ 12 + 1 / 2 ^ 13 < 1 / 2 ^ 10 ∧
    Ledger.Work reg reader (family d p (padding d)) (padding d) none := by
  obtain ⟨_, _, bound, num, work⟩ := recovery_ten d p (padding d) allResults lim akita hash
  exact ⟨fun t => split_probability d p (padding d) t, (false_eq d p (padding d)).le.trans (failure_le d p (padding d) _),
    bound, num, work⟩

end
end ProtogaLattice.Akita.Automatic.Authorized.ROM

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.failure_le
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.joint
