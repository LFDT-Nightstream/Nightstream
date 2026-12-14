import ProtogaLattice.Claims.Compression.Nightstream.JointCreate
import W24CreateLedgers
import W22FoldWork
import tests.Meta.AxiomAudit

/-! # DR-043 ledger execution, complete batches and method-table binding -/

namespace ProtogaLattice.Tests.JointLedger

open Akita Akita.Automatic
open Akita.Fresh24.Transaction.Wire.Deployed (create)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open Exec Exec.IVC.Lane.Live

set_option maxRecDepth 8192
set_option synthInstance.maxSize 512
set_option maxHeartbeats 800000
attribute [local instance] Circuit.fact_nonSquare_v1

def LedgerTen : Prop :=
  ∀ {bytes : ℕ} {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (R : Registry) (parse : Reader (Body bytes))
    (p : Family R bytes Tape) (pad : Padding R bytes) (P : Programs R bytes Tape),
    (∀ r s z, (p r s z).QueryBound 2097152) →
    directAdvantage R parse p pad + foldedAdvantage R parse p pad ≤ 1 / 2^12 →
    Projectable R parse p pad P (1 / 2^20) →
    (∀ x, chance R (binding R parse p pad P x) ≤ 1 / 2^13) →
    (∀ x, chance R (collision R parse p pad P x) ≤ 1 / 2^13) →
    (∀ x, chance R (target R parse p pad P x) ≤ 1 / 2^13) →
    ∃ x : Schedule R P, ∀ r i, Ledger.Registered R r i →
      chance R (Ledger.forgery R r parse p) ≤ chance R (Ledger.failure R r parse p pad P x) ∧
      chance R (Ledger.failure R r parse p pad P x) ≤ 830 / 2^20 ∧
      (830 : ℝ) / 2^20 < 1 / 2^10 ∧ Ledger.Work R parse p pad i ∧
      ∀ a s z b, visits R parse p pad P x a s z b i ≤ 189

theorem ledgerTen : LedgerTen := @Claims.Nightstream.joint_ledger_ten

def AuthorizedCreateTen : Prop :=
  ∀ {bytes : ℕ} {Tape : Type} [Fintype Tape] [Nonempty Tape] (d : Authorized.Setup)
    (parse : Reader (Body bytes)) (p : Family (Authorized.registry d) bytes Tape)
    (pad : Padding (Authorized.registry d) bytes),
    let R := Authorized.registry d
    (∀ a s z, (p a s z).QueryBound 2097152) →
    directAdvantage R parse p pad ≤ 1 / 2^12 →
    chance R (Ledger.directCollision R parse p pad) ≤ 1 / 2^13 →
    chance R (Ledger.forgery R Authorized.schedule parse p) ≤
      chance R (Ledger.directFailure R Authorized.schedule parse p pad) ∧
    chance R (Ledger.directFailure R Authorized.schedule parse p pad) ≤
      1 / 2^35 + 1 / 2^12 + 1 / 2^13 ∧
    (1 : ℝ) / 2^35 + 1 / 2^12 + 1 / 2^13 < 1 / 2^10 ∧ Ledger.Work R parse p pad none

theorem authorizedCreateTen : AuthorizedCreateTen := @Claims.Nightstream.authorized_create_ten

def LedgerDirectTen : Prop :=
  ∀ {bytes : ℕ} {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (R : Registry) (parse : Reader (Body bytes))
    (p : Family R bytes Tape) (pad : Padding R bytes) (r : LiveSchedule),
    Ledger.Registered R r none →
    (∀ a s z, (p a s z).QueryBound 2097152) →
    directAdvantage R parse p pad ≤ 1 / 2^12 →
    chance R (Ledger.directCollision R parse p pad) ≤ 1 / 2^13 →
    chance R (Ledger.forgery R r parse p) ≤ chance R (Ledger.directFailure R r parse p pad) ∧
    chance R (Ledger.directFailure R r parse p pad) ≤ 1 / 2^35 + 1 / 2^12 + 1 / 2^13 ∧
    (1 : ℝ) / 2^35 + 1 / 2^12 + 1 / 2^13 < 1 / 2^10 ∧ Ledger.Work R parse p pad none

theorem ledgerDirectTen : LedgerDirectTen := @Claims.Nightstream.joint_ledger_direct_ten

open scoped BigOperators

def LedgerFoldTen : Prop :=
  ∀ {bytes : ℕ} {Tape : Type} [Fintype Tape] [Nonempty Tape]
    {Coin : Type} [Fintype Coin] [Nonempty Coin]
    (R : Registry) (v : Folded) (parse : Reader (Body bytes))
    (p : Family R bytes Tape) (pad : Padding R bytes) (pool : Ledger.Fold.Extractors R bytes Tape Coin)
    (r : LiveSchedule),
    Ledger.Registered R r (some v) →
    (∀ a s z, (p a s z).QueryBound 2097152) →
    foldedAdvantage R parse p pad ≤ 1 / 2^12 →
    Ledger.Fold.Knowledge R v parse p pad pool (1 / 2^19) →
    (∀ y, (𝔼 d, chance R (Ledger.Fold.binding R v parse p pad pool y d)) ≤ 1 / 2^13) →
    (∀ y, (𝔼 d, chance R (Ledger.Fold.collision R v parse p pad pool y d)) ≤ 1 / 2^13) →
    ∃ y : Ledger.Fold.Plan v pool,
      chance R (Ledger.forgery R r parse p) ≤
        (𝔼 d, chance R (Ledger.Fold.failure R v parse p pad pool y d r)) ∧
      (𝔼 d, chance R (Ledger.Fold.failure R v parse p pad pool y d r)) ≤
        1 / 2^32 + (512 + 2 * ((∑ c, (v.val c).val : ℕ) : ℝ)) / 2^20 ∧
      Ledger.Fold.allowance v ≤ 1 / 2^32 + 890 / 2^20 ∧
      (1 : ℝ) / 2^32 + 890 / 2^20 < 1 / 2^10 ∧ Ledger.Work R parse p pad (some v) ∧
      (∀ d a s z b, (∑ c, (Ledger.Fold.measured R v parse p pad pool y d a s z b c).2) ≤
        Ledger.Fold.count v) ∧ Ledger.Fold.count v ≤ 189

theorem ledgerFoldTen : LedgerFoldTen := @Claims.Nightstream.joint_ledger_fold_ten

theorem create_methods :
    Ledger.dictionary create = create.script :: create.methods ∧
    (methodROM (Ledger.dictionary create)).length = 24 := by
  have sorted : Ledger.dictionary create = create.script :: create.methods := by
    unfold Ledger.dictionary createDictionary
    apply List.mergeSort_of_pairwise
    decide
  exact ⟨sorted, by rw [sorted, methodROM_length]; rfl⟩

theorem batches :
    completeBatches 1 1 1 ∧ completeBatches 8 8 64 ∧
    ¬completeBatches 8 8 0 ∧ ¬completeBatches 8 8 63 ∧
    ¬completeBatches 8 7 64 ∧ ¬completeBatches 1 65 65 := by decide

variable (R : Registry) (r : LiveSchedule) (m : Ledger.Metadata)
  {bytes : ℕ} (parse : Reader (Body bytes)) (a : Seed) (s : Supply)
  (q : Answer R a bytes) (oracle : Tables R a bytes)

theorem positive (ok : Ledger.Registered R r q.1)
    (passes : verify R parse a s q oracle) :
    Ledger.verify R r parse a s ⟨r, Ledger.header q.1⟩ q oracle :=
  ⟨(Ledger.admits_iff _ _ _ _).mpr ⟨ok, rfl, rfl⟩, passes⟩

theorem rejects_header (changed : m.header ≠ Ledger.header q.1) :
    ¬Ledger.verify R r parse a s m q oracle :=
  fun h => changed ((Ledger.admits_iff _ _ _ _).mp h.1).2.2

theorem rejects_profile (changed : m.schedule.automatic ≠ r.automatic) :
    ¬Ledger.verify R r parse a s m q oracle :=
  fun h => changed (congrArg LiveSchedule.automatic ((Ledger.admits_iff _ _ _ _).mp h.1).2.1)

theorem rejects_counts (changed : r.counts ≠ List.ofFn (steps q.1)) :
    ¬Ledger.verify R r parse a s m q oracle :=
  fun h => changed h.1.1.1

theorem rejects_partial (c : Fin 3) (partialBatch : ¬(R.run c).geometry.n ∣ steps q.1 c) :
    ¬Ledger.verify R r parse a s m q oracle :=
  fun h => partialBatch (h.1.1.2.1 c).2.2.2

theorem rejects_dictionary (changed : m.schedule.methods ≠ Ledger.dictionary R.tx) :
    ¬Ledger.verify R r parse a s m q oracle := by
  intro h
  exact changed ((congrArg LiveSchedule.methods ((Ledger.admits_iff _ _ _ _).mp h.1).2.1).trans
    h.1.1.2.2.1)

theorem rejects_word (p : Fin m.schedule.methods.length) (j : Fin 8)
    (changed : (Ledger.image R)[8 * p.val + j.val]? ≠ some (m.schedule.methods.get p j).toNat) :
    ¬Ledger.verify R r parse a s m q oracle :=
  fun h => changed (Ledger.method_word R r q.1 m h.1 p j)

theorem recovered_lengths (o : Ledger.Output R) (w : Ledger.Histories R)
    (got : Ledger.Realizes R r o w) (c : Fin 3) :
    r.counts[c.val]? = some (w c).length := by
  rw [got.1, List.getElem?_ofFn, dite_eq_left c.isLt]

variable {Tape : Type} (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Programs R bytes Tape) (x : Schedule R P) (i : Tag) (z : Tape) (b : Bank R a bytes)

theorem original_packet (reg : Ledger.Registered R r i) :
    Ledger.accepted R r parse p a s z b ↔ chosen R p a s z b = i ∧
      verify R parse a s (submitted R p a s z b) (Automatic.oracle R a b) := by
  constructor
  · intro ok
    exact ⟨Ledger.chosen_eq R r parse p i a s z b reg ok, ok.choose_spec.2⟩
  · rintro ⟨same, ok⟩
    refine ⟨⟨r, Ledger.header i⟩, ?_, ok⟩
    change Ledger.Admits R r (chosen R p a s z b) _
    rw [same]
    exact (Ledger.admits_iff ..).mpr ⟨reg, rfl, rfl⟩

theorem exact_execution (reg : Ledger.Registered R r i)
    (ok : Ledger.accepted R r parse p a s z b)
    (good : ¬Ledger.failure R r parse p pad P x a s z b) (c : Fin 3) :
    let w := Ledger.history R parse p pad P x a s z b i c
    w.length = steps i c ∧
      ((R.run c).statement (steps i c) (Ledger.original R p a s z b c)).Executes
        ((R.run c).trace w) := by
  have got : Ledger.Delivered R r parse p pad P x a s z b :=
    Classical.byContradiction fun h => good ⟨ok, h⟩
  have realized := got.2
  rw [Ledger.chosen_eq R r parse p i a s z b reg ok] at realized
  have len := congrFun (List.ofFn_injective (realized.1.symm.trans reg.1)) c
  refine ⟨len, ?_⟩
  rw [← len]
  exact realized.2.1 c

section Reached

open Ledger.Fold

theorem exact_counts :
    List.ofFn (steps (some three)) = [3, 1, 1] ∧ count three = 2 ∧
      count ⟨![63, 63, 63], ⟨0, by decide⟩⟩ = 189 ∧ completeBatches 1 3 3 ∧
      ¬completeBatches 2 3 3 := by decide

variable {Coin : Type} (pool : Extractors R bytes Tape Coin)
  (v : Folded) (y : Plan v pool) (d : Draw v Coin) (c : Fin 3) (k : Fin (v.val c).val)

local instance : NeZero (three.val 0).val := ⟨by decide⟩

theorem first_request (u u' : Plan three pool) (e e' : Draw three Coin) :
    request R three parse p pad pool u e a s z b 0 1 =
      request R three parse p pad pool u' e' a s z b 0 1 := by
  apply request_congr
  · intro j h
    have lt : j.val < 2 := j.isLt
    exact (Nat.not_lt_of_ge (Nat.le_of_lt_succ lt) h).elim
  · intro j h
    have lt : j.val < 2 := j.isLt
    exact (Nat.not_lt_of_ge (Nat.le_of_lt_succ lt) h).elim

theorem second_request (u u' : Plan three pool) (e e' : Draw three Coin)
    (code : u 0 1 = u' 0 1) (coin : e ⟨0, 1⟩ = e' ⟨0, 1⟩) :
    request R three parse p pad pool u e a s z b 0 0 =
      request R three parse p pad pool u' e' a s z b 0 0 := by
  have at_one (j : Fin (three.val 0).val) (h : 0 < j) : j = 1 := by
    have hi : j.val < 2 := j.isLt
    have lo : 0 < j.val := h
    exact Fin.ext (show j.val = 1 by omega)
  apply request_congr
  · intro j h
    rw [at_one j h, code]
  · intro j h
    rw [at_one j h, coin]

theorem unreachable (rejected : chosen R p a s z b ≠ some v ∨ ¬Automatic.accepted R parse p a s z b) :
    request R v parse p pad pool y d a s z b c k = none := by
  unfold request
  exact ite_eq_right fun ok => rejected.elim (· ok.1) (· ok.2)

theorem observed_only (other : Bank R a bytes)
    (same : (p a s z).observed (Automatic.oracle R a b) =
      (p a s z).observed (Automatic.oracle R a other)) (u : pool.Code c) (coin : Coin) :
    call R p pool a s z b c u coin = call R p pool a s z other c u coin := by
  unfold call
  rw [same]

theorem failed_response (f : Protocols.IVC.FoldClaim (LaneTypes R c a))
    (ok : f.Accepted ((R.run c).app.scheme (List.ofFn a)) ((R.run c).app.relation (List.ofFn a))) :
    Failed R c a (some f) (fun _ => none) ∧
    Failed R c a (some f) (fun _ => some (noAnswer R c a)) ∧
    ¬Failed R c a none (fun _ => none) := by
  simp [failed_iff, answer, noAnswer_invalid, ok]

theorem folded_execution (reg : Ledger.Registered R r (some v))
    (ok : Ledger.accepted R r parse p a s z b)
    (good : ¬Ledger.Fold.failure R v parse p pad pool y d r a s z b) :
    let w := histories R v parse p pad pool y d a s z b c
    w.length = steps (some v) c ∧
      ((R.run c).statement (steps (some v) c) (Ledger.original R p a s z b c)).Executes
        ((R.run c).trace w) ∧
      (measured R v parse p pad pool y d a s z b c).2 = (v.val c).val := by
  have got : Ledger.Fold.Delivered R v parse p pad pool y d a s z b r :=
    Classical.byContradiction fun h => good ⟨ok, h⟩
  have len := congrFun (List.ofFn_injective (got.2.1.symm.trans reg.1)) c
  refine ⟨len, ?_, successful_calls R v parse p pad pool y d a s z b r reg got c⟩
  rw [← len]
  exact got.2.2.1 c

end Reached

end ProtogaLattice.Tests.JointLedger

#audit_axioms ProtogaLattice.Tests.JointLedger.ledgerTen
#audit_axioms ProtogaLattice.Tests.JointLedger.authorizedCreateTen
#audit_axioms ProtogaLattice.Tests.JointLedger.ledgerDirectTen
#audit_axioms ProtogaLattice.Tests.JointLedger.ledgerFoldTen
#audit_axioms ProtogaLattice.Tests.JointLedger.create_methods
#audit_axioms ProtogaLattice.Tests.JointLedger.batches
#audit_axioms ProtogaLattice.Tests.JointLedger.positive
#audit_axioms ProtogaLattice.Tests.JointLedger.rejects_header
#audit_axioms ProtogaLattice.Tests.JointLedger.rejects_profile
#audit_axioms ProtogaLattice.Tests.JointLedger.rejects_counts
#audit_axioms ProtogaLattice.Tests.JointLedger.rejects_partial
#audit_axioms ProtogaLattice.Tests.JointLedger.rejects_dictionary
#audit_axioms ProtogaLattice.Tests.JointLedger.rejects_word
#audit_axioms ProtogaLattice.Tests.JointLedger.recovered_lengths
#audit_axioms ProtogaLattice.Tests.JointLedger.original_packet
#audit_axioms ProtogaLattice.Tests.JointLedger.exact_execution
#audit_axioms ProtogaLattice.Tests.JointLedger.exact_counts
#audit_axioms ProtogaLattice.Tests.JointLedger.first_request
#audit_axioms ProtogaLattice.Tests.JointLedger.second_request
#audit_axioms ProtogaLattice.Tests.JointLedger.unreachable
#audit_axioms ProtogaLattice.Tests.JointLedger.observed_only
#audit_axioms ProtogaLattice.Tests.JointLedger.failed_response
#audit_axioms ProtogaLattice.Tests.JointLedger.folded_execution
