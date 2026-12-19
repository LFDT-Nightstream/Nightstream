import W24HistoryProgram

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.Fresh24.History.LedgerChecks

open NightstreamFPrime.Spec.Compression.Akita.Digest
open Factored.Small.Ideal.Paired (Block)
open Factored.Small.Ideal.Short (Point Input DigestValue)

variable {K R M D A : Type} (key : ℕ → K) (message : ℕ → M) (out : A)

def spend (branch : Bool) : ℕ → Run K R M D A
  | 0 => .done out
  | n + 1 => if branch then .challenge (key n) fun _ => spend branch n
    else .digest (message n) fun _ => spend branch n

theorem spend_total (branch : Bool) (n : ℕ) :
    (spend (R := R) (D := D) key message out branch n).Total n := by
  induction n with
  | zero => exact .done _ _
  | succ n ih =>
    rw [spend]
    split
    · exact .challenge _ _ _ fun _ => ih
    · exact .digest _ _ _ fun _ => ih

variable (choose : R → Bool)

def switchAfterFirst (n : ℕ) : Run K R M D A :=
  .challenge (key n) fun answer => spend key message out (choose answer) n

theorem switch_total (n : ℕ) : (switchAfterFirst (D := D) key message out choose n).Total (n+1) :=
  .challenge _ _ _ fun _ => spend_total ..

theorem switch_length (fs : K → R) (hash : M → D) (n : ℕ) :
    ((switchAfterFirst key message out choose n).trace fs hash).length = n + 1 := by
  have exact_length (branch : Bool) (j : ℕ) :
      ((spend key message out branch j).trace fs hash).length = j := by
    induction j with
    | zero => rfl
    | succ j ih =>
      rw [spend]
      split <;> simp only [Run.trace, List.length_cons, ih]
  rw [switchAfterFirst, Run.trace, List.length_cons, exact_length]

theorem extra_call (fs : K → R) (hash : M → D) (n : ℕ) :
    ¬ (switchAfterFirst (D := D) key message out choose n).Total n := by
  intro bound
  have calls := bound.length_le fs hash
  rw [switch_length] at calls
  exact Nat.not_succ_le_self _ calls

variable {Id : Type} {n : ℕ} (points : ℕ → Point (SlotId Id n)) (inputs : ℕ → Input)
  (b : Bundle Id n) (branch : Block → Bool)

def registered : Producer Id Unit n where
  run _ _ := switchAfterFirst points inputs b branch 1022
  ledger _ _ := ⟨0, 0, 0, 1023, 0⟩
  worst _ _ := by decide
  bound _ _ := switch_total ..

theorem at_limit (setup : W24.SetupVector) (fs : Point (SlotId Id n) → Block) (hash : Input → DigestValue) :
    let p := registered points inputs b branch
    (p.ledger setup ()).W = 1023 ∧
      ((p.run setup ()).trace fs hash).length = 1023 :=
  ⟨rfl, switch_length points inputs b branch fs hash 1022⟩

end ProtogaLattice.Akita.Fresh24.History.LedgerChecks

#audit_axioms ProtogaLattice.Akita.Fresh24.History.LedgerChecks.switch_total
#audit_axioms ProtogaLattice.Akita.Fresh24.History.LedgerChecks.switch_length
#audit_axioms ProtogaLattice.Akita.Fresh24.History.LedgerChecks.extra_call
#audit_axioms ProtogaLattice.Akita.Fresh24.History.LedgerChecks.at_limit
