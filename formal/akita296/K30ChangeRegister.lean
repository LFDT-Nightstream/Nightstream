import K30ChangeRegisterBytes
import W24CreateVerifier
import Batteries.Tactic.OpenPrivate

/-! # DR-039. Public spend checks for the coordinator, loaded Coin, payment and interleaving -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000

namespace ProtogaLattice.Akita.K30.Change.Register

open Exec Exec.IVC.Lane.Change
open Exec.Memory (F natWord)
open Fresh24.Transaction (WasmTerminal Finished interleavingStart wasmColumns interleavingColumns
  commChain finalIO Method)
open private Fresh24.Transaction.record Fresh24.Transaction.methodWords
  Fresh24.Transaction.commitBlock from W24CreateCommitment

-- Starstream dd77197, flat_value_root and value_schema for (i32, i64, i32, i64, i32).
def storage (amount initial : ℕ) : List F :=
  let header := Fresh24.Transaction.commitBlock (Vector.replicate 4 0)
    [0x4a424f4e, 1, 0x4c465353, 5, 10, 0, 7, 0]
  (Fresh24.Transaction.commitBlock header [1, natWord amount, 0, 1, natWord initial, 0, 2]).toList

-- crates/pgl-starstream/src/transaction.rs, transaction_commitment, packed roles 2, 1, 3.
def commitment (s : Spend) (coordinator loaded payment : Root) : Root :=
  let input := Fresh24.Transaction.record (Vector.replicate 4 0) 0x53540001
    (1 :: storage s.input.amount 100)
  let method := Fresh24.Transaction.record input 0x53540002 (Fresh24.Transaction.methodWords debit)
  let entry := Fresh24.Transaction.record method 0x53540008
    (Fresh24.Transaction.methodWords script ++ [1, 0, 0, 0])
  let change := Fresh24.Transaction.record entry 0x53540003
    (1 :: storage s.change.amount 100 ++ List.ofFn loaded)
  let continued := Fresh24.Transaction.record change 0x53540004 (Fresh24.Transaction.methodWords debit)
  let paid := Fresh24.Transaction.record continued 0x53540003
    (3 :: storage s.paid 10 ++ List.ofFn payment)
  let issued := Fresh24.Transaction.record paid 0x53540004 (Fresh24.Transaction.methodWords debit)
  let result := Fresh24.Transaction.record issued 0x53540006 (2 :: List.ofFn coordinator)
  (Fresh24.Transaction.record result 0x53540007 []).get

abbrev Runs := Fin 4 → Invocation

def Widths (xs : Runs) : Prop :=
  (xs 0).terminal.app.length = wasmColumns.length ∧ (xs 1).terminal.app.length = wasmColumns.length ∧
  (xs 2).terminal.app.length = wasmColumns.length ∧ (xs 3).terminal.app.length = interleavingColumns.length

def Size (i : Fin 4) (ep : Endpoint) : Prop :=
  ep.ram.length = (if i = 3 then 4096 else 128) ∧ ep.app.length = (if i = 3 then 32 else 47)

def Matches (s : Spend) (xs : Runs) (h : Widths xs) : Prop :=
  (∀ i, (xs i).tx = s.change.tx ∧ Size i (xs i).initial ∧ Size i (xs i).terminal) ∧
  WasmTerminal h.1 ∧ WasmTerminal h.2.1 ∧ WasmTerminal h.2.2.1 ∧
  (xs 3).initial.app = interleavingStart ∧ Finished h.2.2.2 ∧
  finalIO h.2.2.2 = commitment s (commChain h.1) (commChain h.2.1) (commChain h.2.2.1)

instance (xs : Runs) : Decidable (Widths xs) := by unfold Widths; infer_instance

instance (s : Spend) (xs : Runs) (h : Widths xs) : Decidable (Matches s xs h) := by
  unfold Matches Size WasmTerminal Finished
  infer_instance

def check (s : Spend) (xs : Runs) : Bool :=
  if h : Widths xs then decide (Matches s xs h) else false

theorem check_iff (s : Spend) (xs : Runs) :
    check s xs = true ↔ ∃ h : Widths xs, Matches s xs h := by
  unfold check
  split
  · rename_i h
    simp [h]
  · rename_i h
    simp [h]

variable (initial : Fin 4 → Coin → Endpoint) (layouts : Fin 4 → Layout)

def registration : Ledger.Registration where
  start := issued
  a := a
  b := b
  c := c
  init := initial
  g := layouts
  check s xs := check s xs = true

def accepts (last : Ends) : Bool :=
  let r := registration initial layouts
  decide (replay r.start r.a r.b r.c = some r.c.change ∧
    [r.start.tx, r.a.change.tx, r.b.change.tx, r.c.change.tx].Nodup ∧
    ∀ j : Fin 3, check (![r.a, r.b, r.c] j) (fun i => Ledger.lanes r last i j) = true)

theorem sound {last : Ends} (ok : accepts initial layouts last = true) :
    Ledger.Check (registration initial layouts) last := by
  unfold accepts at ok
  obtain ⟨replayed, distinct, checked⟩ := of_decide_eq_true ok
  exact ⟨replayed, distinct, ⟨rfl, rfl, rfl, rfl⟩, rfl, ⟨rfl, rfl, rfl⟩, checked⟩

-- DR-039, CoinVerifier::new and CoinVerifier::verify in starstream-live.patch.
def wasmStart (i : Fin 4) : List F :=
  List.ofFn fun j : Fin 47 => match j.val with
    | 4 => if i = 0 then 119 else if i = 1 then 93 else 12
    | 5 | 6 => if i = 0 then 1 else if i = 1 then 6 else 3
    | 11 => 1
    | 12 => 65536
    | 20 | 21 => if i = 0 then 28 else if i = 1 then 25 else 19
    | 26 => if i = 0 then 2 else if i = 1 then 5 else 3
    | 27 => if i = 0 then 41 else if i = 1 then 33 else 20
    | _ => 0

def loaded (coin : Coin) : List UInt32 :=
  List.ofFn fun j : Fin 128 => match j.val with
    | 34 | 38 | 48 | 49 | 51 => 1
    | 36 | 50 => coin.amount.toUInt32
    | 40 | 52 => 100
    | 42 | 53 => 2
    | _ => 0

def starts (i : Fin 4) (coin : Coin) : Endpoint :=
  if i = 3 then ⟨List.replicate 4096 0, interleavingStart, by rw [List.length_replicate]; decide, by decide⟩
  else ⟨if i = 1 then loaded coin else List.replicate 128 0, wasmStart i,
    by split <;> simp only [loaded, List.length_ofFn, List.length_replicate] <;> decide,
    by rw [wasmStart, List.length_ofFn]; decide⟩

def fixed (g : Fin 4 → Layout) : Ledger.Registration := registration starts g

end ProtogaLattice.Akita.K30.Change.Register

#audit_axioms ProtogaLattice.Akita.K30.Change.Register.check_iff
#audit_axioms ProtogaLattice.Akita.K30.Change.Register.sound
