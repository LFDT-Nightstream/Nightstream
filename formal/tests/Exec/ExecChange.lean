import ProtogaLattice.Proofs.Compression.History.Change
import tests.Meta.AxiomAudit

/-!
# DR-039. Three Starstream spends under the v1 lane protocol

The ledger supplies the trusted starting output and the digest, output index, decoded
amounts and complete output bytes of each canonical transaction. The adapter checks the
transaction statements against the lane openings. No SHA-256 or CBOR theorem is assumed
from the lane proof.
-/

namespace ProtogaLattice.Tests.ExecChange

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.Lane.Change

local notation "Q" => Params.v1Modulus
attribute [local instance] fact_nonSquare_v1

/-- Sequential replay succeeds exactly for three positive, conserving spends of
the entire preceding output, including its outpoint and snapshot. -/
def V1ChangeReplay : Prop :=
  ∀ (start : Coin) (a b c : Spend),
    replay start a b c = some c.change ↔ a.Valid start ∧ b.Valid a.change ∧ c.Valid b.change

theorem v1ChangeReplay : V1ChangeReplay := replay_iff

/-- The joint lane count test admits a single invocation precisely for a
one-step batch with positive capacity. -/
def V1ChangeGeometry : Prop :=
  ∀ n capacity : ℕ, (1 ≤ n * capacity ∧ n ∣ 1) ↔ n = 1 ∧ 0 < capacity

theorem v1ChangeGeometry : V1ChangeGeometry := geometry

/-- For the registered issuance and payments, replay forces each change
amount. Distinct transaction IDs give distinct spent outpoints. -/
def V1CoinPayments : Prop :=
  ∀ (start : Coin) (a b c : Spend), replay start a b c = some c.change →
    [start.tx, a.change.tx, b.change.tx, c.change.tx].Nodup →
    start.amount = 100 → a.paid = 10 → b.paid = 10 → c.paid = 10 →
    a.change.amount = 90 ∧ b.change.amount = 80 ∧ c.change.amount = 70 ∧
    [(a.input.tx, a.input.index), (b.input.tx, b.input.index), (c.input.tx, c.input.index)].Nodup

theorem v1CoinPayments : V1CoinPayments := coin_payments

/-- Equal-length histories with the same final digest agree at every position or
give two different fixed-width inputs to the DR-039 history digest with equal outputs. -/
def V1HistoryBinding : Prop :=
  ∀ (xs ys : List Frame) (z : Root), xs.length = ys.length →
    xs.foldl advance z = ys.foldl advance z → xs = ys ∨ CollisionAt xs ys z

theorem v1HistoryBinding : V1HistoryBinding := history_binding

/-- Three checked spends conserve value and consume distinct outpoints given
distinct parent IDs. Each recovered lane agrees with the registered frames or
exhibits a collision at the same step of those two histories. -/
def V1ChangeSound : Prop :=
  ∀ (start : Coin) (a b c : Spend) (n : ℕ)
    (openings : Fin n → Fin 3 → Root × Root) (actual : Fin n → List Frame),
    replay start a b c = some c.change →
    start.tx ≠ a.change.tx → start.tx ≠ b.change.tx → a.change.tx ≠ b.change.tx →
    (∀ i, (actual i).length = 3) →
    (∀ i, (actual i).foldl advance 0 = (Frames a b c (openings i)).foldl advance 0) →
    b.input = a.change ∧ c.input = b.change ∧
      (a.input.tx, a.input.index) ≠ (b.input.tx, b.input.index) ∧
      (a.input.tx, a.input.index) ≠ (c.input.tx, c.input.index) ∧
      (b.input.tx, b.input.index) ≠ (c.input.tx, c.input.index) ∧
      start.amount = a.paid + b.paid + c.paid + c.change.amount ∧
      ∀ i, actual i = Frames a b c (openings i) ∨
        CollisionAt (actual i) (Frames a b c (openings i)) 0

theorem v1ChangeSound : V1ChangeSound := change_sound

/-- Every valid v1 witness run for a block refining the DR-039 transition
computes the same ordered history as its decoded transaction frames. -/
def V1ChangeRun : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    let X := v1LaneIVC h8 seed B spans
    ∀ (read : X.types.Witness → Frame),
      (∀ z w, X.scheme.valid z w → X.scheme.step z w = advance z (read w)) →
      ∀ (ws : List X.types.Witness) (z : Root), X.scheme.ValidRun z ws →
        ws.foldl X.scheme.step z = (ws.map read).foldl advance z

theorem v1ChangeRun : V1ChangeRun := change_run

/-- For a fitting v1 block whose transition realizes the history update, three
valid transaction witnesses give an accepted lane proof at the registered digest. -/
def V1ChangeComplete : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V1LaneFits h8 B spans → B.FitsSpans spans →
    let X := v1LaneIVC h8 seed B spans
    ∀ (read : X.types.Witness → Frame) (ws : List X.types.Witness),
      (∀ z w, X.scheme.valid z w → X.scheme.step z w = advance z (read w)) →
      X.scheme.ValidRun 0 ws → ws.length = 3 →
      X.scheme.Accepts X.finalCheck ⟨3, 0, (ws.map read).foldl advance 0,
        X.prove (v1LaneLayout h8 seed B spans) 0 ws⟩

theorem v1ChangeComplete : V1ChangeComplete := change_complete

/-- Given extraction for the accepted DR-039 digest vector, the recovered
invocations use the registered starts, transaction IDs and opened final states
and pass the public transaction checks, or collide on the compared histories
or endpoints. Ledger linkage and conservation hold in either case. -/
def V1PublicChangeSound : Prop :=
  ∀ g init check verify start a b c last,
    PublicAccepts g init check verify start a b c last →
    ∀ (executes : Lanes → Prop),
    (∀ ends, verify ends → ∃ actual, executes actual ∧ ∀ i, laneEnd (g i) (actual i) = ends i) →
    a.input = start ∧ b.input = a.change ∧ c.input = b.change ∧
    start.amount = a.paid + b.paid + c.paid + c.change.amount ∧
    ∃ actual, executes actual ∧
    ((actual = publicLanes start a b c init last ∧
      ∀ j, check (![a, b, c] j) (fun i => actual i j)) ∨
      Mismatch g actual (publicLanes start a b c init last))

theorem v1PublicChangeSound : V1PublicChangeSound := public_sound

/-- With valid DR-039 handoffs, distinct transaction IDs, registered starts,
successful statement checks and an accepted proof of the honest lane ends,
the final endpoints alone suffice to reconstruct the accepted statement. -/
def V1PublicChangeComplete : Prop :=
  ∀ (g : Fin 4 → Layout) (init : Fin 4 → Coin → Endpoint)
    (check : Spend → (Fin 4 → Invocation) → Prop) (verify : (Fin 4 → Root) → Prop)
    (start : Coin) (a b c : Spend) (actual : Lanes),
    a.Valid start → b.Valid a.change → c.Valid b.change →
    [start.tx, a.change.tx, b.change.tx, c.change.tx].Nodup →
    (∀ i j, (actual i j).tx = (![a,b,c] j).change.tx) →
    (∀ i j, (actual i j).initial = init i (![a,b,c] j).input) →
    (∀ j, check (![a,b,c] j) (fun i => actual i j)) →
    verify (fun i => laneEnd (g i) (actual i)) →
    PublicAccepts g init check verify start a b c (fun i j => (actual i j).terminal)

theorem v1PublicChangeComplete : V1PublicChangeComplete := public_complete

#audit_axioms ProtogaLattice.Tests.ExecChange.v1PublicChangeSound
#audit_axioms ProtogaLattice.Tests.ExecChange.v1PublicChangeComplete
#audit_axioms ProtogaLattice.Tests.ExecChange.v1ChangeGeometry
#audit_axioms ProtogaLattice.Tests.ExecChange.v1CoinPayments
#audit_axioms ProtogaLattice.Tests.ExecChange.v1ChangeReplay
#audit_axioms ProtogaLattice.Tests.ExecChange.v1HistoryBinding
#audit_axioms ProtogaLattice.Tests.ExecChange.v1ChangeSound
#audit_axioms ProtogaLattice.Tests.ExecChange.v1ChangeRun
#audit_axioms ProtogaLattice.Tests.ExecChange.v1ChangeComplete

end ProtogaLattice.Tests.ExecChange
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Change.change_complete
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Change.change_run
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Change.change_sound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Change.coin_payments
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Change.geometry
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Change.history_binding
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Change.public_complete
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Change.public_sound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Change.replay_iff
