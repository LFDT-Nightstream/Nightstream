import W24WitnessPrefix

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.Starstream

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open ProtogaLattice.Exec.IVC.HeterogeneousFresh (collect)
open ProtogaLattice.Compression.Lib Polynomial
open W24Link (Coord Reply Send drive Moves)

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local notation "PG" => ProtogaLattice.Compression.Game
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section

open NightstreamFPrime.Spec.RandomOracle (expect_pos)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

theorem finalWire {Wire Answer : Type} [Nonempty Answer] {n : ℕ}
    (accept : Prefix Wire Answer n → Prop) (proof : ℕ → Wire) (table : Address Wire n → Answer)
    (i : ℕ) (le : i ≤ n) :
    ((transcript n accept).final (.done proof) table).wire i = proof i := by
  rw [final_done]
  let path := pointPath n accept proof (fun p => table p.address)
  have step (j : ℕ) (h : j ≤ n) :
      (path j).rest.length = j ∧ ∀ i ≤ j, (path j).wire i = proof i := by
    induction j with
    | zero => exact ⟨rfl, fun i hi => by rw [Nat.eq_zero_of_le_zero hi]; rfl⟩
    | succ j ih =>
      obtain ⟨length, same⟩ := ih (by omega)
      let p := path j
      have len : p.rest.length = j := length
      have room : p.rest.length < n := by omega
      let move := (table p.address, proof (p.rest.length + 1))
      have grow : path (j + 1) = p.snoc move room := transcript_step _ p _ room
      rw [grow]
      refine ⟨by simp [Prefix.snoc, len], fun i hi => ?_⟩
      by_cases old : i ≤ j
      · have bound : i ≤ p.rest.length := by omega
        rw [← Prefix.wire_take (le_refl i) (p.snoc move room), Prefix.take_snoc _ _ _ bound,
          Prefix.wire_take (le_refl i)]
        exact same _ old
      · have eq : i = p.rest.length + 1 := by omega
        exact (Prefix.wire_of (point := p.snoc move room)
          (before := p.rest) (after := []) (move := move) rfl eq).trans (congrArg proof eq.symm)
  exact (step n le_rfl).2 i le

variable {Id : Type} {A : Type} [Registration A] (registry : Id → A) (entry : Id)

abbrev Responses (Id : Type) := Address (Message Id) 568 → Reply Slot

def runProof (s : W24.SetupVector) (prover : Producer Id) (table : Responses Id) : Transcript Id :=
  (transcript 568 (Accepted registry s)).final prover table

theorem changedFirst (proof : ℕ → Message Id) (changed : Message Id)
    (different : commitment changed ≠ commitment (proof 75))
    (s : W24.SetupVector) (table : Responses Id) :
    ¬ Accepted registry s (runProof registry s
      (.done (fun i => if i = 0 then changed else proof i)) table) := by
  apply rejects_changed_commitment
  unfold runProof
  rw [finalWire _ _ _ 75 (by decide), finalWire _ _ _ 0 (by decide)]
  exact Ne.symm different

def code (c : Payload) : Rq 32 := c 0 ⟨0, by decide⟩

def delta : Rq 32 := ofCoeffs fun i => if i = 0 then 1 else 0

def edit (w : Message Id) : Message Id :=
  let payload : Payload := fun _ _ => code (commitment w) + delta
  {w with data := ((w.data.1.1, payload), w.data.2)}

theorem editChanges (w : Message Id) : commitment (edit w) ≠ commitment w := by
  intro eq
  have h : code (commitment w) + delta = code (commitment w) := congrArg code eq
  have zero : delta = 0 := add_left_cancel (h.trans (add_zero _).symm)
  have bad := congrArg (fun x : Rq 32 => NightstreamFPrime.Spec.Compression.Akita.coeff x 0) zero
  dsimp only [delta] at bad
  rw [coeff_ofCoeffs _ (by decide), NightstreamFPrime.Spec.Compression.Akita.coeff_zero] at bad
  exact one_ne_zero bad

/-- An accepted transcript and a one-field edit of its first page. Resampling
every challenge for the edited proof still results in rejection. -/
theorem alteredControl :
    ∃ p : Transcript Id, (p.wire 0).data.1.1 = entry ∧ Accepted registry 0 p ∧
      ∀ (s : W24.SetupVector) (table : Responses Id),
        ¬ Accepted registry s (runProof registry s
          (.done (fun i => if i = 0 then edit (p.wire 0) else p.wire i)) table) := by
  obtain ⟨p, chosen, _, ok⟩ := acceptedZero registry entry
  refine ⟨p, chosen, ok, changedFirst registry _ _ ?_⟩
  rw [ok.sameCommitment]
  exact editChanges _

def chosenAndAccepted (s : W24.SetupVector) (p : Transcript Id) :=
  p.first.data.1.1 = entry ∧ Accepted registry s p

def uniformMass {A B : Type} [Fintype A] [Fintype B] (event : A → B → Prop) : ℝ :=
  𝔼 x, 𝔼 y, if event x y then (1 : ℝ) else 0

theorem eventPositive {A B : Type} [Fintype A] [Fintype B] (event : A → B → Prop)
    (witness : ∃ a b, event a b) :
    0 < uniformMass event := by
  obtain ⟨a, b, ok⟩ := witness
  unfold uniformMass
  refine expect_pos ?_ (item := a) ?_
  · exact fun _ => Finset.expect_nonneg fun _ _ => by split <;> norm_num
  · refine expect_pos (fun _ => by split <;> norm_num) (item := b) ?_
    rw [ite_eq_left ok]
    norm_num

/-- Every registry entry has positive acceptance mass under uniform setup and
oracle responses. This witnesses nonempty support only. It uses the zero setup
and zero equality factors and gives no honest-prover success bound. -/
theorem positiveAcceptance [Finite Id] :
    ∃ prover : Producer Id, prover.QueryBound 0 ∧
      0 < uniformMass (fun s table =>
        chosenAndAccepted registry entry s (runProof registry s prover table)) := by
  obtain ⟨p, chosen, _, ok⟩ := acceptedZero registry entry
  refine ⟨.done p.wire, .done _ _, ?_⟩
  let event := fun (s : W24.SetupVector) (table : Responses Id) =>
    chosenAndAccepted registry entry s (runProof registry s (.done p.wire) table)
  have okEvent : event 0 (W24Link.replyTable p) := by
    unfold event runProof
    have len : p.rest.length = 568 := by
      obtain ⟨len, _⟩ := ok.suffix
      exact len
    rw [W24Link.final_eq _ p len]
    exact ⟨chosen, ok⟩
  refine eventPositive _ ?_
  exact ⟨0, W24Link.replyTable p, okEvent⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.positiveAcceptance
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.alteredControl
end
end ProtogaLattice.Akita.Fresh24.Starstream
