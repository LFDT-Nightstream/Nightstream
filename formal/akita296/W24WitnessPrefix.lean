import W24WitnessGame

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

def zeroPayload : Payload := fun g => (commit (W24Link.keys 0 g) 0).1
def zeroRow : W24Link.Row E 3 7 7 7 := W24Link.blank E
def zeroOpening := W24Link.dataAt 0 0 zeroRow

theorem zeroPoint : zeroRow.coords = List.replicate 24 0 := by
  simp only [zeroRow, W24Link.Row.coords, W24Link.blank, Pi.zero_def,
    List.ofFn_const, List.replicate_append_replicate]

theorem zeroValue :
    zeroRow.value = NightstreamFPrime.Spec.Compression.Lib.mle zeroRow.coords (lifted E 0) := by
  rw [zeroPoint, ← List.nil_append (List.replicate 24 (0 : E)),
    NightstreamFPrime.Spec.Compression.Lib.mle_append_zeros]
  change (0 : E) = algebraMap Zq E 0
  exact (map_zero _).symm

variable {Id : Type} {A : Type} [Registration A] (registry : Id → A) (entry : Id)

theorem inputPrefix (payload : Payload) (input : W24Link.Data E)
    (query : input.row₀.coords = List.replicate 24 0) :
    ∃ p : Transcript Id, p.rest.length = 75 ∧ (p.wire 0).data.1.1 = entry ∧
      commitment (p.wire 0) = payload ∧ commitment (p.wire 75) = payload ∧
      opening (p.wire 75) = input ∧ Page.read.nonce (p.wire 75) < responseTries ∧
      application registry p = some true := by
  let data := ((entry, payload), input)
  have car : Carries (Send E) 4 Page.read (fun w : Message Id => w.data) :=
    Page.carries id Function.surjective_id
  obtain ⟨sent, moves, size, fits, length, held, realize⟩ :=
    (walkPublicValue (Registration.rows (registry entry)) input.row₀.value).bundle car data
  obtain ⟨first, firstEq, _, reads⟩ := car data sent size fits
  let p : Transcript Id := ⟨first, moves, by rw [length]; decide⟩
  have h : 74 < moves.length := by omega
  have last : p.wire 75 = moves[74].2 := by
    change (moves[74]?.map Prod.snd).getD first = _
    rw [List.getElem?_eq_getElem h]
    rfl
  have atLast : (p.wire 75).data = data ∧ Page.read.nonce (p.wire 75) < responseTries := by
    rw [last]
    exact held _ (List.getElem_mem h)
  have atFirst : (p.wire 0).data = data := firstEq
  refine ⟨p, length, by rw [atFirst], ?_, ?_, ?_, atLast.2, ?_⟩
  · unfold commitment
    rw [atFirst]
  · unfold commitment
    rw [atLast.1]
  · unfold opening
    rw [atLast.1]
  · have pointEq : point (p.wire 75) 0 = List.replicate 24 0 := by
      unfold point opening
      rw [atLast.1]
      exact query
    have valueEq : value (p.wire 75) 0 = input.row₀.value := by
      unfold value opening
      rw [atLast.1]
    have regEq : registered registry (p.wire 0) = Registration.rows (registry entry) := by
      unfold registered
      rw [atFirst]
    have taken : p.rest.take 75 = moves := by
      change moves.take 75 = moves
      rw [← length, List.take_length]
    unfold application
    rw [pointEq, valueEq, regEq, taken]
    exact realize first fun place inside => by rw [Nat.zero_add]; exact reads _ inside

theorem zeroPrefix :
    ∃ p : Transcript Id, p.rest.length = 75 ∧ (p.wire 0).data.1.1 = entry ∧
      commitment (p.wire 0) = zeroPayload ∧ commitment (p.wire 75) = zeroPayload ∧
      opening (p.wire 75) = zeroOpening ∧ Page.read.nonce (p.wire 75) < responseTries ∧
      application registry p = some true :=
  inputPrefix registry entry zeroPayload zeroOpening zeroPoint

theorem application_take (p : Transcript Id) :
    application registry (p.take 75) = application registry p := by
  unfold application
  rw [Prefix.wire_take (by decide : 0 ≤ 75), Prefix.wire_take (le_refl 75)]
  have taken : (p.take 75).rest.take 75 = p.rest.take 75 := by
    simp [Prefix.take]
  rw [taken]

def payloadFor (s : W24.SetupVector) (w : Table) : Payload :=
  fun g => (commit (W24Link.keys s g) w).1

def queriedRow (w : Table) : W24Link.Row E 3 7 7 7 :=
  {zeroRow with value := NightstreamFPrime.Spec.Compression.Lib.mle zeroRow.coords (lifted E w)}

theorem queryCoords (v : E) :
    ({zeroRow with value := v} : W24Link.Row E 3 7 7 7).coords = List.replicate 24 0 :=
  zeroPoint

theorem queriedValue (w : Table) :
    (queriedRow w).value =
      NightstreamFPrime.Spec.Compression.Lib.mle (queriedRow w).coords (lifted E w) := by
  dsimp only [queriedRow, W24Link.Row.coords]

theorem acceptedAt (s : W24.SetupVector) (w : Table)
    (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) (fits : W24Link.Fits E s w) :
    ∃ q : Transcript Id, (q.wire 0).data.1.1 = entry ∧
      commitment (q.wire 0) = payloadFor s w ∧
      opening (q.wire 75) = W24Link.dataAt s w (queriedRow w) ∧ Accepted registry s q := by
  obtain ⟨p, length, chosen, init, last, opened, low, ran⟩ := inputPrefix registry entry
    (payloadFor s w) (W24Link.dataAt s w (queriedRow w)) (queryCoords _)
  have car : W24Link.CanSend Page.read (@opening Id) :=
    W24Link.pageCanSend Prod.snd fun z => ⟨((entry, payloadFor s w), z), rfl⟩
  obtain ⟨q, keep, checks⟩ :=
    W24Link.extend car s w commitment value point p length low last rfl rfl
      (by rw [opened]; exact queriedValue w) (by rw [opened]; rfl)
      live fits
  have h₀ := Prefix.wire_take (by decide : 0 ≤ 75) q
  have h₇₅ := Prefix.wire_take (le_refl 75) q
  rw [keep] at h₀ h₇₅
  rw [h₀] at chosen init
  rw [h₇₅] at last opened
  rw [← keep, application_take] at ran
  exact ⟨q, chosen, init, opened, ran, last.trans init.symm, checks⟩

/-- For every registered choice the entire verifier accepts a path at setup zero.
The path uses a zero equality factor in both batches and makes no claim that
the registered computations have an honest nonzero witness. -/
theorem acceptedZero :
    ∃ q : Transcript Id, (q.wire 0).data.1.1 = entry ∧
      commitment (q.wire 0) = zeroPayload ∧ Accepted registry 0 q := by
  obtain ⟨q, chosen, init, _, ok⟩ :=
    acceptedAt registry entry 0 0 (fun _ _ => rfl) (W24Link.fits_zero E)
  exact ⟨q, chosen, init, ok⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.acceptedAt
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.acceptedZero
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.zeroPrefix
end
end ProtogaLattice.Akita.Fresh24.Starstream
