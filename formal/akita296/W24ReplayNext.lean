import W24ReplayPrefix
import W24CausalCellsAll
import W24CausalData

/-! DR-034. The next Akita query uses only earlier oracle replies.
The two terminal inputs are fixed before either terminal digest is read. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (cellsOf)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open W24Terminal Replayer
open W24Link
open W24Link.PrefixLaw (K)
open W24Link.Work.Law (Stage stage)
open DirectBytes (Draws)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

def nextCells (early : List Move) (pub : Public) (proof : ByteArray) (ms : Array Replay.Message)
    (k : ℕ) : Canonical.Cells K :=
  if k = 75 then cellsOf early k
  else Canonical.localCells K pub (Work.state pub proof ms (Work.index k)) k

theorem nextCells_eq {pub : Public} {proof : ByteArray} {ms : Array Replay.Message}
    {y u : Coupling.Y} {k zMax rice : ℕ} (early : List Move)
    (initial : pub.sponge = Timeline.sponge y)
    (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof ms).1 = none)
    (lo : 75 ≤ k) (hi : k < 568) (same : ∀ i : Stage, stage i < k → y i = u i) :
    nextCells early {pub with sponge := Timeline.sponge u} proof ms k =
      Canonical.cells K early pub proof ms k := by
  unfold nextCells
  split
  · rename_i eq
    exact ((Canonical.slices (E := K) early pub proof ms).prefixCells k eq.le).symm
  · have core := CausalState.core_eq initial layout scripted replayed lo hi same _ le_rfl
    refine Eq.trans ?_ (Canonical.localCells_eq K early layout scripted replayed (by omega : 76 ≤ k) (by omega))
    exact Canonical.localCells_core K rfl rfl core k

namespace Input
variable {Id : Type} {cfg : Protocol Id}
  (x : Input cfg) (d : Draws) (log : Log) (u : Coupling.Y)

/-- Later cells and the final response are never part of a challenge address. -/
def pending : Submission Id where
  raw := x.raw
  pages k :=
    if k < 75 then (x.initialPages (PrefixLaw.expected d)).pages k
    else
      let pub := (x.publicFor d u).sealed
      let ms := messages pub x.proof
      ⟨((x.entry, x.body.payload), CanonicalData.fromLog pub x.proof ms log #[] (x.row d) k),
        nextCells (x.early d) pub x.proof ms k, CanonicalData.nonce32 pub x.proof ms k,
        Transaction.Wire.Native.Responses.atPage pub x.proof ms k⟩

variable (y : Coupling.Y)

def finalLog := completeLog (x.publicFor d y).sealed x.proof

theorem pending_eq
    (accepted : verifyProof (x.publicFor d y) x.proof = .verdict .accept)
    (sent : log = x.finalLog d y) (k : ℕ) (hi : k < 568)
    (same : ∀ i : Stage, stage i < k → y i = u i) :
    (x.pending d log u).pages k = (x.restored d y).pages k := by
  subst log
  by_cases lt : k < 75
  · simp only [pending, ite_eq_left lt]
    exact x.initial_eq _ _ y k lt fun _ _ => rfl
  let pub := x.publicFor d y
  let plan := cfg.schedule x.entry
  have layout : pub.layout = layout24 plan.zMax plan.rice := rfl
  have checked := verifyProof_scripted ((verifyProof_accept_iff pub _).mp accepted).2
  have initial : pub.sealed.sponge = Timeline.sponge y := rfl
  obtain ⟨ms, full, z, b, n, h⟩ := ofReplay K pub x.proof layout accepted
  have replayed := h.checkpoints.replayed
  have seen : messages pub.sealed x.proof = ms := by
    rw [messages, h.checkpoints.decoded]
  have data := CausalData.fromLog_eq initial layout checked replayed (le_of_not_gt lt) hi same
    (x.finalLog d y) #[] (response pub.sealed x.proof ms) (x.row d)
  have ns := CausalData.nonce32_eq initial layout checked replayed (le_of_not_gt lt) hi same
  have cs := nextCells_eq (x.early d) initial layout checked replayed (le_of_not_gt lt) hi same
  simp only [pending, ite_eq_right lt]
  let other := {pub.sealed with sponge := Timeline.sponge u}
  have seen' : messages other x.proof = ms := seen
  change (⟨((x.entry, x.body.payload), CanonicalData.fromLog other x.proof (messages other x.proof)
      (x.finalLog d y) #[] (x.row d) k), nextCells (x.early d) other x.proof (messages other x.proof) k,
      CanonicalData.nonce32 other x.proof (messages other x.proof) k,
      Transaction.Wire.Native.Responses.atPage other x.proof (messages other x.proof) k⟩ : Starstream.Message Id) =
    (x.assemble d pub.sealed (messages pub.sealed x.proof) (x.finalLog d y)
      (response pub.sealed x.proof (messages pub.sealed x.proof))).pages k
  rw [seen', seen]
  unfold other
  rw [data, ns, cs]
  rfl

theorem pending_request
    (accepted : verifyProof (x.publicFor d y) x.proof = .verdict .accept)
    (sent : log = x.finalLog d y) (i : Stage) (same : ∀ j : Stage, j.val < i.val → u j = y j) :
    request (x.pending d log u) (stage i) = request (x.restored d y) (stage i) := by
  apply request_eq
  intro k le
  have high : stage i < 568 := Nat.add_lt_add_left i.isLt 75
  apply x.pending_eq d log u y accepted sent k (le.trans_lt high)
  intro j lt
  exact (same j (Nat.lt_of_add_lt_add_left (lt.trans_le le))).symm

end Input

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.nextCells_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.pending_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.pending_request

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw
