import tests.Whiteout.Prover
import tests.Whiteout.Gate
import tests.Whiteout.CompletionPadding

namespace Whiteout.Execution

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh Whiteout.Adapter
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

abbrev Native := Registration → Packet.Claim → Option (Chunk 241)

def backend (get : Packet.Coefficients) (native : Native) (reg : Registration) (c : Packet.Claim) :=
  let x := c.body.instanceFor reg (get reg c.trace)
  (native reg c).any (Completion.gate x c.body.payload)

variable {n : ℕ} (r : Joint.Registered n) (shape : CreateProfile r.batches r.profile.wVars)

def verify (native : Native) :=
  Packet.verify (registration r shape) (coefficients r shape) (backend (coefficients r shape) native)

structure Accepted (native : Native) (bs : Bytes) (c : Packet.Claim) (v : Chunk 241) : Prop where
  prepared : Packet.prepare (registration r shape) (coefficients r shape) bs = some c
  verified : native (registration r shape) c = some v
  reductions : Completion.Consistent c.body.payload v
  terminal : Completion.check c.body.payload (Completion.capture v) = true

theorem verify_iff (native : Native) (bs : Bytes) :
    verify r shape native bs = true ↔ ∃ c v, Accepted r shape native bs c v := by
  unfold verify
  rw [Packet.verify_iff]
  constructor
  · rintro ⟨c, h, a⟩
    unfold backend at a
    cases nv : native (registration r shape) c with
    | none => rw [nv] at a; contradiction
    | some v =>
      rw [nv] at a
      have hgate := (Completion.gate_iff ..).mp a
      exact ⟨c,v,h,nv,hgate.2.1,hgate.2.2⟩
  · rintro ⟨c,v,h⟩
    refine ⟨c,h.prepared,?_⟩
    unfold backend
    rw [h.verified]
    apply (Completion.gate_iff ..).mpr
    have read := ((Packet.prepare_iff ..).mp h.prepared).1
    have pins := (Packet.pinned read).2.2.2.2
    exact ⟨⟨rfl, pins.1, pins.2.2⟩,h.reductions,h.terminal⟩

variable {V T : Type} [AddCommGroup V] [Module E V] [AddCommGroup T] [Module E T]

structure Evidence (c : Packet.Claim) (v : Chunk 241) (a : LinearOpening.View E V T)
    (labels : ℕ → E) (bounds : Sigma.Bounds E V) where
  columns : Completion.Columns
  opened : Completion.Opened c.body.payload (Completion.capture v) columns
  outside : Completion.Good c.body.payload (Completion.capture v) (columns.tables (Completion.capture v))
  reduce : Completion.Claims c.body.payload (Completion.capture v) (columns.tables (Completion.capture v)) →
    LinearOpening.Fork a c.query labels bounds
  binding : Sigma.Binding (LinearOpening.system a c.query labels) bounds

variable {r shape} {native : Native} {bs : Bytes} {c : Packet.Claim} {v : Chunk 241}
  {a : LinearOpening.View E V T} {labels : ℕ → E} {bounds : Sigma.Bounds E V}

def recover (accepted : Accepted r shape native bs c v)
    (e : Evidence c v a labels bounds) : V :=
  let sums := Completion.transfer_opened accepted.terminal e.opened e.outside
  (e.reduce sums).recover a c.query labels bounds

theorem same_opening (accepted : Accepted r shape native bs c v)
    (e : Evidence c v a labels bounds)
    (noCancel : ¬Residual.cancelled c.rows (a.pads (recover accepted e)) labels) :
    LinearOpening.Opened a c.query (recover accepted e) :=
  (LinearOpening.extracted a c.query labels bounds
    (e.reduce (Completion.transfer_opened accepted.terminal e.opened e.outside))
    e.binding noCancel).1

theorem sound (accepted : Accepted r shape native bs c v) (lanes : PrivateLanes r)
    (e : Evidence c v a labels bounds)
    (noCancel : ¬Residual.cancelled c.rows (a.pads (recover accepted e)) labels)
    (W : ℕ → ZMod Q) (base : a.table (recover accepted e) = RegisteredLanes.embedTable W)
    (good : RegisteredGood r shape (draws c.trace) (RegisteredLanes.embedTable W)
      (decode (c.body.wire - a.pads (recover accepted e)))) :
    r.Extracted W ∧ (r.FalseClaim → r.Collision W) := by
  obtain ⟨_, rows, last⟩ := same_opening accepted e noCancel
  rw [base] at last
  exact extracted r shape accepted.prepared lanes W _ rows last good

theorem honest_response (prepared : Packet.prepare (registration r shape)
    (coefficients r shape) bs = some c)
    (W : ℕ → ZMod Q) (s y : V) (challenge : E) (weights : ℕ → E)
    (linked : a.matrix s = a.target) (base : a.table s = RegisteredLanes.embedTable W)
    (sat : Satisfied (registeredInputs r shape (draws c.trace)) (RegisteredLanes.embedTable W)
      (a.pads s) c.body.wire) :
    let p := LinearOpening.system a c.query weights
    Sigma.Equations p (Sigma.commit p s y) challenge (y + challenge • s) := by
  have ok := (application r shape prepared _ _).mpr sat
  apply Sigma.complete
  apply LinearOpening.valid_of_opened
  exact ⟨linked, ok.1, by rw [base]; exact ok.2⟩

end
end Whiteout.Execution
