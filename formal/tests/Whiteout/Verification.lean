import tests.Whiteout.Prover
import tests.Whiteout.Gate
import tests.Whiteout.IntegerNorm

/-! # Verification of registered packets and response evidence -/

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

structure SamePrefix (c d : Packet.Claim) : Prop where
  commitment : c.body.commitment = d.body.commitment
  pads : c.body.payload.padCommitment = d.body.payload.padCommitment
  wire : c.body.wire = d.body.wire
  masked : c.body.payload.maskedPrefix = d.body.payload.maskedPrefix
  auxiliary : c.body.payload.maskedAuxiliary = d.body.payload.maskedAuxiliary
  rho : c.body.payload.sigma.rhoNonce = d.body.payload.sigma.rhoNonce
  first : c.body.payload.sigma.first = d.body.payload.sigma.first
  attempt : c.body.payload.sigma.attempt = d.body.payload.sigma.attempt

theorem SamePrefix.query {c d : Packet.Claim} (h : SamePrefix c d)
    {reg : Registration} {get : Packet.Coefficients} {bs ds : Bytes}
    (left : Packet.prepare reg get bs = some c) (right : Packet.prepare reg get ds = some d) :
    c.query = d.query := by
  have l := (prepare_iff ..).mp ((Packet.prepare_iff ..).mp left).2
  have u := (prepare_iff ..).mp ((Packet.prepare_iff ..).mp right).2
  have lc : c.body.trace reg = some c.trace := l.1
  have rc : d.body.trace reg = some d.trace := u.1
  have same : c.trace = d.trace := by
    unfold Packet.Body.trace at lc rc
    rw [h.commitment,h.pads,h.wire] at lc
    exact Option.some.inj (lc.symm.trans rc)
  rw [Packet.Claim.query,Packet.Claim.query,l.2.2.2,u.2.2.2]
  unfold Packet.Body.instanceFor
  rw [same,h.commitment,h.pads,h.wire]

structure Response (c : Packet.Claim) (v : Chunk 241) (a : LinearOpening.View E V T)
    (labels : ℕ → E) (bounds : Sigma.Bounds E V) (first : Sigma.First E (T × E)) where
  columns : Completion.Columns
  projection : Completion.Projection
  challenge : E
  z : V
  opened : Completion.Opened c.body.payload (Completion.capture v) columns
  outside : Completion.Good c.body.payload (Completion.capture v) (columns.tables (Completion.capture v))
  transpose : Completion.Transpose columns projection (Completion.capture v)
  batch : Completion.OutsideBatch c.body.payload columns projection (Completion.capture v)
  admissible : bounds.admissible challenge
  equations : Completion.Separate c.body.payload columns projection (Completion.capture v) →
    Sigma.Equations (LinearOpening.system a c.query labels) first challenge z
  digits : ℕ → ℤ
  integral : Completion.Integral columns digits
  size : bounds.size z ≤ Real.sqrt (Completion.squaredLength digits : ℝ)
  radius : Real.sqrt 913991147879040 ≤ bounds.H

structure Replay (c : Packet.Claim) (a : LinearOpening.View E V T)
    (labels : ℕ → E) (bounds : Sigma.Bounds E V) (first : Sigma.First E (T × E)) where
  oracle : Native
  bytes : Bytes
  claim : Packet.Claim
  record : Chunk 241
  checked : Accepted r shape oracle bytes claim record
  prefixEq : SamePrefix c claim
  response : Response claim record a labels bounds first

structure Evidence (c : Packet.Claim) (v : Chunk 241) (a : LinearOpening.View E V T)
    (labels : ℕ → E) (bounds : Sigma.Bounds E V) where
  first : Sigma.First E (T × E)
  original : Response c v a labels bounds first
  second : Replay r shape c a labels bounds first
  third : Replay r shape c a labels bounds first
  cd : original.challenge ≠ second.response.challenge
  ce : original.challenge ≠ third.response.challenge
  de : second.response.challenge ≠ third.response.challenge
  binding : Sigma.Binding (LinearOpening.system a c.query labels) bounds

variable {r shape} {native : Native} {bs : Bytes} {c : Packet.Claim} {v : Chunk 241}
  {a : LinearOpening.View E V T} {labels : ℕ → E} {bounds : Sigma.Bounds E V}
  {first : Sigma.First E (T × E)}

theorem Response.accepted (d : Response c v a labels bounds first)
    (checked : Accepted r shape native bs c v) :
    Sigma.Accepted (LinearOpening.system a c.query labels) bounds first d.challenge d.z := by
  have separate := Completion.transfer_separate checked.terminal d.opened d.outside d.transpose d.batch
  have valid := (Packet.pinned ((Packet.prepare_iff ..).mp checked.prepared).1).2.2.2.1
  have length := (Completion.exact_norm valid d.integral separate.norm).2
  refine ⟨d.equations separate,d.admissible,d.size.trans ((Real.sqrt_le_sqrt ?_).trans d.radius)⟩
  exact_mod_cast length

theorem Replay.accepted (d : Replay r shape c a labels bounds first)
    (checked : Accepted r shape native bs c v) :
    Sigma.Accepted (LinearOpening.system a c.query labels) bounds first
      d.response.challenge d.response.z := by
  rw [d.prefixEq.query checked.prepared d.checked.prepared]
  exact d.response.accepted d.checked

def Evidence.fork (e : Evidence r shape c v a labels bounds)
    (checked : Accepted r shape native bs c v) : LinearOpening.Fork a c.query labels bounds :=
  ⟨e.first,e.original.challenge,e.second.response.challenge,e.third.response.challenge,
   e.original.z,e.second.response.z,e.third.response.z,e.original.accepted checked,
   e.second.accepted checked,e.third.accepted checked,e.cd,e.ce,e.de⟩

def recover (accepted : Accepted r shape native bs c v)
    (e : Evidence r shape c v a labels bounds) : V :=
  (e.fork accepted).recover a c.query labels bounds

theorem same_opening (accepted : Accepted r shape native bs c v)
    (e : Evidence r shape c v a labels bounds)
    (noCancel : ¬Residual.cancelled c.rows (a.pads (recover accepted e)) labels) :
    LinearOpening.Opened a c.query (recover accepted e) :=
  (LinearOpening.extracted a c.query labels bounds
    (e.fork accepted)
    e.binding noCancel).1

theorem sound (accepted : Accepted r shape native bs c v) (lanes : PrivateLanes r)
    (e : Evidence r shape c v a labels bounds)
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
