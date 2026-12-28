import tests.Whiteout.Execution
import tests.Whiteout.OnlineMask

/-! # Correctness and distribution of honest issuance -/

namespace Whiteout.Execution

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh Whiteout.Adapter
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

private theorem points (t : Trace) :
    Canonical.points t = (draws t).point := by
  funext g
  fin_cases g <;> rfl

private theorem inputs (t : Trace) (d : Canonical.PublicData) :
    Canonical.inputs d t = (draws t).inputs d.owner d.matrices d.known := by
  unfold Canonical.inputs
  rw [points]
  rfl

variable {k g w : ℕ} {B : Fin g → DirectBatch E k 5}

def issue (shape : CreateProfile B w) (owner : Fin k → Fin g)
    (A : Fin k → Fin 5 → ℕ → ℕ → E) (table : PublicTable k) (s : Canonical.Session)
    (W : ℕ → E) (pads : Slots E) : Option (Slots E × Trace) := by
  cases shape with
  | create a b _ _ =>
    exact Canonical.issue s ⟨a,b⟩ ⟨owner,A,table⟩ W pads

theorem issue_correct (shape : CreateProfile B w) (owner : Fin k → Fin g)
    (A : Fin k → Fin 5 → ℕ → ℕ → E) (table : PublicTable k) (s : Canonical.Session)
    (W : ℕ → E) (pads wire : Slots E) (t : Trace)
    (data : ColumnData B owner table) (degrees : ∀ i, (B i).Degree)
    (clear : Cleared B A W w) (sent : issue shape owner A table s W pads = some (wire,t)) :
    s.read wire = some t ∧ Satisfied (shape.inputs (draws t) owner A table) W pads wire := by
  cases shape with
  | @create B a b wasm inter =>
    let d : Canonical.PublicData := ⟨owner,A,table⟩
    have valid : d.Matches B :=
      ⟨data.routes, fun i j e => (data.known i j e).symm,
        fun i j x _ => congrFun (data.noShift i j) x, data.lane, data.ccs, wasm, inter⟩
    have h := Canonical.issued_satisfied s ⟨a,b⟩ valid W degrees data.degree clear pads wire t sent
    rw [inputs t d] at h
    exact h

theorem issue_uniform (shape : CreateProfile B w) (owner : Fin k → Fin g)
    (A : Fin k → Fin 5 → ℕ → ℕ → E) (table : PublicTable k) (s : Canonical.Session)
    (W : ℕ → E) (test : Option (Slots E × Trace) → ℝ) :
    Privacy.average (fun pads => test (issue shape owner A table s W pads)) =
      Privacy.average (fun wire => test ((s.read wire).map (wire, ·))) := by
  cases shape with
  | create a b _ _ =>
    exact Canonical.issue_uniform s ⟨a,b⟩ ⟨owner,A,table⟩ W test

variable {n : ℕ} (r : Joint.Registered n) (shape : CreateProfile r.batches r.profile.wVars)

def session (commitment pads : ByteArray) : Canonical.Session :=
  let reg := registration r shape
  ⟨2, reg.key, List.ofFn (fun i => List.ofFn (reg.runs i)), commitment, pads⟩

def prove (commitment padCommitment : ByteArray) (W : ℕ → ZMod Q) (pads : Slots E) :=
  issue shape r.split.group r.weights (publicTable r) (session r shape commitment padCommitment)
    (RegisteredLanes.embedTable W) pads

def honestClaim (b : Packet.Body) (t : Trace) : Packet.Claim :=
  let x := b.instanceFor (registration r shape) (coefficients r shape (registration r shape) t)
  ⟨b, t, x.rows t⟩

theorem complete {bs : Bytes} {b : Packet.Body} {t : Trace} (lanes : PrivateLanes r)
    (W : ℕ → ZMod Q) (pads : Slots E)
    (clear : Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars)
    (sent : prove r shape b.commitment b.payload.padCommitment W pads = some (b.wire, t))
    (encoded : Packet.read (registration r shape) bs = some b) :
    let c := honestClaim r shape b t
    Packet.prepare (registration r shape) (coefficients r shape) bs = some c ∧
    c.rows.check pads = true ∧ b.payload.evaluation - pads 358 =
      ProtogaLattice.Compression.Lib.mle (List.ofFn t.rho) (RegisteredLanes.embedTable W) := by
  let reg := registration r shape
  let p := registeredInputs r shape (draws t)
  let c := honestClaim r shape b t
  obtain ⟨read, sat⟩ := issue_correct shape r.split.group r.weights (publicTable r)
    (session r shape b.commitment b.payload.padCommitment) _ pads b.wire t lanes.data
    r.batchDegree clear sent
  have same : (coefficients r shape reg t).inputs t p.weights = p := inputs_eq r shape t
  have hw := congrArg (fun x => x.wasm.scale) same.symm
  have hi := congrArg (fun x => x.interleaving.scale) same.symm
  have prepared : Packet.prepare reg (coefficients r shape) bs = some c :=
    (Packet.prepare_iff ..).mpr ⟨encoded, (Adapter.prepare_iff ..).mpr ⟨read, hw, hi, rfl⟩⟩
  have rows := (application r shape prepared _ pads).mpr sat
  have pin := (Packet.pinned encoded).2.2.2.2.1
  exact ⟨prepared, rows.1, (congrArg (· - pads 358) pin).trans rows.2⟩

end
end Whiteout.Execution
