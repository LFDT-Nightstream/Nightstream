import tests.Whiteout.RegisteredLayout
import tests.Whiteout.Completeness

/-! # Layout and challenge path for the three registered runs -/

namespace Whiteout

open ProtogaLattice.Compression ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => ProtogaLattice.Params.v1Modulus
local notation "E" => Fq2 Q 2

noncomputable section

namespace CreateProfile

variable {k g w : ℕ} {B : Fin g → DirectBatch E k 5}

def inputs (shape : CreateProfile B w) (d : CreateDraws) (owner : Fin k → Fin g)
    (A : Fin k → Fin 5 → ℕ → ℕ → E) (table : PublicTable k) : Inputs E := by
  cases shape
  exact d.inputs owner A table

def freshSafe {n : ℕ} (b : DirectBatch E 3 5) (A : Matrices E) (W : ℕ → E) (len : n = b.n)
    (draw : Draw E n) (t : Fin n → Tail E) : Prop :=
  FreshGood (fun j => b.residual (b.lane j) (b.columns 22 W A))
    (fun j => b.residual (b.ccs j) (b.columns 22 W A))
    (b.rounds (b.columns 22 W A)) (len ▸ draw) (len ▸ t)

def Good (shape : CreateProfile B w) (d : CreateDraws) (owner : Fin k → Fin g)
    (A : Fin k → Fin 5 → ℕ → ℕ → E) (table : PublicTable k) (W : ℕ → E) (v : Values E) : Prop := by
  cases shape with
  | @create B first second _ _ =>
    exact freshSafe (B 0) A W first d.wasm v.wasm ∧
      freshSafe (B 1) A W second d.interleaving v.interleaving ∧
      MainGood (d.inputs owner A table) W v

theorem layout (shape : CreateProfile B w) (d : CreateDraws) (owner : Fin k → Fin g)
    (A : Fin k → Fin 5 → ℕ → ℕ → E) (table : PublicTable k) (h : ColumnData B owner table) :
    RegisteredLayout (shape.inputs d owner A table) B owner A w := by
  cases shape with
  | create first second wasm inter =>
    exact .create (h.layout d A first second wasm inter 0 0)

theorem path (shape : CreateProfile B w) (d : CreateDraws) (owner : Fin k → Fin g)
    (A : Fin k → Fin 5 → ℕ → ℕ → E) (table : PublicTable k) (W : ℕ → E) (v : Values E)
    (h : ColumnData B owner table) (good : shape.Good d owner A table W v) :
    RegisteredPath (shape.inputs d owner A table) W v B owner A w := by
  cases shape with
  | create first second wasm inter =>
    let p := d.inputs owner A table
    exact .create ⟨h.layout d A first second wasm inter (p.first v) (p.second v),
      ⟨first, h.degree 0, rfl, good.1⟩,
      ⟨second, h.degree 1, rfl, good.2.1⟩, good.2.2⟩

end CreateProfile

variable {draws : ℕ} (r : Joint.Registered draws)
    (shape : CreateProfile r.batches r.profile.wVars) (d : CreateDraws)

def registeredInputs : Inputs E :=
  shape.inputs d r.split.group r.weights (publicTable r)

def RegisteredGood (W : ℕ → E) (v : Values E) : Prop :=
  shape.Good d r.split.group r.weights (publicTable r) W v

theorem registered_layout (lanes : PrivateLanes r) :
    RegisteredLayout (registeredInputs r shape d) r.batches r.split.group r.weights r.profile.wVars :=
  shape.layout d r.split.group r.weights (publicTable r) lanes.data

theorem registered_path (W : ℕ → E) (v : Values E)
    (lanes : PrivateLanes r) (good : RegisteredGood r shape d W v) :
    RegisteredPath (registeredInputs r shape d) W v r.batches r.split.group r.weights r.profile.wVars :=
  shape.path d r.split.group r.weights (publicTable r) W v lanes.data good

end
end Whiteout
