import tests.Whiteout.Slots
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Joint

/-! # Registered application rows and their initial claims -/

namespace Whiteout
open ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.DirectFresh
noncomputable section

structure Draw (K : Type) (n : ℕ) where
  alpha : Fin n → K
  gamma : K
  beta : K
  point : Fin n → K

structure Inputs (K : Type) where
  wasm : Draw K 21
  interleaving : Draw K 20
  omega : K
  mu : K
  rho : Fin 22 → K
  offsets : Fin 3 → Offset K
  lane : Fin 3 → K
  weights : Fin 3 → Fin 5 → ℕ → K

variable {K : Type} [Field K] {n : ℕ}

def Draw.rounds (d : Draw K n) (t : Fin n → Tail K) :=
  List.ofFn (fun i => fresh (d.alpha i) (d.point i) (t i))

def Draw.scale (d : Draw K n) := eqEval (List.ofFn d.alpha) (List.ofFn d.point)

def Inputs.rounds (p : Inputs K) (v : Values K) :=
  List.ofFn (fun i => main (p.rho i) (v.quadratic i))

theorem Draw.valid (d : Draw K n) (t : Fin n → Tail K) :
    ∀ m ∈ d.rounds t, m.Valid 8 := by
  intro m hm
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hm
  exact fresh_valid (d.alpha i) (d.point i) (t i)

theorem Inputs.valid (p : Inputs K) (v : Values K) :
    ∀ m ∈ p.rounds v, m.Valid 2 := by
  intro m hm
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hm
  exact main_valid (p.rho i) (v.quadratic i)

def Inputs.G (p : Inputs K) :=
  mle (List.ofFn p.rho) (combinedG p.weights p.omega p.mu)

def Inputs.first (p : Inputs K) (v : Values K) :=
  clear (v.named 0) (p.offsets 0) (p.lane 0) p.wasm.scale p.wasm.gamma +
  clear (v.named 1) (p.offsets 1) (p.lane 1) (p.wasm.scale * p.wasm.beta) p.wasm.gamma

def Inputs.second (p : Inputs K) (v : Values K) :=
  clear (v.named 2) (p.offsets 2) (p.lane 2) p.interleaving.scale p.interleaving.gamma

def Source (p : Inputs K) (W : ℕ → K) (v : Values K) : Prop :=
  replay 8 (p.wasm.rounds v.wasm) 0 (p.first v) ∧
  replay 8 (p.interleaving.rounds v.interleaving) 0 (p.second v) ∧
  replay 2 (p.rounds v) (combinedClaim v.named p.omega p.mu) (v.evaluation * p.G) ∧
  v.evaluation = mle (List.ofFn p.rho) W

def expected (p : Inputs K) (v : Values K) (i : Fin 3) := aux (v.named i) (p.offsets i)

def rows (p : Inputs K) (v : Values K) (z : Fin 3 → Aux K) : Prop :=
  (∀ i, valid (v.named i) (p.offsets i) (z i)) ∧
  runRows (p.wasm.rounds v.wasm) 0 =
    residual (v.named 0) (p.offsets 0) (z 0) (p.lane 0) p.wasm.scale p.wasm.gamma +
    residual (v.named 1) (p.offsets 1) (z 1) (p.lane 1) (p.wasm.scale * p.wasm.beta) p.wasm.gamma ∧
  runRows (p.interleaving.rounds v.interleaving) 0 =
    residual (v.named 2) (p.offsets 2) (z 2) (p.lane 2) p.interleaving.scale p.interleaving.gamma ∧
  runRows (p.rounds v)
    (∑ i : Fin 3, ∑ j : Fin 5, v.named i j * (p.mu ^ i.val * p.omega ^ j.val)) -
      p.G * v.evaluation = 0

def Satisfied (p : Inputs K) (W : ℕ → K) (pads wire : Slots K) : Prop :=
  rows p (decode (wire - pads)) (decodeAux (wire - pads)) ∧
    wire 358 - pads 358 = mle (List.ofFn p.rho) W

def send (p : Inputs K) (v : Values K) (pads : Slots K) : Slots K :=
  pack v (expected p v) + pads

theorem initial (p : Inputs K) (v : Values K) :
    (∑ i : Fin 3, ∑ j : Fin 5, v.named i j * (p.mu ^ i.val * p.omega ^ j.val)) =
    combinedClaim v.named p.omega p.mu := by
  unfold combinedClaim
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem rows_iff (p : Inputs K) (W : ℕ → K) (v : Values K) (z : Fin 3 → Aux K) :
    (rows p v z ∧ v.evaluation = mle (List.ofFn p.rho) W) ↔
      Source p W v ∧ z = expected p v := by
  have eq : (∀ i, valid (v.named i) (p.offsets i) (z i)) ↔ z = expected p v := by
    simp only [valid_iff, expected, funext_iff]
  unfold rows Source
  rw [eq, replay_iff (p.wasm.valid v.wasm), replay_iff (p.interleaving.valid v.interleaving),
    replay_iff (p.valid v), initial, sub_eq_zero, mul_comm p.G]
  constructor
  · rintro ⟨⟨rfl, w, i, m⟩, y⟩
    simp only [expected, residual_aux] at w i
    exact ⟨⟨w, i, m, y⟩, rfl⟩
  · rintro ⟨⟨w, i, m, y⟩, rfl⟩
    simp only [expected, residual_aux]
    exact ⟨⟨trivial, w, i, m⟩, y⟩

theorem sound (p : Inputs K) (W : ℕ → K) (pads wire : Slots K)
    (h : Satisfied p W pads wire) :
    Source p W (decode (wire - pads)) ∧ send p (decode (wire - pads)) pads = wire := by
  obtain ⟨ok, hz⟩ := (rows_iff p W (decode (wire - pads)) (decodeAux (wire - pads))).mp h
  refine ⟨ok, ?_⟩
  rw [send, ← hz, pack_decode, sub_add_cancel]

theorem complete (p : Inputs K) (W : ℕ → K) (v : Values K) (pads : Slots K)
    (h : Source p W v) : Satisfied p W pads (send p v pads) := by
  change rows p (decode (send p v pads - pads)) (decodeAux (send p v pads - pads)) ∧
    (decode (send p v pads - pads)).evaluation = _
  rw [rows_iff, send, add_sub_cancel_right, decode_pack, decodeAux_pack]
  exact ⟨h, rfl⟩

theorem exact_iff (p : Inputs K) (W : ℕ → K) (pads wire : Slots K) :
    Satisfied p W pads wire ↔ ∃! v, Source p W v ∧ send p v pads = wire := by
  constructor
  · intro h
    refine ⟨_, sound p W pads wire h, ?_⟩
    rintro v ⟨_, rfl⟩
    rw [send, add_sub_cancel_right, decode_pack]
  · rintro ⟨v, ⟨h, rfl⟩, _⟩
    exact complete p W v pads h

end
end Whiteout
