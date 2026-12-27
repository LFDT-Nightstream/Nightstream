import tests.Whiteout.RegisteredColumns

/-! # Output points and the layout of private lanes -/

namespace Whiteout

open ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => ProtogaLattice.Params.v1Modulus
local notation "E" => Fq2 Q 2

noncomputable section

structure CreateDraws where
  wasm : Draw E 21
  interleaving : Draw E 20
  omega : E
  mu : E
  rho : Fin 22 → E

inductive CreateProfile : {k g : ℕ} → (Fin g → DirectBatch E k 5) → ℕ → Type where
  | create {B : Fin 2 → DirectBatch E 3 5}
      (first : 21 = (B 0).n) (second : 20 = (B 1).n)
      (wasm : List.ofFn (B 0).run = [0, 1])
      (interleaving : List.ofFn (B 1).run = [2]) : CreateProfile B 22

abbrev PublicTable (k : ℕ) := Fin k → Option (Fin 5) → ℕ → E

namespace CreateDraws

def point (d : CreateDraws) : Fin 2 → List E :=
  ![List.ofFn d.wasm.point, List.ofFn d.interleaving.point]

def inputs (d : CreateDraws) (owner : Fin 3 → Fin 2) (A : Matrices E) (table : PublicTable 3) :
    Inputs E where
  wasm := d.wasm
  interleaving := d.interleaving
  omega := d.omega
  mu := d.mu
  rho := d.rho
  offsets c j := mle (d.point (owner c)) (table c (some j.succ))
  lane c := mle (d.point (owner c)) (table c none)
  weights c e x := mle (d.point (owner c)) (fun i => A c e i x)

variable {B : Fin 2 → DirectBatch E 3 5}

def outputs (d : CreateDraws) (first : 21 = (B 0).n) (second : 20 = (B 1).n)
    (y z : E) : BatchResults B :=
  Fin.cons (α := fun g => BatchedFreshOut E (B g).n)
    ((first ▸ d.wasm : Draw E (B 0).n).output y)
    (Fin.cons (α := fun i : Fin 1 => BatchedFreshOut E (B i.succ).n)
      ((second ▸ d.interleaving : Draw E (B 1).n).output z) (fun i => Fin.elim0 i))

private theorem cast_point {n m : ℕ} (d : Draw E n) (h : n = m) (y : E) :
    ((h ▸ d : Draw E m).output y).2.2.2.1 = List.ofFn d.point := by
  subst m
  rfl

theorem output_point (d : CreateDraws) (first : 21 = (B 0).n) (second : 20 = (B 1).n)
    (y z : E) (g : Fin 2) :
    (d.outputs (B := B) first second y z g).2.2.2.1 = d.point g := by
  fin_cases g
  · exact cast_point d.wasm first y
  · exact cast_point d.interleaving second z

end CreateDraws

structure ColumnData {k groups : ℕ} (B : Fin groups → DirectBatch E k 5)
    (owner : Fin k → Fin groups) (table : PublicTable k) : Prop where
  routes : ∀ g j, owner ((B g).run j) = g
  degree : ∀ g, (B g).d = 8
  known : ∀ g j e, table ((B g).run j) e = (B g).known (j, e)
  noShift : ∀ g j, (B g).known (j, some 0) = fun _ => 0
  lane : ∀ g j, (B g).lane j = MvPolynomial.X (j, none) *
    (MvPolynomial.X (j, some 0) * (MvPolynomial.X (j, some 0) ^ 2 - 1))
  ccs : ∀ g j, (B g).ccs j = MvPolynomial.X (j, some 1) * MvPolynomial.X (j, some 2) -
    MvPolynomial.X (j, some 3) + MvPolynomial.X (j, some 4) ^ 7

theorem PrivateLanes.data {draws : ℕ} {r : Joint.Registered draws} (h : PrivateLanes r) :
    ColumnData r.batches r.split.group (publicTable r) :=
  ⟨r.split.routes, r.degree, publicTable_run r, h.noShift, h.lane, h.ccs⟩

theorem ColumnData.layout {B : Fin 2 → DirectBatch E 3 5} {owner : Fin 3 → Fin 2}
    {table : PublicTable 3} (h : ColumnData B owner table) (d : CreateDraws) (A : Matrices E)
    (first : 21 = (B 0).n) (second : 20 = (B 1).n)
    (wasm : List.ofFn (B 0).run = [0, 1]) (interleaving : List.ofFn (B 1).run = [2]) (y z : E) :
    Layout (d.inputs owner A table) B owner A (d.outputs (B := B) first second y z) where
  weights := by
    funext c e x
    rw [scalarWeights, CreateDraws.output_point]
    rfl
  first := ⟨first, y, rfl⟩
  second := ⟨second, z, rfl⟩
  wasm := wasm
  interleaving := interleaving
  columns g := {
    selector := by
      intro j
      simp only [CreateDraws.inputs, CreateDraws.output_point, h.routes, h.known]
    noShift := by
      intro j
      rw [h.noShift, mle_const]
    shifts := by
      intro j l
      simp only [CreateDraws.inputs, CreateDraws.output_point, h.routes, h.known]
    lane := h.lane g
    ccs := h.ccs g
  }

end
end Whiteout
