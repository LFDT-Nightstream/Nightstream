import tests.Whiteout.Online

/-! # Layout of the honest registered prover -/

namespace Whiteout.Canonical
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section

variable {B : Fin 2 → DirectBatch E 3 5} {data : PublicData}

structure PublicData.Matches (data : PublicData) (B : Fin 2 → DirectBatch E 3 5) : Prop where
  route : ∀ g j, data.owner ((B g).run j) = g
  static : ∀ g j e, (B g).known (j, e) = data.known ((B g).run j) e
  noShift : ∀ g j i, i < 2 ^ (B g).n → (B g).known (j, some 0) i = 0
  lane : ∀ g j, (B g).lane j = MvPolynomial.X (j, none) *
    (MvPolynomial.X (j, some 0) * (MvPolynomial.X (j, some 0) ^ 2 - 1))
  ccs : ∀ g j, (B g).ccs j = MvPolynomial.X (j, some 1) * MvPolynomial.X (j, some 2) -
    MvPolynomial.X (j, some 3) + MvPolynomial.X (j, some 4) ^ 7
  wasm : List.ofFn (B 0).run = [0, 1]
  interleaving : List.ofFn (B 1).run = [2]

def results (shape : Shape B) (t : Trace) : BatchResults B :=
  Fin.cases ((shape.wasm ▸ t.wasm : Draw E (B 0).n).output 0)
    (Fin.cases ((shape.interleaving ▸ t.interleaving : Draw E (B 1).n).output 0)
      (fun i => i.elim0))

private theorem draw_point {n m : ℕ} {d : Draw E n} {o : BatchedFreshOut E m}
    (shape : OpenDraw d o) : o.2.2.2.1 = List.ofFn d.point := by
  obtain ⟨hn, y, ho⟩ := shape
  subst n
  subst o
  rfl

theorem layout (shape : Shape B) (valid : data.Matches B) (t : Trace) :
    Layout (inputs data t) B data.owner data.matrices (results shape t) := by
  have first : OpenDraw t.wasm (results shape t 0) := ⟨shape.wasm, 0, rfl⟩
  have second : OpenDraw t.interleaving (results shape t 1) := ⟨shape.interleaving, 0, rfl⟩
  have same (g : Fin 2) : (results shape t g).2.2.2.1 = points t g := by
    fin_cases g
    · exact draw_point first
    · exact draw_point second
  refine ⟨?_, first, second, ?_, valid.wasm, valid.interleaving⟩
  · funext c e x
    simp only [inputs, scalarWeights, same]
  · intro g
    refine ⟨?_, ?_, ?_, valid.lane g, valid.ccs g⟩
    · intro j
      simp only [same, valid.static, inputs, valid.route]
    · intro j
      rw [same]
      have size : (points t g).length = (B g).n := by
        rw [← same]
        fin_cases g
        · exact first.length
        · exact second.length
      rw [mle_eq_cubeSum, size, cubeSum_eq_sum_range]
      exact Finset.sum_eq_zero fun i hi => by
        rw [valid.noShift g j i (Finset.mem_range.mp hi), mul_zero]
    · intro j l
      simp only [same, valid.static, inputs, valid.route]

theorem honest (shape : Shape B) (valid : data.Matches B)
    (W : ℕ → E) (deg : ∀ g, (B g).Degree) (eight : ∀ g, (B g).d = 8)
    (ok : Cleared B data.matrices W 22) (t : Trace) :
    Source (inputs data t) W (prover shape data.matrices W (inputs data t)) :=
  source shape W deg eight valid.route (layout shape valid t) ok

end
end Whiteout.Canonical
