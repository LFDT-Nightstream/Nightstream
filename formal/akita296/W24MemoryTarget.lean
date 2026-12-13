import W24Round

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Round.Target
open ProtogaLattice.Exec.Memory ProtogaLattice.Protocols.Memory
open ProtogaLattice.Compression.Game
open Fin.CommRing
open scoped BigOperators Classical

noncomputable section

structure Input where
  geometry : Geometry
  openTs : ℕ
  records : List StepRecords

def ctx (x : Input) : Context Draw Digest :=
  Exec.Memory.context ⟨x.geometry, fun _ => 0, fun _ => 0⟩

def view (x : Input) : View where
  index := 0
  openTs := x.openTs
  memIn := chainRoot (ctx x).hash .mem (ctx x).planDigest (x.records.map (initialPacked x.geometry))
  proposal :=
    (chainRoot (ctx x).hash .ops (ctx x).planDigest (x.records.map (opsPacked x.geometry)),
     chainRoot (ctx x).hash .mem (ctx x).planDigest (x.records.map (finalPacked x.geometry)))
  records := x.records

def GateAt (bits : ℕ) (g : Geometry) : Prop :=
  g.Valid ∧ g.FitsWord fieldModulus ∧ g.maxTuples ^ 3 * 2 ^ bits ≤ fieldModulus ^ 3

def RelationAt (bits : ℕ) (x : Input) (d : Draw) : Prop :=
  GateAt bits x.geometry ∧ RoundBad (ctx x) (view x) d

def challenge (x : Input) : Draw :=
  Exec.Memory.etaChallenges ((view x).etaInput (ctx x))

theorem densityAt (bits : ℕ) (x : Input) :
    (𝔼 d : Draw, if RelationAt bits x d then (1 : ℝ) else 0) ≤ 1 / 2 ^ bits := by
  by_cases gate : GateAt bits x.geometry
  · have zeroWord : 0 < 2 ^ 32 := by decide +kernel
    have valid : (ctx x).plan.Valid :=
      ⟨gate.1, fun _ _ => zeroWord, fun _ _ => zeroWord⟩
    have bound := (memoryRound_density (ctx x) valid gate.2.1 (view x)).1
    rw [field_card] at bound
    refine le_trans ?_ (bound.trans ?_)
    · rw [← expect_mem]
      simp only [RelationAt, gate, roundBadSet, Finset.mem_filter, Finset.mem_univ, true_and]
      exact le_rfl
    · have pos : 0 < fieldModulus := by decide +kernel
      rw [div_pow, div_le_div_iff₀ (by positivity) (by positivity), one_mul]
      exact_mod_cast gate.2.2
  · refine Finset.expect_le Finset.univ_nonempty fun d _ => ?_
    rw [ite_eq_right (show ¬ RelationAt bits x d from fun h => gate h.1)]
    positivity

theorem reduceAt (bits : ℕ) (p : Plan) (v : View) (h : Eligible (Exec.Memory.context p) v)
    (bad : RoundBad (Exec.Memory.context p) v (v.eta (Exec.Memory.context p)))
    (valid : p.Valid) (gate : p.FitsWord fieldModulus ∧
      p.maxTuples ^ 3 * 2 ^ bits ≤ fieldModulus ^ 3) :
    let x : Input := ⟨p.toGeometry, v.openTs, v.records⟩
    RelationAt bits x (challenge x) := by
  intro x
  have same : challenge x = v.eta (Exec.Memory.context p) := by
    let c := Exec.Memory.context p
    change etaChallenges ⟨c.planDigest, v.openTs,
      chainRoot c.hash .ops c.planDigest (v.opsLanes c.plan.toGeometry),
      chainRoot c.hash .mem c.planDigest (v.initialLanes c.plan.toGeometry),
      chainRoot c.hash .mem c.planDigest (v.finalLanes c.plan.toGeometry)⟩ = _
    rw [h.opsRoot, h.initialRoot, h.finalRoot]
    rfl
  rw [same]
  exact ⟨⟨valid.toValid, gate⟩, ⟨h.length, h.rows, rfl, rfl, rfl, bad.1.products⟩, h.unbalanced⟩

abbrev Gate := GateAt 150
abbrev Relation := RelationAt 150

theorem density (x : Input) :
    (𝔼 d : Draw, if Relation x d then (1 : ℝ) else 0) ≤ 1 / 2 ^ 150 :=
  densityAt 150 x

theorem reduce (p : Plan) (v : View) (h : Eligible (Exec.Memory.context p) v)
    (bad : RoundBad (Exec.Memory.context p) v (v.eta (Exec.Memory.context p)))
    (valid : p.Valid) (gate : p.FitsWord fieldModulus ∧
      p.maxTuples ^ 3 * 2 ^ 150 ≤ fieldModulus ^ 3) :
    let x : Input := ⟨p.toGeometry, v.openTs, v.records⟩
    Relation x (challenge x) :=
  reduceAt 150 p v h bad valid gate

#audit_axioms ProtogaLattice.Akita.Fresh24.Round.Target.densityAt
#audit_axioms ProtogaLattice.Akita.Fresh24.Round.Target.reduceAt
#audit_axioms ProtogaLattice.Akita.Fresh24.Round.Target.density
#audit_axioms ProtogaLattice.Akita.Fresh24.Round.Target.reduce

end
end ProtogaLattice.Akita.Fresh24.Round.Target
