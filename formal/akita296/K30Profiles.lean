import K30Deployment
import W24CircuitEvidenceRegistration

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Profiles

open Exec Exec.IVC Fresh24.Transaction
open Fresh24.Transaction.Wire Fresh24.Transaction.Wire.Deployed
open Fresh24.Transaction.Wire.Deployed.Template
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC

noncomputable section

def one (x : SmallCircuits) : Deployment where
  seed := x.C.seed
  tx := small.tx
  cols := ![22, 22, 21]
  run := x.programs.run
  initial c := (small.start c).initial
  width c := by
    have eq := (small_ready c).1
    rw [x.programs.starts c] at eq
    exact eq
  prior _ := 0
  depth _ := by decide
  segments _ := 1
  range c := by
    have eq := (small_ready c).2.2.1
    rw [x.programs.starts c] at eq
    exact ⟨Nat.le_refl _, eq⟩
  count c := by
    have eq := (small_ready c).2.1
    rw [x.programs.starts c] at eq
    exact congrArg (1 * ·) eq
  coord := .small
  utxo := .small
  first := x.coord.geometry
  second := x.utxo.geometry
  third := x.interleaving.geometry

def two (x : MediumCircuits) : Deployment where
  seed := x.C.seed
  tx := medium.tx
  cols := ![22, 22, 21]
  run := (K30.Program.split x.C (x.registration.assemble medium_ready.fallback)).run
  initial c := (medium.start c).initial
  width := by
    intro c
    fin_cases c
    · exact (medium_ready 0).1.trans x.coord.width.symm
    · exact (medium_ready 1).1.trans x.utxo.width.symm
    · exact (medium_ready 2).1.trans x.interleaving.width.symm
  prior := ![1, 1, 0]
  depth := by decide
  segments _ := 1
  range := by
    intro c
    refine ⟨le_rfl, ?_⟩
    fin_cases c
    · exact (medium_ready 0).2.2.1.trans_eq (congrArg (·.maxSegments) x.registration.coord)
    · exact (medium_ready 1).2.2.1.trans_eq (congrArg (·.maxSegments) x.registration.utxo)
    · exact (medium_ready 2).2.2.1.trans_eq (congrArg (·.maxSegments) x.registration.interleaving)
  count := by
    intro c
    fin_cases c
    · change 2 * x.C.coord.n = 1 * x.C.coord.plan.n
      rw [x.coord.shape.steps, x.coord.geometry]
      rfl
    · change 2 * x.C.utxo.n = 1 * x.C.utxo.plan.n
      rw [x.utxo.shape.steps, x.utxo.geometry]
      rfl
    · change 1 * x.C.interleaving.n = 1 * x.C.interleaving.plan.n
      rw [x.interleaving.shape.steps, x.interleaving.geometry]
      rfl
  coord := .medium
  utxo := .medium
  first := x.coord.geometry
  second := x.utxo.geometry
  third := x.interleaving.geometry

theorem small_profile {seed : List UInt8} {w : Package .smallWasm} {i : Package .interleaving}
    (hw : w.Checked seed) (hi : i.Checked seed) :
    let d := one (Package.smallCircuits hw hi)
    d.tx = small.tx ∧ d.initial = (fun c => (small.start c).initial) ∧
      d.cols = ![22, 22, 21] ∧ (∀ c, d.prior c = 0) ∧
      (∀ c, Fintype.card (d.program.lane c).Index = 1) ∧ d.program.Standard :=
  ⟨rfl, rfl, rfl, fun _ => rfl, fun _ => by
    rw [Fintype.card_option, Fintype.card_fin]
    simp [Exec.IVC.Lane.RecursiveFold.Registration.packets,
      Exec.IVC.Lane.RecursiveFold.Registration.total, Program.lane, Deployment.program, one],
    Deployment.standard _⟩

theorem medium_profile {seed : List UInt8} {w : Package .mediumWasm} {i : Package .interleaving}
    (hw : w.Checked seed) (hi : i.Checked seed) :
    let d := two (Package.mediumCircuits hw hi)
    d.tx = medium.tx ∧ d.initial = (fun c => (medium.start c).initial) ∧
      d.cols = ![22, 22, 21] ∧ d.prior = ![1, 1, 0] ∧
      (∀ c, Fintype.card (d.program.lane c).Index = ![2, 2, 1] c) ∧ d.program.Standard := by
  let d := two (Package.mediumCircuits hw hi)
  refine ⟨rfl, rfl, rfl, rfl, ?_, Deployment.standard _⟩
  intro c
  rw [Fintype.card_option, Fintype.card_fin]
  have h : (d.program.lane c).total = d.prior c := by
    simp [Exec.IVC.Lane.RecursiveFold.Registration.total, Program.lane, Deployment.program]
  rw [Exec.IVC.Lane.RecursiveFold.Registration.packets, h]
  rw [show d.prior = ![1, 1, 0] from rfl]
  clear h
  revert c
  decide +kernel

end
end ProtogaLattice.Akita.K30.Profiles

#audit_axioms ProtogaLattice.Akita.K30.Profiles.small_profile
#audit_axioms ProtogaLattice.Akita.K30.Profiles.medium_profile
