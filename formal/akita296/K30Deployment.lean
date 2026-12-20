import K30Auxiliary

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30

open Exec Exec.IVC
open Exec.IVC.HeterogeneousCreate (Run)
open Exec.Memory (F fieldModulus)
open Fresh24.Transaction Params
open Fin.CommRing
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

structure Deployment where
  seed : List UInt8
  tx : Create
  cols : Fin 3 → ℕ
  run : ∀ c, Run (cols c)
  initial : Fin 3 → List F
  width : ∀ c, (initial c).length = (run c).app.width
  prior : Fin 3 → ℕ
  depth : ∀ c, prior c + 1 ≤ 64
  segments : Fin 3 → ℕ
  range : ∀ c, 1 ≤ segments c ∧ segments c ≤ (run c).plan.sMax
  count : ∀ c, (prior c + 1) * (run c).n = segments c * (run c).plan.n
  coord : WasmSize
  utxo : WasmSize
  first : (run 0).plan.toGeometry = coord.geometry
  second : (run 1).plan.toGeometry = utxo.geometry
  third : (run 2).plan.toGeometry = interleaving

namespace Deployment

variable (d : Deployment)

theorem fits (c : Fin 3) :
    d.segments c < fieldModulus ∧ (d.run c).plan.n < fieldModulus := by
  have bound : (d.run c).plan.sMax < fieldModulus ∧ (d.run c).plan.n < fieldModulus := by
    fin_cases c
    · erw [d.first]
      cases d.coord <;> decide +kernel
    · erw [d.second]
      cases d.utxo <;> decide +kernel
    · erw [d.third]
      decide +kernel
  exact ⟨lt_of_le_of_lt (d.range c).2 bound.1, bound.2⟩

def padding (c : Fin 3) : PieceWire.Claim fieldModulus :=
  let carry : Fin 42 → F := fun j =>
    if j = 0 then ⟨d.segments c, (d.fits c).1⟩
    else if j = 1 then ⟨(d.run c).plan.n, (d.fits c).2⟩ else 0
  ⟨UInt32.ofNat (d.prior c + 1), UInt64.ofNat (d.segments c),
    Run.wireDigest (d.initial c) (d.run c).startWords, Run.wireDigest (d.initial c) carry,
    d.initial c, carry⟩

theorem padding_checks (c : Fin 3) :
    (d.padding c).steps.toNat = d.prior c + 1 ∧
      PieceWire.ClaimChecks Run.wireDigest ((d.run c).wireStart d.seed (d.initial c)) (d.padding c) := by
  have steps : (d.padding c).steps.toNat = d.prior c + 1 := by
    change (UInt32.ofNat _).toNat = _
    rw [UInt32.toNat_ofNat', Nat.mod_eq_of_lt]
    exact lt_of_le_of_lt (d.depth c) (by decide)
  have count : (d.padding c).segments.toNat = d.segments c := by
    change (UInt64.ofNat _).toNat = _
    rw [UInt64.toNat_ofNat', Nat.mod_eq_of_lt]
    exact lt_trans (d.fits c).1 (by decide)
  refine ⟨steps, d.width c, d.width c, rfl, rfl, rfl, ?_, ?_, ?_, ?_⟩
  · rw [count]; exact (d.range c).1
  · rw [count]; exact (d.range c).2
  · rw [steps, count]; exact d.count c
  · rw [count]; rfl

noncomputable def program : Program where
  seed := d.seed
  cols := d.cols
  run := d.run
  prior := d.prior
  depth := d.depth
  checked c := (d.run c).ofWire d.seed (d.initial c) (d.padding c)
    (d.padding_checks c).2 (d.padding_checks c).1

theorem standard : d.program.Standard := ⟨⟨d.coord, d.first⟩, ⟨d.utxo, d.second⟩, d.third⟩

structure Readers (d : Deployment) (Wire : Type) where
  claims : Wire → Option Claims
  decoder : ∀ c i, Decoder ((d.program.lane c).batch i) ((d.program.admitted c).row i) Wire

noncomputable def registration {Wire : Type} (readers : d.Readers Wire) : Registry d.program Wire :=
  ⟨d.tx, d.initial, readers.claims, readers.decoder⟩

theorem live {Wire : Type} (readers : d.Readers Wire) :
    (d.registration readers).Valid d.padding := d.padding_checks

theorem no_default {Wire : Type} (readers : d.Readers Wire) (s : Supply)
    (p : Mixed.Prover d.program Wire) (t : Mixed.Coins d.program Wire)
    (rejected : readers.claims (Mixed.input (Mixed.original p t)) = none) :
    ¬ (d.registration readers).Accepted s p t := by
  intro accepted
  obtain ⟨cs, found, _⟩ := ((d.registration readers).read_iff _).mp accepted.1.1
  exact (Option.some_ne_none cs) (found.symm.trans rejected)

end Deployment
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Deployment.fits
#audit_axioms ProtogaLattice.Akita.K30.Deployment.padding_checks
#audit_axioms ProtogaLattice.Akita.K30.Deployment.standard
#audit_axioms ProtogaLattice.Akita.K30.Deployment.live
#audit_axioms ProtogaLattice.Akita.K30.Deployment.no_default
