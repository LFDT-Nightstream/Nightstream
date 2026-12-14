import ProtogaLattice.Claims.Compression.Nightstream.SeededCreate
import tests.Meta.AxiomAudit

/-! # Sampled registration, public create recovery and primitive premises -/

namespace ProtogaLattice.Tests.SeededCreate

open Akita.K30 Akita.K30.Seeded
open Exec Exec.IVC.AdaptiveFoldGame Math Relations
open scoped BigOperators Matrix
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1600000

local notation "Q" => Params.v1Modulus

def PublicTen : Prop :=
  ∀ (d : Deployment) {bytes : ℕ} {Tape : Type}
    (parse : Terminal.Parsing (Fin bytes → UInt8))
    (p : ∀ r : Fin 32 → UInt8, Public.Family (register d r) bytes Tape)
    (P : Programs d (Public.Body bytes) Tape) [Fintype Tape] [Nonempty Tape],
    let f := fun r => Public.family (register d r) (p r)
    let plan := fun (x : Schedule d P) (r : Seed) (c : Fin 3) k => P.eval c (x c k) r
    (∀ r s z, (p r s z).QueryBound 2097152) →
    (𝔼 r : Seed, ∑ i, Terminal.advantage (register d r) parse (f r) i) ≤ 1 / 2^12 →
    (∀ x c (k : Fin (d.prior c)), ∃ u : P.Code c, (𝔼 r : Seed, Terminal.chance (register d r)
      (Stage.queryGap (register d r) parse (f r) (plan x r) c k (P.eval c u r))) ≤ 1 / 2^20) →
    (∀ x, (𝔼 r : Seed, Terminal.chance (register d r) fun s z t => ∃ v,
      Primitive.report (register d r) parse (f r) (plan x r) s z t = some v ∧
      IsMSISSolution (negaNorm Q 64)
        (Matrix.map (deriveKey Q 64 17 (2^19) (List.ofFn r)) RqC.toRq) 16777216 v)
      ≤ 1 / 2^13) →
    (∀ x, (𝔼 r : Seed, Terminal.chance (register d r)
      (Recursive.collision (register d r) parse (f r) (plan x r))) ≤ 1 / 2^13) →
    (∀ x, (𝔼 r : Seed, Terminal.chance (register d r)
      (Recursive.memory (register d r) parse (f r) (plan x r))) ≤ 1 / 2^13) →
    (∀ x, (𝔼 r : Seed, Terminal.chance (register d r)
      (Recursive.root (register d r) parse (f r) (plan x r))) ≤ 1 / 2^13) →
    ∃ x : Schedule d P,
      let failure := 𝔼 r : Seed, Terminal.chance (register d r) fun s z t =>
        Public.verify (register d r) parse s ((p r s z).run (Bundle.table t))
          (Terminal.publicOracle (register d r) t) ∧
        ¬ Public.Recovered (register d r) parse s (p r s z) t
          (Stage.solver (register d r) (f r) (plan x r) s z t)
      let allowance : ℝ := (771 + ((∑ c, d.prior c : ℕ) : ℝ)) / 2^20
      (𝔼 r : Seed, Terminal.chance (register d r) fun s z t =>
        let proof := (p r s z).run (Bundle.table t)
        Public.verify (register d r) parse s proof (Terminal.publicOracle (register d r) t) ∧
          ¬ Public.Statement (register d r) proof) ≤ failure ∧
      failure ≤ allowance ∧ allowance ≤ 960 / 2^20 ∧ (960 : ℝ) / 2^20 < 1 / 2^10 ∧
      ∀ r, Recursive.Resources (register d r) parse (f r) (plan x r)

theorem publicTen : PublicTen := @Claims.Nightstream.seeded_ivc_ten

theorem registrationKey (d : Deployment) (r : Fin 32 → UInt8) (c : Fin 3) :
    ((Stage.App (register d r) c).lane (register d r).seed).key =
      deriveKey Q 64 17 (2^19) (List.ofFn r) := rfl

def RawChecker : Prop :=
  ∀ (a : Application) (seed : List UInt8) (pre : Raw.Prefix a seed)
    (c : RqC Q 64) (w : Fin (2^19) → RqC Q 64),
    (RqC.isChallenge c && (decide (∀ j, RqC.infNorm (w j) ≤ 16384) &&
      decide (∀ i, RqC.commit (deriveKey Q 64 17 (2^19) seed) w i =
        pre.running.cm i + c * pre.fresh.1 i))) = true ↔
    Raw.Valid a seed pre ⟨RqC.toRq c, fun j => RqC.toRq (w j)⟩

theorem rawChecker : RawChecker := @Primitive.check_iff

end ProtogaLattice.Tests.SeededCreate

#audit_axioms ProtogaLattice.Tests.SeededCreate.publicTen
#audit_axioms ProtogaLattice.Tests.SeededCreate.registrationKey
#audit_axioms ProtogaLattice.Tests.SeededCreate.rawChecker
