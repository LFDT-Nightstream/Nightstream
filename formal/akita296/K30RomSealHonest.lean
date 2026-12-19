import K30RomSealPacket
import K30RomOriginEncode
import K30RomAjtaiHonest

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.AdaptiveFoldGame Protocols.IVC Math Relations
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
open Live
attribute [local instance] fieldAlgebra K30.quadratic

noncomputable section

variable (a : Application) (seed : List UInt8) (ω ω' : Gate.Advice a seed)

def secondVector : Unmix.Vector := fun j => RqC.toRq ((Start.second a seed ω ω').w j)

def header : Header a seed :=
  ⟨Pin.pin a seed ω, Ajtai.honestLine a seed ω ω', Origin.margin (secondVector a seed ω ω')⟩

theorem honest (spans : a.block.FitsSpans a.spans) (valid : (a.lane seed).valid 0 ω)
    (next : (a.lane seed).valid (Start.ps a seed ω).zi ω') :
    let x := header a seed ω ω'
    let v := secondVector a seed ω ω'
    let A := Fresh.key a seed
    let U := ((a.lane seed).fold (Start.second a seed ω ω')).2.acc
    Origin.restore x.edge v = v ∧
      Fresh.solves (Origin.key A) (Origin.shift A (image a seed x) x.edge) v ∧
      negaInfNorm x.edge ≤ 1 ∧ U.r 0 = value a seed x ∧
      (passes a seed x U ↔ minor a seed U (image a seed x)) := by
  have h := Start.second_honest a seed ω spans valid ω' next
  have solved : Fresh.solves (Fresh.key a seed) (image a seed (header a seed ω ω'))
      (secondVector a seed ω ω') := by
    refine ⟨(negaNorm Params.v1Modulus 64).vecNorm_le_iff.mpr fun j => ?_, ?_⟩
    · rw [negaNorm_norm, secondVector, ← RqC.infNorm_eq_negaInfNorm]
      exact h.norm j
    · change ((a.lane seed).key.map RqC.toRq) *ᵥ
        (fun j => RqC.toRq ((Start.second a seed ω ω').w j)) =
        fun j => RqC.toRq ((Start.second a seed ω ω').fresh.1 j)
      funext j
      rw [← RqC.toRq_commit, RqC.commit_eq_mulVec, h.fresh]
  have zero : Origin.EmptyBase (secondVector a seed ω ω') :=
    Origin.encode a seed ω ω' spans valid next
  have fields := Origin.supports _ _ _ zero solved
  have pin := Ajtai.honestLine_pin a seed ω ω' spans valid next
  exact ⟨Origin.original _ zero, fields.2, fields.1, pin,
    fun ok => ok.2.2, fun check => ⟨fields.1, pin, check⟩⟩

theorem zero_rejected (U : (a.lane seed).types.Running) (V : Fresh.Image)
    (cm : U.cm = 0) : ¬ minor a seed U V := by
  rintro ⟨i, j, bad⟩
  apply bad
  simp [cm, RqC.toRq_zero]

theorem batch (b : Setup) (i : Seed) (x : Headers b i) (v : Fin 4 → Unmix.Vector)
    (good : ∀ c, Fresh.solves (Origin.key (matrix b i)) (targets b i x c) (v c)) :
    let A := Origin.key (matrix b i)
    let V := targets b i x
    ∃ e : Ajtai.Values, Ajtai.Valid A V e (Ajtai.pack v) ∧
      Compression.Game.Reach (1/2^48)
        (Compression.Verifier.afterTables (Ajtai.verifier A) (Ajtai.statement A V e) (Ajtai.pack v))
        (· = some (Ajtai.statement A V e, Ajtai.pack v)) 57 2 :=
  Ajtai.honest _ _ _ good

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.secondVector
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.header
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.honest
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.zero_rejected
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.batch
