import K30FreshNative
import K30FreshLocal

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

namespace Capacity

def vector : W ↪ Unmix.Vector where
  toFun w j := RqC.toRq (w.val j)
  inj' := fun _ _ h => Subtype.ext (funext fun i => RqC.toRq_injective (congrFun h i))

def witness (v : Unmix.Vector) : Fin (2 ^ 19) → RqC Params.v1Modulus 64 :=
  fun i => RqC.ofRq (v i)

theorem witness_vector (w : W) : witness (vector w) = w.val :=
  funext fun _ => RqC.ofRq_toRq _

theorem short_vector (w : W) : (negaNorm Params.v1Modulus 64).vecNorm (vector w) ≤ 1 := by
  refine (negaNorm Params.v1Modulus 64).vecNorm_le_iff.mpr fun i => ?_
  change (negaNorm Params.v1Modulus 64).norm (RqC.toRq (w.val i)) ≤ _
  rw [negaNorm_norm, ← RqC.infNorm_eq_negaInfNorm]
  exact w.property i

end Capacity

namespace Domain

variable {Root Proof K : Type} {m : ℕ} [Field K] (D : Domain Root Proof K m)
    (C : Test Root Proof) (space : D.Space) (a : Application) (seed : List UInt8)

def committed (i : Input (D.TypesAt C a seed)) : Image :=
  key a seed *ᵥ Capacity.vector (D.write C a seed space i)

theorem binds (i : Input (D.TypesAt C a seed)) (v : Unmix.Vector)
    (solved : solves (key a seed) (D.committed C space a seed i) v) :
    v = Capacity.vector (D.write C a seed space i) ∨
    IsMSISSolution (negaNorm Params.v1Modulus 64) (key a seed) 2
      (v - Capacity.vector (D.write C a seed space i)) :=
  or_iff_not_imp_left.mpr (binding_collision solved.2 rfl solved.1 (Capacity.short_vector _))

variable (digest : Digest (D.acc 0) C a seed)

theorem altered (fits : a.block.FitsSpans a.spans)
    (room : 4 * 41 + spanLanes 41 a.spans ≤ 10000000)
    (x y) (hx : D.step C a seed digest x) (hy : D.step C a seed digest y)
    (changed : x ≠ y)
    (same : D.committed C space a seed x.1 = D.committed C space a seed y.1) :
    IsMSISSolution (negaNorm Params.v1Modulus 64) (key a seed) 2
      (Capacity.vector (D.write C a seed space x.1) -
        Capacity.vector (D.write C a seed space y.1)) := by
  refine (D.binds C space a seed y.1 _ ⟨Capacity.short_vector _, same⟩).resolve_left ?_
  intro eq
  have inputs := D.write_injective C a seed space digest fits room x y hx hy
    (Capacity.vector.injective eq)
  have right : x.2 = y.2 := (D.staticScheme C a seed digest).transition_unique
    (inputs ▸ hx.2) hy.2
  exact changed (Prod.ext inputs right)

open ChangeLane in
theorem read_or_msis (b : Change.Live.Setup) (s : Seed) (c : Fin 4)
    (hash : Digest (D.acc 0) C (app b.programs s c) (List.ofFn s))
    (wasm : b.wasm.app.block.FitsSpans b.wasm.app.spans)
    (interleaving : b.interleaving.app.block.FitsSpans b.interleaving.app.spans) :
    let a := app b.programs s c
    let seed := List.ofFn s
    ∃ read : Decoder (D.acc 0) C a seed, ∀ x, D.step C a seed hash x → ∀ v,
      solves (key a seed) (D.committed C space a seed x.1) v →
        read (Capacity.witness v) = x ∨
        IsMSISSolution (negaNorm Params.v1Modulus 64) (key a seed) 2
          (v - Capacity.vector (D.write C a seed space x.1)) := by
  obtain ⟨read, correct⟩ := D.live_readback C space b s c hash wasm interleaving
  refine ⟨read, fun x hx v valid => ?_⟩
  rcases D.binds C space _ _ x.1 v valid with rfl | clash
  · left
    rw [Capacity.witness_vector]
    exact correct x hx
  · exact .inr clash

end Domain

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Capacity.vector
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Capacity.witness
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Capacity.witness_vector
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Capacity.short_vector
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.committed
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.binds
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.altered
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Domain.read_or_msis
