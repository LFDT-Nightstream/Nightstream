import RecursiveFoldV1
import ProtogaLattice.Proofs.Compression.Heterogeneous.Create

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30

open Exec Exec.IVC Exec.IVC.Lane
open Exec.IVC.AdaptiveFoldGame (V1Lane)
open Exec.Memory (F fieldModulus)
attribute [local instance] Circuit.fact_nonSquare_v1

local instance rqFinite {q n : ℕ} : Finite (RqC q n) :=
  Finite.of_injective RqC.coeff fun a b h => by
    cases a
    cases b
    congr 1
    apply Vector.ext
    intro i hi
    exact congrFun h ⟨i, hi⟩

local instance runningFinite {R E : Type} [Finite R] [Finite E] {k a b c d t n : ℕ} :
    Finite (LaneAccC R E k a b c d t n) :=
  Finite.of_injective (fun x => (x.cm, x.r, x.lam, x.μ0, x.K, x.Y, x.β, x.e, x.u))
    fun x y h => by cases x; cases y; simp_all

structure Header {e : ℕ} (Y : V1Lane e) where
  initial : Fin Y.zw → Fin fieldModulus
  final : Fin Y.zw → Fin fieldModulus
  running : Y.types.Running
  fresh : Y.types.Fresh

namespace Header

variable {e : ℕ} {Y : V1Lane e}

instance : Finite (Header Y) :=
  Finite.of_injective (fun h => (h.initial, h.final, h.running, h.fresh))
    fun x y h => by cases x; cases y; simp_all

instance : Nonempty (Header Y) := ⟨⟨0, 0, laneInitAcc, (0, 0)⟩⟩

def statement (h : Header Y) (steps : ℕ) : RunProof (ℓ₀ := 6) Y :=
  ⟨steps, h.initial, h.final, h.running, h.fresh⟩

def fields (p : RunProof (ℓ₀ := 6) Y) : Header Y := ⟨p.z0, p.zn, p.running, p.fresh⟩

theorem restore (p : RunProof (ℓ₀ := 6) Y) : (fields p).statement p.steps = p := rfl

end Header

structure ClaimWords (width : ℕ) where
  steps : UInt32
  segments : UInt64
  initial : Fin 4 → F
  final : Fin 4 → F
  state : Fin width → F
  carry : Fin 42 → F

namespace ClaimWords

variable {n : ℕ}

instance : Finite (ClaimWords n) :=
  Finite.of_injective (fun x => (x.steps.toFin, x.segments.toFin, x.initial, x.final, x.state, x.carry))
    fun x y h => by cases x; cases y; simp_all [UInt32.toFin_inj, UInt64.toFin_inj]

def claim (x : ClaimWords n) : PieceWire.Claim fieldModulus :=
  ⟨x.steps, x.segments, x.initial, x.final, List.ofFn x.state, x.carry⟩

def fields (x : PieceWire.Claim fieldModulus) (n : ℕ) : ClaimWords n :=
  ⟨x.steps, x.segments, x.z0, x.zn, fun i => x.finalState.getD i.val 0, x.finalWords⟩

theorem restore (x : PieceWire.Claim fieldModulus) (width : x.finalState.length = n) :
    (fields x n).claim = x := by
  unfold claim fields
  rw [HeterogeneousCreate.Run.readState width]

end ClaimWords
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Header.restore
#audit_axioms ProtogaLattice.Akita.K30.ClaimWords.restore
