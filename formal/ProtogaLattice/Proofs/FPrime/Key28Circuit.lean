import ProtogaLattice.Proofs.FPrime.V1
import ProtogaLattice.Proofs.FPrime.ChallengeBind
import ProtogaLattice.Implementation.Folding.Lane.Computation.RadixLayout
import ProtogaLattice.Spec.Parameters.V2Key28

/-! # Executable augmented circuit with four bounded nonces -/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Exec.IVC ProtogaLattice.Relations

local notation "Q" => Params.v1Modulus
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1

abbrev Key28Shape (ℓz : ℕ) := LaneIVC Q 2 64 64 16 6 18 ℓz 4 3 1

namespace Key28

variable {ℓz : ℕ} (X : Key28Shape ℓz)

def slot := (laneInSlot X).pair ((linSlot.vec 1).vec 4)

def aux : Fin 4 → Fin 1 → Lin Q := ((slot X).forms 0).2

def gadget (ys : List (Lin Q)) (a : Fin 1 → Lin Q) :=
  boundedNonceFC 27 8 (by decide) (boundedNonceSeed ys) (a 0) (by decide) (by decide)

def transcript (inp : LaneFInput X) (dig : List (Lin Q)) :
    FormalCircuit Q (LStackChallenges Q 64 6 (6 + 18) 3) :=
  let kh := mergedKh X.b X.dk.cs.degree
  let π := inp.π
  (opsFC (RoK.Duplex.init (rootForms (Duplex.tag domainLabel X.params
      (boundedStackStepPattern 1 64 16 6 18 kh kh 6 3 1 X.dk.cs.w))))
    (boundedStackOps (aux X) (laneStmtForms inp.stmt dig) (stackMsgForms π) (stackValueForms π)
      (stackClaimForms π) (vecForms π.F) 6 24 3)).andThen fun o =>
  (gadget (o.1.getD 28 []) (aux X 0)).andThen fun σ =>
  (gadget (o.1.getD 29 []) (aux X 1)).andThen fun δ =>
  (gadget (o.1.getD 30 []) (aux X 2)).andThen fun αF =>
  (gadget (o.1.getD 31 []) (aux X 3)).mapOut fun c =>
    ⟨fun i => pairL (o.1.getD 0 []) i, fun i => pairL (o.1.getD 1 []) i, pairL (o.1.getD 2 []) 0,
      fun i => pairL (o.1.getD (3 + i) []) 0, fun i => pairL (o.1.getD 27 []) i, σ, δ, αF, c⟩

def verifier (inp : LaneFInput X) (dig : List (Lin Q)) (e : Lin Q) :=
  let x := inp.stmt
  let π := inp.π
  (transcript X inp dig).andThen fun ch =>
  (laneCheckFC 2 (v1_twoN_lt le_rfl) X.idx X.bits X.b X.dk.cs e x.state x.acc ch.α ch.βlo ch.γ
    ch.ρ ch.lam π.msgs π.v1 π.v0 π.Y1 π.Y0).andThen fun μK =>
  laneFoldFC (v1_twoN_lt le_rfl) x.acc.cm x.fresh x.acc.u π.Y0 π.Y1 ch.σ ch.δ ch.αF ch.c π.F
    ch.ρ ch.lam μK.1 μK.2

def foldStep (inp : LaneFInput X) (zf : Lin Q) :=
  (laneAccDigestFC X.params inp.U).andThen fun dig =>
  (verifier X inp dig (Lin.ofConst 1 - zf)).andThen fun V =>
  (laneAccScaleFC (Lin.ofConst 1 - zf) V).mapOut fun U' => (dig, U')

def circuit (inp : LaneFInput X) : FormalCircuit Q (LaneFOutput X) :=
  (iterGuardFC 6 v1_hk inp.iter).andThen fun zf =>
  (foldStep X inp zf).andThen fun f =>
  laneHashesFC X inp zf f.1 f.2

theorem circuit_eq (inp : LaneFInput X) :
    circuit X inp = v2SamplerT27B8.fPrimeFC X (aux X) 6 v1_hk inp := rfl

def ops := (circuit X (laneInputForms X)).main.ops (slot X).width

end Key28
end ProtogaLattice.Exec.Circuit
