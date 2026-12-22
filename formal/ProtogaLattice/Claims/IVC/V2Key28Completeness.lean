import ProtogaLattice.Proofs.IVC.Scheme.Key28Scheme

/-! # Rank-16 run completeness and the terminal opening -/

namespace ProtogaLattice.Claims.IVC

open Exec Exec.Circuit Exec.IVC Protocols.IVC
open scoped Matrix

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 20000

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
  (B : Block Params.v1Modulus 4) (spans : List Span)

theorem v2Key28Lane_complete (fits : V2Key28LaneFits h8 B spans) (hs : B.FitsSpans spans) :
    let X := v2Key28LaneIVC h8 seed B spans
    let Y := v2Key28LaneBase h8 seed B spans
    let S := v2Key28LaneScheme h8 seed B spans
    ∀ (z : X.types.State) (ws : List X.types.Witness)
    (_valid : S.ValidRun z ws) (_length : ws.length ≤ 64)
    (_found : Key28.NoncesFound X z (Circuit.Key28.write Y) ws),
    S.Accepts (Key28.finalCheck X)
      ⟨ws.length, z, ws.foldl X.F z, Key28.prove X (Circuit.Key28.write Y) z ws⟩ :=
  Exec.IVC.v2Key28Lane_run h8 seed B spans fits hs

theorem v2Key28Lane_terminal (fits : V2Key28LaneFits h8 B spans) (hs : B.FitsSpans spans) :
    let X := v2Key28LaneIVC h8 seed B spans
    let Y := v2Key28LaneBase h8 seed B spans
    ∀ (a : Circuit.Key28.Advice) (i : Input X.types) (o : Output X.types)
    (W : X.types.RunningWitness) (b : ℕ)
    (_key : i.key = X.ppElems) (_step : i.iteration < 64)
    (_tr : (v2SamplerT27B8.scheme X a).Transition i o) (_hon : Circuit.Key28.ValidAdvice X i a)
    (_running : Key28.Running X b o.runningNext W) (_bound : b ≤ 24576),
    let z := Circuit.Key28.write Y a i o
    let w := X.lay.encodeLaneCBase 7 z
    let u := (X.key *ᵥ w, X.dk.cs.pubOf z)
    Key28.Terminal X i.iteration i.z0 o.zNext o.runningNext u i.proof a W w :=
  Exec.IVC.v2Key28Lane_terminal h8 seed B spans fits hs

end ProtogaLattice.Claims.IVC
