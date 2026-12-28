import tests.Whiteout.RefProduce
import tests.Whiteout.SaltCreate

/-! # Honesty at the sampled salts and a common reference for the correction -/

namespace Whiteout.RefWitness
open Whiteout.FiatShamir
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for (m,n) in [(`RefProduce,`RefProduce),(`RefApp,`RefApp),(`RefChain,`RefChain),(`RefRes,`RefRes),
      (`RefResHash,`RefResHash),(`SaltUnit,`SaltUnit),(`SaltKey,`SaltKey),(`SaltDigits,`SaltDigits),
      (`StepAccess,`StepAccess),(`StepMessage,`StepMessage),(`LawGeometry,`LawGeometry),
      (`LawPad,`LawPad),(`LinearMatrix,`LinearMatrix),(`Authentication,`Auth),
      (`RefSquare,`RefSquare)] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ n)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefResFixed `Whiteout.RefResFixed
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `resFixed (ns ++ `fixed) ::
      .explicit `resSquare (ns ++ `square) :: s.openDecls }

private def zeroAt (f : Quad slices) (d : Vec slices) := ∀ t, f (0,d) t = 0 ∧ f t (0,d) = 0

private theorem compose (f : Quad slices) (x y z : Vec slices)
    (u : zeroAt f (x - y)) (v : zeroAt f (y - z)) : zeroAt f (x - z) := by
  intro t
  have add : ((0 : ChallengeRing),x-z) = ((0 : ChallengeRing),x-y) + ((0 : ChallengeRing),y-z) := by
    apply Prod.ext
    · exact (zero_add _).symm
    · change x - z = x - y + (y - z)
      abel
  rw [add,map_add,LinearMap.add_apply,map_add,(u t).1,(u t).2,(v t).1,(v t).2,zero_add]
  exact ⟨rfl,rfl⟩

private theorem transitive (b : Statement) (x y z : Vec slices)
    (u : Radical b (x - y)) (v : Radical b (y - z)) : Radical b (x - z) := by
  delta Radical quad at u v ⊢
  simp only [← compiled_eq] at u v ⊢
  exact compose _ x y z u v

variable (st : Stream) (c : Call) (p : Sessions) (d : Context)
    (r r' : Randomness) (m : Message) (s : Coins) (e : Entry)

private theorem both (b : Statement) :
    Radical b (secret (witness (headAt st p r) m s) - nativeVec (headAt st p r') m middle) :=
  transitive b (secret (witness (headAt st p r) m s)) (nativeVec (headAt st p r) m middle)
    (nativeVec (headAt st p r') m middle) (fixed (headAt st p r) m s b) (resFixed st (Sessions.cut p) r r' m b)

private theorem issued (ok : produce st c p d r m s = some e) (u : Out 1280)
    (actual : u = (splitPad (image st m s)).1) :
    Honest (statement st e u) (witness (headAt st p r) m s) :=
  honest st e (headAt st p r) m s (base st c p d r m s e ok) u actual

private theorem complete (ok : produce st c p d r m s = some e) :
    ct (Entry.square e) = 0 := by
  have h := base st c p d r m s e ok
  rw [← Base.value h,← compiled_eq]
  exact aggregate_complete _ _ _ (by rw [List.length_ofFn]; exact encode_rows _ _ (Base.layout h) (Base.decoded h))

private theorem scheduled (ok : produce st c p d r m s = some e) :
    Entry.res e = residualShift st (Sessions.cut p) + residualHash (residualKey st) r := by
  simp only [produce,Option.bind_eq_bind,Option.bind_eq_some_iff,pure] at ok
  obtain ⟨⟨wire,t⟩,_,_,_,h⟩ := ok
  cases Option.some.inj h
  exact makeRes_eq st (Sessions.cut p) r

private theorem independent (ok : produce st c p d r m s = some e) :
    compiled (Entry.rel e) (Setup.stages (installAt st e)) (Setup.rho (installAt st e))
      (1,nativeVec (headAt st p r') m middle) (1,nativeVec (headAt st p r') m middle) =
        Entry.square e :=
  (resSquare st (Sessions.cut p) r' r m _ _ _).trans (Base.value (base st c p d r m s e ok))

end
end Whiteout.RefWitness
