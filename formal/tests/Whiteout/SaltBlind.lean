import tests.Whiteout.SaltKey

/-! # The two blinding rows yield exactly the hidden pad element -/

namespace Whiteout.SaltBlind
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for (m,n) in [(`SaltRow,`SaltRow),(`SaltDigits,`SaltDigits),(`SaltKey,`SaltKey),
      (`LawSalt,`LawSalt),(`LawGeometry,`LawGeometry),(`LawPad,`LawPad),
      (`LinearMatrix,`LinearMatrix),(`Authentication,`Auth),(`SetupZ,`SetupZ),
      (`LinearTensor,`Tensor)] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ n)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private theorem stride (st : Stream) (h : Head) (m : Message) (s : Coins)
    (k : Fin 2) (j : Fin 64) :
    Nega.cf B 64 (row st 89 (1940+k.val*89) 5420 0 0 (nativeVec h m s)) j =
    Nega.cf B 256 (noise st s ⟨5+k.val,by omega⟩) ⟨4*j.val, by omega⟩ := by
  let t : Fin 256 := ⟨4*j.val,by omega⟩
  have e := row_cf st 89 (1940+k.val*89) 5420 0 (nativeVec h m s) t
  have zero : t.val%4 = 0 := by dsimp only [t]; omega
  have pos : coordinate t.val = j := by
    apply Fin.ext
    dsimp only [t,coordinate]
    omega
  rw [zero,pos] at e
  have loc (l : Fin 89) : ring st (1940+k.val*89+0*89+l.val) *
      ring (digit (nativeVec h m s)) (5420+l.val) =
      ring st (column ⟨5+k.val,by omega⟩ l) * encode s l := by
    have loc : column ⟨5+k.val,by omega⟩ l = 1940+k.val*89+0*89+l.val := by
      dsimp only [column]
      rw [ite_eq_right (by omega)]
      omega
    rw [tail_ring,loc]
  delta noise
  rw [e,Finset.sum_congr rfl (fun l _ => loc l)]

private theorem unpack (st : Stream) (z : Vec slices) (j : Fin 64) :
    Nega.cf E 64 (zBlind st z) j =
    ∑ k : Fin 2, basis k * algebraMap B E
      (Nega.cf B 64 (row st 89 (1940+k.val*89) 5420 0 0 z) j) := by
  delta zBlind
  rw [LinearMap.sum_apply,map_sum,Finset.sum_apply]
  apply Finset.sum_congr rfl
  intro k _
  let r := row st 89 (1940+k.val*89) 5420 0 0 z
  change coeff j (scalar (basis k) * baseMap r) = _
  rw [coeff_scalar_mul]
  exact congrArg (basis k * ·) (cf_baseMap r j)

private theorem blind_value (st : Stream) (h : Head) (m : Message) (s : Coins) :
    zBlind st (nativeVec h m s) = (splitPad (image st m s)).2 := by
  apply (Nega.cf E 64).injective
  funext j
  rw [unpack]
  refine Eq.trans ?_ (restore (Nega.cf E 64 (splitPad (image st m s)).2 j))
  apply Finset.sum_congr rfl
  intro k _
  rw [hidden st m s k j,stride]

end
end Whiteout.SaltBlind
