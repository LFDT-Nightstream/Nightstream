import tests.Whiteout.SaltUnit

/-! # The thirty product evaluations and the affine contribution to the first message -/

namespace Whiteout.RefSquare
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open Whiteout.FiatShamir
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for (m,n) in [(`Authentication,`Auth),(`SaltDigits,`SaltDigits),(`SaltUnit,`SaltUnit),
      (`SaltRadical,`SaltRadical),(`StepAccess,`StepAccess),(`StepMessage,`StepMessage)] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ n)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable (rel : Residual.Relation E) (pre : Native.Prefix) (rho : Fin 11 → E) (z : Vec slices)

private def e2 :=
  let v : Input slices := (1,z)
  (productPairs rel pre rho).foldl (fun acc pair => acc + pairValue v pair) 0 +
    affineTerm rel pre rho v

private theorem loopSum (v : Input slices) (ps : List PairTerms) (a : ExtRing) :
    ps.foldl (fun acc pair => acc + pairValue v pair) a =
      a + (ps.map (pairValue v)).sum := by
  induction ps generalizing a with
  | nil => simp
  | cons p ps ih => rw [List.foldl_cons,ih,List.map_cons,List.sum_cons,add_assoc]

private theorem computed (h : Aligned rel) :
    compiled rel pre rho (1,z) (1,z) = e2 rel pre rho z := by
  have count := product_count rel pre rho h
  have pad := padded_sum ((1 : ChallengeRing),z) (productPairs rel pre rho) 32
    (count.le.trans (by decide))
  rw [decompose rel pre rho _ h,map_one,one_mul,e2,loopSum,zero_add]
  exact congrArg (· + _) pad

private theorem reference (h : Aligned rel) (a : Head) (m : Message) (s : Coins) :
    compiled rel pre rho (1,nativeVec a m middle) (1,nativeVec a m middle) =
      e2 rel pre rho (nativeVec a m s) := by
  have eq : Agree (1,nativeVec a m middle) (1,nativeVec a m s) :=
    ⟨rfl,same a m middle s⟩
  rw [← computed _ _ _ _ h,← compiled_eq,← compiled_eq]
  exact aggregate_eq eq eq _ _ _

private theorem valid (h : Aligned rel) (ok : Decoded rel pre z) :
    ct (e2 rel pre rho z) = 0 := by
  rw [← computed _ _ _ _ h,← compiled_eq]
  exact aggregate_complete _ _ _ (by rw [List.length_ofFn]; exact encode_rows rel pre h ok)

end
end Whiteout.RefSquare
