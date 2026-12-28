import tests.Whiteout.NativeLayout

/-! # Canonical encoding of the 32 compressed commitment coefficients -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

open LaneAccCodec

abbrev Payload := Fin 32 → ZMod Q

def policyDigest : Bytes :=
  [229,166,191,135,11,146,9,169,197,16,162,81,12,203,117,110,229,71,157,129,30,58,169,235,
   53,90,205,66,233,7,71,121]

-- akita-types/src/proof/commitment.rs, write_group, dense-2-256.json root group.
def groupHeader : Bytes :=
  [4] ++ [22,1,4096,64,64,4].flatMap (wordBytes 8) ++ wordBytes 4 8 ++ wordBytes 8 8 ++
  [2,2,1] ++ policyDigest ++ wordBytes 4 1024 ++ wordBytes 8 1 ++ wordBytes 8 512 ++
  wordBytes 16 32505732 ++ wordBytes 4 3 ++ wordBytes 8 22 ++ [2,2,2] ++ policyDigest ++
  wordBytes 4 128 ++ wordBytes 8 1 ++ wordBytes 8 2839 ++ wordBytes 16 7

def canonicalWords (x : Payload) : Fin 32 → CompressedPrefix.Field :=
  fun i => ⟨(x i).val,ZMod.val_lt _⟩

def encodeGroup (x : Payload) :=
  (groupHeader ++ (word.vector 32).encode (canonicalWords x)).toByteArray

theorem header_length : groupHeader.length = 215 := by
  simp only [groupHeader,List.length_append,List.flatMap_cons,List.flatMap_nil]
  rfl

theorem group_injective : Function.Injective encodeGroup := by
  intro x y eq
  have equal := List.append_cancel_left (List.toByteArray_inj.mp eq)
  have left := ((word.vector 32).canonical _ _).mpr equal
  have right := ((word.vector 32).canonical _ (canonicalWords y)).mpr rfl
  have same := Option.some.inj (left.symm.trans right)
  funext i
  exact ZMod.val_injective _ (congrArg Fin.val (congrFun same i))

abbrev Opens := Payload → (ℕ → ZMod Q) → Prop

def Committed (opens : Opens) (bytes : ByteArray) (table : ℕ → ZMod Q) :=
  ∃ payload, encodeGroup payload = bytes ∧ opens payload table

theorem unique_source {opens : Opens} {bytes : ByteArray} {u v : ℕ → ZMod Q}
    (binding : ∀ z x y, opens z x → opens z y → x = y)
    (left : Committed opens bytes u) (right : Committed opens bytes v) : u = v := by
  obtain ⟨a,ha,x⟩ := left
  obtain ⟨b,hb,y⟩ := right
  obtain rfl := group_injective (ha.trans hb.symm)
  exact binding _ _ _ x y

end
end Whiteout.Native
