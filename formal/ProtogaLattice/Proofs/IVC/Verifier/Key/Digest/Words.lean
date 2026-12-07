import ProtogaLattice.Implementation.IVC.Verifier.Key.Digest.Wire

/-!
# The padded rate stream represents the canonical v1 field words
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyDigestWords

open KeyDigestChunks CompilerModel

def wordPad (n : ℕ) := (12-n%12)%12

theorem rate_words (xs : List F) (hs : xs.length≤12) : List.ofFn (padded xs) = xs ++ List.replicate (12-xs.length) 0 := by
  apply List.ext_getElem
  · simp only [List.length_ofFn,List.length_append,List.length_replicate]; omega
  · intro i _ _
    rw [List.getElem_ofFn,padded]
    by_cases h : i<xs.length
    · rw [List.getElem_append_left h,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem h]; rfl
    · rw [List.getElem_append_right (by omega : xs.length ≤ i),List.getElem_replicate,List.getD_eq_getElem?_getD,List.getElem?_eq_none (by omega : xs.length ≤ i)]; rfl

theorem flatten_blocks (xs : List F) (ne : xs≠[]) : (blocks xs).flatMap List.ofFn = xs ++ List.replicate (wordPad xs.length) 0 := by
  rw [blocks]
  split
  next h =>
    have len : 0<xs.length := List.length_pos_iff.mpr ne
    simp only [List.flatMap_cons,List.flatMap_nil,List.append_nil,rate_words xs h]
    congr 2
    dsimp only [wordPad]; by_cases eq : xs.length=12
    · rw [eq]
    · rw [Nat.mod_eq_of_lt (by omega : xs.length<12),Nat.mod_eq_of_lt (by omega : 12-xs.length<12)]
  next large =>
    have pre : (xs.take 12).length = 12 := by simp; omega
    have tail : xs.drop 12≠[] := by intro e; have := congrArg List.length e; simp at this; omega
    rw [List.flatMap_cons,rate_words _ pre.le,pre,Nat.sub_self,List.replicate_zero,List.append_nil,flatten_blocks _ tail]
    have eq : wordPad (xs.drop 12).length = wordPad xs.length := by simp only [wordPad,List.length_drop]; omega
    rw [eq,← List.append_assoc,List.take_append_drop]
termination_by xs.length
decreasing_by simp; omega

theorem unpack_word (v : F) : (wordBytes 8 v.val).flatMap KeyDigestWire.bits = CompilerCCS.FieldMachine.packed v := by
  have bytes : wordBytes 8 v.val = List.ofFn (fun i : Fin 8 => UInt8.ofNat (v.val/256^i.val)) := by
    apply List.ext_getElem?; intro i; by_cases h : i<8
    · rw [getElem?_wordBytes _ h,List.getElem?_ofFn,dite_eq_left h]
    · rw [List.getElem?_eq_none (by rw [length_wordBytes]; omega),List.getElem?_eq_none (by rw [List.length_ofFn]; omega)]
  rw [bytes,List.flatMap_def,List.map_ofFn,CompilerCCS.FieldMachine.packed,List.ofFn_mul (m:=8) (n:=8)]
  apply congrArg List.flatten; apply congrArg List.ofFn; funext i
  apply congrArg List.ofFn; funext j
  simp only [UInt8.toNat_ofNat',show (256:ℕ)=2^8 by rfl,← pow_mul,Nat.testBit_mod_two_pow,
    j.isLt,decide_true,Bool.true_and,Nat.testBit_div_two_pow,Nat.add_comm,Nat.mul_comm]

theorem unpack (xs : List F) : (Duplex.bytesOfElems xs).flatMap KeyDigestWire.bits = xs.flatMap CompilerCCS.FieldMachine.packed := by
  induction xs with
  | nil => rfl
  | cons x xs ih => exact (List.flatMap_append ..).trans (congrArg₂ List.append (unpack_word x) ih)

theorem zero_bytes (n : ℕ) : Duplex.bytesOfElems (List.replicate n (0:F)) = List.replicate (8*n) (0:UInt8) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.replicate_succ,Duplex.bytesOfElems,List.flatMap_cons,← Duplex.bytesOfElems,ih,Nat.mul_succ,Nat.add_comm (8*n) 8,List.replicate_add]
    rfl

theorem encode_rate (r : KeyDigestRate.Rate) : (List.ofFn r).flatMap CompilerCCS.FieldMachine.packed = KeyFieldProgram.encode r := by
  rw [List.flatMap_def,List.map_ofFn,KeyFieldProgram.encode,List.ofFn_mul (m:=12) (n:=64)]
  apply congrArg List.flatten; apply congrArg List.ofFn; funext i
  apply congrArg List.ofFn; funext j
  have idx : (⟨(i.val*64+j.val)/64,by omega⟩ : Fin 12) = i := Fin.ext (by dsimp; omega)
  simp only [idx,show (i.val*64+j.val)%64=j.val by omega]

theorem field_payload (xs : List F) (ne : xs ≠ []) :
    let bs := Duplex.bytesOfElems xs
    bs.flatMap KeyDigestWire.bits ++ KeyDigestWire.fill bs = (blocks xs).flatMap KeyFieldProgram.encode := by
  have len : (Duplex.bytesOfElems xs).length=8*xs.length := by
    rw [Duplex.bytesOfElems,SeededKeyMatrix.uniform_length _ _ 8 (fun _ => length_wordBytes ..),Nat.mul_comm]
  have eq : KeyDigestWire.pad (Duplex.bytesOfElems xs).length = 8*wordPad xs.length := by rw [len]; unfold KeyDigestWire.pad wordPad; omega
  have each : (blocks xs).flatMap KeyFieldProgram.encode = ((blocks xs).flatMap List.ofFn).flatMap CompilerCCS.FieldMachine.packed := by
    rw [List.flatMap_assoc]; exact List.flatMap_congr fun _ _ => (encode_rate _).symm
  change (Duplex.bytesOfElems xs).flatMap KeyDigestWire.bits ++ (List.replicate (KeyDigestWire.pad (Duplex.bytesOfElems xs).length) (0:UInt8)).flatMap KeyDigestWire.bits = (blocks xs).flatMap KeyFieldProgram.encode
  rw [eq,← zero_bytes,each,flatten_blocks _ ne,List.flatMap_append,unpack,unpack]

theorem payload (s : KeyInput) :
    let bs := KeyDigestInput.encoded (KeyDigestInput.words s)
    bs.flatMap KeyDigestWire.bits ++ KeyDigestWire.fill bs = KeyDigestPrepared.payload s := by
  let xs := (KeyDigestInput.words s).map (Fin.ofNat Params.v1Modulus)
  have ne : xs ≠ [] := by
    intro e
    have z := congrArg List.length e
    simp only [xs,List.length_map,KeyDigestInput.words,KeyDigestInput.setup,List.length_append,List.length_cons,List.length_nil] at z
    omega
  exact field_payload xs ne

end ProtogaLattice.Exec.IVC.LaneCost.KeyDigestWords
