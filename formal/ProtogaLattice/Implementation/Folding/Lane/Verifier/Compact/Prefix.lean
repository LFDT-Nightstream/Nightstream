import ProtogaLattice.Implementation.Folding.Lane.Verifier.Compact.Codec
import ProtogaLattice.Implementation.Folding.Lane.Verifier.WireSize

/-!
# Agreement of the v1 verifier on the first 31,048 wire bytes
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.VerifierCompact

open CompilerModel Circuit

def publicWords (c : Check) := c.2.index.val :: fieldWords c.2.fresh.2

def header (c : Check) : List UInt8 :=
  framed c.1.lane.pp ++ bits (publicWords c) ++ laneAccBytes c.2.running ++ RqC.encodeVec c.2.fresh.1

theorem header_append (c : Check) : c.bytes c.1.lane.pp = header c ++ c.2.message := rfl

theorem header_length (c : Check) : (header c).length ≤ 25095 := by
  rcases c with ⟨s,c⟩
  have h := VerifierWireSize.length_le ⟨s,{c with message := []}⟩
  change (header ⟨s,c⟩ ++ []).length ≤ 25095+0 at h
  simpa only [List.append_nil,Nat.add_zero] using h

theorem coverage (c : Check) : 5953 ≤ 31048-(header c).length := by
  have := header_length c
  omega

theorem take_header (c : Check) :
    (c.bytes c.1.lane.pp).take 31048 = header c ++ c.2.message.take (31048-(header c).length) := by
  rw [header_append,List.take_append,List.take_of_length_le (le_trans (header_length c) (by decide))]

theorem reject_long (pp : List UInt8) (index : Fin 65) (acc : Acc) (fresh : Fresh) (x : State)
    (message : List UInt8) (tooLong : 5952 < message.length) :
    verify pp index acc fresh x message = [0] := by
  have fixed : stackProofLen 64 6 19 (mergedKh 2 cs.degree) (mergedKh 2 cs.degree) (4+2) 1=5952 := by decide
  have bad : message.length ≠ 5952 := Nat.ne_of_gt tooLong
  unfold verify laneFsVerify laneFsCheck
  by_cases cap : 64 ≤ index.val
  · rw [ite_eq_left cap]
    rfl
  · rw [ite_eq_right cap]
    simp only [fixed]
    rw [ite_eq_left bad]
    rfl

theorem verify_truncate (pp : List UInt8) (index : Fin 65) (acc : Acc) (fresh : Fresh) (x : State)
    (message : List UInt8) (k : ℕ) (sufficient : 5953 ≤ k) :
    verify pp index acc fresh x message = verify pp index acc fresh x (message.take k) := by
  by_cases small : message.length ≤ k
  · rw [List.take_of_length_le small]
  · have large : 5952 < message.length := by omega
    have trunc : 5952 < (message.take k).length := by rw [List.length_take]; omega
    rw [reject_long _ _ _ _ _ _ large, reject_long _ _ _ _ _ _ trunc]

theorem word_length (c : Check) : (publicWords c).length = 9 := by
  simp only [publicWords, fieldWords, List.length_cons, List.length_map, List.length_ofFn]
  rfl

theorem fieldWords_injective {n : ℕ} : Function.Injective (@fieldWords n) := by
  intro x y h
  unfold fieldWords at h
  exact List.ofFn_injective (List.map_injective_iff.mpr (fun _ _ eq => Fin.ext eq) h)

theorem recover_public {i j : Fin 65} {x y : State}
    (h : i.val :: fieldWords x = j.val :: fieldWords y) : i=j ∧ x=y := by
  have parts := List.cons.inj h
  exact ⟨Fin.ext parts.1,fieldWords_injective (n:=8) parts.2⟩

set_option maxRecDepth 10000 in
set_option maxHeartbeats 1000000 in
theorem prefix_agrees (a b : Check)
    (same : (a.bytes a.1.lane.pp).take 31048 = (b.bytes b.1.lane.pp).take 31048) :
    a.output = b.output := by
  rw [take_header,take_header] at same
  simp only [header,List.append_assoc] at same
  have pre := split_fixed ((VerifierWireSize.framed_length a.1).trans
    (VerifierWireSize.framed_length b.1).symm) same
  have pp : a.1.lane.pp=b.1.lane.pp := by
    have h := pre.1
    unfold framed at h
    rw [VerifierWireSize.digest_length,VerifierWireSize.digest_length] at h
    exact (split_fixed rfl h).2
  have words := split_bits ((word_length a).trans (word_length b).symm) pre.2
  have pub := recover_public (i:=a.2.index) (j:=b.2.index) (x:=a.2.fresh.2) (y:=b.2.fresh.2) words.1
  have accSize (a : Check) : (laneAccBytes a.2.running).length = 15824 := by rw [accumulator_size]
  have acc := split_fixed ((accSize a).trans (accSize b).symm) words.2
  have freshSize (a : Check) : (RqC.encodeVec a.2.fresh.1).length = 8704 := by rw [RqC.length_encodeVec]
  have commitment := split_fixed ((freshSize a).trans (freshSize b).symm) acc.2
  rw [check_output a,check_output b,
    verify_truncate a.1.lane.pp a.2.index a.2.running a.2.fresh.1 a.2.fresh.2 a.2.message _ (coverage a),
    verify_truncate b.1.lane.pp b.2.index b.2.running b.2.fresh.1 b.2.fresh.2 b.2.message _ (coverage b),
    pp,pub.1,pub.2,acc_injective acc.1,ring_vec_injective 17 commitment.1]
  apply congrArg (verify b.1.lane.pp b.2.index b.2.running b.2.fresh.1 b.2.fresh.2)
  simpa only [header,List.append_assoc] using commitment.2

end ProtogaLattice.Exec.IVC.LaneCost.VerifierCompact
