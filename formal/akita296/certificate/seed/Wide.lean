import ProtogaLattice.Compression.Akita.Replay.TerminalSetup
import Std.Tactic.BVDecide
set_option maxHeartbeats 2300000
namespace Sweep
open ProtogaLattice.Compression.Akita.AjtaiSetupV1
abbrev Wide := BitVec 16384
def Rep (p : Fin 256) (x : Wide) (y : UInt64) : Prop :=
  ∀ i, i < 64 → x.getLsbD (256*i+p) = y.toBitVec.getLsbD i

theorem rxor {p a b c d} (ha : Rep p a c) (hb : Rep p b d) : Rep p (a ^^^ b) (c ^^^ d) := by
  intro i hi
  simp [UInt64.toBitVec_xor, ha i hi, hb i hi]

theorem rand {p a b c d} (ha : Rep p a c) (hb : Rep p b d) : Rep p (a &&& b) (c &&& d) := by
  intro i hi
  simp [UInt64.toBitVec_and, ha i hi, hb i hi]

theorem rnot {p a c} (ha : Rep p a c) : Rep p (~~~a) (~~~c) := by
  intro i hi
  have low : 256*i+p.val < 16384 := by omega
  simp only [UInt64.toBitVec_not, BitVec.getLsbD_not, low, hi, decide_true, Bool.true_and, ha i hi]

def packedRot (x : Wide) (r : Nat) := x.rotateLeft (256*r)

theorem scalar_rot (u : UInt64) (r : Fin 64) :
    (Shake128.rotl u r.val.toUInt64).toBitVec = u.toBitVec.rotateLeft r.val := by
  obtain ⟨k,h⟩ := r
  match k with
  | 0 =>
    rw [show (0 : Nat).toUInt64 = (0 : UInt64) by decide]
    change (u.toBitVec <<< (0:Nat) ||| u.toBitVec >>> (0:Nat)) = (u.toBitVec <<< (0:Nat) ||| u.toBitVec >>> (64:Nat))
    bv_decide
  | 1 => rw [show (1 : Nat).toUInt64 = (1 : UInt64) by decide]; rfl
  | 2 => rw [show (2 : Nat).toUInt64 = (2 : UInt64) by decide]; rfl
  | 3 => rw [show (3 : Nat).toUInt64 = (3 : UInt64) by decide]; rfl
  | 4 => rw [show (4 : Nat).toUInt64 = (4 : UInt64) by decide]; rfl
  | 5 => rw [show (5 : Nat).toUInt64 = (5 : UInt64) by decide]; rfl
  | 6 => rw [show (6 : Nat).toUInt64 = (6 : UInt64) by decide]; rfl
  | 7 => rw [show (7 : Nat).toUInt64 = (7 : UInt64) by decide]; rfl
  | 8 => rw [show (8 : Nat).toUInt64 = (8 : UInt64) by decide]; rfl
  | 9 => rw [show (9 : Nat).toUInt64 = (9 : UInt64) by decide]; rfl
  | 10 => rw [show (10 : Nat).toUInt64 = (10 : UInt64) by decide]; rfl
  | 11 => rw [show (11 : Nat).toUInt64 = (11 : UInt64) by decide]; rfl
  | 12 => rw [show (12 : Nat).toUInt64 = (12 : UInt64) by decide]; rfl
  | 13 => rw [show (13 : Nat).toUInt64 = (13 : UInt64) by decide]; rfl
  | 14 => rw [show (14 : Nat).toUInt64 = (14 : UInt64) by decide]; rfl
  | 15 => rw [show (15 : Nat).toUInt64 = (15 : UInt64) by decide]; rfl
  | 16 => rw [show (16 : Nat).toUInt64 = (16 : UInt64) by decide]; rfl
  | 17 => rw [show (17 : Nat).toUInt64 = (17 : UInt64) by decide]; rfl
  | 18 => rw [show (18 : Nat).toUInt64 = (18 : UInt64) by decide]; rfl
  | 19 => rw [show (19 : Nat).toUInt64 = (19 : UInt64) by decide]; rfl
  | 20 => rw [show (20 : Nat).toUInt64 = (20 : UInt64) by decide]; rfl
  | 21 => rw [show (21 : Nat).toUInt64 = (21 : UInt64) by decide]; rfl
  | 22 => rw [show (22 : Nat).toUInt64 = (22 : UInt64) by decide]; rfl
  | 23 => rw [show (23 : Nat).toUInt64 = (23 : UInt64) by decide]; rfl
  | 24 => rw [show (24 : Nat).toUInt64 = (24 : UInt64) by decide]; rfl
  | 25 => rw [show (25 : Nat).toUInt64 = (25 : UInt64) by decide]; rfl
  | 26 => rw [show (26 : Nat).toUInt64 = (26 : UInt64) by decide]; rfl
  | 27 => rw [show (27 : Nat).toUInt64 = (27 : UInt64) by decide]; rfl
  | 28 => rw [show (28 : Nat).toUInt64 = (28 : UInt64) by decide]; rfl
  | 29 => rw [show (29 : Nat).toUInt64 = (29 : UInt64) by decide]; rfl
  | 30 => rw [show (30 : Nat).toUInt64 = (30 : UInt64) by decide]; rfl
  | 31 => rw [show (31 : Nat).toUInt64 = (31 : UInt64) by decide]; rfl
  | 32 => rw [show (32 : Nat).toUInt64 = (32 : UInt64) by decide]; rfl
  | 33 => rw [show (33 : Nat).toUInt64 = (33 : UInt64) by decide]; rfl
  | 34 => rw [show (34 : Nat).toUInt64 = (34 : UInt64) by decide]; rfl
  | 35 => rw [show (35 : Nat).toUInt64 = (35 : UInt64) by decide]; rfl
  | 36 => rw [show (36 : Nat).toUInt64 = (36 : UInt64) by decide]; rfl
  | 37 => rw [show (37 : Nat).toUInt64 = (37 : UInt64) by decide]; rfl
  | 38 => rw [show (38 : Nat).toUInt64 = (38 : UInt64) by decide]; rfl
  | 39 => rw [show (39 : Nat).toUInt64 = (39 : UInt64) by decide]; rfl
  | 40 => rw [show (40 : Nat).toUInt64 = (40 : UInt64) by decide]; rfl
  | 41 => rw [show (41 : Nat).toUInt64 = (41 : UInt64) by decide]; rfl
  | 42 => rw [show (42 : Nat).toUInt64 = (42 : UInt64) by decide]; rfl
  | 43 => rw [show (43 : Nat).toUInt64 = (43 : UInt64) by decide]; rfl
  | 44 => rw [show (44 : Nat).toUInt64 = (44 : UInt64) by decide]; rfl
  | 45 => rw [show (45 : Nat).toUInt64 = (45 : UInt64) by decide]; rfl
  | 46 => rw [show (46 : Nat).toUInt64 = (46 : UInt64) by decide]; rfl
  | 47 => rw [show (47 : Nat).toUInt64 = (47 : UInt64) by decide]; rfl
  | 48 => rw [show (48 : Nat).toUInt64 = (48 : UInt64) by decide]; rfl
  | 49 => rw [show (49 : Nat).toUInt64 = (49 : UInt64) by decide]; rfl
  | 50 => rw [show (50 : Nat).toUInt64 = (50 : UInt64) by decide]; rfl
  | 51 => rw [show (51 : Nat).toUInt64 = (51 : UInt64) by decide]; rfl
  | 52 => rw [show (52 : Nat).toUInt64 = (52 : UInt64) by decide]; rfl
  | 53 => rw [show (53 : Nat).toUInt64 = (53 : UInt64) by decide]; rfl
  | 54 => rw [show (54 : Nat).toUInt64 = (54 : UInt64) by decide]; rfl
  | 55 => rw [show (55 : Nat).toUInt64 = (55 : UInt64) by decide]; rfl
  | 56 => rw [show (56 : Nat).toUInt64 = (56 : UInt64) by decide]; rfl
  | 57 => rw [show (57 : Nat).toUInt64 = (57 : UInt64) by decide]; rfl
  | 58 => rw [show (58 : Nat).toUInt64 = (58 : UInt64) by decide]; rfl
  | 59 => rw [show (59 : Nat).toUInt64 = (59 : UInt64) by decide]; rfl
  | 60 => rw [show (60 : Nat).toUInt64 = (60 : UInt64) by decide]; rfl
  | 61 => rw [show (61 : Nat).toUInt64 = (61 : UInt64) by decide]; rfl
  | 62 => rw [show (62 : Nat).toUInt64 = (62 : UInt64) by decide]; rfl
  | 63 => rw [show (63 : Nat).toUInt64 = (63 : UInt64) by decide]; rfl
  | k + 64 => omega

theorem rrot {p x y} (r : Nat) (lt : r < 64) (h : Rep p x y) :
    Rep p (packedRot x r) (Shake128.rotl y r.toUInt64) := by
  intro i hi
  rw [scalar_rot y ⟨r,lt⟩]
  have largelt : 256*r < 16384 := by omega
  have biti : 256*i + p.val < 16384 := by omega
  unfold packedRot
  rw [BitVec.getLsbD_rotateLeft_of_le largelt, BitVec.getLsbD_rotateLeft_of_le lt]
  by_cases less : i < r
  · have lr : 256*i + p.val < 256*r := by omega
    simp only [less, lr, ite_true]
    rw [show 16384 - 256*r + (256*i + p.val) = 256*(64-r+i)+p.val by omega]
    exact h _ (by omega)
  · have more : ¬256*i + p.val < 256*r := by omega
    simp only [less, more, ite_false, hi, biti, decide_true, Bool.true_and]
    rw [show 256*i+p.val - 256*r = 256*(i-r)+p.val by omega]
    exact h _ (by omega)

def broadcast (x : UInt64) : Wide :=
  (BitVec.ofBoolListLE (List.ofFn (n := 16384) fun j =>
    x.toBitVec.getLsbD (j.val / 256))).cast List.length_ofFn

theorem rbroadcast (p : Fin 256) (x : UInt64) : Rep p (broadcast x) x := by
  intro i hi
  have below : 256*i+p.val < 16384 := by omega
  unfold broadcast
  rw [BitVec.getLsbD_cast, BitVec.getLsbD_ofBoolListLE, List.getD_eq_getElem?_getD,
    List.getElem?_ofFn]
  simp only [below, ↓reduceDIte, Option.getD_some, show (256*i+p.val)/256=i by omega]

end Sweep
