import ProtogaLattice.Proofs.Ring.Rq.Toom8x4

/-! # Toom-8×4 evaluations, accumulation and CRT reconstruction -/

namespace ProtogaLattice.Claims.Ring

open Exec Exec.Toom8x4 Params

theorem preparePieces_cast (a : RqC v1Modulus 64) (h : Fin 2) (i : Fin 15) (p : Fin 7) :
    (preparePieces a h i p : ZMod v1Modulus) =
      toom8x4Eval toom8Pts toom4Pts (halveN 32 (halfRoot h) (zseq a)) i p :=
  Exec.Toom8x4.preparePieces_cast a h i p

theorem toom8_sched_lane_cast {n : ℕ} (hn : n ≤ toom8MaxProducts) (wa wb : Fin n → ℕ)
    (hwa : ∀ c, wa c < 2 ^ 64) (hwb : ∀ c, wb c < 2 ^ 64) (s : LazySched)
    (hperm : s.products.Perm (List.ofFn fun c => wa c * wb c)) :
    s.U64Safe ∧
    s.run = ((∑ c, wa c * wb c) % 2 ^ 128, (∑ c, wa c * wb c) / 2 ^ 128) ∧
    s.run.2 ≤ foldWideMaxHi ∧
    foldWide s.run.1 s.run.2 < v1Modulus ∧
    ((foldWide s.run.1 s.run.2 : ℕ) : ZMod v1Modulus) =
      ∑ c, (wa c : ZMod v1Modulus) * (wb c : ZMod v1Modulus) :=
  Exec.Toom8x4.toom8_sched_lane_cast hn wa wb hwa hwb s hperm

theorem toom8x4_prepare_crt_dot_eq_sum_mul_sched {n : ℕ} (hn : n ≤ toom8MaxProducts)
    (a b : Fin n → RqC v1Modulus 64) (schedP schedN : Fin 15 → Fin 7 → LazySched)
    (hP : PreparedSchedule 0 a b schedP) (hN : PreparedSchedule 1 a b schedN) (k : Fin 64) :
    (∑ c, a c * b c).zcoeff k =
      crtJoin 32 (toZ crtHalf) (toZ crtHalfOverR)
        (foldBack 32 (toZ crtR) (toom8x4Interp toom8Pts toom4Pts fun i p =>
          ((foldWide (schedP i p).run.1 (schedP i p).run.2 : ℕ) : ZMod v1Modulus)))
        (foldBack 32 (-toZ crtR) (toom8x4Interp toom8Pts toom4Pts fun i p =>
          ((foldWide (schedN i p).run.1 (schedN i p).run.2 : ℕ) : ZMod v1Modulus))) k :=
  Exec.Toom8x4.toom8x4_prepare_crt_dot_eq_sum_mul_sched hn a b schedP schedN hP hN k

end ProtogaLattice.Claims.Ring
