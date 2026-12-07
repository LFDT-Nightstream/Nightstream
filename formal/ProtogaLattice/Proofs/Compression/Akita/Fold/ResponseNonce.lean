import ProtogaLattice.Implementation.Compression.Akita.Root.Sponge

/-!
# Root fold-response and work nonce transport

Akita d50f700 `proof_stream/nonce.rs::receive_nonce` and Jolt 25d87ba
`verifier.rs::check_grind` read canonical unsigned LEB128 before absorbing
the decoded value as a little-endian u64. The standard rows need up to three bytes.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFoldResponseNonce

open CompressedArgument

def leb : ℕ → ℕ → Bytes
  | 0, _ => []
  | k+1, n => if n < 128 then [n.toUInt8] else (128 + n % 128).toUInt8 :: leb k (n / 128)

def parse : ℕ → Bytes → Option (ℕ × Bytes)
  | 0, _ | _+1, [] => none
  | k+1, b :: bs =>
    if b.toNat < 128 then some (b.toNat, bs) else do
      let (hi, tail) ← parse k bs
      guard (hi ≠ 0)
      return (b.toNat % 128 + 128 * hi, tail)

theorem parse_encoded (k n : ℕ) (nonempty : 0 < k) (fits : n < 128^k) (tail : Bytes) :
    parse k (leb k n ++ tail) = some (n, tail) := by
  induction k generalizing n with
  | zero => omega
  | succ k ih =>
    by_cases one : n < 128
    · have width : n % 256 = n := Nat.mod_eq_of_lt (by omega)
      simp [leb,parse,one,width]
    · have next : n / 128 < 128^k := by rw [Nat.pow_succ] at fits; omega
      have pos : 0 < k := by
        by_contra! h
        have eq : k = 0 := by omega
        simp [eq] at fits
        omega
      have width : (128 + n % 128) % 256 = 128 + n % 128 := Nat.mod_eq_of_lt (by omega)
      have lo : ¬128 + n % 128 < 128 := by omega
      have hi : n / 128 ≠ 0 := by omega
      simp only [leb,ite_eq_right one,List.cons_append,parse,UInt8.toNat_ofNat',width,ite_eq_right lo,
        ih _ pos next, Option.bind_eq_bind, Option.bind_some, guard, ite_eq_left hi, pure, Option.some.injEq, Prod.mk.injEq]
      exact ⟨by omega, trivial⟩

theorem parse_canonical (k : ℕ) (bs : Bytes) (n : ℕ) (tail : Bytes)
    (ok : parse k bs = some (n,tail)) : n < 128^k ∧ bs = leb k n ++ tail := by
  induction k generalizing n bs with
  | zero => simp [parse] at ok
  | succ k ih =>
    cases bs with
    | nil => simp [parse] at ok
    | cons b bs =>
      simp only [parse] at ok
      split at ok
      next small =>
        cases ok
        have positive : 0 < 128^k := Nat.pow_pos (by decide)
        exact ⟨by rw [Nat.pow_succ]; omega, by simp [leb,small]⟩
      next large =>
        obtain ⟨⟨hi,rest⟩,prior,ok⟩ := Option.bind_eq_some_iff.mp ok
        by_cases nz : hi = 0
        · simp [guard,nz] at ok
        · simp only [guard,ite_eq_left nz,Option.bind_eq_bind,Option.bind_some,pure] at ok
          cases ok
          obtain ⟨limit,encoded⟩ := ih _ _ prior
          have bmax := b.toNat_lt
          have short : ¬ b.toNat % 128 + 128*hi < 128 := by omega
          have lo : (128 + (b.toNat % 128 + 128*hi) % 128).toUInt8 = b := by
            apply UInt8.toNat_inj.mp
            simp only [UInt8.toNat_ofNat']
            omega
          have quotient : (b.toNat % 128 + 128*hi) / 128 = hi := by omega
          exact ⟨by rw [Nat.pow_succ]; omega, by simp only [leb,ite_eq_right short,lo,quotient,List.cons_append,encoded]⟩

def read (bound : ℕ) (bs : Bytes) : Option (Fin bound × Bytes) := do
  let (n,tail) ← parse 3 bs
  if h : n < bound then some (⟨n,h⟩,tail) else none

theorem read_iff (bound : ℕ) (fits : bound ≤ 128^3) (bs tail : Bytes) (n : Fin bound) :
    read bound bs = some (n,tail) ↔ bs = leb 3 n.val ++ tail := by
  constructor
  · intro ok
    obtain ⟨⟨m,rest⟩,parsed,ok⟩ := Option.bind_eq_some_iff.mp ok
    dsimp only at ok
    split at ok
    · cases ok
      exact (parse_canonical 3 _ _ _ parsed).2
    · contradiction
  · rintro rfl
    simp [read,parse_encoded 3 n.val (by decide) (n.isLt.trans_le fits),n.isLt]

end ProtogaLattice.Exec.IVC.Lane.AkitaFoldResponseNonce
