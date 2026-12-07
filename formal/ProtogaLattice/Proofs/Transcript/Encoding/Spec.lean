import ProtogaLattice.Implementation.Transcript.Encoding.Bytes
import ProtogaLattice.Foundations.Ring.Rq.Norm
import Mathlib.Data.FinEnum

/-!
# The byte interfaces are correct

Decision records: `paper/decisions/DR-008-recursion-transcript.md` and
`paper/decisions/DR-022-field-ring.md`. Paper: Section 2.3, Section 6.1 and Table 3
(lines 727–763) of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

**Codec** (`q ≤ 2^64`). `encode x` has `8N` bytes, byte `8i + t` being byte `t` of the canonical
coefficient `x_i` (`length_encode`, `getElem?_encode`). `decode bs = some x` holds exactly when
`encode x = bs` (`decode_eq_some_iff`), so `decode` inverts `encode` and each element has one
encoding. `decode` succeeds exactly on the canonical inputs: `8N` bytes whose `N` little-endian
words are all below `q` (`decode_isSome_iff`, which needs no bound on `q`). For vectors,
`encodeVec` is the concatenation of the encodings (`encodeVec_eq_flatten`) and
`decodeVec_eq_some_iff` is the same statement. The generic facts are about `encodeFn` and
`decodeFn` for any record codec whose decoder inverts its encoder.

**Challenges** (`q ≥ 5`). DR-023's `challengeOfDraw` lands in `C = negaChallenges q N 2`
(`toRq_challengeOfDraw_mem`), and its coefficient `h` is digit `h` of `(Σ_k x_k q^k) mod 5^N` in
base 5, minus 2 (`valMinAbs_challengeOfDraw`). `Proofs.Transcript.Encoding.Law` gives its law.
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Math Finset

/-! ## Little-endian words -/

theorem length_wordBytes (n v : ℕ) : (wordBytes n v).length = n := by
  induction n generalizing v with
  | zero => rfl
  | succ n ih => simp [wordBytes, ih]

theorem wordValue_cons (b : UInt8) (bs : List UInt8) :
    wordValue (b :: bs) = b.toNat + 256 * wordValue bs :=
  rfl

theorem wordValue_wordBytes (n v : ℕ) : wordValue (wordBytes n v) = v % 256 ^ n := by
  induction n generalizing v with
  | zero => simp [wordBytes, wordValue, Nat.mod_one]
  | succ n ih =>
    rw [wordBytes, wordValue_cons, ih, UInt8.toNat_ofNat',
      show (256 : ℕ) ^ (n + 1) = 256 * 256 ^ n from pow_succ' 256 n, Nat.mod_mul]

theorem wordValue_lt (bs : List UInt8) : wordValue bs < 256 ^ bs.length := by
  induction bs with
  | nil => simp [wordValue]
  | cons b bs ih =>
    rw [wordValue_cons, List.length_cons, pow_succ']
    have := b.toNat_lt
    omega

theorem wordBytes_wordValue (bs : List UInt8) : wordBytes bs.length (wordValue bs) = bs := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    have hb := b.toNat_lt
    rw [List.length_cons, wordBytes, wordValue_cons]
    have h1 : UInt8.ofNat (b.toNat + 256 * wordValue bs) = b := by
      rw [← UInt8.toNat_inj, UInt8.toNat_ofNat']
      omega
    have h2 : (b.toNat + 256 * wordValue bs) / 256 = wordValue bs := by omega
    rw [h1, h2, ih]

theorem getElem?_wordBytes {n t : ℕ} (v : ℕ) (ht : t < n) :
    (wordBytes n v)[t]? = some (UInt8.ofNat (v / 256 ^ t)) := by
  induction n generalizing v t with
  | zero => omega
  | succ n ih =>
    cases t with
    | zero => simp [wordBytes]
    | succ t =>
      rw [wordBytes, List.getElem?_cons_succ, ih _ (by omega), Nat.div_div_eq_div_mul,
        ← pow_succ']

/-! ## Concatenations of equal-length lists -/

/-- Entry `t` of block `i` of a concatenation of blocks of length `w` is at `i w + t`. -/
theorem getElem?_flatten_ofFn {β : Type} {w : ℕ} :
    ∀ {n : ℕ} (L : Fin n → List β), (∀ i, (L i).length = w) → ∀ (i : Fin n) {t : ℕ}, t < w →
      (List.ofFn L).flatten[i * w + t]? = (L i)[t]?
  | 0, _, _, i, _, _ => i.elim0
  | n + 1, L, hl, i, t, ht => by
    rw [List.ofFn_succ, List.flatten_cons]
    refine Fin.cases ?_ (fun j => ?_) i
    · rw [Fin.val_zero, zero_mul, zero_add, List.getElem?_append_left (by rw [hl]; exact ht)]
    · rw [List.getElem?_append_right (by rw [hl, Fin.val_succ, Nat.succ_mul]; omega), hl,
        show ((j.succ : Fin (n + 1)) : ℕ) * w + t - w = j * w + t by
          rw [Fin.val_succ, Nat.succ_mul]; omega,
        getElem?_flatten_ofFn (fun i => L i.succ) (fun i => hl i.succ) j ht]

theorem length_flatten_ofFn {β : Type} {w n : ℕ} (L : Fin n → List β) (hl : ∀ i, (L i).length = w) :
    (List.ofFn L).flatten.length = n * w := by
  simp [List.length_flatten, Function.comp_def, hl]

/-! ## Records -/

section Records

variable {α : Type} (enc : α → List UInt8) (dec : List UInt8 → Option α) (w : ℕ)

theorem encodeFn_succ (n : ℕ) (f : Fin (n + 1) → α) :
    encodeFn enc (n + 1) f = enc (f 0) ++ encodeFn enc n fun i => f i.succ := by
  simp [encodeFn, List.ofFn_succ]

theorem consFn_eq {n : ℕ} (a : α) (f : Fin n → α) : consFn a f = Fin.cons a f := by
  funext i
  refine Fin.cases ?_ (fun j => ?_) i
  · simp [consFn]
  · simp [consFn]

theorem length_encodeFn (hl : ∀ a, (enc a).length = w) (n : ℕ) (f : Fin n → α) :
    (encodeFn enc n f).length = n * w :=
  length_flatten_ofFn _ fun i => hl (f i)

theorem decodeFn_succ (n : ℕ) (bs : List UInt8) :
    decodeFn w dec (n + 1) bs =
      match dec (bs.take w), decodeFn w dec n (bs.drop w) with
      | some a, some f => some (consFn a f)
      | _, _ => none :=
  rfl

theorem decodeFn_succ_eq_some {n : ℕ} {bs : List UInt8} {f : Fin (n + 1) → α} :
    decodeFn w dec (n + 1) bs = some f ↔
      dec (bs.take w) = some (f 0) ∧ decodeFn w dec n (bs.drop w) = some fun i => f i.succ := by
  rw [decodeFn_succ]
  rcases h1 : dec (bs.take w) with _ | a <;> rcases h2 : decodeFn w dec n (bs.drop w) with _ | g
  · simp
  · simp
  · simp
  · simp only [Option.some.injEq, consFn_eq]
    constructor
    · rintro rfl
      exact ⟨rfl, rfl⟩
    · rintro ⟨rfl, rfl⟩
      exact Fin.cons_self_tail f

/-- A record decoder that inverts its encoder lifts to `n` records. -/
theorem decodeFn_eq_some (hl : ∀ a, (enc a).length = w)
    (hd : ∀ bs a, dec bs = some a ↔ enc a = bs) :
    ∀ (n : ℕ) (bs : List UInt8) (f : Fin n → α),
      decodeFn w dec n bs = some f ↔ encodeFn enc n f = bs
  | 0, bs, f => by
    have hf : f = Fin.elim0 := funext fun i => i.elim0
    subst hf
    cases bs with
    | nil => simp [decodeFn, encodeFn]
    | cons b bs => simp [decodeFn, encodeFn]
  | n + 1, bs, f => by
    rw [decodeFn_succ_eq_some, hd, decodeFn_eq_some hl hd n, encodeFn_succ]
    constructor
    · rintro ⟨h1, h2⟩
      rw [h1, h2, List.take_append_drop]
    · rintro rfl
      exact ⟨(List.take_left' (hl _)).symm, (List.drop_left' (hl _)).symm⟩

theorem decodeFn_eq_some_exists {n : ℕ} {bs : List UInt8} :
    (∃ f, decodeFn w dec (n + 1) bs = some f) ↔
      (∃ a, dec (bs.take w) = some a) ∧ ∃ f, decodeFn w dec n (bs.drop w) = some f := by
  constructor
  · rintro ⟨f, hf⟩
    obtain ⟨h1, h2⟩ := (decodeFn_succ_eq_some dec w).mp hf
    exact ⟨⟨_, h1⟩, ⟨_, h2⟩⟩
  · rintro ⟨⟨a, ha⟩, ⟨g, hg⟩⟩
    refine ⟨Fin.cons a g, (decodeFn_succ_eq_some dec w).mpr ?_⟩
    simpa using ⟨ha, hg⟩

/-- `decodeFn` succeeds exactly when the input has `n w` bytes and each `w`-byte chunk decodes. -/
theorem decodeFn_isSome_iff (hlen : ∀ bs a, dec bs = some a → bs.length = w) :
    ∀ (n : ℕ) (bs : List UInt8), (∃ f, decodeFn w dec n bs = some f) ↔
      bs.length = n * w ∧ ∀ i : Fin n, ∃ a, dec ((bs.drop (i * w)).take w) = some a
  | 0, bs => by
    cases bs with
    | nil => simp [decodeFn]
    | cons b bs => simp [decodeFn]
  | n + 1, bs => by
    rw [decodeFn_eq_some_exists, decodeFn_isSome_iff hlen n, Fin.forall_fin_succ]
    simp only [Fin.val_zero, zero_mul, List.drop_zero, Fin.val_succ, List.length_drop,
      List.drop_drop]
    constructor
    · rintro ⟨⟨a, ha⟩, hn, hrest⟩
      have hw := hlen _ _ ha
      rw [List.length_take] at hw
      refine ⟨by rw [Nat.succ_mul]; omega, ⟨a, ha⟩, fun i => ?_⟩
      obtain ⟨b, hb⟩ := hrest i
      exact ⟨b, by rw [Nat.succ_mul, Nat.add_comm (i * w) w]; exact hb⟩
    · rintro ⟨hn, ha, hrest⟩
      refine ⟨ha, by rw [Nat.succ_mul] at hn; omega, fun i => ?_⟩
      obtain ⟨b, hb⟩ := hrest i
      exact ⟨b, by rw [Nat.succ_mul, Nat.add_comm (i * w) w] at hb; exact hb⟩

theorem getElem?_encodeFn (hl : ∀ a, (enc a).length = w) (n : ℕ) (f : Fin n → α) (i : Fin n)
    {t : ℕ} (ht : t < w) : (encodeFn enc n f)[i * w + t]? = (enc (f i))[t]? :=
  getElem?_flatten_ofFn _ (fun i => hl (f i)) i ht

end Records

/-! ## Coefficients and ring elements -/

theorem decodeCoeff_eq_some {q : ℕ} (hq : q ≤ 2 ^ 64) (bs : List UInt8) (a : Fin q) :
    decodeCoeff q bs = some a ↔ wordBytes 8 a.val = bs := by
  unfold decodeCoeff
  constructor
  · intro h
    split_ifs at h with hc
    cases h
    rw [← hc.1, wordBytes_wordValue]
  · rintro rfl
    have hv : wordValue (wordBytes 8 a.val) = a.val := by
      rw [wordValue_wordBytes]
      exact Nat.mod_eq_of_lt (by have := a.isLt; norm_num at hq ⊢; omega)
    rw [dite_eq_left ⟨length_wordBytes 8 _, by rw [hv]; exact a.isLt⟩]
    simp only [hv]

theorem length_of_decodeCoeff {q : ℕ} {bs : List UInt8} {a : Fin q}
    (h : decodeCoeff q bs = some a) : bs.length = 8 := by
  unfold decodeCoeff at h
  split_ifs at h with hc
  exact hc.1

theorem decodeCoeff_isSome_iff {q : ℕ} (bs : List UInt8) :
    (∃ a, decodeCoeff q bs = some a) ↔ bs.length = 8 ∧ wordValue bs < q := by
  unfold decodeCoeff
  split_ifs with hc
  · exact ⟨fun _ => hc, fun _ => ⟨_, rfl⟩⟩
  · simp only [exists_false, false_iff]
    exact hc

namespace RqC

variable {q N : ℕ}

theorem length_encode (x : RqC q N) : (encode x).length = 8 * N := by
  rw [encode, length_encodeFn _ 8 (fun a => length_wordBytes 8 _), Nat.mul_comm]

/-- Byte `t` of word `i` of the encoding is byte `t` of the canonical coefficient `x_i`. -/
theorem getElem?_encode (x : RqC q N) (i : Fin N) (t : Fin 8) :
    (encode x)[8 * (i : ℕ) + t]? = some (UInt8.ofNat ((x.coeff i).val / 256 ^ (t : ℕ))) := by
  rw [encode, Nat.mul_comm 8 (i : ℕ), getElem?_encodeFn _ 8 (fun a => length_wordBytes 8 _) N _ i t.isLt,
    getElem?_wordBytes _ t.isLt]

theorem decode_eq_some_iff (hq : q ≤ 2 ^ 64) (bs : List UInt8) (x : RqC q N) :
    decode bs = some x ↔ encode x = bs := by
  rw [decode, encode]
  constructor
  · intro h
    obtain ⟨f, hf, rfl⟩ := Option.map_eq_some_iff.mp h
    have hcoeff : (ofFn f).coeff = f := funext (coeff_ofFn f)
    rw [hcoeff]
    exact (decodeFn_eq_some _ _ 8 (fun a => length_wordBytes 8 _) (decodeCoeff_eq_some hq) N bs
      f).mp hf
  · intro h
    rw [(decodeFn_eq_some _ _ 8 (fun a => length_wordBytes 8 _) (decodeCoeff_eq_some hq) N bs
      x.coeff).mpr h, Option.map_some, ofFn_coeff]

theorem decode_encode (hq : q ≤ 2 ^ 64) (x : RqC q N) : decode (encode x) = some x :=
  (decode_eq_some_iff hq _ x).mpr rfl

/-- `decode` succeeds exactly on `8N` bytes whose little-endian words are all below `q`. -/
theorem decode_isSome_iff (bs : List UInt8) :
    (∃ x : RqC q N, decode bs = some x) ↔
      bs.length = 8 * N ∧ ∀ i : Fin N, wordValue ((bs.drop (8 * i)).take 8) < q := by
  have h : (∃ x : RqC q N, decode bs = some x) ↔ ∃ f, decodeFn 8 (decodeCoeff q) N bs = some f := by
    simp only [decode, Option.map_eq_some_iff]
    exact ⟨fun ⟨_, f, hf, _⟩ => ⟨f, hf⟩, fun ⟨f, hf⟩ => ⟨_, f, hf, rfl⟩⟩
  rw [h, decodeFn_isSome_iff _ 8 (fun _ _ => length_of_decodeCoeff) N bs]
  simp only [decodeCoeff_isSome_iff, Nat.mul_comm N 8]
  constructor
  · rintro ⟨hl, hc⟩
    exact ⟨hl, fun i => by rw [Nat.mul_comm 8]; exact (hc i).2⟩
  · rintro ⟨hl, hc⟩
    refine ⟨hl, fun i => ⟨?_, by rw [Nat.mul_comm (i : ℕ) 8]; exact hc i⟩⟩
    rw [List.length_take, List.length_drop, hl]
    have := i.isLt
    omega

theorem length_encodeVec {n : ℕ} (v : Fin n → RqC q N) : (encodeVec v).length = n * (8 * N) :=
  length_encodeFn _ _ length_encode n v

theorem encodeVec_eq_flatten {n : ℕ} (v : Fin n → RqC q N) :
    encodeVec v = (List.ofFn fun c => encode (v c)).flatten :=
  rfl

theorem decodeVec_eq_some_iff (hq : q ≤ 2 ^ 64) {n : ℕ} (bs : List UInt8)
    (v : Fin n → RqC q N) : decodeVec n bs = some v ↔ encodeVec v = bs :=
  decodeFn_eq_some _ _ _ length_encode (decode_eq_some_iff hq) n bs v

theorem decodeVec_encodeVec (hq : q ≤ 2 ^ 64) {n : ℕ} (v : Fin n → RqC q N) :
    decodeVec n (encodeVec v) = some v :=
  (decodeVec_eq_some_iff hq _ v).mpr rfl

end RqC

/-! ## Challenges from five field elements -/

section Draw

variable {q N : ℕ} [NeZero q]

theorem zcoeff_challengeOfDraw (xs : Fin 5 → Fin q) (h : Fin N) :
    RqC.zcoeff (challengeOfDraw xs) h =
      (((((∑ k, (xs k).val * q ^ k.val) % 5 ^ N / 5 ^ h.val % 5 : ℕ) : ℤ) - 2 : ℤ) : ZMod q) := by
  have hn : (xs 0).val + q * ((xs 1).val + q * ((xs 2).val + q * ((xs 3).val + q * (xs 4).val))) =
      ∑ k, (xs k).val * q ^ k.val := by
    simp only [Fin.sum_univ_five, Fin.val_zero, Fin.val_one, Fin.val_two]
    norm_num
    ring
  simp only [challengeOfDraw, RqC.zcoeff_ofFn, hn]
  exact toZ_ofInt _

theorem valMinAbs_challengeOfDraw (hq : 5 ≤ q) (xs : Fin 5 → Fin q) (h : Fin N) :
    (RqC.zcoeff (challengeOfDraw xs) h).valMinAbs =
      (((∑ k, (xs k).val * q ^ k.val) % 5 ^ N / 5 ^ h.val % 5 : ℕ) : ℤ) - 2 := by
  rw [zcoeff_challengeOfDraw]
  have h5 := Nat.mod_lt ((∑ k, (xs k).val * q ^ k.val) % 5 ^ N / 5 ^ h.val) (by decide : 0 < 5)
  exact valMinAbs_intCast_of_mem_Icc (a := 2) hq ⟨by omega, by omega⟩

theorem isChallenge_challengeOfDraw (hq : 5 ≤ q) (xs : Fin 5 → Fin q) :
    RqC.isChallenge (challengeOfDraw (N := N) xs) = true := by
  rw [RqC.isChallenge_iff]
  intro h
  rw [valMinAbs_challengeOfDraw hq]
  have h5 := Nat.mod_lt ((∑ k, (xs k).val * q ^ k.val) % 5 ^ N / 5 ^ h.val) (by decide : 0 < 5)
  omega

variable [Fact (1 < q)] [NeZero N]

theorem toRq_challengeOfDraw_mem (hq : 5 ≤ q) (xs : Fin 5 → Fin q) :
    RqC.toRq (challengeOfDraw (N := N) xs) ∈ negaChallenges q N 2 :=
  (RqC.isChallenge_iff_mem hq _).mp (isChallenge_challengeOfDraw hq xs)

end Draw

end ProtogaLattice.Exec
