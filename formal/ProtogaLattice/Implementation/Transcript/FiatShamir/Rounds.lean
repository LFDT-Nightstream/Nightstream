import ProtogaLattice.Proofs.Transcript.FiatShamir.Spec
import ProtogaLattice.Foundations.Field.Fq2.Field
import ProtogaLattice.Foundations.Polynomials.Computation.UPoly
import ProtogaLattice.Spec.Folding.Merged.Acc

/-!
# The step's hashes and sum-check rounds in the transcript

DR-007 (`paper/decisions/DR-007-fiat-shamir-transcript.md`) and DR-008
(`paper/decisions/DR-008-recursion-transcript.md`): the parts of the non-interactive step that do
carry over from DR-010's step to DR-015's and DR-027's (`Implementation.Folding.Stack.Computation.Step`).

* `encodeFq2`, `decodeFq2`, `encodeRound`: an element of `E = F_q[u]/(u^2 − r)` as two canonical
  8-byte words, and a round message as `k` of them; each decodes exactly from its own encoding
  (`decodeFq2_eq_some_iff`, `decodeRound_eq_some_iff`).
* `FSHash`: the step's hashes, the transcript oracle read one operation at a time and the digest of
  the input accumulator `(cm, r, Y, β, e, u)`. `FSHash.track`, `sAbsorb` and `sSqueeze` hash a
  transcript as it grows (`sAbsorb_track`, `sSqueeze_track`). `domainLabel` and `accDomainLabel`
  are DR-008's domains.
* `scRounds`, `scRoundsS`: a sum-check's rounds in the transcript, each message absorbed and its
  challenge squeezed, on the transcript and on the oracle's state (`scRoundsS_track`).
* `roundPoly`, `compress`: a round message omits the linear coefficient, which the verifier
  recovers from the round's claim `g(0) + g(1)`, so a round of degree `k` costs `k` elements of
  `E` (`toPoly_roundPoly_compress`).
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Protocols

variable {q r M M' κ ℓ₁ n t : ℕ} [NeZero q]

/-! ## Encodings -/

/-- An element of `F_q[u]/(u^2 − r)` as two canonical 8-byte little-endian words, the constant
coordinate first. -/
def encodeFq2 (x : Fq2 q r) : List UInt8 :=
  wordBytes 8 x.re.val ++ wordBytes 8 x.im.val

/-- The element of `F_q[u]/(u^2 − r)` with encoding `bs`, if `bs` is one. -/
def decodeFq2 (bs : List UInt8) : Option (Fq2 q r) :=
  if bs.length = 16 then
    match decodeCoeff q (bs.take 8), decodeCoeff q (bs.drop 8) with
    | some a, some c => some ⟨a, c⟩
    | _, _ => none
  else none

/-- The bytes of one round message: `k` elements of `E`. -/
def encodeRound {k : ℕ} (c : Fin k → Fq2 q r) : List UInt8 :=
  encodeFn encodeFq2 k c

omit [NeZero q] in
theorem length_encodeFq2 (x : Fq2 q r) : (encodeFq2 x).length = 16 := by
  simp [encodeFq2, length_wordBytes]

omit [NeZero q] in
theorem decodeFq2_eq_some_iff (hq : q ≤ 2 ^ 64) (bs : List UInt8) (x : Fq2 q r) :
    decodeFq2 bs = some x ↔ encodeFq2 x = bs := by
  unfold decodeFq2
  constructor
  · intro h
    split_ifs at h with hl
    split at h
    · rename_i a c ha hc
      cases h
      rw [encodeFq2, (decodeCoeff_eq_some hq _ a).mp ha, (decodeCoeff_eq_some hq _ c).mp hc,
        List.take_append_drop]
    · cases h
  · rintro rfl
    have h1 : (encodeFq2 x).take 8 = wordBytes 8 x.re.val :=
      List.take_left' (length_wordBytes 8 _)
    have h2 : (encodeFq2 x).drop 8 = wordBytes 8 x.im.val :=
      List.drop_left' (length_wordBytes 8 _)
    rw [ite_eq_left (length_encodeFq2 x), h1, h2, (decodeCoeff_eq_some hq _ x.re).mpr rfl,
      (decodeCoeff_eq_some hq _ x.im).mpr rfl]

omit [NeZero q] in
theorem length_encodeRound {k : ℕ} (c : Fin k → Fq2 q r) :
    (encodeRound c).length = k * 16 := by
  rw [encodeRound, length_encodeFn _ 16 length_encodeFq2]

omit [NeZero q] in
theorem decodeRound_eq_some_iff (hq : q ≤ 2 ^ 64) {k : ℕ} (bs : List UInt8)
    (c : Fin k → Fq2 q r) :
    decodeFn 16 decodeFq2 k bs = some c ↔ encodeRound c = bs :=
  decodeFn_eq_some _ _ _ length_encodeFq2 (decodeFq2_eq_some_iff hq) _ bs c

/-- `bs` split at `n` and `n + a`, and put back together. -/
theorem take_append_take_append_drop {α : Type} (bs : List α) (n a : ℕ) :
    bs.take n ++ (bs.drop n).take a ++ bs.drop (n + a) = bs := by
  rw [← List.drop_drop, List.append_assoc, List.take_append_drop, List.take_append_drop]

/-! ## The step's hashes -/

/-- The step's hashes: the transcript oracle, a state `σ` from `start`, `feed` for each operation and
`read` for the answer (`FSHash.oracle`), so a transcript can be hashed as it grows
(`stackChallengesS`);
and the digest of the input accumulator, which the statement absorbs instead of the accumulator
(DR-008). -/
structure FSHash (q r D κ ℓ₁ n t : ℕ) where
  σ : Type
  start : σ
  feed : σ → Op → σ
  read : σ → Nat → List UInt8
  digest : PointAccInst (RqC q D) (Fq2 q r) κ ℓ₁ n t → List UInt8

namespace FSHash

variable {D : ℕ}

/-- The oracle: the first `len` bytes of its answer on the transcript `tr`. -/
def oracle (xof : FSHash q r D κ ℓ₁ n t) (tr : Transcript) (len : Nat) : List UInt8 :=
  xof.read (tr.foldl xof.feed xof.start) len

end FSHash

/-- DR-008's domain of the step. -/
def domainLabel : String := "ProtogaLattice/v1/step/poseidon2"

/-- DR-008's domain of the accumulator digest. -/
def accDomainLabel : String := "ProtogaLattice/v1/acc/poseidon2"

namespace FSHash

variable {D : ℕ} (xof : FSHash q r D κ ℓ₁ n t)

/-- The oracle's state after the transcript `tr`. -/
def track (tr : Transcript) : xof.σ :=
  tr.foldl xof.feed xof.start

/-- `Transcript.absorb`, on the oracle's state. -/
def sAbsorb (s : xof.σ) (label : String) (payload : List UInt8) : xof.σ :=
  xof.feed s ⟨.absorb, labelBytes label, payload⟩

/-- `Transcript.squeeze`, on the oracle's state. -/
def sSqueeze (s : xof.σ) (label : String) (sk : UInt8) (count len : Nat) : List UInt8 × xof.σ :=
  let s' := xof.feed s ⟨.squeeze, labelBytes label, sk :: wordBytes 4 count⟩
  (xof.read s' len, s')

omit [NeZero q] in
theorem sAbsorb_track (tr : Transcript) (label : String) (payload : List UInt8) :
    xof.sAbsorb (xof.track tr) label payload = xof.track (tr.absorb label payload) := by
  simp only [sAbsorb, track, Transcript.absorb, List.foldl_append, List.foldl_cons, List.foldl_nil]

omit [NeZero q] in
theorem sSqueeze_track (tr : Transcript) (label : String) (sk : UInt8) (count len : Nat) :
    xof.sSqueeze (xof.track tr) label sk count len =
      ((tr.squeeze xof.oracle label sk count len).1,
        xof.track (tr.squeeze xof.oracle label sk count len).2) := by
  simp only [sSqueeze, track, Transcript.squeeze, oracle, List.foldl_append, List.foldl_cons,
    List.foldl_nil]

omit [NeZero q] in
theorem foldl_sAbsorb_track (L : List (String × List UInt8)) (tr : Transcript) :
    L.foldl (fun s x => xof.sAbsorb s x.1 x.2) (xof.track tr) =
      xof.track (L.foldl (fun tr x => tr.absorb x.1 x.2) tr) := by
  induction L generalizing tr with
  | nil => rfl
  | cons x L ih => rw [List.foldl_cons, List.foldl_cons, sAbsorb_track, ih]

end FSHash

/-! ## Sum-check rounds -/

/-- Absorb each round's message under `absL` and squeeze its challenge under `sqL`. -/
def scRounds (xof : Transcript → Nat → List UInt8) (absL sqL : String) : Transcript →
    List (List UInt8) → List (Fq2 q r) × Transcript
  | tr, [] => ([], tr)
  | tr, m :: ms =>
    let (bs, tr') := (tr.absorb absL m).squeeze xof sqL kindE 1 16
    let (rs, tr'') := scRounds xof absL sqL tr' ms
    (sampleE q r bs :: rs, tr'')

/-- A round polynomial from its message `(c_0, c_2, c_3, …, c_k)`, as a list, and its claim `c`:
the linear coefficient `c_1 = c − 2c_0 − ∑_{j ≥ 2} c_j` makes `g(0) + g(1) = c`. -/
def roundPoly (ms : List (Fq2 q r)) (c : Fq2 q r) : UPoly (Fq2 q r) :=
  match ms with
  | [] => ⟨[]⟩
  | c₀ :: rest => ⟨c₀ :: (c - (c₀ + c₀) - rest.foldr (· + ·) 0) :: rest⟩

/-- A round polynomial's message: its `k` coefficients other than the linear one, the constant
first. -/
def compress (k : ℕ) (p : UPoly (Fq2 q r)) : Fin k → Fq2 q r :=
  fun j => if j.val = 0 then p.coeff 0 else p.coeff (j.val + 1)

/-- `scRounds`, on the oracle's state. -/
def scRoundsS {D : ℕ} (xof : FSHash q r D κ ℓ₁ n t) (absL sqL : String) :
    xof.σ → List (List UInt8) → List (Fq2 q r) × xof.σ
  | s, [] => ([], s)
  | s, m :: ms =>
    let (bs, s') := xof.sSqueeze (xof.sAbsorb s absL m) sqL kindE 1 16
    let (rs, s'') := scRoundsS xof absL sqL s' ms
    (sampleE q r bs :: rs, s'')

theorem scRoundsS_track {D : ℕ} (xof : FSHash q r D κ ℓ₁ n t) (absL sqL : String) :
    ∀ (tr : Transcript) (ms : List (List UInt8)),
      scRoundsS (r := r) xof absL sqL (xof.track tr) ms =
        ((scRounds (q := q) (r := r) xof.oracle absL sqL tr ms).1,
          xof.track (scRounds (q := q) (r := r) xof.oracle absL sqL tr ms).2)
  | tr, [] => rfl
  | tr, m :: ms => by
    obtain ⟨bs, tr', h⟩ : ∃ (bs : List UInt8) (tr' : Transcript),
        (tr.absorb absL m).squeeze xof.oracle sqL kindE 1 16 = (bs, tr') := ⟨_, _, rfl⟩
    obtain ⟨rs, tr'', h'⟩ : ∃ (rs : List (Fq2 q r)) (tr'' : Transcript),
        scRounds (q := q) (r := r) xof.oracle absL sqL tr' ms = (rs, tr'') := ⟨_, _, rfl⟩
    have hs := scRoundsS_track xof absL sqL tr' ms
    rw [h'] at hs
    simp only [scRoundsS, scRounds, FSHash.sAbsorb_track, FSHash.sSqueeze_track, h, hs, h']

section RoundMessages

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero M] {ℓ₀ ℓz ℓn s kc : ℕ}

theorem ofFn_compress {k : ℕ} (hk : 1 ≤ k) (p : UPoly (Fq2 q r)) :
    List.ofFn (compress k p) = p.coeff 0 :: (List.range (k - 1)).map (fun j => p.coeff (j + 2)) := by
  apply List.ext_getElem
  · simp; omega
  · intro n h1 h2
    rcases n with _ | n
    · simp [compress]
    · simp [compress]

omit [Fact q.Prime] [Fact (NonSquare q r)] in
theorem foldr_add_eq_sum (l : List (Fq2 q r)) : l.foldr (· + ·) 0 = l.sum := by
  induction l with
  | nil => rfl
  | cons a l ih => simp [ih]

theorem foldr_map_range (g : ℕ → Fq2 q r) (n : ℕ) :
    ((List.range n).map g).foldr (· + ·) 0 = ∑ j ∈ Finset.range n, g j := by
  rw [foldr_add_eq_sum]
  induction n with
  | zero => simp
  | succ n ih => rw [List.range_succ, List.map_append, List.sum_append, ih, Finset.sum_range_succ]; simp

/-- A round polynomial of degree at most `k` is recovered from its message of length `k` and its
claim `g(0) + g(1)`. -/
theorem toPoly_roundPoly_compress {k : ℕ} (hk : 1 ≤ k) (p : UPoly (Fq2 q r)) (c : Fq2 q r)
    (hdeg : p.toPoly.natDegree ≤ k) (hsum : p.eval 0 + p.eval 1 = c) :
    (roundPoly (List.ofFn (compress k p)) c).toPoly = p.toPoly := by
  have hz : ∀ n, k < n → p.coeff n = 0 := fun n hn => by
    rw [← UPoly.coeff_toPoly]
    exact Polynomial.coeff_eq_zero_of_natDegree_lt (by omega)
  have h1 : p.eval 1 = ∑ i ∈ Finset.range (k + 1), p.coeff i := by
    rw [← UPoly.eval_toPoly, Polynomial.eval_eq_sum_range' (n := k + 1) (by omega)]
    simp [UPoly.coeff_toPoly]
  have h0 : p.eval 0 = p.coeff 0 := by
    rw [← UPoly.eval_toPoly, ← Polynomial.coeff_zero_eq_eval_zero, UPoly.coeff_toPoly]
  have hsplit : ∑ i ∈ Finset.range (k + 1), p.coeff i =
      p.coeff 0 + (p.coeff 1 + ∑ j ∈ Finset.range (k - 1), p.coeff (j + 2)) := by
    rw [Finset.sum_range_succ', show k = k - 1 + 1 by omega, Finset.sum_range_succ']
    simp only [show k - 1 + 1 - 1 = k - 1 by omega]
    ring
  have hc1 : c - (p.coeff 0 + p.coeff 0) - ∑ j ∈ Finset.range (k - 1), p.coeff (j + 2) =
      p.coeff 1 := by
    rw [← hsum, h0, h1, hsplit]
    ring
  unfold roundPoly
  rw [ofFn_compress hk]
  dsimp only
  rw [foldr_map_range, hc1]
  ext n
  rw [UPoly.coeff_toPoly, UPoly.coeff_toPoly]
  rcases n with _ | _ | n
  · rfl
  · rfl
  · show ((List.range (k - 1)).map fun j => p.coeff (j + 2)).getD n 0 = p.coeff (n + 2)
    rw [List.getD_eq_getElem?_getD, List.getElem?_map]
    by_cases hn : n < k - 1
    · rw [List.getElem?_range hn]
      rfl
    · rw [List.getElem?_eq_none (by simp; omega)]
      exact (hz _ (by omega)).symm

end RoundMessages

end ProtogaLattice.Exec
