import ProtogaLattice.Spec.Transcript.FiatShamir.Transcript
import ProtogaLattice.Implementation.Transcript.FiatShamir.Duplex
import ProtogaLattice.Proofs.Transcript.Encoding.Spec

/-!
# The transcript's bytes are unambiguous, and its samplers land in their sets

DR-007 (`paper/decisions/DR-007-fiat-shamir-transcript.md`) and DR-008
(`paper/decisions/DR-008-recursion-transcript.md`). An operation is well formed (`Op.WF`) when its
label has at most 255 bytes and its payload fewer than `2^64`.

* `unframe_frame`: `unframe` reads a well-formed frame back off the front of any bytes.
* `unframes_frames`: a transcript of well-formed operations is read back from its bytes, so
  `frames_injective`: two such transcripts with the same bytes are equal.
* `toRq_sampleChallenge_mem`: `sampleChallenge` lands in v1's `C = [−2, 2]^N` (for `5 ≤ q`).
* `sampleChallenge_elems`: from five squeezed field elements, given as their 8-byte words,
  `sampleChallenge` is `challengeOfDraw` of the elements; `Proofs.Transcript.Encoding.Law` gives its law.
* `sampleE_wordBytes`: from two squeezed field elements, `sampleE` returns exactly those two.
* `calls_opOf`: DR-008's sponge on a transcript of well-formed operations makes the calls that
  its I/O pattern (`Duplex.patternOp`) gives (`RoK.Duplex.calls`).
-/

namespace ProtogaLattice.Exec

/-- An operation whose frame `unframe` reads back: a label of at most 255 bytes and a payload of
fewer than `2^64` bytes. -/
def Op.WF (o : Op) : Prop :=
  o.label.length < 256 ∧ o.payload.length < 2 ^ 64

theorem OpKind.ofCode?_code (k : OpKind) : OpKind.ofCode? k.code = some k := by
  cases k <;> rfl

theorem length_frame (o : Op) : o.frame.length = 10 + o.label.length + o.payload.length := by
  simp only [Op.frame, List.length_cons, List.length_append, length_wordBytes]
  omega

theorem unframe_frame {o : Op} (h : o.WF) (rest : List UInt8) :
    unframe (o.frame ++ rest) = some (o, rest) := by
  obtain ⟨hl, hp⟩ := h
  have hn : (UInt8.ofNat o.label.length).toNat = o.label.length :=
    UInt8.toNat_ofNat_of_lt' (by simpa using hl)
  have hw : wordValue (wordBytes 8 o.payload.length) = o.payload.length := by
    rw [wordValue_wordBytes]
    exact Nat.mod_eq_of_lt (by simpa using hp)
  simp only [Op.frame, List.cons_append, unframe, OpKind.ofCode?_code, hn, List.append_assoc,
    List.drop_left', List.take_left', length_wordBytes, hw, List.length_append]
  rw [ite_eq_left ⟨by omega, by omega⟩]

theorem frames_cons (o : Op) (os : List Op) : frames (o :: os) = o.frame ++ frames os := by
  simp [frames]

theorem length_frames_ge (os : List Op) : os.length ≤ (frames os).length := by
  induction os with
  | nil => simp [frames]
  | cons o os ih =>
    rw [frames_cons, List.length_append, length_frame, List.length_cons]
    omega

theorem unframesFuel_succ {bs : List UInt8} (hbs : bs ≠ []) (fuel : ℕ) :
    unframesFuel (fuel + 1) bs =
      match unframe bs with
      | none => none
      | some (o, rest) => (unframesFuel fuel rest).map (o :: ·) := by
  cases bs with
  | nil => exact absurd rfl hbs
  | cons b bs => rfl

theorem unframesFuel_frames {os : List Op} (h : ∀ o ∈ os, o.WF) :
    ∀ fuel, os.length ≤ fuel → unframesFuel fuel (frames os) = some os := by
  induction os with
  | nil => intro fuel _; cases fuel <;> rfl
  | cons o os ih =>
    intro fuel hf
    obtain ⟨fuel, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by simp at hf; omega⟩
    have hne : o.frame ++ frames os ≠ [] := by simp [Op.frame]
    rw [frames_cons, unframesFuel_succ hne, unframe_frame (h o (by simp))]
    dsimp only
    rw [ih (fun o' ho' => h o' (by simp [ho'])) fuel (by simp at hf; omega)]
    rfl

theorem unframes_frames {os : List Op} (h : ∀ o ∈ os, o.WF) : unframes (frames os) = some os :=
  unframesFuel_frames h _ (length_frames_ge os)

/-- Two transcripts of well-formed operations with the same bytes are equal. -/
theorem frames_injective {os₁ os₂ : List Op} (h₁ : ∀ o ∈ os₁, o.WF) (h₂ : ∀ o ∈ os₂, o.WF)
    (h : frames os₁ = frames os₂) : os₁ = os₂ := by
  have := unframes_frames h₁
  rw [h, unframes_frames h₂] at this
  exact (Option.some.inj this).symm

theorem toRq_sampleChallenge_mem {q N : ℕ} [NeZero q] [NeZero N] [Fact (1 < q)] (hq : 5 ≤ q)
    (bs : List UInt8) : RqC.toRq (sampleChallenge q N bs) ∈ Math.negaChallenges q N 2 :=
  toRq_challengeOfDraw_mem hq _

theorem wordValue_wordBytes_val {q : ℕ} (hq : q ≤ 2 ^ 64) (x : Fin q) :
    wordValue (wordBytes 8 x.val) = x.val := by
  rw [wordValue_wordBytes]
  exact Nat.mod_eq_of_lt (by have := x.isLt; omega)

/-- From two squeezed field elements, given as their 8-byte words, `sampleE` returns them. -/
theorem sampleE_wordBytes {q r : ℕ} [NeZero q] (hq : q ≤ 2 ^ 64) (x y : Fin q) :
    sampleE q r (wordBytes 8 x.val ++ wordBytes 8 y.val) = ⟨x, y⟩ := by
  have h8 : (wordBytes 8 x.val).length = 8 := length_wordBytes 8 _
  simp only [sampleE, List.take_left' h8, List.drop_left' h8]
  rw [List.take_of_length_le (by rw [length_wordBytes]), wordValue_wordBytes_val hq,
    wordValue_wordBytes_val hq]
  congr 1 <;> exact Fin.ext (by rw [Fin.val_ofNat]; exact Nat.mod_eq_of_lt (Fin.isLt _))

/-- Word `i` of the 8-byte encodings of a list of field elements is element `i`'s encoding. -/
theorem take_drop_flatMap_wordBytes {q : ℕ} :
    ∀ (xs : List (Fin q)) (i : ℕ) (h : i < xs.length),
      ((xs.flatMap fun x => wordBytes 8 x.val).drop (8 * i)).take 8 = wordBytes 8 (xs[i]).val
  | [], _, h => absurd h (by simp)
  | x :: xs, 0, _ => by
    rw [List.flatMap_cons, Nat.mul_zero, List.drop_zero, List.take_left' (length_wordBytes 8 _)]
    rfl
  | x :: xs, i + 1, h => by
    rw [List.flatMap_cons, Nat.mul_succ, Nat.add_comm, ← List.drop_drop,
      List.drop_left' (length_wordBytes 8 _)]
    exact take_drop_flatMap_wordBytes xs i (by simpa using h)

/-- From five squeezed field elements, given as their 8-byte words, the challenge is
`challengeOfDraw` of the elements. -/
theorem sampleChallenge_elems {q N : ℕ} [NeZero q] (hq : q ≤ 2 ^ 64) (xs : Fin 5 → Fin q) :
    sampleChallenge q N ((List.ofFn xs).flatMap fun x => wordBytes 8 x.val) = challengeOfDraw xs := by
  unfold sampleChallenge
  congr 1
  funext k
  rw [take_drop_flatMap_wordBytes (List.ofFn xs) k (by simp), List.getElem_ofFn,
    wordValue_wordBytes_val hq]
  exact Fin.ext (by rw [Fin.val_ofNat]; exact Nat.mod_eq_of_lt (xs k).isLt)

/-! ## The sponge's calls follow the I/O pattern -/

namespace Duplex

variable {q : ℕ} [NeZero q]

theorem erase_opOf {o : Op} (h : o.WF) :
    (opOf (q := q) o).erase = patternSize (patternOp o) := by
  cases hk : o.kind with
  | absorb =>
    have hlt : (o.payload.length + 7) / 8 < 18446744073709551616 := by
      have := h.2
      norm_num at this
      omega
    simp [opOf, patternOp, patternSize, hk, elemsOfBytes, RoK.SpongeOp.erase, wordValue_wordBytes,
      Nat.mod_eq_of_lt hlt, Function.comp_def]
  | squeeze => simp [opOf, patternOp, patternSize, hk, RoK.SpongeOp.erase]

/-- A transcript of well-formed operations makes the permutation calls of its I/O pattern. -/
theorem calls_opOf (r : ℕ) {tr : Transcript} (h : ∀ o ∈ tr, o.WF) :
    RoK.Duplex.calls r (tr.map (opOf (q := q))) =
      RoK.Duplex.calls r ((tr.map patternOp).map patternSize) := by
  rw [← RoK.Duplex.calls_erase, List.map_map, List.map_map]
  congr 1
  exact List.map_congr_left fun o ho => erase_opOf (h o ho)

end Duplex

end ProtogaLattice.Exec
