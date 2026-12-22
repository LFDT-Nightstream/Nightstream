import ProtogaLattice.Proofs.Compression.Files.WireKind

/-!
# VK2 round trip, profile agreement and DR-008 key absorption
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressionKey

open Circuit CompressedArgument CompressedTranscript DirectFile Fin.CommRing

local notation "Q" => Params.v1Modulus

private theorem part_append (xs tail : Bytes) :
    readPart xs.length (xs ++ tail) = some (xs, tail) := by
  simp [readPart]

private theorem count_append {n : ℕ} (h : n < 2^64) (tail : Bytes) :
    readCount (wordBytes 8 n ++ tail) = some (n, tail) := by
  have hp := part_append (wordBytes 8 n) tail
  rw [length_wordBytes] at hp
  simp only [readCount, hp, Option.map_some, wordValue_wordBytes,
    Nat.mod_eq_of_lt (show n < 256^8 from h)]

private theorem sized_append {xs : Bytes} (h : xs.length < 2^64) (tail : Bytes) :
    readSized (sized xs ++ tail) = some (xs, tail) := by
  simp only [readSized, sized, List.append_assoc, count_append h, Option.bind_eq_bind,
    Option.bind_some, part_append]

private theorem mode_append (mode : SetupMode) (tail : Bytes) :
    SetupMode.read ([mode.byte] ++ tail) = some (mode, tail) := by
  cases mode <;> rfl

theorem decodeVK2_encodeVK2 {k : KeyRecord} (fits : k.Fits) :
    decodeVK2 (encodeVK2 k) = some k := by
  obtain ⟨hb, hk, hc, hs⟩ := fits
  have last := sized_append hs []
  rw [List.append_nil] at last
  simp only [decodeVK2, encodeVK2, List.append_assoc, part_append, Option.bind_eq_bind,
    Option.bind_some, guard, ite_true, pure, count_append hb, count_append hk, mode_append,
    sized_append hc, last]

theorem encodeVK2_injective {a b : KeyRecord} (ha : a.Fits) (hb : b.Fits)
    (eqn : encodeVK2 a = encodeVK2 b) : a = b := by
  apply Option.some.inj
  rw [← decodeVK2_encodeVK2 ha, ← decodeVK2_encodeVK2 hb, eqn]

theorem encodeVK1_ne_encodeVK2 (a b : KeyRecord) : encodeVK1 a ≠ encodeVK2 b := by
  intro eqn
  have h := congrArg (List.take 16) eqn
  simp only [encodeVK1, encodeVK2, List.append_assoc, List.take_left' (show magic1.length = 16 by decide),
    List.take_left' (show magic2.length = 16 by decide)] at h
  exact (show magic1 ≠ magic2 by decide) h

theorem checkKappa_eq_true_iff (keyKappa : ℕ) (runs : List ℕ) :
    checkKappa keyKappa runs = true ↔ ∀ k ∈ runs, k = keyKappa := by
  simp [checkKappa]

private theorem packed_injective {xs ys : Bytes} (len : xs.length = ys.length)
    (eqn : byteWords xs = byteWords ys) : xs = ys := by
  apply List.ext_getElem len
  intro i hi _
  let j := i / 7
  have he := congrArg (fun ws : List Word => ws[j+1]?) eqn
  rw [byteWords_chunk xs j (by unfold j; omega), byteWords_chunk ys j (by unfold j; omega)] at he
  have small (bs : Bytes) : wordValue ((bs.drop (7*j)).take 7) < Q :=
    (wordValue_lt _).trans_le ((Nat.pow_le_pow_right (by decide) (List.length_take_le ..)).trans
      (by decide : 256^7 ≤ Q))
  have hv := congrArg Fin.val (Option.some.inj he)
  change wordValue _ % Q = wordValue _ % Q at hv
  rw [Nat.mod_eq_of_lt (small xs), Nat.mod_eq_of_lt (small ys)] at hv
  have chunks : (xs.drop (7*j)).take 7 = (ys.drop (7*j)).take 7 := by
    rw [← wordBytes_wordValue ((xs.drop (7*j)).take 7),
        ← wordBytes_wordValue ((ys.drop (7*j)).take 7), hv]
    simp [len]
  have fit : i%7 < ((xs.drop (7*j)).take 7).length := by simp [j]; omega
  simpa [List.getElem_take, List.getElem_drop, show 7*j+i%7=i by unfold j; omega] using
    List.getElem_of_eq chunks fit

private theorem packed_tail {xs ys : Bytes} (len : xs.length = ys.length)
    (tail : xs.drop 35 = ys.drop 35) : (byteWords xs).drop 6 = (byteWords ys).drop 6 := by
  apply List.ext_getElem
  · simp [byteWords_length, len]
  intro i hi hj
  apply Option.some.inj
  rw [← List.getElem?_eq_getElem hi, ← List.getElem?_eq_getElem hj]
  simp only [List.length_drop, byteWords_length] at hi
  rw [List.getElem?_drop, List.getElem?_drop, show 6+i = (5+i)+1 by omega,
    byteWords_chunk xs _ (by omega), byteWords_chunk ys _ (by omega),
    show 7*(5+i) = 35 + 7*i by omega, ← List.drop_drop, ← List.drop_drop, tail]

private theorem within_rate (st : Sponge) (x : Word) (lt : st.absorbPos.val < 12) :
    absorbV st x =
      ⟨(Function.update st.block.1 ⟨st.absorbPos.val, lt⟩
        (st.block.1 ⟨st.absorbPos.val, lt⟩ + x), st.block.2),
        ⟨st.absorbPos.val + 1, Nat.succ_lt_succ lt⟩, st.squeezePos⟩ := by
  have next : st.absorbPos ≠ Fin.last 12 := fun he => (ne_of_lt lt) (congrArg Fin.val he)
  rw [absorbV, ite_eq_right next, RoK.Duplex.addAt, dite_eq_left lt]

private theorem initial_rate (root : Word × Word) (xs : List Word) (h : xs.length ≤ 12) :
    let st := xs.foldl absorbV (Duplex.init root)
    st.absorbPos.val = xs.length ∧ st.squeezePos = Fin.last 12 ∧
    ∀ i : Fin 12, st.block.1 i = xs[i.val]?.getD 0 := by
  induction xs using List.reverseRecOn with
  | nil => exact ⟨rfl, rfl, fun i => by simp [Duplex.init, RoK.Duplex.init]⟩
  | append_singleton xs x ih =>
    rw [List.length_append, List.length_singleton] at h
    obtain ⟨pos, sq, rate⟩ := ih (by omega)
    have lt : (xs.foldl absorbV (Duplex.init root)).absorbPos.val < 12 := by omega
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, List.length_append,
      List.length_singleton, within_rate _ _ lt]
    refine ⟨by rw [pos], sq, ?_⟩
    intro i
    by_cases he : i.val = xs.length
    · have e : i = ⟨_, lt⟩ := Fin.ext (he.trans pos.symm)
      subst i
      rw [Function.update_self, rate]
      simp [pos]
    · have e : i ≠ ⟨_, lt⟩ := fun eqn => he ((congrArg Fin.val eqn).trans pos)
      rw [Function.update_of_ne e, rate]
      by_cases hi : i.val < xs.length
      · rw [List.getElem?_append_left hi]
      · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by simp; omega)]

private theorem key_absorption (root : Word × Word) {xs ys : List Word}
    (hx : 6 ≤ xs.length) (hy : 6 ≤ ys.length) (tail : xs.drop 6 = ys.drop 6)
    (ne : xs ≠ ys) : Diverged (absorbS (Duplex.init root) xs) (absorbS (Duplex.init root) ys) := by
  have lx : (xs.take 6).length = 6 := by simp [hx]
  have ly : (ys.take 6).length = 6 := by simp [hy]
  obtain ⟨px, sx, rx⟩ := initial_rate root (xs.take 6) (by omega)
  obtain ⟨py, sy, ry⟩ := initial_rate root (ys.take 6) (by omega)
  have first : Diverged ((xs.take 6).foldl absorbV (Duplex.init root))
      ((ys.take 6).foldl absorbV (Duplex.init root)) := by
    refine ⟨Fin.ext (by rw [px, py, lx, ly]), sx.trans sy.symm, fun eqn => ne ?_⟩
    have head : xs.take 6 = ys.take 6 := by
      apply List.ext_getElem (lx.trans ly.symm)
      intro i hi hj
      let j : Fin 12 := ⟨i, by omega⟩
      have same := (rx j).symm.trans ((congrArg (fun b : Duplex.Block Q => b.1 j) eqn).trans (ry j))
      simpa only [j, List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hj, Option.getD_some] using same
    rw [← List.take_append_drop 6 xs, head, tail, List.take_append_drop]
  have hd := foldl_absorbV_diverged (xs.drop 6) first
  rw [← List.foldl_append, List.take_append_drop, tail, ← List.foldl_append, List.take_append_drop] at hd
  exact ⟨hd.1, rfl, hd.2.2⟩

/-- With common opaque payloads and a common initial tag, the first rate block binds both
profile fields. Every common continuation preserves the difference in the full state. -/
theorem vk2_transcript_diverged (root : Word × Word) {a b : KeyRecord}
    (ha : a.Fits) (hb : b.Fits) (hc : a.commitment = b.commitment)
    (hs : a.setupPrefixes = b.setupPrefixes) (diff : a.kappa ≠ b.kappa ∨ a.mode ≠ b.mode)
    (ops : List Operation) :
    Diverged (keyState root .vk2 a) (keyState root .vk2 b) ∧
    Diverged (runFrom (keyState root .vk2 a) ops).2 (runFrom (keyState root .vk2 b) ops).2 := by
  suffices hd : Diverged (keyState root .vk2 a) (keyState root .vk2 b) from ⟨hd, opsV_diverged _ hd⟩
  have size (k : KeyRecord) : 6 ≤ (byteWords (encodeVK2 k)).length := by
    simp only [byteWords_length, encodeVK2, List.length_append, length_wordBytes,
      show magic2.length = 16 by decide]
    omega
  have len : (encodeVK2 a).length = (encodeVK2 b).length := by
    simp only [encodeVK2, List.length_append, length_wordBytes, List.length_singleton, hc, hs]
  have tail : (encodeVK2 a).drop 35 = (encodeVK2 b).drop 35 := by
    have width (k : KeyRecord) :
        (magic2 ++ wordBytes 8 k.blocks ++ wordBytes 8 k.kappa ++ [k.mode.byte]).length = 33 := by
      simp [length_wordBytes, show magic2.length = 16 by decide]
    have suffix (k : KeyRecord) : (encodeVK2 k).drop 33 = sized k.commitment ++ sized k.setupPrefixes := by
      rw [encodeVK2, List.append_assoc, List.drop_left' (width k)]
    rw [show 35 = 33 + 2 by decide, ← List.drop_drop, ← List.drop_drop, suffix, suffix, hc, hs]
  apply key_absorption root (size a) (size b) (packed_tail len tail)
  intro eqn
  have same := encodeVK2_injective ha hb (packed_injective len eqn)
  subst b
  simp at diff

theorem vk2_tag_eq (p : Profile) (runs : List (List Word)) (kind : Word) (w : Bytes)
    {a b : KeyRecord} (hc : a.commitment = b.commitment) (hs : a.setupPrefixes = b.setupPrefixes) :
    freshOnlyKeyTag p runs.length (freshOnlyOps a runs kind w) =
    freshOnlyKeyTag p runs.length (freshOnlyOps b runs kind w) := by
  simp only [freshOnlyKeyTag, freshOnlyOps, startOps, List.map_append, List.map_cons, List.map_nil,
    Operation.pattern, byteWords_length, KeyVersion.encode, encodeVK2, List.length_append,
    length_wordBytes, List.length_singleton, hc, hs]

end ProtogaLattice.Exec.IVC.Lane.CompressionKey
