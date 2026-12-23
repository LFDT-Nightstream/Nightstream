import ProtogaLattice.Proofs.Transcript.Duplex.Trace
import ProtogaLattice.Spec.Transcript.HashTree.Tree
import Mathlib.Data.List.GetD

/-!
# The calls of one sponge hash

DR-008's sponge as a hash (`Duplex.hash`, `Spec.Transcript.Duplex.Model`) absorbs its input and
squeezes a digest. This module reads its trace, for a digest of `1` to `r` elements at rate `r`.

* `squeeze_of_room`, `squeeze_of_full`: a squeeze within the rate reads it with no call, and one
  from a full squeeze position makes one call and reads the answer's rate.
* `Buffered st pre`: the rate holds the elements `pre` absorbed since the last call and zero after
  them. `absorb_blocks`: the rates the absorbing passes to `clearRate`, then its final rate, hold
  the absorbed elements in order. `foldlM_absorbOne_of_room`: absorbing within the rate makes no
  call.
* `hash_anatomy`: on any `O`, the hash's trace is calls that follow blocks from `(0, root)`
  (`Follows`, `Proofs.Transcript.Duplex.Trace`) and then one last call, the digest is the start of
  that call's answer, and the blocks hold the input. An input within the rate makes only the
  last call.
-/

namespace ProtogaLattice.RoK

namespace OracleComp

variable {T F α : Type*}

/-- A run's trace is no longer than a bound on its queries. -/
theorem length_trace_le {A : OracleComp T F α} {Q : ℕ} (h : A.QueryBound Q) (O : T → F) :
    (A.trace O).length ≤ Q := by
  induction h with
  | pure a Q => exact Nat.zero_le _
  | @query t k Q _ ih => exact Nat.succ_le_succ (ih (O t))

end OracleComp

namespace Duplex

variable {F : Type*} {r c : ℕ}

section Squeeze

variable [Zero F] (O : Block F r c → Block F r c)

/-- A squeeze that stays within the rate makes no call and reads the rate from its position. -/
theorem squeeze_of_room : ∀ (n : ℕ) (st : DState F r c), st.squeezePos.val + n ≤ r →
    (squeeze st n).trace O = [] ∧
      ((squeeze st n).run O).1 = ((List.ofFn st.block.1).drop st.squeezePos).take n
  | 0, st, _ => ⟨rfl, rfl⟩
  | n + 1, st, h => by
    have hlt : st.squeezePos.val < r := by omega
    have hne : st.squeezePos ≠ Fin.last r := fun h' => by
      rw [h', Fin.val_last] at hlt
      exact lt_irrefl _ hlt
    have hread : readAt st =
        (st.block.1 ⟨st.squeezePos, hlt⟩, { st with squeezePos := ⟨st.squeezePos + 1, by omega⟩ }) := by
      simp [readAt, hlt]
    obtain ⟨htr, hrun⟩ := squeeze_of_room n (readAt st).2 (by
      rw [hread]
      show st.squeezePos.val + 1 + n ≤ r
      omega)
    have hone : squeezeOne st = OracleComp.pure (readAt st) := by
      simp only [squeezeOne, hne, ↓reduceIte]
      rfl
    refine ⟨?_, ?_⟩
    · simp only [squeeze, hone, OracleComp.bind_eq, OracleComp.bind, OracleComp.trace_map, htr]
    · simp only [squeeze, hone, OracleComp.bind_eq, OracleComp.bind, OracleComp.run_map, hrun]
      rw [hread]
      simp only
      rw [List.drop_eq_getElem_cons (i := st.squeezePos.val) (by simpa using hlt),
        List.take_succ_cons, List.getElem_ofFn]

/-- A squeeze of `1` to `r` elements from a full squeeze position makes one call and reads the
start of the answer's rate. -/
theorem squeeze_of_full (st : DState F r c) (hsq : st.squeezePos = Fin.last r) (n : ℕ)
    (hn : n + 1 ≤ r) :
    (squeeze st (n + 1)).trace O = [(st.block, O st.block)] ∧
      ((squeeze st (n + 1)).run O).1 = (List.ofFn (O st.block).1).take (n + 1) := by
  have hone : squeezeOne st = (fun s => readAt ⟨s, 0, 0⟩) <$> OracleComp.ask st.block := by
    simp [squeezeOne, hsq]
  have hread : readAt (⟨O st.block, 0, 0⟩ : DState F r c) =
      ((O st.block).1 ⟨0, by omega⟩, ⟨O st.block, 0, ⟨1, by omega⟩⟩) := by
    have h0 : (0 : ℕ) < r := by omega
    simp [readAt, h0]
  obtain ⟨htr, hrun⟩ := squeeze_of_room O n (readAt (⟨O st.block, 0, 0⟩ : DState F r c)).2
    (by
      rw [hread]
      show 1 + n ≤ r
      omega)
  refine ⟨?_, ?_⟩
  · simp only [squeeze, hone, OracleComp.bind_eq, OracleComp.trace_bind, OracleComp.trace_map,
      OracleComp.trace_ask, OracleComp.run_map, OracleComp.run_ask, htr, List.append_nil]
  · simp only [squeeze, hone, OracleComp.bind_eq, OracleComp.run_bind, OracleComp.run_map,
      OracleComp.run_ask, hrun]
    rw [hread]
    simp only
    conv_rhs => rw [show List.ofFn (O st.block).1 = (List.ofFn (O st.block).1).drop 0 from rfl,
      List.drop_eq_getElem_cons (by simp; omega), List.take_succ_cons, List.getElem_ofFn]

end Squeeze

section Absorb

variable [AddMonoid F]

/-- The rate holds the elements `pre`, absorbed since the last call, and zero after them, and the
absorb position is at their end. -/
def Buffered (st : DState F r c) (pre : List F) : Prop :=
  pre.length = st.absorbPos.val ∧ ∀ i : Fin r, st.block.1 i = pre.getD i 0

theorem buffered_addAt {st : DState F r c} {pre : List F} (h : Buffered st pre)
    (hlt : st.absorbPos.val < r) (x : F) : Buffered (addAt st x) (pre ++ [x]) := by
  obtain ⟨hlen, hrate⟩ := h
  unfold addAt
  simp only [hlt, ↓reduceDIte]
  refine ⟨by simp [hlen], fun i => ?_⟩
  dsimp only
  by_cases hi : i = ⟨st.absorbPos, hlt⟩
  · subst hi
    rw [Function.update_self, hrate, List.getD_eq_default _ _ (by simp [hlen]),
      zero_add, List.getD_append_right _ _ _ _ (by simp [hlen])]
    simp [hlen]
  · rw [Function.update_of_ne hi, hrate]
    have hne : i.val ≠ st.absorbPos.val := fun h' => hi (Fin.ext h')
    by_cases hlt' : i.val < pre.length
    · rw [List.getD_append _ _ _ _ hlt']
    · rw [List.getD_eq_default _ _ (by omega),
        List.getD_eq_default _ _ (by simp; omega)]

/-- A rate that holds `r` buffered elements is those elements. -/
theorem ofFn_of_buffered {st : DState F r c} {pre : List F} (h : Buffered st pre) :
    (List.ofFn st.block.1).take pre.length = pre := by
  obtain ⟨hlen, hrate⟩ := h
  have hle : pre.length ≤ r := by rw [hlen]; exact Nat.lt_succ_iff.mp st.absorbPos.isLt
  refine List.ext_getElem (by simp [hle]) fun i h₁ h₂ => ?_
  rw [List.getElem_take, List.getElem_ofFn, hrate ⟨i, by omega⟩, List.getD_eq_getElem _ _ h₂]

variable (O : Block F r c → Block F r c)

/-- Absorbing within the rate makes no call. -/
theorem foldlM_absorbOne_of_room : ∀ (xs : List F) (st : DState F r c),
    st.absorbPos.val + xs.length ≤ r → (xs.foldlM absorbOne st).trace O = []
  | [], _, _ => rfl
  | x :: xs, st, h => by
    have hlt : st.absorbPos.val < r := by simp at h; omega
    have hne : st.absorbPos ≠ Fin.last r := fun h' => by
      rw [h', Fin.val_last] at hlt
      exact lt_irrefl _ hlt
    have hone : absorbOne st x = OracleComp.pure (addAt st x) := by
      simp only [absorbOne, hne, ↓reduceIte]
      rfl
    have hpos : (addAt st x).absorbPos.val = st.absorbPos.val + 1 := by simp [addAt, hlt]
    simp only [List.foldlM_cons, hone, OracleComp.bind_eq, OracleComp.bind]
    exact foldlM_absorbOne_of_room xs _ (by rw [hpos]; simp at h; omega)

/-- **The absorbed blocks.** From a rate that holds `pre`, the rates that absorbing `xs` passes
to `clearRate`, then its final rate, hold `pre` and then `xs`. -/
theorem absorb_blocks (hr : 0 < r) : ∀ (xs : List F) (st : DState F r c) (pre : List F),
    Buffered st pre →
      (((((xs.foldlM absorbOne st).trace clearRate).map fun e => e.1.1) ++
        [((xs.foldlM absorbOne st).run clearRate).block.1]).flatMap List.ofFn).take
          (pre.length + xs.length) = pre ++ xs
  | [], st, pre, h => by
    show (List.flatMap List.ofFn ([] ++ [st.block.1])).take (pre.length + 0) = pre ++ []
    simpa using ofFn_of_buffered h
  | x :: xs, st, pre, h => by
    by_cases hlast : st.absorbPos = Fin.last r
    · have hone : absorbOne st x =
          (fun s => addAt ⟨s, 0, st.squeezePos⟩ x) <$> OracleComp.ask st.block := by
        simp [absorbOne, hlast]
      have hlen : pre.length = r := by rw [h.1, hlast, Fin.val_last]
      have hpre : List.ofFn st.block.1 = pre := by
        have := ofFn_of_buffered h
        rwa [hlen, List.take_of_length_le (by simp)] at this
      have hnew : Buffered (addAt (⟨clearRate st.block, 0, st.squeezePos⟩ : DState F r c) x)
          ([] ++ [x]) :=
        buffered_addAt ⟨rfl, fun i => by simp [clearRate]⟩ hr x
      have ih := absorb_blocks hr xs _ _ hnew
      simp only [List.foldlM_cons, hone, OracleComp.bind_eq, OracleComp.trace_bind,
        OracleComp.trace_map, OracleComp.trace_ask, OracleComp.run_bind, OracleComp.run_map,
        OracleComp.run_ask, List.map_append, List.map_cons, List.map_nil, List.append_assoc,
        List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil, hpre]
      simp only [List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil,
        List.nil_append, List.length_singleton] at ih
      rw [List.length_cons, show pre.length + (xs.length + 1) = pre.length + (1 + xs.length) by
        omega, List.take_length_add_append, ih]
      rfl
    · have hlt : st.absorbPos.val < r := by
        have := st.absorbPos.isLt
        have hne : st.absorbPos.val ≠ r := fun h' => hlast (Fin.ext (by simp [h']))
        omega
      have hone : absorbOne st x = OracleComp.pure (addAt st x) := by
        simp only [absorbOne, hlast, ↓reduceIte]
        rfl
      have ih := absorb_blocks hr xs _ _ (buffered_addAt h hlt x)
      simp only [List.foldlM_cons, hone, OracleComp.bind_eq, OracleComp.bind]
      rw [List.length_cons, show pre.length + (xs.length + 1) = (pre ++ [x]).length + xs.length by
        simp; omega, ih, List.append_assoc]
      rfl

end Absorb

/-- **One hash's calls.** On any `O`, a hash of `xs` from `root` with a digest of `1` to `r`
elements calls along blocks from `(0, root)` and then once more at `q`. Its digest is the start of
that answer's rate, the blocks hold `xs`, and an input within the rate makes only the last call. -/
theorem hash_anatomy [AddMonoid F] (O : Block F r c → Block F r c) (root : Fin c → F)
    (xs : List F) {d : ℕ} (hd : 0 < d) (hdr : d ≤ r) :
    ∃ (tr₁ : List (Block F r c × Block F r c)) (q : Block F r c) (B : List (Fin r → F)),
      (hash root xs d).trace O = tr₁ ++ [(q, O q)] ∧
      (hash root xs d).run O = (List.ofFn (O q).1).take d ∧
      Follows O (0, root) B tr₁ q ∧
      (B.flatMap List.ofFn).take xs.length = xs ∧
      (xs.length ≤ r → tr₁ = []) := by
  obtain ⟨n, rfl⟩ : ∃ n, d = n + 1 := ⟨d - 1, by omega⟩
  have hsq : ((absorb (init root) xs).run O).squeezePos = Fin.last r := by
    simp [absorb]
  obtain ⟨htr, hrun⟩ := squeeze_of_full O _ hsq n hdr
  have h0 : Shifted ((0 : Fin r → F), root) (init root) (init root) :=
    ⟨rfl, rfl, by simp [init]⟩
  obtain ⟨e, hc, hs⟩ := coupled_absorb O h0 xs
  refine ⟨(absorb (init root) xs).trace O, ((absorb (init root) xs).run O).block, _, ?_, ?_,
    follows_of_coupled O hc hs, ?_, fun hle => ?_⟩
  · simp only [hash, OracleComp.bind_eq, OracleComp.trace_bind, OracleComp.trace_map, htr]
  · simp only [hash, OracleComp.bind_eq, OracleComp.run_bind, OracleComp.run_map, hrun]
  · have := absorb_blocks (c := c) (by omega : 0 < r) xs (init root) []
      ⟨rfl, fun i => by simp [init]⟩
    simpa [absorb] using this
  · simp only [absorb, OracleComp.trace_map]
    exact foldlM_absorbOne_of_room O xs (init root) (by simpa [init] using hle)

end Duplex

end ProtogaLattice.RoK
