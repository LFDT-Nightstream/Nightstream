import W24LinkedLawDecode

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open W24Link (Coord)
open W24Link.PrefixLaw (K R scalar vector coords)
open NightstreamFPrime.Spec.Compression.Game (Move)
open W24Link.PrefixLaw (drawList ReadMove types)
open scoped Matrix

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open NightstreamFPrime.Spec.Compression (Game)

variable {Wire α : Type}

private def Matching (cs : List Type) (xs ys : List (R × Wire)) : Prop :=
  ∀ (i : ℕ) (C : Type), cs[i]? = some C →
    ∃ (a b : R) (w : Wire), xs[i]? = some (a, w) ∧ ys[i]? = some (b, w) ∧
      ∀ [Fintype C] [Nonempty C],
        sample (Coord → CodeSlot K) C (view a) = sample (Coord → CodeSlot K) C (view b)

private theorem matching_path (reader : Reader Wire) (g : Game α) (w : Wire) (i : ℕ)
    (xs ys : List (R × Wire)) (len : xs.length = ys.length)
    (same : Matching (types (pathOf reader g w i (Factored.inputs xs))) xs ys) :
    pathOf reader g w i (Factored.inputs xs) = pathOf reader g w i (Factored.inputs ys) := by
  induction g generalizing i w xs ys with
  | pure => rfl
  | recv M next ih =>
    rw [pathOf, pathOf]
    exact congrArg _ (ih _ _ _ _ _ len same)
  | @draw C finite inhabited bad next ih =>
    cases xs with
    | nil => cases ys <;> first | rfl | simp at len
    | cons x xs =>
      cases ys with
      | nil => simp at len
      | cons y ys =>
        obtain ⟨a, b, z, ha, hb, eq⟩ := same 0 C (by
          simp only [Factored.inputs, List.map_cons, pathOf, types, List.getElem?_cons_zero])
        obtain rfl : x = (a, z) := Option.some.inj ha
        obtain rfl : y = (b, z) := Option.some.inj hb
        simp only [Factored.inputs, List.map_cons, pathOf, types] at same ⊢
        rw [← eq]
        refine congrArg _ (ih _ _ _ xs ys (Nat.succ.inj len) ?_)
        exact fun j D h => same (j+1) D h

def Same (p q : W24Link.Path K Wire) : Prop :=
  (∀ i ≤ 75, p.wire i = q.wire i) ∧
    ∀ k : Fin 75, ∃ a b, p.reply k = some a ∧ q.reply k = some b ∧ read k a = read k b

theorem Same.symm {p q : W24Link.Path K Wire} (h : Same p q) : Same q p := by
  refine ⟨fun i hi => (h.1 i hi).symm, fun k => ?_⟩
  obtain ⟨a, b, ha, hb, eq⟩ := h.2 k
  exact ⟨b, a, hb, ha, eq.symm⟩

private theorem at_reply {p : W24Link.Path K Wire} {k : Fin 75} {a : R}
    (h : p.reply k = some a) :
    (p.rest.take 75)[k.val]? = some (a, p.wire (k.val+1)) := by
  unfold Prefix.reply at h
  rw [List.getElem?_take_of_lt k.isLt, Prefix.wire]
  cases e : p.rest[k.val]? with
  | none => simp [e] at h
  | some m =>
    simp only [e, Option.map_some, Option.some.injEq] at h
    subst a
    rfl

private theorem full {p q : W24Link.Path K Wire} (h : Same p q) :
    (p.rest.take 75).length = 75 := by
  obtain ⟨a, _, ha, _⟩ := h.2 74
  have low := (List.getElem?_eq_some_iff.mp (at_reply ha)).choose
  have low' : 74 < (p.rest.take 75).length := low
  exact le_antisymm (List.length_take_le _ _) low'

private theorem sampled_eq {C : Type} [finite : Fintype C] [Nonempty C] {k : Fin 75} {a b : R}
    (hk : challenge k = C) (eq : read k a = read k b) :
    sample (Coord → CodeSlot K) C (view a) = sample (Coord → CodeSlot K) C (view b) := by
  have h := (agrees k a b).mp eq
  unfold challenge at hk
  split at h
  next one =>
    rw [ite_eq_left one] at hk
    let f : Fintype K := inferInstance
    subst C
    obtain rfl : finite = f := Subsingleton.elim _ _
    exact h
  next many =>
    rw [ite_eq_right many] at hk
    let f : Fintype (Fin (width k) → K) := inferInstance
    subst C
    obtain rfl : finite = f := Subsingleton.elim _ _
    exact h

private theorem matching {p q : W24Link.Path K Wire} (h : Same p q) :
    Matching (List.ofFn challenge) (p.rest.take 75) (q.rest.take 75) := by
  intro i C found
  obtain ⟨inside, hc⟩ := List.getElem?_eq_some_iff.mp found
  rw [List.getElem_ofFn] at hc
  let k : Fin 75 := ⟨i, by simpa only [List.length_ofFn] using inside⟩
  obtain ⟨a, b, ha, hb, eq⟩ := h.2 k
  refine ⟨a, b, p.wire (i+1), at_reply ha, ?_, sampled_eq hc eq⟩
  rw [h.1 (i+1) k.isLt]
  exact at_reply hb

theorem presents_of_same {path : List Move} (schedule : types path = List.ofFn challenge)
    (reader : Reader Wire) (g : Game α) {p q : W24Link.Path K Wire} (h : Same p q)
    (hp : Presents reader (p.wire 0) (Early.prefixMoves p) path g) :
    Presents reader (q.wire 0) (Early.prefixMoves q) path g := by
  have run : pathOf reader g (p.wire 0) 0 (Factored.inputs (p.rest.take 75)) = path := hp
  have m := matching_path reader g (p.wire 0) 0 (p.rest.take 75) (q.rest.take 75)
    ((full h).trans (full h.symm).symm) (by rw [run, schedule]; exact matching h)
  rw [← h.1 0 (by decide)]
  exact m.symm.trans run

theorem presents_iff_of_schedule {path : List Move} (schedule : types path = List.ofFn challenge)
    (reader : Reader Wire) (g : Game α) {p q : W24Link.Path K Wire} (h : Same p q) :
    Presents reader (p.wire 0) (Early.prefixMoves p) path g ↔
      Presents reader (q.wire 0) (Early.prefixMoves q) path g :=
  ⟨presents_of_same schedule reader g h, presents_of_same schedule reader g h.symm⟩

private theorem from_reads {α Wire : Type} {g : Game α} {path : List Move} {result : α}
    {xs : List (R × Wire)}
    (run : g.Runs path result)
    (seen : ∀ (i : ℕ) (m : Move), (drawList path)[i]? = some m →
      ∃ x : R × Wire, xs[i]? = some x ∧ ReadMove x.1 m) :
    Samples (Coord → CodeSlot K) g path (xs.map fun x => view x.1) := by
  induction g generalizing path xs with
  | pure =>
    cases path with
    | nil => exact trivial
    | cons m path => cases m <;> exact run.elim
  | recv M next ih =>
    cases path with
    | nil => exact run.elim
    | cons m path =>
      cases m with
      | draw => exact run.elim
      | recv x =>
        obtain ⟨same, rest⟩ := run
        exact ⟨same, ih _ rest seen⟩
  | draw C bad next ih =>
    cases path with
    | nil => exact run.elim
    | cons m path =>
      cases m with
      | recv => exact run.elim
      | draw x =>
        obtain ⟨same, rest⟩ := run
        obtain rfl := same.symm
        obtain ⟨first, got, ok⟩ := seen 0 (.draw x) (by rw [drawList, List.getElem?_cons_zero])
        cases xs with
        | nil => cases got
        | cons y ys =>
          obtain rfl : y = first := Option.some.inj got
          exact ⟨rfl, ok, ih x rest (fun i m found => seen (i + 1) m found)⟩

theorem samples_of_reads {path : List Move} {g : Game α} {result : α} (d : Draws)
    (paths : drawList path = List.ofFn (expectedMove d)) (run : g.Runs path result)
    (p : W24Link.Path K Wire)
    (seen : ∀ k : Fin 75, ∃ reply, p.reply k.val = some reply ∧ read k reply = expected d k) :
    Samples (Coord → CodeSlot K) g path ((Early.prefixMoves p).map Prod.fst) := by
  rw [Early.prefixMoves, List.map_map]
  apply from_reads (xs := p.rest.take 75) run
  rw [paths]
  intro i m got
  obtain ⟨inside, eq⟩ := List.getElem?_eq_some_iff.mp got
  rw [List.getElem_ofFn] at eq
  rw [List.length_ofFn] at inside
  let k : Fin 75 := ⟨i, inside⟩
  obtain ⟨reply, got, readout⟩ := seen k
  rw [← eq]
  exact ⟨(reply, p.wire (k.val + 1)), at_reply got, readMove_expected d k reply readout⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.Same.symm
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.presents_of_same
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.presents_iff_of_schedule
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.samples_of_reads

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law
