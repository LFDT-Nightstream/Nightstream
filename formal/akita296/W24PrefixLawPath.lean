import W24PrefixLaw

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Early.Transcript
open ProtogaLattice.Exec

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

theorem onto (k : Fin 75) : Function.Surjective (read k) := by
  intro y
  have pos : 0 < Nat.card {r // read k r = y} * Fintype.card (Words k) := by
    rw [count]
    exact Fintype.card_pos
  obtain ⟨⟨r, hr⟩⟩ := (Nat.card_ne_zero.mp (Nat.pos_of_mul_pos_right pos).ne').1
  exact ⟨r, hr⟩

def representative (k : Fin 75) (w : Words k) : R := (onto k w).choose

theorem read_representative (k : Fin 75) (w : Words k) : read k (representative k w) = w :=
  (onto k w).choose_spec

def challenge (k : Fin 75) : Type := if width k = 1 then K else Fin (width k) → K

def types : List Move → List Type
  | [] => []
  | .recv _ :: rest => types rest
  | @Move.draw C _ :: rest => C :: types rest

private theorem types_append (x y : List Move) : types (x ++ y) = types x ++ types y := by
  induction x with
  | nil => rfl
  | cons m rest ih => cases m <;> simp only [List.cons_append, types, ih]

private theorem types_rounds {d : ℕ} (x : List (Round K d)) :
    types (roundPath x) = List.replicate x.length K := by
  induction x with
  | nil => rfl
  | cons x xs ih =>
    change K :: types (roundPath xs) = _
    rw [ih, List.length_cons, List.replicate_succ]

private theorem types_batch {n d : ℕ} (x : BatchTrace n d) :
    types x.path = (Fin n → K) :: K :: K :: List.replicate n K := by
  rw [BatchTrace.path, types, types, types, types_rounds, x.length]

theorem schedule {r : Early.ApplicationRows} (t : Early.Transcript.Data r) :
    types t.path = List.ofFn challenge := by
  conv_lhs => simp only [Early.Transcript.Data.path, List.ofFn_succ, List.ofFn_zero, List.flatten_cons, List.flatten_nil,
      List.append_nil, types_append, types_batch, types, types_rounds, t.mainLength, r.width]
  rfl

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

private theorem presents_of_same {r : Early.ApplicationRows} (t : Early.Transcript.Data r)
    (reader : Reader Wire) (g : Game α) {p q : W24Link.Path K Wire} (h : Same p q)
    (hp : Presents reader (p.wire 0) (Early.prefixMoves p) t.path g) :
    Presents reader (q.wire 0) (Early.prefixMoves q) t.path g := by
  have run : pathOf reader g (p.wire 0) 0 (Factored.inputs (p.rest.take 75)) = t.path := hp
  have m := matching_path reader g (p.wire 0) 0 (p.rest.take 75) (q.rest.take 75)
    ((full h).trans (full h.symm).symm) (by rw [run, schedule]; exact matching h)
  rw [← h.1 0 (by decide)]
  exact m.symm.trans run

theorem presents_iff {r : Early.ApplicationRows} (t : Early.Transcript.Data r)
    (reader : Reader Wire) (g : Game α) {p q : W24Link.Path K Wire} (h : Same p q) :
    Presents reader (p.wire 0) (Early.prefixMoves p) t.path g ↔
      Presents reader (q.wire 0) (Early.prefixMoves q) t.path g :=
  ⟨presents_of_same t reader g h, presents_of_same t reader g h.symm⟩

theorem presented_iff {raw : ByteArray} {widths : DirectBytes.Widths} {tails : Factored.Tails}
    (a : Factored.Argument raw widths tails) (r : Early.ApplicationRows) (draws : DirectBytes.Draws)
    {D : Type} {p q : W24Link.Path K (Factored.Message D)} (h : Same p q) :
    a.Presented r draws p ↔ a.Presented r draws q :=
  presents_iff (a.transcript r draws) Page.read (a.game r draws) h

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.onto
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.read_representative
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.schedule
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.Same.symm
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.presents_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.presented_iff

end
end ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw
