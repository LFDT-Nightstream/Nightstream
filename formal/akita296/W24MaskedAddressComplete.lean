import W24MaskedAddress

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)

noncomputable section

variable {Id : Type} {key : Key Id}

theorem page_request (pages : ℕ → Starstream.Message Id) {k j : ℕ}
    (hk : k ≤ 568) (hj : j ≤ k) : page (Pages.request 568 pages k) j = pages j := by
  cases j with
  | zero => rfl
  | succ j =>
    change ((List.ofFn (fun i : Fin 568 => pages (i.val + 1))).take k)[j]?.getD (pages 0) = _
    rw [List.getElem?_take_of_lt hj, List.getElem?_eq_getElem (by rw [List.length_ofFn]; omega),
      List.getElem_ofFn]
    rfl

theorem current_request (pages : ℕ → Starstream.Message Id) {k : ℕ}
    (hk : k ≤ 568) : current (Pages.request 568 pages k) = pages k := by
  rw [current, Pages.rank pages hk, page_request pages hk le_rfl]

theorem page_ext {other : Key Id} (len : key.rest.length = other.rest.length)
    (same : ∀ j ≤ key.rest.length, page key j = page other j) : key = other := by
  refine Address.ext (same 0 (Nat.zero_le _)) (List.ext_getElem len ?_)
  intro i hi hi'
  have pair := same (i + 1) hi
  rw [page, page, List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hi'] at pair
  exact pair

theorem mapKey_length (f : ℕ → Starstream.Message Id → Starstream.Message Id) (key : Key Id) :
    (mapKey f key).rest.length = key.rest.length := Pages.rank _ key.short

theorem page_mapKey (f : ℕ → Starstream.Message Id → Starstream.Message Id) (key : Key Id)
    {j : ℕ} (hj : j ≤ key.rest.length) : page (mapKey f key) j = f j (page key j) :=
  page_request _ key.short hj

theorem masked_congr (pages other : ℕ → Starstream.Message Id) (k : ℕ) (hk : k ≤ 568)
    {de dt de' dt' : DigestValue}
    (same : ∀ j ≤ k, erase j (pages j) = erase j (other j))
    (he : 567 ≤ k → de = de') (ht : 474 ≤ k → dt = dt') :
    masked (Pages.request 568 pages k) de dt = masked (Pages.request 568 other k) de' dt' := by
  apply Point.ext
  · change mapKey erase _ = mapKey erase _
    refine page_ext (by rw [mapKey_length, mapKey_length, Pages.rank pages hk, Pages.rank other hk]) ?_
    intro j hj
    rw [mapKey_length, Pages.rank pages hk] at hj
    rw [page_mapKey _ _ (by rw [Pages.rank pages hk]; exact hj),
      page_mapKey _ _ (by rw [Pages.rank other hk]; exact hj), page_request pages hk hj,
      page_request other hk hj]
    exact same j hj
  · simp only [masked, Pages.rank pages hk, Pages.rank other hk]
    split
    · exact congrArg some (he ‹_›)
    · rfl
  · simp only [masked, Pages.rank pages hk, Pages.rank other hk]
    split
    · exact congrArg some (ht ‹_›)
    · rfl

theorem write_erase (j : ℕ) (e : Atom) (t : Stripe) (w : Starstream.Message Id)
    (he : 567 ≤ j → eOf w = e) (ht : 474 ≤ j → tOf w = t) :
    write j e t (erase j w) = w := by
  unfold eOf at he
  unfold tOf at ht
  simp only [erase, write]
  split_ifs with h h'
  all_goals simp only [Function.update_idem]
  all_goals try rw [← he (by assumption), Function.update_eq_self]
  all_goals rw [← ht (by assumption), Function.update_eq_self]

def Unique (record : List (Input × DigestValue)) (x : Input) (d : DigestValue) : Prop :=
  (x, d) ∈ record ∧ ∀ y, (y, d) ∈ record → y = x

theorem Unique.lookup_eq {record : List (Input × DigestValue)} {x : Input} {d : DigestValue}
    (h : Unique record x d) : lookup record (some d) = some x := by
  unfold lookup
  cases found : record.find? (fun entry => some entry.2 == some d) with
  | none => exact (List.find?_eq_none.mp found _ h.1 (by simp)).elim
  | some pair =>
    obtain ⟨y, v⟩ := pair
    have pred := List.find?_some found
    have eq : v = d := Option.some.inj (eq_of_beq pred)
    subst v
    exact congrArg some (h.2 y (List.mem_of_find?_eq_some found))

theorem recover_key (record : List (Input × DigestValue)) (key : Key Id) (e : Atom) (t : Stripe)
    (de dt : DigestValue)
    (he : ∀ j ≤ key.rest.length, 567 ≤ j → eOf (page key j) = e)
    (ht : ∀ j ≤ key.rest.length, 474 ≤ j → tOf (page key j) = t)
    (le : 567 ≤ key.rest.length → Unique record (.inl e) de)
    (lt : 474 ≤ key.rest.length → Unique record (.inr t) dt) :
    candidate record (masked key de dt) = key := by
  unfold candidate
  dsimp only [masked]
  apply page_ext (by rw [mapKey_length, mapKey_length])
  intro j hj
  rw [mapKey_length, mapKey_length] at hj
  rw [page_mapKey _ _ (by rw [mapKey_length]; exact hj), page_mapKey _ _ hj]
  apply write_erase
  · intro late
    rw [ite_eq_left (late.trans hj), (le (late.trans hj)).lookup_eq]
    exact he j hj late
  · intro late
    rw [ite_eq_left (late.trans hj), (lt (late.trans hj)).lookup_eq]
    exact ht j hj late

theorem resolve_masked (record : List (Input × DigestValue)) (key : Key Id) (e : Atom) (t : Stripe)
    (de dt : DigestValue)
    (he : ∀ j ≤ key.rest.length, 567 ≤ j → eOf (page key j) = e)
    (ht : ∀ j ≤ key.rest.length, 474 ≤ j → tOf (page key j) = t)
    (le : 567 ≤ key.rest.length → Unique record (.inl e) de)
    (lt : 474 ≤ key.rest.length → Unique record (.inr t) dt) :
    resolve record (masked key de dt) = some key := by
  unfold resolve
  rw [recover_key record key e t de dt he ht le lt]
  dsimp only
  apply ite_eq_left
  refine ⟨?_, ?_, ?_⟩
  · apply Point.ext
    · rfl
    · simp only [masked]
      split <;> rfl
    · simp only [masked]
      split <;> rfl
  · intro h
    simp only [masked, current, ite_eq_left h, Option.getD_some, he _ le_rfl h]
    exact (le h).1
  · intro h
    simp only [masked, current, ite_eq_left h, Option.getD_some, ht _ le_rfl h]
    exact (lt h).1

theorem complete (hash : Hash) (record : List (Input × DigestValue))
    (pages : ℕ → Starstream.Message Id) (k : ℕ) (hk : k < 568) (e : Atom) (t : Stripe)
    (he : ∀ j ≤ k, 567 ≤ j → eOf (pages j) = e)
    (ht : ∀ j ≤ k, 474 ≤ j → tOf (pages j) = t)
    (le : 567 ≤ k → Unique record (.inl e) (hash (.inl e)))
    (lt : 474 ≤ k → Unique record (.inr t) (hash (.inr t))) :
    resolve record (masked (Pages.request 568 pages k) (hash (.inl e)) (hash (.inr t))) =
      some (Pages.request 568 pages k) := by
  apply resolve_masked record _ e t
  all_goals rw [Pages.rank pages hk.le]
  · intro j hj
    rw [page_request pages hk.le hj]
    exact he j hj
  · intro j hj
    rw [page_request pages hk.le hj]
    exact ht j hj
  · exact le
  · exact lt

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.page_request
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.current_request
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.page_ext
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.mapKey_length
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.page_mapKey
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.masked_congr
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.write_erase
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Unique.lookup_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.recover_key
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.resolve_masked
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.complete

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
