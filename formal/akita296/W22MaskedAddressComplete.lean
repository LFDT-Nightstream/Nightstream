import W22MaskedAddress

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Short

open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)

open Fresh24.Factored.Small

noncomputable section

variable {r : Early.Registered} {key : Key r}

theorem page_request (pages : ℕ → Wire r) {k j : ℕ}
    (hk : k ≤ 507) (hj : j ≤ k) : page (Ideal.Pages.request 507 pages k) j = pages j := by
  cases j with
  | zero => rfl
  | succ j =>
    change ((List.ofFn (fun i : Fin 507 => pages (i.val + 1))).take k)[j]?.getD (pages 0) = _
    rw [List.getElem?_take_of_lt hj, List.getElem?_eq_getElem (by rw [List.length_ofFn]; omega),
      List.getElem_ofFn]
    rfl

theorem current_request (pages : ℕ → Wire r) {k : ℕ}
    (hk : k ≤ 507) : current (Ideal.Pages.request 507 pages k) = pages k := by
  rw [current, Ideal.Pages.rank pages hk, page_request pages hk le_rfl]

theorem page_ext {other : Key r} (len : key.rest.length = other.rest.length)
    (same : ∀ j ≤ key.rest.length, page key j = page other j) : key = other := by
  refine Address.ext (same 0 (Nat.zero_le _)) (List.ext_getElem len ?_)
  intro i hi hi'
  have pair := same (i + 1) hi
  rw [page, page, List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hi'] at pair
  exact pair

theorem mapKey_length (f : ℕ → Wire r → Wire r) (key : Key r) :
    (mapKey f key).rest.length = key.rest.length := Ideal.Pages.rank _ key.short

theorem page_mapKey (f : ℕ → Wire r → Wire r) (key : Key r)
    {j : ℕ} (hj : j ≤ key.rest.length) : page (mapKey f key) j = f j (page key j) :=
  page_request _ key.short hj

theorem masked_congr (pages other : ℕ → Wire r) (k : ℕ) (hk : k ≤ 507)
    {de dt de' dt' : DigestValue}
    (same : ∀ j ≤ k, erase j (pages j) = erase j (other j))
    (he : 506 ≤ k → de = de') (ht : 413 ≤ k → dt = dt') :
    masked (Ideal.Pages.request 507 pages k) de dt = masked (Ideal.Pages.request 507 other k) de' dt' := by
  apply Point.ext
  · change mapKey erase _ = mapKey erase _
    refine page_ext (by rw [mapKey_length, mapKey_length, Ideal.Pages.rank pages hk, Ideal.Pages.rank other hk]) ?_
    intro j hj
    rw [mapKey_length, Ideal.Pages.rank pages hk] at hj
    rw [page_mapKey _ _ (by rw [Ideal.Pages.rank pages hk]; exact hj),
      page_mapKey _ _ (by rw [Ideal.Pages.rank other hk]; exact hj), page_request pages hk hj,
      page_request other hk hj]
    exact same j hj
  · simp only [masked, Ideal.Pages.rank pages hk, Ideal.Pages.rank other hk]
    split
    · exact congrArg some (he ‹_›)
    · rfl
  · simp only [masked, Ideal.Pages.rank pages hk, Ideal.Pages.rank other hk]
    split
    · exact congrArg some (ht ‹_›)
    · rfl

theorem write_erase (j : ℕ) (e : Atom) (t : Stripe) (w : Wire r)
    (he : 506 ≤ j → eOf w = e) (ht : 413 ≤ j → tOf w = t) :
    write j e t (erase j w) = w := by
  unfold eOf at he
  unfold tOf at ht
  simp only [erase, write]
  split_ifs with h h'
  all_goals simp only [Function.update_idem]
  all_goals try rw [← he (by assumption), Function.update_eq_self]
  all_goals rw [← ht (by assumption), Function.update_eq_self]

abbrev Unique := Fresh24.Factored.Small.Ideal.Short.Unique

theorem recover_key (record : List (Input × DigestValue)) (key : Key r) (e : Atom) (t : Stripe)
    (de dt : DigestValue)
    (he : ∀ j ≤ key.rest.length, 506 ≤ j → eOf (page key j) = e)
    (ht : ∀ j ≤ key.rest.length, 413 ≤ j → tOf (page key j) = t)
    (le : 506 ≤ key.rest.length → Unique record (.inl e) de)
    (lt : 413 ≤ key.rest.length → Unique record (.inr t) dt) :
    candidate record (masked key de dt) = key := by
  unfold candidate
  dsimp only [masked, lookup]
  apply page_ext (by rw [mapKey_length, mapKey_length])
  intro j hj
  rw [mapKey_length, mapKey_length] at hj
  rw [page_mapKey _ _ (by rw [mapKey_length]; exact hj), page_mapKey _ _ hj]
  apply write_erase
  · intro late
    rw [ite_eq_left (late.trans hj), Fresh24.Factored.Small.Ideal.Short.Unique.lookup_eq (le (late.trans hj))]
    exact he j hj late
  · intro late
    rw [ite_eq_left (late.trans hj), Fresh24.Factored.Small.Ideal.Short.Unique.lookup_eq (lt (late.trans hj))]
    exact ht j hj late

theorem resolve_masked (record : List (Input × DigestValue)) (key : Key r) (e : Atom) (t : Stripe)
    (de dt : DigestValue)
    (he : ∀ j ≤ key.rest.length, 506 ≤ j → eOf (page key j) = e)
    (ht : ∀ j ≤ key.rest.length, 413 ≤ j → tOf (page key j) = t)
    (le : 506 ≤ key.rest.length → Unique record (.inl e) de)
    (lt : 413 ≤ key.rest.length → Unique record (.inr t) dt) :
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
    (pages : ℕ → Wire r) (k : ℕ) (hk : k < 507) (e : Atom) (t : Stripe)
    (he : ∀ j ≤ k, 506 ≤ j → eOf (pages j) = e)
    (ht : ∀ j ≤ k, 413 ≤ j → tOf (pages j) = t)
    (le : 506 ≤ k → Unique record (.inl e) (hash (.inl e)))
    (lt : 413 ≤ k → Unique record (.inr t) (hash (.inr t))) :
    resolve record (masked (Ideal.Pages.request 507 pages k) (hash (.inl e)) (hash (.inr t))) =
      some (Ideal.Pages.request 507 pages k) := by
  apply resolve_masked record _ e t
  all_goals rw [Ideal.Pages.rank pages hk.le]
  · intro j hj
    rw [page_request pages hk.le hj]
    exact he j hj
  · intro j hj
    rw [page_request pages hk.le hj]
    exact ht j hj
  · exact le
  · exact lt

#audit_axioms ProtogaLattice.Akita.W22.Short.page_request
#audit_axioms ProtogaLattice.Akita.W22.Short.current_request
#audit_axioms ProtogaLattice.Akita.W22.Short.page_ext
#audit_axioms ProtogaLattice.Akita.W22.Short.mapKey_length
#audit_axioms ProtogaLattice.Akita.W22.Short.page_mapKey
#audit_axioms ProtogaLattice.Akita.W22.Short.masked_congr
#audit_axioms ProtogaLattice.Akita.W22.Short.write_erase
#audit_axioms ProtogaLattice.Akita.W22.Short.recover_key
#audit_axioms ProtogaLattice.Akita.W22.Short.resolve_masked
#audit_axioms ProtogaLattice.Akita.W22.Short.complete

end
end ProtogaLattice.Akita.W22.Short
