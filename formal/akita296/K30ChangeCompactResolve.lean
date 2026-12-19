import K30ChangeCompact

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Compact

open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)

open Fresh24.Factored.Small

noncomputable section

variable {D : Deployment} {M : Type} {key : Key D M}

theorem page_request (pages : ℕ → Word D M) {k j : ℕ}
    (hk : k ≤ maxStages) (hj : j ≤ k) : page (Ideal.Pages.request maxStages pages k) j = pages j := by
  cases j with
  | zero => rfl
  | succ j =>
    change ((List.ofFn (fun i : Fin maxStages => pages (i.val + 1))).take k)[j]?.getD (pages 0) = _
    rw [List.getElem?_take_of_lt hj, List.getElem?_eq_getElem (by rw [List.length_ofFn]; omega),
      List.getElem_ofFn]
    rfl

theorem current_request (pages : ℕ → Word D M) {k : ℕ}
    (hk : k ≤ maxStages) : current (Ideal.Pages.request maxStages pages k) = pages k := by
  rw [current, Ideal.Pages.rank pages hk, page_request pages hk le_rfl]

theorem page_ext {other : Key D M} (len : key.rest.length = other.rest.length)
    (same : ∀ j ≤ key.rest.length, page key j = page other j) : key = other := by
  refine Address.ext (same 0 (Nat.zero_le _)) (List.ext_getElem len ?_)
  intro i hi hi'
  have pair := same (i + 1) hi
  rw [page, page, List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hi'] at pair
  exact pair

theorem mapKey_length (f : ℕ → Word D M → Word D M) (key : Key D M) :
    (mapKey f key).rest.length = key.rest.length := Ideal.Pages.rank _ key.short

theorem page_mapKey (f : ℕ → Word D M → Word D M) (key : Key D M)
    {j : ℕ} (hj : j ≤ key.rest.length) : page (mapKey f key) j = f j (page key j) :=
  page_request _ key.short hj

theorem masked_congr (pages other : ℕ → Word D M) (k : ℕ) (hk : k ≤ maxStages)
    {de dt de' dt' : DigestValue}
    (same : ∀ j ≤ k, erase j (pages j) = erase j (other j))
    (he : 734 ≤ k → de = de') (ht : 641 ≤ k → dt = dt') :
    masked (Ideal.Pages.request maxStages pages k) de dt = masked (Ideal.Pages.request maxStages other k) de' dt' := by
  apply Masked.ext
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

theorem write_erase (j : ℕ) (e : Atom) (t : Stripe) (w : Word D M)
    (he : 734 ≤ j → eOf w = e) (ht : 641 ≤ j → tOf w = t) :
    write j e t (erase j w) = w := by
  unfold eOf at he
  unfold tOf at ht
  simp only [erase, write]
  split_ifs with h h'
  all_goals simp only [Function.update_idem]
  all_goals try rw [← he (by assumption), Function.update_eq_self]
  all_goals rw [← ht (by assumption), Function.update_eq_self]

abbrev Unique := Fresh24.Factored.Small.Ideal.Short.Unique

theorem recover_key (record : List (Input × DigestValue)) (key : Key D M) (e : Atom) (t : Stripe)
    (de dt : DigestValue)
    (he : ∀ j ≤ key.rest.length, 734 ≤ j → eOf (page key j) = e)
    (ht : ∀ j ≤ key.rest.length, 641 ≤ j → tOf (page key j) = t)
    (le : 734 ≤ key.rest.length → Unique record (.inl e) de)
    (lt : 641 ≤ key.rest.length → Unique record (.inr t) dt) :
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

theorem resolve_masked (record : List (Input × DigestValue)) (key : Key D M) (e : Atom) (t : Stripe)
    (de dt : DigestValue)
    (he : ∀ j ≤ key.rest.length, 734 ≤ j → eOf (page key j) = e)
    (ht : ∀ j ≤ key.rest.length, 641 ≤ j → tOf (page key j) = t)
    (le : 734 ≤ key.rest.length → Unique record (.inl e) de)
    (lt : 641 ≤ key.rest.length → Unique record (.inr t) dt) :
    resolve record (masked key de dt) = some key := by
  unfold resolve
  rw [recover_key record key e t de dt he ht le lt]
  dsimp only
  apply ite_eq_left
  refine ⟨?_, ?_, ?_⟩
  · apply Masked.ext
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
    (pages : ℕ → Word D M) (k : ℕ) (hk : k < maxStages) (e : Atom) (t : Stripe)
    (he : ∀ j ≤ k, 734 ≤ j → eOf (pages j) = e)
    (ht : ∀ j ≤ k, 641 ≤ j → tOf (pages j) = t)
    (le : 734 ≤ k → Unique record (.inl e) (hash (.inl e)))
    (lt : 641 ≤ k → Unique record (.inr t) (hash (.inr t))) :
    resolve record (masked (Ideal.Pages.request maxStages pages k) (hash (.inl e)) (hash (.inr t))) =
      some (Ideal.Pages.request maxStages pages k) := by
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

#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.page_request
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.current_request
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.page_ext
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.mapKey_length
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.page_mapKey
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.masked_congr
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.write_erase
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.recover_key
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.resolve_masked
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.complete

end
end ProtogaLattice.Akita.K30.Change.Compact
