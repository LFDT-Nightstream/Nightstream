import ProtogaLattice.Foundations.Ring.Rq.Setup
import ProtogaLattice.Proofs.Transcript.Encoding.Spec

/-!
# DR-011's setup: `pgl/pp` binds the seed and the CCS

Decision record: `paper/decisions/DR-011-setup-key-derivation.md`, item 4, and DR-007 item 1
(strong Fiat–Shamir: the challenges depend on the relation as well as the instance). The step's
verifier reads `pgl/pp` from its statement, and DR-014's decider key derives it
(`Implementation.IVC.Verifier.Key.DeciderKey`).

* `decodeCCS`: reads a CCS back from `ccsWords`, its state width included, so the encoding is
  injective (`ccsWords_injective`). Every count precedes what it counts, so the words split one way,
  and after the matrices there is no word (`w = 0`) or one word `w > 0` (DR-014, decision 5). The
  first three words are the shape, so CCSs of different shapes have different words
  (`ccsWords_heq`).
* `seedWords_injective`: a 32-byte seed is determined by its 8 four-byte words.
* `ppInput_injective`: when every word is below `q` and the layouts have as many words, the field
  elements `ppDigest` hashes determine the seed, `κ`, `m`, the CCS's shape, the CCS with its state
  width and the layout's words. `ppDigest_binds`: two setups with the same digest, of any shapes,
  are the same setup, or their digest inputs or their layouts' lengths differ and DR-008's sponge,
  under the digest's tags, maps them to the same digest. So `pgl/pp` binds the key, the relation,
  its public columns included, and the layout's words, up to a collision of the sponge.
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Relations ProtogaLattice.Protocols

/-! ## The CCS's encoding is injective -/

section Decode

variable {q n M s : ℕ}

/-- `k` items read by `dec` in turn, and the words after them. -/
def decodeMany {α : Type} (dec : List ℕ → Option (α × List ℕ)) :
    ℕ → List ℕ → Option (List α × List ℕ)
  | 0, ws => some ([], ws)
  | k + 1, ws =>
    match dec ws with
    | none => none
    | some (a, ws') =>
      match decodeMany dec k ws' with
      | none => none
      | some (as, ws'') => some (a :: as, ws'')

theorem decodeMany_flatMap {α : Type} (dec : List ℕ → Option (α × List ℕ)) (enc : α → List ℕ)
    (h : ∀ a ws, dec (enc a ++ ws) = some (a, ws)) (L : List α) (ws : List ℕ) :
    decodeMany dec L.length (L.flatMap enc ++ ws) = some (L, ws) := by
  induction L with
  | nil => rfl
  | cons a L ih =>
    rw [List.flatMap_cons, List.append_assoc, List.length_cons, decodeMany, h]
    simp only [ih]

/-- `x` as an element of `Fin k`, if it is below `k`. -/
def finOf (k x : ℕ) : Option (Fin k) :=
  if h : x < k then some ⟨x, h⟩ else none

theorem finOf_val {k : ℕ} (i : Fin k) : finOf k i.val = some i := by
  simp [finOf]

/-- One matrix index. -/
def decIdx (ws : List ℕ) : Option (Fin s × List ℕ) :=
  match ws with
  | x :: rest => (finOf s x).map fun i => (i, rest)
  | [] => none

/-- A term: its coefficient, `|S_j|` and `S_j`. -/
def decTerm (ws : List ℕ) : Option ((Fin q × List (Fin s)) × List ℕ) :=
  match ws with
  | c :: k :: rest =>
    match finOf q c, decodeMany (decIdx (s := s)) k rest with
    | some c', some (idx, rest') => some ((c', idx), rest')
    | _, _ => none
  | _ => none

/-- A cell: its row, column and value. -/
def decCell (ws : List ℕ) : Option (FqCell q n M × List ℕ) :=
  match ws with
  | r :: c :: v :: rest =>
    match finOf n r, finOf M c, finOf q v with
    | some r', some c', some v' => some (⟨r', c', v'⟩, rest)
    | _, _, _ => none
  | _ => none

/-- A matrix: its number of cells, then the cells. -/
def decMat (ws : List ℕ) : Option (List (FqCell q n M) × List ℕ) :=
  match ws with
  | k :: rest => decodeMany decCell k rest
  | [] => none

/-- A CCS from its words, if they are the words of one (`decodeCCS_ccsWords`): after the matrices,
no word (`w = 0`) or one word `w > 0`. -/
def decodeCCS (ws : List ℕ) : Option (FqCCS q n M s) :=
  match ws with
  | rows :: cols :: count :: k :: rest =>
    if (rows, cols, count) ≠ (n, M, s) then none else
    match decodeMany (decTerm (q := q) (s := s)) k rest with
    | some (terms, rest') =>
      match decodeMany (decMat (q := q) (n := n) (M := M)) s rest' with
      | some (mats, []) => some ⟨fun l => mats.getD l.val [], terms, 0⟩
      | some (mats, [w]) => if w = 0 then none else some ⟨fun l => mats.getD l.val [], terms, w⟩
      | _ => none
    | none => none
  | _ => none

theorem decodeMany_idx (L : List (Fin s)) (ws : List ℕ) :
    decodeMany (decIdx (s := s)) L.length (L.map Fin.val ++ ws) = some (L, ws) := by
  induction L with
  | nil => rfl
  | cons i L ih =>
    rw [List.map_cons, List.cons_append, List.length_cons, decodeMany]
    simp only [decIdx, finOf_val, Option.map_some, ih]

theorem decTerm_enc (T : Fin q × List (Fin s)) (ws : List ℕ) :
    decTerm (T.1.val :: T.2.length :: T.2.map Fin.val ++ ws) = some (T, ws) := by
  rw [List.cons_append, List.cons_append, decTerm]
  simp only [finOf_val, decodeMany_idx]

theorem decCell_enc (c : FqCell q n M) (ws : List ℕ) :
    decCell ([c.row.val, c.col.val, c.val.val] ++ ws) = some (c, ws) := by
  simp only [List.cons_append, List.nil_append, decCell, finOf_val]

theorem decMat_enc (L : List (FqCell q n M)) (ws : List ℕ) :
    decMat (L.length :: L.flatMap (fun c => [c.row.val, c.col.val, c.val.val]) ++ ws) =
      some (L, ws) := by
  rw [List.cons_append, decMat]
  exact decodeMany_flatMap _ _ decCell_enc L ws

theorem decodeCCS_ccsWords (C : FqCCS q n M s) : decodeCCS (ccsWords C) = some C := by
  have hmats := decodeMany_flatMap (decMat (q := q) (n := n) (M := M))
    (fun L => L.length :: L.flatMap fun c => [c.row.val, c.col.val, c.val.val])
    decMat_enc ((List.finRange s).map C.mats) (if C.w = 0 then [] else [C.w])
  rw [List.flatMap_map, List.length_map, List.length_finRange] at hmats
  have hterms := decodeMany_flatMap (decTerm (q := q) (s := s))
    (fun T => T.1.val :: T.2.length :: T.2.map Fin.val) decTerm_enc C.terms
    (((List.finRange s).flatMap fun l =>
      (C.mats l).length :: (C.mats l).flatMap fun c => [c.row.val, c.col.val, c.val.val]) ++
      if C.w = 0 then [] else [C.w])
  rw [ccsWords, List.append_assoc, List.append_assoc]
  simp only [List.cons_append, List.nil_append, decodeCCS, ne_eq, not_true_eq_false, ite_false, hterms, hmats]
  have hm : (fun l : Fin s => ((List.finRange s).map C.mats).getD l.val []) = C.mats :=
    funext fun l => by simp [List.getD_eq_getElem?_getD]
  rcases C with ⟨mats, terms, w⟩
  by_cases hw : w = 0
  · subst hw
    simp only [ite_true] at hm ⊢
    rw [hm]
  · simp only [hw, ite_false] at hm ⊢
    rw [hm]

/-- DR-011's encoding of a CCS is injective. -/
theorem ccsWords_injective :
    Function.Injective (ccsWords (q := q) (n := n) (M := M) (s := s)) := fun C C' h =>
  Option.some.inj (by rw [← decodeCCS_ccsWords C, h, decodeCCS_ccsWords])

/-- CCSs with the same words have the same shape and are the same CCS. -/
theorem ccsWords_heq {n M s n' M' s' : ℕ} {C : FqCCS q n M s} {C' : FqCCS q n' M' s'}
    (h : ccsWords C = ccsWords C') : n = n' ∧ M = M' ∧ s = s' ∧ HEq C C' := by
  have h3 : n = n' ∧ M = M' ∧ s = s' := by
    simp only [ccsWords, List.cons_append, List.cons.injEq] at h
    exact ⟨h.1, h.2.1, h.2.2.1⟩
  obtain ⟨rfl, rfl, rfl⟩ := h3
  exact ⟨rfl, rfl, rfl, heq_of_eq (ccsWords_injective h)⟩

end Decode

/-! ## The seed and the digest's input -/

theorem flatMap_chunks4 : ∀ (k : ℕ) (bs : List UInt8), bs.length = 4 * k →
    (List.range k).flatMap (fun i => (bs.drop (4 * i)).take 4) = bs
  | 0, bs, h => by simp_all
  | k + 1, bs, h => by
    rw [List.range_succ_eq_map, List.flatMap_cons, List.flatMap_map]
    have ih := flatMap_chunks4 k (bs.drop 4) (by rw [List.length_drop]; omega)
    have hshift : (fun i => (bs.drop (4 * (i + 1))).take 4) =
        fun i => ((bs.drop 4).drop (4 * i)).take 4 := by
      funext i
      rw [List.drop_drop]
      congr 2
      ring
    simp only [Nat.mul_zero, List.drop_zero]
    rw [show (fun i => (bs.drop (4 * Nat.succ i)).take 4) =
      fun i => ((bs.drop 4).drop (4 * i)).take 4 from hshift, ih, List.take_append_drop]

/-- A 32-byte seed is its words' bytes. -/
theorem seedWords_bytes {seed : List UInt8} (h : seed.length = 32) :
    (seedWords seed).flatMap (wordBytes 4) = seed := by
  rw [seedWords, List.flatMap_map]
  conv_rhs => rw [← flatMap_chunks4 8 seed (by rw [h])]
  refine List.flatMap_congr fun k hk => ?_
  have hlen : ((seed.drop (4 * k)).take 4).length = 4 := by
    rw [List.length_take, List.length_drop, h]
    have := List.mem_range.mp hk
    omega
  conv_rhs => rw [← wordBytes_wordValue ((seed.drop (4 * k)).take 4)]
  rw [hlen]

/-- A 32-byte seed is determined by its words. -/
theorem seedWords_injective {seed seed' : List UInt8} (h : seed.length = 32)
    (h' : seed'.length = 32) (hw : seedWords seed = seedWords seed') : seed = seed' := by
  rw [← seedWords_bytes h, ← seedWords_bytes h', hw]

theorem seedWords_lt (seed : List UInt8) : ∀ w ∈ seedWords seed, w < 2 ^ 32 := by
  intro w hw
  rw [seedWords, List.mem_map] at hw
  obtain ⟨k, -, rfl⟩ := hw
  refine (wordValue_lt _).trans_le ?_
  calc 256 ^ ((seed.drop (4 * k)).take 4).length ≤ 256 ^ 4 :=
        Nat.pow_le_pow_right (by norm_num) (List.length_take_le _ _)
    _ = 2 ^ 32 := by norm_num

theorem map_ofNat_injective {q : ℕ} [NeZero q] :
    ∀ {l l' : List ℕ}, (∀ x ∈ l, x < q) → (∀ x ∈ l', x < q) →
      l.map (Fin.ofNat q) = l'.map (Fin.ofNat q) → l = l'
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, _, h => by simp at h
  | _ :: _, [], _, _, h => by simp at h
  | x :: l, x' :: l', hl, hl', h => by
    rw [List.map_cons, List.map_cons, List.cons.injEq] at h
    have hx : x = x' := by
      have := congrArg Fin.val h.1
      simp only [Fin.val_ofNat] at this
      rwa [Nat.mod_eq_of_lt (hl x List.mem_cons_self),
        Nat.mod_eq_of_lt (hl' x' List.mem_cons_self)] at this
    rw [hx, map_ofNat_injective (fun y hy => hl y (List.mem_cons_of_mem _ hy))
      (fun y hy => hl' y (List.mem_cons_of_mem _ hy)) h.2]

variable {q : ℕ} [NeZero q]

/-- What `ppDigest` hashes: the seed's words, `κ`, `m`, the CCS's words and the layout's words, as
elements of `F_q`. -/
def ppInput {n M s : ℕ} (seed : List UInt8) (κ m : ℕ) (C : FqCCS q n M s) (layout : List ℕ) :
    List (Fin q) :=
  (seedWords seed ++ [κ, m] ++ ccsWords C ++ layout).map (Fin.ofNat q)

theorem ppDigest_eq_hash {n M s : ℕ} (S : Duplex.Sponge q) (params : List ℕ) (seed : List UInt8)
    (κ m : ℕ) (C : FqCCS q n M s) (layout : List ℕ) :
    ppDigest q S params seed κ m C layout = Duplex.bytesOfElems (Duplex.hash S
      (Duplex.tag (q := q) ppDomainLabel params (ppPattern C layout)) (ppInput seed κ m C layout) 4) :=
  rfl

/-- When every word is below `q` and the layouts have as many words, the digest's input determines
the seed's words, `κ`, `m`, the CCS and the layout's words. -/
theorem ppInput_injective {n M s n' M' s' : ℕ} (hq : 2 ^ 32 ≤ q) {seed seed' : List UInt8}
    {κ κ' m m' : ℕ} {C : FqCCS q n M s} {C' : FqCCS q n' M' s'} {layout layout' : List ℕ}
    (hκ : κ < q) (hκ' : κ' < q) (hm : m < q) (hm' : m' < q) (hC : ∀ w ∈ ccsWords C, w < q)
    (hC' : ∀ w ∈ ccsWords C', w < q) (hL : ∀ w ∈ layout, w < q) (hL' : ∀ w ∈ layout', w < q)
    (hlen : layout.length = layout'.length)
    (h : ppInput seed κ m C layout = ppInput seed' κ' m' C' layout') :
    seedWords seed = seedWords seed' ∧ κ = κ' ∧ m = m' ∧ n = n' ∧ M = M' ∧ s = s' ∧ HEq C C' ∧
      layout = layout' := by
  have hlt : ∀ {n M s : ℕ} (sd : List UInt8) (k m : ℕ) (C : FqCCS q n M s) (L : List ℕ), k < q →
      m < q → (∀ w ∈ ccsWords C, w < q) → (∀ w ∈ L, w < q) →
        ∀ w ∈ seedWords sd ++ [k, m] ++ ccsWords C ++ L, w < q := by
    intro _ _ _ sd k m C L hk hm hC hL w hw
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hw
    rcases hw with ((hw | rfl | rfl) | hw) | hw
    · exact (seedWords_lt sd w hw).trans_le hq
    · exact hk
    · exact hm
    · exact hC w hw
    · exact hL w hw
  have heq := map_ofNat_injective (hlt seed κ m C layout hκ hm hC hL)
    (hlt seed' κ' m' C' layout' hκ' hm' hC' hL') h
  obtain ⟨heq, hlay⟩ := List.append_inj' heq hlen
  have hlen10 : ∀ sd : List UInt8, (seedWords sd ++ [κ, m]).length = 10 := fun sd => by
    simp [seedWords]
  obtain ⟨h1, h2⟩ := List.append_inj heq (by rw [hlen10]; simp [seedWords])
  obtain ⟨hs, hkm⟩ := List.append_inj h1 (by simp [seedWords])
  simp only [List.cons.injEq, and_true] at hkm
  exact ⟨hs, hkm.1, hkm.2, (ccsWords_heq h2).1, (ccsWords_heq h2).2.1, (ccsWords_heq h2).2.2.1,
    (ccsWords_heq h2).2.2.2, hlay⟩

/-- `pgl/pp` binds the setup up to a collision of DR-008's sponge: two setups of any shapes with the
same digest are the same seed, `κ`, `m`, shape, CCS and layout words, or their digest inputs or
their layouts' lengths differ and the sponge, under their digests' tags, maps them to the same
digest. -/
theorem ppDigest_binds {n M s n' M' s' : ℕ} (hq : 2 ^ 32 ≤ q) (S : Duplex.Sponge q)
    (params : List ℕ) {seed seed' : List UInt8} (hs : seed.length = 32) (hs' : seed'.length = 32)
    {κ κ' m m' : ℕ} {C : FqCCS q n M s} {C' : FqCCS q n' M' s'} {layout layout' : List ℕ}
    (hκ : κ < q) (hκ' : κ' < q) (hm : m < q) (hm' : m' < q) (hC : ∀ w ∈ ccsWords C, w < q)
    (hC' : ∀ w ∈ ccsWords C', w < q) (hL : ∀ w ∈ layout, w < q) (hL' : ∀ w ∈ layout', w < q)
    (h : ppDigest q S params seed κ m C layout = ppDigest q S params seed' κ' m' C' layout') :
    (seed = seed' ∧ κ = κ' ∧ m = m' ∧ n = n' ∧ M = M' ∧ s = s' ∧ HEq C C' ∧ layout = layout') ∨
      (¬ (ppInput seed κ m C layout = ppInput seed' κ' m' C' layout' ∧
          layout.length = layout'.length) ∧
        Duplex.bytesOfElems (Duplex.hash S
            (Duplex.tag (q := q) ppDomainLabel params (ppPattern C layout))
            (ppInput seed κ m C layout) 4) =
          Duplex.bytesOfElems (Duplex.hash S
            (Duplex.tag (q := q) ppDomainLabel params (ppPattern C' layout'))
            (ppInput seed' κ' m' C' layout') 4)) := by
  by_cases hin : ppInput seed κ m C layout = ppInput seed' κ' m' C' layout' ∧
      layout.length = layout'.length
  · obtain ⟨hw, hrest⟩ := ppInput_injective hq hκ hκ' hm hm' hC hC' hL hL' hin.2 hin.1
    exact Or.inl ⟨seedWords_injective hs hs' hw, hrest⟩
  · exact Or.inr ⟨hin, h⟩

end ProtogaLattice.Exec
