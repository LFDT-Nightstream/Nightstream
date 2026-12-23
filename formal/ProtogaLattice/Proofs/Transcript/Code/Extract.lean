import ProtogaLattice.Proofs.Transcript.HashTree.Unqueried
import ProtogaLattice.Proofs.Transcript.Code.Interleave
import ProtogaLattice.Spec.Transcript.Code.Commit

/-!
# The code commitment: completeness and straight-line extraction of exact words

`paper/decisions/DR-041-refresh-certificate.md`, section 3, for one tree: the extractor reads the
tree's leaves from the trace of permutation queries (`Proofs.Transcript.HashTree.Reader`) and
corrects erasures, with no rewinding and no error-tolerant decoding (ePrint 2025/753,
Section 2.7).

* `index_digits`, `length_digits`: `digits` inverts `index` on a tree's positions.
* `SpongeTree.verifiesOn_openAt`, `map_fst_openAt`: completeness, an honest opening of a
  committed word verifies at its position.
* `SpongeTree.readWord`: the word with erasures that a trace gives a root, the reader at every
  position. `SpongeTree.extract ec h S`: the extractor, `ec` on the read word restricted to `S`.
  `S` is the set of positions the caller trusts. For a committed codeword it is every position.
  For a committed word that is only close to a codeword it is the set where the word agrees with
  that codeword, which WARP's extractor takes from the next accumulator's witness
  (ePrint 2025/753, Section 2.7).
* `SpongeTree.OpensOn`: a symbol has a verifying opening at a position whose calls the trace
  holds. `SpongeTree.OpensAfter` is the same with the opening's calls made after the trace.
* `SpongeTree.extract_eq_of_verifiesOn`: **extraction.** On a trace with no escape
  (`treeEsc`), if the symbols of a codeword `U` have verifying openings at a set `S` of positions
  that misses fewer than `d` of them, the extractor returns `U`, `U` is the only codeword with
  those symbols, and every other verifying opening opens `U`'s symbol or lies in the set
  `disagree (readWord …) U`, which has fewer than `d` positions, none in `S`.
  `extract_eq_of_verifiesOn_adversary` reads the adversary's queries alone.
* `SpongeTree.of_extract_eq_some`: whatever the extractor returns is a codeword that has every
  symbol opened in `S`.
* `SpongeTree.extract_eq_none_of_error`, `Code.eq_of_card_disagree_add_lt`,
  `SpongeTree.extract_compl_disagree`: a committed word that is close to a codeword and not equal
  to it. The extractor on every position returns `none`. Within half the distance the codeword
  is unique, and the extractor on the positions of agreement returns it.
* `SpongeTree.extractMessages`, `extractMessages_eq_of_verifiesOn`, `extract_commit`: for a
  linear code the extractor returns the messages, and it returns the committed codeword on a
  trace of honest openings.
-/

namespace ProtogaLattice.RoK

namespace Code

open Finset

variable {ι A : Type*} [Fintype ι] [DecidableEq ι] [DecidableEq A] {C : Set (ι → A)} {d : ℕ}
  {ec : (ι → Option A) → Option (ι → A)}

omit [DecidableEq A] in
theorem restrict_univ (f : ι → Option A) : restrict univ f = f := by
  funext j
  simp [restrict]

/-- **Correction from an agreement set.** If a word with erasures has the symbols of the
codeword `U` on a set `S` that misses fewer than `d` positions, the corrector returns `U` on its
restriction to `S`, no other codeword has those symbols on `S`, and the word disagrees with `U`
on fewer than `d` positions, none in `S`. -/
theorem IsErasureCorrector.agreement (hec : IsErasureCorrector C d ec) {U : ι → A} (hU : U ∈ C)
    {f : ι → Option A} {S : Finset ι} (hS : #Sᶜ < d) (hon : ∀ j ∈ S, f j = some (U j)) :
    ec (restrict S f) = some U ∧ (∀ U' ∈ C, (∀ j ∈ S, U' j = U j) → U' = U) ∧
      Disjoint S (disagree f U) ∧ #(disagree f U) < d := by
  have hdisj : Disjoint S (disagree f U) := disjoint_left.mpr fun j hj hjd => by
    simp [disagree, hon j hj] at hjd
  refine ⟨hec.restrict_eq_some hU hdisj hS, fun U' hU' hagree => ?_, hdisj, ?_⟩
  · by_contra hne
    have h₁ := hec.hasDist U' hU' U hU hne
    have h₂ : hammingDist U' U ≤ #Sᶜ := card_le_card fun j => by
      simp only [mem_filter, mem_univ, true_and, mem_compl]
      exact fun hj hjS => hj (hagree j hjS)
    omega
  · exact lt_of_le_of_lt (card_le_card fun j hj =>
      mem_compl.mpr fun hjS => disjoint_left.mp hdisj hjS hj) hS

end Code

namespace HashTree

open Finset Equiv PermQuery Code

theorem foldl_base (a : ℕ) : ∀ (l : List ℕ) (acc : ℕ),
    l.foldl (fun n i => n * a + i) acc = acc * a ^ l.length + l.foldl (fun n i => n * a + i) 0
  | [], acc => by simp
  | i :: l, acc => by
    rw [List.foldl_cons, List.foldl_cons, foldl_base a l (acc * a + i), foldl_base a l (0 * a + i),
      List.length_cons]
    ring

theorem index_cons {a : ℕ} (i : Fin a) (pos : List (Fin a)) :
    index (i :: pos) = i * a ^ pos.length + index pos := by
  have hlen : ∀ l : List (Fin a), (do let x ← l; pure (x : ℕ) : List ℕ).length = l.length :=
    fun l => by simp
  have hcons : (do let x ← i :: pos; pure (x : ℕ) : List ℕ) =
      (i : ℕ) :: (do let x ← pos; pure (x : ℕ)) := by simp
  unfold index
  rw [hcons, List.foldl_cons, foldl_base, hlen]
  ring

/-- The position of a leaf of the tree has the tree's height. -/
theorem length_digits {a : ℕ} : ∀ (h j : ℕ), j < a ^ h → (digits a h j).length = h
  | 0, _, _ => rfl
  | h + 1, j, hj => by
    have ha : 0 < a := Nat.pos_of_ne_zero fun h0 => by simp [h0] at hj
    simp only [digits, ha, ↓reduceDIte, List.length_cons]
    rw [length_digits h _ (Nat.mod_lt _ (Nat.pow_pos ha))]

/-- `digits` inverts `index`: the `j`-th leaf's position has index `j`. -/
theorem index_digits {a : ℕ} : ∀ (h j : ℕ), j < a ^ h → index (digits a h j) = j
  | 0, j, hj => by
    simp only [pow_zero, Nat.lt_one_iff] at hj
    simp [digits, index, hj]
  | h + 1, j, hj => by
    have ha : 0 < a := Nat.pos_of_ne_zero fun h0 => by simp [h0] at hj
    have hpow : 0 < a ^ h := Nat.pow_pos ha
    have hlen := length_digits h (j % a ^ h) (Nat.mod_lt _ hpow)
    have hrec := index_digits h (j % a ^ h) (Nat.mod_lt _ hpow)
    have hdiv : j / a ^ h < a := Nat.div_lt_of_lt_mul (by rw [← pow_succ]; exact hj)
    simp only [digits, ha, ↓reduceDIte]
    rw [index_cons, hlen, hrec]
    show j / a ^ h % a * a ^ h + j % a ^ h = j
    rw [Nat.mod_eq_of_lt hdiv, Nat.div_add_mod']

namespace SpongeTree

section Complete

variable {F : Type*} [Add F] [Zero F] {r c : ℕ} (T : SpongeTree F c)
  (O : Block F r c → Block F r c) {n h : ℕ}

omit [Add F] in
theorem wordLeaves_digits (hn : n ≤ T.arity ^ h) (W : Fin n → T.Leaf) (j : Fin n) :
    T.wordLeaves W (digits T.arity h j) = W j := by
  have hj : index (digits T.arity h j) = j := index_digits h j (lt_of_lt_of_le j.isLt hn)
  unfold wordLeaves
  rw [dite_eq_left (by rw [hj]; exact j.isLt)]
  exact congrArg W (Fin.ext hj)

/-- **Completeness.** Whatever answers the permutation's calls, the honest opening of symbol `j`
of a word of at most `arity ^ h` symbols verifies against the word's commitment. -/
theorem verifiesOn_openAt (hn : n ≤ T.arity ^ h) (W : Fin n → T.Leaf) (j : Fin n) :
    T.VerifiesOn O (T.commit O h W) (W j) (T.openAt O h W j) := by
  have := T.verifiesOn_openOn O h (T.wordLeaves W) (digits T.arity h j)
    (length_digits h j (lt_of_lt_of_le j.isLt hn))
  rwa [T.wordLeaves_digits hn W j] at this

/-- The honest opening of symbol `j` is a path to the `j`-th position. -/
theorem map_fst_openAt (hn : n ≤ T.arity ^ h) (W : Fin n → T.Leaf) (j : Fin n) :
    (T.openAt O h W j).map Prod.fst = digits T.arity h j :=
  map_fst_openPath _ _ h _ _ (length_digits h j (lt_of_lt_of_le j.isLt hn))

end Complete

section Extractor

variable {F : Type*} [DecidableEq F] [Zero F] [Sub F] {r c : ℕ} (T : SpongeTree F c)

/-- The word with erasures that a trace of permutation queries gives the root `rt`: the reader
at each of the `n` positions of a tree of height `h`. -/
def readWord (n h : ℕ) (tr : List (PermQuery (Block F r c) × Block F r c)) (rt : T.Digest) :
    Fin n → Option T.Leaf :=
  fun j => T.readTree tr rt (digits T.arity h j)

/-- **The extractor.** Read the word from the trace, keep the positions of `S`, and correct the
erasures with `ec`. A function of the trace and the root alone. -/
def extract {n : ℕ} (ec : (Fin n → Option T.Leaf) → Option (Fin n → T.Leaf)) (h : ℕ)
    (S : Finset (Fin n)) (tr : List (PermQuery (Block F r c) × Block F r c)) (rt : T.Digest) :
    Option (Fin n → T.Leaf) :=
  ec (restrict S (T.readWord n h tr rt))

end Extractor

section Extraction

variable {F : Type*} [AddCommGroup F] {r c : ℕ} (T : SpongeTree F c)

/-- The row `leaf` has an opening at the `j`-th position of a tree of height `h` that verifies
against `rt` on `σ` and whose calls the trace `tr` holds. -/
def OpensOn (σ : Perm (Block F r c)) (tr : List (PermQuery (Block F r c) × Block F r c)) (h : ℕ)
    (rt : T.Digest) (j : ℕ) (leaf : T.Leaf) : Prop :=
  ∃ path : List (Step T.Digest T.arity), path.map Prod.fst = digits T.arity h j ∧
    (∀ p ∈ (T.pathDigestM leaf path).trace σ, p ∈ known [] tr) ∧ T.VerifiesOn σ rt leaf path

/-- The row `leaf` has an opening at the `j`-th position that verifies against `rt` on `σ`, and
the trace `trA` followed by the opening's calls has no escape of `esc`. -/
def OpensAfter (σ : Perm (Block F r c))
    (esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c))
    (trA : List (PermQuery (Block F r c) × Block F r c)) (h : ℕ) (rt : T.Digest) (j : ℕ)
    (leaf : T.Leaf) : Prop :=
  ∃ path : List (Step T.Digest T.arity), path.map Prod.fst = digits T.arity h j ∧
    ¬ TraceEscapes esc [] (trA ++
      ((T.pathDigestM leaf path).trace σ).map fun e => (.inl e.1, e.2)) ∧
    T.VerifiesOn σ rt leaf path

variable [DecidableEq F] [Fintype F] {n h d : ℕ} {roots : Finset (Fin c → F)}
  {σ : Perm (Block F r c)} {tr : List (PermQuery (Block F r c) × Block F r c)} {rt : T.Digest}
  {C : Set (Fin n → T.Leaf)} {ec : (Fin n → Option T.Leaf) → Option (Fin n → T.Leaf)}

/-- On a trace with no escape, the read word has every symbol that has a verifying opening. -/
theorem readWord_eq_of_opensOn (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots)
    (hd : 0 < T.digest) (hdr : T.digest ≤ r) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr) {j : Fin n} {leaf : T.Leaf}
    (hopen : T.OpensOn σ tr h rt j leaf) : T.readWord n h tr rt j = some leaf := by
  obtain ⟨path, hpos, hin, hv⟩ := hopen
  rw [readWord, ← hpos]
  exact T.readTree_eq_of_verifiesOn hleaf hnode hd hdr htr hE hin hv

/-- **Extraction, deterministic form.** Let `tr` be a trace of forward and backward queries to a
permutation `σ` in which no fresh answer has a known capacity or a known output's digest
(`treeEsc`), for roots that include the leaf and node capacities, and let `ec` correct fewer than
`d` erasures of a code `C` over the tree's rows. If the symbols of a codeword `U` have verifying
openings against `rt`, with their calls in `tr`, at a set `S` of positions that misses fewer than
`d` of the `n`, then:

* the extractor returns `U`;
* `U` is the only codeword with those symbols on `S`;
* the read word disagrees with `U` on fewer than `d` positions, none of them in `S`;
* every verifying opening against `rt` with its calls in `tr`, at any position, opens `U`'s
  symbol there or lies in that set of disagreement. -/
theorem extract_eq_of_verifiesOn (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots)
    (hd : 0 < T.digest) (hdr : T.digest ≤ r) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr)
    (hec : IsErasureCorrector C d ec) {U : Fin n → T.Leaf} (hU : U ∈ C) {S : Finset (Fin n)}
    (hS : #Sᶜ < d) (hopen : ∀ j ∈ S, T.OpensOn σ tr h rt j (U j)) :
    T.extract ec h S tr rt = some U ∧ (∀ U' ∈ C, (∀ j ∈ S, U' j = U j) → U' = U) ∧
      Disjoint S (disagree (T.readWord n h tr rt) U) ∧
      #(disagree (T.readWord n h tr rt) U) < d ∧
      ∀ (j : Fin n) (leaf : T.Leaf), T.OpensOn σ tr h rt j leaf →
        leaf = U j ∨ j ∈ disagree (T.readWord n h tr rt) U := by
  obtain ⟨hx, huniq, hdisj, hcard⟩ := hec.agreement hU hS fun j hj =>
    T.readWord_eq_of_opensOn hleaf hnode hd hdr htr hE (hopen j hj)
  refine ⟨hx, huniq, hdisj, hcard, fun j leaf hj => ?_⟩
  have hread := T.readWord_eq_of_opensOn hleaf hnode hd hdr htr hE hj
  by_cases hl : leaf = U j
  · exact Or.inl hl
  · exact Or.inr (by simp [disagree, hread, hl])

/-- **What the extractor returns.** On a trace with no escape, a word the extractor returns is a
codeword, `S` misses fewer than `d` positions, and every verifying opening at a position of `S`
opens that codeword's symbol. No codeword is assumed. -/
theorem of_extract_eq_some (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots)
    (hd : 0 < T.digest) (hdr : T.digest ≤ r) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr)
    (hec : IsErasureCorrector C d ec) {U : Fin n → T.Leaf} {S : Finset (Fin n)}
    (hx : T.extract ec h S tr rt = some U) :
    U ∈ C ∧ #Sᶜ < d ∧ ∀ j ∈ S, ∀ leaf : T.Leaf, T.OpensOn σ tr h rt j leaf → leaf = U j := by
  obtain ⟨hU, hcard, hsym⟩ := hec.of_restrict_eq_some hx
  refine ⟨hU, lt_of_le_of_lt (card_le_card subset_union_left) hcard, fun j hj leaf hopen => ?_⟩
  exact (hsym j hj leaf (T.readWord_eq_of_opensOn hleaf hnode hd hdr htr hE hopen)).symm

/-- **A committed word close to a codeword, with an error.** On a trace with no escape, if the
read word disagrees with the codeword `U` on fewer than `d` positions and one verifying opening
opens a symbol that is not `U`'s, the extractor on every position returns `none`. -/
theorem extract_eq_none_of_error (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots)
    (hd : 0 < T.digest) (hdr : T.digest ≤ r) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr)
    (hec : IsErasureCorrector C d ec) {U : Fin n → T.Leaf} (hU : U ∈ C)
    (hclose : #(disagree (T.readWord n h tr rt) U) < d) {j : Fin n} {leaf : T.Leaf}
    (hopen : T.OpensOn σ tr h rt j leaf) (hne : leaf ≠ U j) :
    T.extract ec h univ tr rt = none := by
  rw [extract, restrict_univ]
  exact hec.eq_none_of_error hU hclose
    (T.readWord_eq_of_opensOn hleaf hnode hd hdr htr hE hopen) hne

omit [AddCommGroup F] [Fintype F] in
/-- **A committed word close to a codeword, on its agreement set.** If the read word disagrees
with the codeword `U` on fewer than `d` positions, the extractor on the other positions returns
`U`. This holds on every trace. -/
theorem extract_compl_disagree [Zero F] [Sub F] (hec : IsErasureCorrector C d ec)
    {U : Fin n → T.Leaf} (hU : U ∈ C) (hclose : #(disagree (T.readWord n h tr rt) U) < d) :
    T.extract ec h (disagree (T.readWord n h tr rt) U)ᶜ tr rt = some U :=
  hec.restrict_eq_some hU disjoint_compl_left (by rwa [compl_compl])

/-- On the adversary's queries alone, the read word has every symbol whose opening verifies
afterwards with no escape. -/
theorem readWord_eq_of_opensAfter (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots)
    (hd : 0 < T.digest) (hdr : T.digest ≤ r) (har : T.arity * T.digest ≤ r)
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    {esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c)}
    (hcapE : ∀ h t, capEsc roots h t ⊆ esc h t)
    (hdigE : ∀ h t, digEsc (digestOf T.digest) h t ⊆ esc h t)
    (hchE : ∀ h t, chunkEsc T.arity T.digest h t ⊆ esc h t)
    (htgt : ∀ h', (∀ q ∈ known [] tr, q ∈ h') → Agrees σ h' → ∀ t,
      (univ.filter fun s : Block F r c => digestOf T.digest s.1 = rt) ⊆ esc h' t)
    {j : Fin n} {leaf : T.Leaf} (hopen : T.OpensAfter σ esc tr h rt j leaf) :
    T.readWord n h tr rt j = some leaf := by
  obtain ⟨path, hpos, hE, hv⟩ := hopen
  rw [readWord, ← hpos]
  exact T.readTree_eq_of_verifiesOn_adversary hleaf hnode hd hdr har htr hcapE hdigE hchE htgt
    hE hv

/-- **Extraction on the adversary's queries, deterministic form.** `extract_eq_of_verifiesOn`
with the reader on the adversary's trace `tr` alone: each opening's calls come after `tr`, and on
`tr` followed by them no fresh answer has a known capacity, a known output's digest, a child of a
known input, or after `tr` the digest `rt` (`readTree_eq_of_verifiesOn_adversary`). -/
theorem extract_eq_of_verifiesOn_adversary (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (har : T.arity * T.digest ≤ r) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    {esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c)}
    (hcapE : ∀ h t, capEsc roots h t ⊆ esc h t)
    (hdigE : ∀ h t, digEsc (digestOf T.digest) h t ⊆ esc h t)
    (hchE : ∀ h t, chunkEsc T.arity T.digest h t ⊆ esc h t)
    (htgt : ∀ h', (∀ q ∈ known [] tr, q ∈ h') → Agrees σ h' → ∀ t,
      (univ.filter fun s : Block F r c => digestOf T.digest s.1 = rt) ⊆ esc h' t)
    (hec : IsErasureCorrector C d ec) {U : Fin n → T.Leaf} (hU : U ∈ C) {S : Finset (Fin n)}
    (hS : #Sᶜ < d) (hopen : ∀ j ∈ S, T.OpensAfter σ esc tr h rt j (U j)) :
    T.extract ec h S tr rt = some U ∧ (∀ U' ∈ C, (∀ j ∈ S, U' j = U j) → U' = U) ∧
      Disjoint S (disagree (T.readWord n h tr rt) U) ∧
      #(disagree (T.readWord n h tr rt) U) < d ∧
      ∀ (j : Fin n) (leaf : T.Leaf), T.OpensAfter σ esc tr h rt j leaf →
        leaf = U j ∨ j ∈ disagree (T.readWord n h tr rt) U := by
  obtain ⟨hx, huniq, hdisj, hcard⟩ := hec.agreement hU hS fun j hj =>
    T.readWord_eq_of_opensAfter hleaf hnode hd hdr har htr hcapE hdigE hchE htgt (hopen j hj)
  refine ⟨hx, huniq, hdisj, hcard, fun j leaf hj => ?_⟩
  have hread := T.readWord_eq_of_opensAfter hleaf hnode hd hdr har htr hcapE hdigE hchE htgt hj
  by_cases hl : leaf = U j
  · exact Or.inl hl
  · exact Or.inr (by simp [disagree, hread, hl])

/-- **Extraction of an honest commitment.** On a trace of `σ` with no escape that holds the
calls of the honest openings of a codeword `W` at the positions of `S`, which misses fewer than
`d` positions, the extractor returns `W` from the trace and `W`'s commitment. -/
theorem extract_commit (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots)
    (hd : 0 < T.digest) (hdr : T.digest ≤ r) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr)
    (hec : IsErasureCorrector C d ec) (hn : n ≤ T.arity ^ h) {W : Fin n → T.Leaf} (hW : W ∈ C)
    {S : Finset (Fin n)} (hS : #Sᶜ < d)
    (hin : ∀ j ∈ S, ∀ p ∈ (T.pathDigestM (W j) (T.openAt σ h W j)).trace σ, p ∈ known [] tr) :
    T.extract ec h S tr (T.commit σ h W) = some W :=
  (T.extract_eq_of_verifiesOn hleaf hnode hd hdr htr hE hec hW hS fun j hj =>
    ⟨T.openAt σ h W j, T.map_fst_openAt σ hn W j, hin j hj, T.verifiesOn_openAt σ hn W j⟩).1

end Extraction

section Messages

variable {F : Type*} [Field F] [DecidableEq F] [Fintype F] {r c : ℕ} (T : SpongeTree F c)
  {k n h d : ℕ}

/-- **The extractor of messages** for an interleaved linear code: extract the interleaved word,
correcting each row with `ec`, and decode each row. -/
def extractMessages (C : LinearCode F k n) (ec : (Fin n → Option F) → Option (Fin n → F))
    (h : ℕ) (S : Finset (Fin n)) (tr : List (PermQuery (Block F r c) × Block F r c))
    (rt : T.Digest) : Option (Fin T.width → Fin k → F) :=
  (T.extract (correctRows ec) h S tr rt).map C.decodeRows

/-- **Extraction of exact messages.** For a linear code `C` of distance `d` with the erasure
corrector `ec`, and a tree of at least one element a row: on a trace with no escape, if the
symbols of the interleaved encoding of the messages `msgs` have verifying openings at a set `S`
of positions that misses fewer than `d`, the extractor returns exactly `msgs`. -/
theorem extractMessages_eq_of_verifiesOn {roots : Finset (Fin c → F)}
    {σ : Perm (Block F r c)} {tr : List (PermQuery (Block F r c) × Block F r c)} {rt : T.Digest}
    (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest)
    (hdr : T.digest ≤ r) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr) (C : LinearCode F k n)
    {ec : (Fin n → Option F) → Option (Fin n → F)}
    (hec : IsErasureCorrector (C.words : Set (Fin n → F)) d ec) (hw : 0 < T.width)
    (msgs : Fin T.width → Fin k → F) {S : Finset (Fin n)} (hS : #Sᶜ < d)
    (hopen : ∀ j ∈ S, T.OpensOn σ tr h rt j (C.encodeRows msgs j)) :
    T.extractMessages C ec h S tr rt = some msgs := by
  have hx := (T.extract_eq_of_verifiesOn hleaf hnode hd hdr htr hE
    (isErasureCorrector_correctRows hec hw) (C.encodeRows_mem msgs) hS hopen).1
  rw [extractMessages, hx, Option.map_some, C.decodeRows_encodeRows]

end Messages

end SpongeTree

end HashTree

end ProtogaLattice.RoK
