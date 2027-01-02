import ProtogaLattice.Proofs.Transcript.HashTree.Closed
import ProtogaLattice.Proofs.Transcript.Code.Extract
import ProtogaLattice.Proofs.Transcript.Duplex.FreshForward

/-!
# The word under a root does not change once the root is fixed

`paper/decisions/DR-041-refresh-certificate.md`, section 3. The reader
(`Proofs.Transcript.HashTree.Reader`) is a function of a trace. A Fiat-Shamir transcript fixes a
root when it absorbs it, and the extractor reads the tree from the final trace. This module
compares the reader on a trace `tr₁` and on an extension `tr₁ ++ tr₂`, for a root `rt`.

* `readVec_mono`, `SpongeTree.read_mono`, `SpongeTree.readTree_append_of_eq_some`: a leaf the
  reader returns on `tr₁` it returns on the extension, when the extension has no escape of
  `treeEsc` (`Proofs.Transcript.HashTree.Extract`).
* `SpongeTree.readTree_of_append_eq_some`: a leaf the reader returns on the extension it returns
  on `tr₁`, when also no fresh answer is a child of a known input (`chunkEsc`,
  `Proofs.Transcript.HashTree.Unqueried`) and none after `tr₁` has the digest `rt`. It needs a
  node's children within the rate.
* `SpongeTree.readTree_append_eq`, `SpongeTree.readWord_append_eq`: so the reader, and the word
  with erasures, are the same on `tr₁` and on the extension.
* `SpongeTree.readWord_append_eq_of_opensOn`: a verifying opening whose calls the extension
  holds opens the symbol that the word read on `tr₁` has at its position.
* `rootsEsc`, `stableEsc`, `SpongeTree.card_readWord_append_ne_le`,
  `SpongeTree.readWord_append_ne_le`: over a uniform permutation, an adversary that outputs at
  most `m` roots and then continues changes the word under one of them on at most a
  `(N² + #roots · N)/(|F|^c − 1) + ((arity + 1) N (N − 1) + 2 (arity + m) N)/|F|^d` share of the
  permutations, `N` the queries of both parts.
-/

namespace ProtogaLattice.RoK

namespace OracleComp

variable {T F α : Type*}

/-- A property every path's result has holds of the run on any table. -/
theorem Ensures.run {P : α → Prop} {A : OracleComp T F α} (h : A.Ensures P) (O : T → F) :
    P (A.run O) := by
  induction h with
  | pure h => exact h
  | query _ ih => exact ih _

end OracleComp

namespace HashTree

open Finset Equiv PermQuery

section Mono

variable {F : Type*} [AddCommGroup F] [DecidableEq F] {r c : ℕ}

/-- **Reading one hash is monotone.** A vector `readVec` returns from the pairs `P` it returns
from more pairs `P'`, where chains and digests are unique among `P'`. -/
theorem readVec_mono {roots : Finset (Fin c → F)} {root : Fin c → F} (hroot : root ∈ roots)
    {P P' : List (Block F r c × Block F r c)} (hsub : ∀ p ∈ P, p ∈ P')
    (hu : ChainsUnique roots P') {d n : ℕ} (hdu : DigestsUnique (digestOf d) roots P')
    {g : Fin d → F} {v : Fin n → F} (h : readVec P root d n g = some v) :
    readVec P' root d n g = some v := by
  have hroots : ({root} : Finset (Fin c → F)) ⊆ roots := singleton_subset_iff.mpr hroot
  unfold readVec at h ⊢
  obtain ⟨ys, hys⟩ := List.head?_eq_some_iff.mp h
  have hv : v ∈ (P.filter fun p => digestOf d p.2.1 = g).flatMap fun p =>
      (chainsUpTo P root (Duplex.hashCalls r n d) p.1).map fun ch =>
        decodeVec n (chainBlocks p.1 ch).reverse := by
    rw [hys]
    exact List.mem_cons_self ..
  simp only [List.mem_flatMap, List.mem_filter, List.mem_map, decide_eq_true_eq] at hv
  obtain ⟨p, ⟨hp, hpd⟩, ch, hpch, rfl⟩ := hv
  obtain ⟨hpc, hlen⟩ := mem_chainsUpTo.mp hpch
  have hpc' : BTChain {root} P' p.1 ch := btChain_mono hsub hpc
  have hall : ∀ x ∈ (P'.filter fun p => digestOf d p.2.1 = g).flatMap fun p =>
      (chainsUpTo P' root (Duplex.hashCalls r n d) p.1).map fun ch =>
        decodeVec n (chainBlocks p.1 ch).reverse,
      x = decodeVec n (chainBlocks p.1 ch).reverse := by
    intro x hx
    simp only [List.mem_flatMap, List.mem_filter, List.mem_map, decide_eq_true_eq] at hx
    obtain ⟨p₂, ⟨hp₂, hpd₂⟩, ch₂, hpch₂, rfl⟩ := hx
    have hpc₂ := (mem_chainsUpTo.mp hpch₂).1
    obtain rfl : p₂ = p :=
      hdu p₂ hp₂ p (hsub p hp) ch₂ ch (btChain_roots_mono hroots hpc₂)
        (btChain_roots_mono hroots hpc') (hpd₂.trans hpd.symm)
    rw [hu p₂.1 _ _ (btChain_roots_mono hroots hpc₂) (btChain_roots_mono hroots hpc')]
  have hmem : decodeVec n (chainBlocks p.1 ch).reverse ∈
      (P'.filter fun p => digestOf d p.2.1 = g).flatMap fun p =>
        (chainsUpTo P' root (Duplex.hashCalls r n d) p.1).map fun ch =>
          decodeVec n (chainBlocks p.1 ch).reverse := by
    simp only [List.mem_flatMap, List.mem_filter, List.mem_map, decide_eq_true_eq]
    exact ⟨p, ⟨hsub p hp, hpd⟩, ch, mem_chainsUpTo.mpr ⟨hpc', hlen⟩, rfl⟩
  generalize (P'.filter fun p => digestOf d p.2.1 = g).flatMap (fun p =>
    (chainsUpTo P' root (Duplex.hashCalls r n d) p.1).map fun ch =>
      decodeVec n (chainBlocks p.1 ch).reverse) = l at hall hmem
  cases l with
  | nil => simp at hmem
  | cons x l => simp [hall x (List.mem_cons_self ..)]

namespace SpongeTree

variable (T : SpongeTree F c)

/-- **The reader is monotone.** A leaf the reader returns from the pairs `P` it returns from more
pairs `P'`, where chains and digests are unique among `P'`. -/
theorem read_mono {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) {P P' : List (Block F r c × Block F r c)}
    (hsub : ∀ p ∈ P, p ∈ P') (hu : ChainsUnique roots P')
    (hdu : DigestsUnique (digestOf T.digest) roots P') {leaf : T.Leaf} :
    ∀ (pos : List (Fin T.arity)) (g : T.Digest),
      read (T.readLeaf P) (T.readNode P) g pos = some leaf →
        read (T.readLeaf P') (T.readNode P') g pos = some leaf
  | [], g, h => readVec_mono hleaf hsub hu hdu h
  | i :: pos, g, h => by
    simp only [read, Option.bind_eq_some_iff] at h ⊢
    obtain ⟨kids, hkids, hrest⟩ := h
    simp only [readNode, Option.map_eq_some_iff] at hkids
    obtain ⟨v, hv, rfl⟩ := hkids
    refine ⟨Duplex.unflat v, ?_, read_mono hleaf hnode hsub hu hdu pos _ hrest⟩
    simp only [readNode, Option.map_eq_some_iff]
    exact ⟨v, readVec_mono hnode hsub hu hdu hv, rfl⟩

variable [Fintype F]

/-- **A read leaf stays.** On a trace `tr₁ ++ tr₂` of `σ` with no escape of `treeEsc`, a leaf
the reader returns on `tr₁` it returns on the whole trace. -/
theorem readTree_append_of_eq_some {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) {σ : Perm (Block F r c)}
    {tr₁ tr₂ : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr₁ ++ tr₂, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] (tr₁ ++ tr₂)) {rt : T.Digest}
    {pos : List (Fin T.arity)} {leaf : T.Leaf} (h : T.readTree tr₁ rt pos = some leaf) :
    T.readTree (tr₁ ++ tr₂) rt pos = some leaf := by
  have hu : ChainsUnique roots (known [] (tr₁ ++ tr₂)) :=
    chainsUnique_known htr (by simp [Agrees]) chainsUnique_nil fun h =>
      hE (traceEscapes_mono (fun _ _ => subset_union_left) h)
  have hdu : DigestsUnique (digestOf T.digest) roots (known [] (tr₁ ++ tr₂)) :=
    digestsUnique_known (fun _ _ => subset_union_left) (fun _ _ => subset_union_right) htr
      (by simp [Agrees]) digestsUnique_nil hE
  exact T.read_mono hleaf hnode (fun _ hp => mem_known_append hp) hu hdu pos rt h

end SpongeTree

end Mono

section Restrict

variable {R C : Type*}

/-- The state a chain to `s` starts from: `s` itself, or the oldest pair's input. -/
def chainBase : R × C → List ((R × C) × (R × C)) → R × C
  | s, [] => s
  | _, p :: ch => chainBase p.1 ch

/-- A chain's base is its end or the input of one of its pairs. -/
theorem chainBase_eq_or_mem :
    ∀ (ch : List ((R × C) × (R × C))) (s : R × C),
      chainBase s ch = s ∨ ∃ q ∈ ch, chainBase s ch = q.1
  | [], _ => Or.inl rfl
  | p :: ch, _ => by
    rcases chainBase_eq_or_mem ch p.1 with h | ⟨q, hq, h⟩
    · exact Or.inr ⟨p, List.mem_cons_self .., h⟩
    · exact Or.inr ⟨q, List.mem_cons_of_mem _ hq, h⟩

/-- The oldest block of a chain is its base's rate. -/
theorem reverse_chainBlocks [Sub R] :
    ∀ (ch : List ((R × C) × (R × C))) (s : R × C),
      ∃ rest, (chainBlocks s ch).reverse = (chainBase s ch).1 :: rest
  | [], s => ⟨[], rfl⟩
  | p :: ch, s => by
    obtain ⟨rest, h⟩ := reverse_chainBlocks ch p.1
    exact ⟨rest ++ [s.1 - p.2.1], by simp [chainBlocks, chainBase, h]⟩

theorem mem_of_btChain {roots : Finset C} {P : List ((R × C) × (R × C))} :
    ∀ {ch : List ((R × C) × (R × C))} {s : R × C}, BTChain roots P s ch → ∀ q ∈ ch, q ∈ P
  | [], _, _, _, hq => absurd hq List.not_mem_nil
  | _ :: _, _, ⟨hp, _, hrest⟩, q, hq => by
    rcases List.mem_cons.mp hq with rfl | hq
    · exact hp
    · exact mem_of_btChain hrest q hq

/-- A chain among `P` to a state whose capacity an input of `P₁` has is a chain among `P₁`, when
every pair of `P` whose input has a chain is in `P₁` or has an output capacity that no input of
`P₁` has. -/
theorem btChain_restrict {roots roots' : Finset C} (hroots : roots' ⊆ roots)
    {P P₁ : List ((R × C) × (R × C))}
    (hlate : ∀ p ∈ P, (∃ ch, BTChain roots P p.1 ch) → p ∈ P₁ ∨ ∀ q ∈ P₁, q.1.2 ≠ p.2.2) :
    ∀ (ch : List ((R × C) × (R × C))) (s : R × C), (∃ q ∈ P₁, q.1.2 = s.2) →
      BTChain roots' P s ch → BTChain roots' P₁ s ch
  | [], _, _, h => h
  | q :: ch, s, ⟨q₀, hq₀, hcap⟩, ⟨hq, hqs, hrest⟩ => by
    rcases hlate q hq ⟨ch, btChain_roots_mono hroots hrest⟩ with hq₁ | hne
    · exact ⟨hq₁, hqs, btChain_restrict hroots hlate ch q.1 ⟨q, hq₁, rfl⟩ hrest⟩
    · exact absurd (hcap.trans hqs.symm) (hne q₀ hq₀)

end Restrict

section ReadBack

variable {F : Type*} {r c : ℕ}

/-- The children of a node within the rate are the chunks of the oldest block. -/
theorem unflat_decodeVec_cons [Zero F] {a d : ℕ} (har : a * d ≤ r) (x : Fin r → F)
    (rest : List (Fin r → F)) (i : Fin a) :
    Duplex.unflat (decodeVec (a * d) (x :: rest)) i = chunkOf d x i := by
  funext j
  have hlt : (j : ℕ) + d * i < r := by
    have := (finProdFinEquiv (i, j)).isLt
    simp only [finProdFinEquiv_apply_val] at this
    omega
  simp only [Duplex.unflat, decodeVec, chunkOf, List.flatMap_cons, finProdFinEquiv_apply_val]
  rw [List.getD_append _ _ _ _ (by simpa using hlt)]

variable [AddCommGroup F] [DecidableEq F]

/-- **Reading one hash back.** Let `readVec` return `v` at the digest `g` from pairs `P`, where
chains and digests are unique, and let `P₁` be some of them. If every pair of `P` whose input
has a chain and whose output has the digest `g` is in `P₁`, and every pair of `P` whose input has
a chain is in `P₁` or has an output capacity that no input of `P₁` has, then `readVec` returns
`v` from `P₁`, and `v` is decoded from blocks whose oldest is the rate of an input of `P₁`. -/
theorem readVec_restrict {roots : Finset (Fin c → F)} {root : Fin c → F} (hroot : root ∈ roots)
    {P P₁ : List (Block F r c × Block F r c)} (hsub : ∀ p ∈ P₁, p ∈ P)
    (hu : ChainsUnique roots P) {d n : ℕ} (hdu : DigestsUnique (digestOf d) roots P)
    (hlate : ∀ p ∈ P, (∃ ch, BTChain roots P p.1 ch) → p ∈ P₁ ∨ ∀ q ∈ P₁, q.1.2 ≠ p.2.2)
    {g : Fin d → F}
    (hg : ∀ p ∈ P, (∃ ch, BTChain roots P p.1 ch) → digestOf d p.2.1 = g → p ∈ P₁)
    {v : Fin n → F} (h : readVec P root d n g = some v) :
    readVec P₁ root d n g = some v ∧
      ∃ q ∈ P₁, ∃ rest, v = decodeVec n (q.1.1 :: rest) := by
  have hroots : ({root} : Finset (Fin c → F)) ⊆ roots := singleton_subset_iff.mpr hroot
  have h' := h
  unfold readVec at h'
  obtain ⟨ys, hys⟩ := List.head?_eq_some_iff.mp h'
  have hv : v ∈ (P.filter fun p => digestOf d p.2.1 = g).flatMap fun p =>
      (chainsUpTo P root (Duplex.hashCalls r n d) p.1).map fun ch =>
        decodeVec n (chainBlocks p.1 ch).reverse := by
    rw [hys]
    exact List.mem_cons_self ..
  simp only [List.mem_flatMap, List.mem_filter, List.mem_map, decide_eq_true_eq] at hv
  obtain ⟨p, ⟨hp, hpd⟩, ch, hpch, rfl⟩ := hv
  obtain ⟨hpc, hlen⟩ := mem_chainsUpTo.mp hpch
  have hp₁ : p ∈ P₁ := hg p hp ⟨ch, btChain_roots_mono hroots hpc⟩ hpd
  have hpc₁ : BTChain {root} P₁ p.1 ch :=
    btChain_restrict hroots hlate ch p.1 ⟨p, hp₁, rfl⟩ hpc
  have hmem : decodeVec n (chainBlocks p.1 ch).reverse ∈
      (P₁.filter fun p => digestOf d p.2.1 = g).flatMap fun p =>
        (chainsUpTo P₁ root (Duplex.hashCalls r n d) p.1).map fun ch =>
          decodeVec n (chainBlocks p.1 ch).reverse := by
    simp only [List.mem_flatMap, List.mem_filter, List.mem_map, decide_eq_true_eq]
    exact ⟨p, ⟨hp₁, hpd⟩, ch, mem_chainsUpTo.mpr ⟨hpc₁, hlen⟩, rfl⟩
  obtain ⟨x, hx⟩ : ∃ x, readVec P₁ root d n g = some x := by
    unfold readVec
    exact Option.isSome_iff_exists.mp (List.isSome_head?.mpr (List.ne_nil_of_mem hmem))
  have hxv := readVec_mono hroot hsub hu hdu hx
  rw [h] at hxv
  obtain rfl := Option.some.inj hxv
  refine ⟨hx, ?_⟩
  obtain ⟨rest, hrev⟩ := reverse_chainBlocks ch p.1
  rcases chainBase_eq_or_mem ch p.1 with hb | ⟨q, hq, hb⟩
  · exact ⟨p, hp₁, rest, by rw [hrev, hb]⟩
  · exact ⟨q, mem_of_btChain hpc₁ q hq, rest, by rw [hrev, hb]⟩

namespace SpongeTree

variable (T : SpongeTree F c)

/-- **Reading a leaf back.** Let the reader return a leaf under the digest `g` from pairs `P`,
where chains and digests are unique, let `P₁` be some of them, and let a node's children be
within the rate. If every pair of `P` whose input has a chain is in `P₁`, or has an output
capacity that no input of `P₁` has and an output digest that is no child of an input of `P₁`,
and every such pair whose output has the digest `g` is in `P₁`, the reader returns the leaf from
`P₁`. -/
theorem read_restrict {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (har : T.arity * T.digest ≤ r)
    {P P₁ : List (Block F r c × Block F r c)} (hsub : ∀ p ∈ P₁, p ∈ P)
    (hu : ChainsUnique roots P) (hdu : DigestsUnique (digestOf T.digest) roots P)
    (hlate : ∀ p ∈ P, (∃ ch, BTChain roots P p.1 ch) → p ∈ P₁ ∨
      ((∀ q ∈ P₁, q.1.2 ≠ p.2.2) ∧
        ∀ q ∈ P₁, ∀ i < T.arity, chunkOf T.digest q.1.1 i ≠ digestOf T.digest p.2.1))
    {leaf : T.Leaf} :
    ∀ (pos : List (Fin T.arity)) (g : T.Digest),
      (∀ p ∈ P, (∃ ch, BTChain roots P p.1 ch) → digestOf T.digest p.2.1 = g → p ∈ P₁) →
      read (T.readLeaf P) (T.readNode P) g pos = some leaf →
        read (T.readLeaf P₁) (T.readNode P₁) g pos = some leaf
  | [], g, hg, h =>
    (readVec_restrict hleaf hsub hu hdu (fun p hp hch => (hlate p hp hch).imp id And.left) hg
      h).1
  | i :: pos, g, hg, h => by
    simp only [read, Option.bind_eq_some_iff] at h ⊢
    obtain ⟨kids, hkids, hrest⟩ := h
    simp only [readNode, Option.map_eq_some_iff] at hkids
    obtain ⟨v, hv, rfl⟩ := hkids
    obtain ⟨hv₁, q, hq, rest, rfl⟩ := readVec_restrict hnode hsub hu hdu
      (fun p hp hch => (hlate p hp hch).imp id And.left) hg hv
    refine ⟨_, ?_, read_restrict hleaf hnode har hsub hu hdu hlate pos _ (fun p hp hch hpd => ?_)
      hrest⟩
    · simp only [readNode, Option.map_eq_some_iff]
      exact ⟨_, hv₁, rfl⟩
    · rcases hlate p hp hch with hp₁ | ⟨-, hchunk⟩
      · exact hp₁
      · rw [unflat_decodeVec_cons har] at hpd
        exact absurd hpd.symm (hchunk q hq i i.isLt)

variable [Fintype F]

/-- **A leaf read late was there.** Let `tr₁ ++ tr₂` be a trace of forward and backward queries
to `σ`, for a tree whose nodes' children are within the rate. If on the whole trace no fresh
answer has a known capacity, a known output's digest or a child of a known input, and after `tr₁`
none has the digest `rt`, a leaf the reader returns under `rt` on the whole trace it returns on
`tr₁`. -/
theorem readTree_of_append_eq_some {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (har : T.arity * T.digest ≤ r) {σ : Perm (Block F r c)}
    {tr₁ tr₂ : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr₁ ++ tr₂, e.2 = answer σ e.1)
    {esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c)}
    (hcapE : ∀ h t, capEsc roots h t ⊆ esc h t)
    (hdigE : ∀ h t, digEsc (digestOf T.digest) h t ⊆ esc h t)
    (hchE : ∀ h t, chunkEsc T.arity T.digest h t ⊆ esc h t) {rt : T.Digest}
    (htgt : ∀ h', (∀ q ∈ known [] tr₁, q ∈ h') → Agrees σ h' → ∀ t,
      (univ.filter fun s : Block F r c => digestOf T.digest s.1 = rt) ⊆ esc h' t)
    (hE : ¬ TraceEscapes esc [] (tr₁ ++ tr₂)) {pos : List (Fin T.arity)} {leaf : T.Leaf}
    (h : T.readTree (tr₁ ++ tr₂) rt pos = some leaf) : T.readTree tr₁ rt pos = some leaf := by
  have hu : ChainsUnique roots (known [] (tr₁ ++ tr₂)) :=
    chainsUnique_known htr (by simp [Agrees]) chainsUnique_nil fun h =>
      hE (traceEscapes_mono hcapE h)
  have hdu : DigestsUnique (digestOf T.digest) roots (known [] (tr₁ ++ tr₂)) :=
    digestsUnique_known hcapE hdigE htr (by simp [Agrees]) digestsUnique_nil hE
  refine T.read_restrict hleaf hnode har (fun _ hp => mem_known_append hp) hu hdu
    (fun p hp hch => ?_) pos rt (fun p hp hch hpd => ?_) h
  · obtain ⟨ch, hch⟩ := hch
    rcases mem_or_fresh_of_btChain hcapE htr hE hp hch with hp₁ | ⟨h', hsub, hag, hout⟩
    · exact Or.inl hp₁
    · refine Or.inr ⟨fun q hq hqe => ?_, fun q hq i hi hqe => ?_⟩
      · have hc : p.2.2 ∉ knownCaps roots h' (.inl p.1) := fun hm =>
          hout (hcapE h' _ (by simp [capEsc, hm]))
        exact ((not_mem_knownCaps hag hc).2.2 q (hsub q hq)).1 hqe
      · refine hout (hchE h' _ ?_)
        simp only [chunkEsc, mem_filter, mem_univ, true_and, mem_biUnion, mem_insert, mem_image,
          mem_range]
        exact ⟨q.1, Or.inr (lookup_of_mem hag (hsub q hq)).1, i, hi, hqe⟩
  · obtain ⟨ch, hch⟩ := hch
    rcases mem_or_fresh_of_btChain hcapE htr hE hp hch with hp₁ | ⟨h', hsub, hag, hout⟩
    · exact hp₁
    · exact absurd (htgt h' hsub hag _ (by simp [hpd])) hout

/-- **The reader is stable.** On such a trace the reader under `rt` is the same on `tr₁` and on
`tr₁ ++ tr₂`, at every position. -/
theorem readTree_append_eq {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (har : T.arity * T.digest ≤ r) {σ : Perm (Block F r c)}
    {tr₁ tr₂ : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr₁ ++ tr₂, e.2 = answer σ e.1)
    {esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c)}
    (hcapE : ∀ h t, capEsc roots h t ⊆ esc h t)
    (hdigE : ∀ h t, digEsc (digestOf T.digest) h t ⊆ esc h t)
    (hchE : ∀ h t, chunkEsc T.arity T.digest h t ⊆ esc h t) {rt : T.Digest}
    (htgt : ∀ h', (∀ q ∈ known [] tr₁, q ∈ h') → Agrees σ h' → ∀ t,
      (univ.filter fun s : Block F r c => digestOf T.digest s.1 = rt) ⊆ esc h' t)
    (hE : ¬ TraceEscapes esc [] (tr₁ ++ tr₂)) (pos : List (Fin T.arity)) :
    T.readTree (tr₁ ++ tr₂) rt pos = T.readTree tr₁ rt pos := by
  have hE' : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] (tr₁ ++ tr₂) := fun h =>
    hE (traceEscapes_mono (fun h t => union_subset (hcapE h t) (hdigE h t)) h)
  cases h₁ : T.readTree tr₁ rt pos with
  | some leaf => exact T.readTree_append_of_eq_some hleaf hnode htr hE' h₁
  | none =>
    cases h₂ : T.readTree (tr₁ ++ tr₂) rt pos with
    | none => rfl
    | some leaf =>
      rw [T.readTree_of_append_eq_some hleaf hnode har htr hcapE hdigE hchE htgt hE h₂] at h₁
      exact absurd h₁ (by simp)

/-- **The read word is stable.** On such a trace the word with erasures under `rt` is the same
on `tr₁` and on `tr₁ ++ tr₂`. -/
theorem readWord_append_eq {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (har : T.arity * T.digest ≤ r) {σ : Perm (Block F r c)}
    {tr₁ tr₂ : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr₁ ++ tr₂, e.2 = answer σ e.1)
    {esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c)}
    (hcapE : ∀ h t, capEsc roots h t ⊆ esc h t)
    (hdigE : ∀ h t, digEsc (digestOf T.digest) h t ⊆ esc h t)
    (hchE : ∀ h t, chunkEsc T.arity T.digest h t ⊆ esc h t) {rt : T.Digest}
    (htgt : ∀ h', (∀ q ∈ known [] tr₁, q ∈ h') → Agrees σ h' → ∀ t,
      (univ.filter fun s : Block F r c => digestOf T.digest s.1 = rt) ⊆ esc h' t)
    (hE : ¬ TraceEscapes esc [] (tr₁ ++ tr₂)) (n h : ℕ) :
    T.readWord n h (tr₁ ++ tr₂) rt = T.readWord n h tr₁ rt :=
  funext fun _ => T.readTree_append_eq hleaf hnode har htr hcapE hdigE hchE htgt hE _

/-- **A later opening opens the word read at the root.** On such a trace, a symbol with a
verifying opening against `rt` whose calls the whole trace holds is the symbol that the word
read on `tr₁` has at that position. -/
theorem readWord_append_eq_of_opensOn {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (har : T.arity * T.digest ≤ r) {σ : Perm (Block F r c)}
    {tr₁ tr₂ : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr₁ ++ tr₂, e.2 = answer σ e.1)
    {esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c)}
    (hcapE : ∀ h t, capEsc roots h t ⊆ esc h t)
    (hdigE : ∀ h t, digEsc (digestOf T.digest) h t ⊆ esc h t)
    (hchE : ∀ h t, chunkEsc T.arity T.digest h t ⊆ esc h t) {rt : T.Digest}
    (htgt : ∀ h', (∀ q ∈ known [] tr₁, q ∈ h') → Agrees σ h' → ∀ t,
      (univ.filter fun s : Block F r c => digestOf T.digest s.1 = rt) ⊆ esc h' t)
    (hE : ¬ TraceEscapes esc [] (tr₁ ++ tr₂)) {n h : ℕ} {j : Fin n} {leaf : T.Leaf}
    (hopen : T.OpensOn σ (tr₁ ++ tr₂) h rt j leaf) : T.readWord n h tr₁ rt j = some leaf := by
  have hE' : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] (tr₁ ++ tr₂) := fun h =>
    hE (traceEscapes_mono (fun h t => union_subset (hcapE h t) (hdigE h t)) h)
  rw [← T.readWord_append_eq hleaf hnode har htr hcapE hdigE hchE htgt hE n h]
  exact T.readWord_eq_of_opensOn hleaf hnode hd hdr htr hE' hopen

end SpongeTree

end ReadBack

end HashTree

end ProtogaLattice.RoK
