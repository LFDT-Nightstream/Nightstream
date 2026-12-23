import ProtogaLattice.Proofs.Transcript.HashTree.Game

/-!
# The reader on the adversary's queries alone

`SpongeTree.card_readTree_ne_le` (`Proofs.Transcript.HashTree.Game`) runs the reader on the
adversary's queries and the check's calls. The extractor of
`paper/decisions/DR-041-refresh-certificate.md`, section 3, sees the adversary's queries only.
Here the reader runs on those, and a verifying path whose calls the adversary did not all make is
counted with the paths that open another leaf. Two more events make such a path unlikely:

* a fresh answer whose digest is a child in the rate of a known input or of the query, `chunkEsc`:
  a node hashed before one of its children;
* a fresh answer whose digest is the root the adversary outputs, `tgtEsc`: a root never hashed.

The second depends on the adversary's output, and an escape set (`PermEscapes`,
`Proofs.Transcript.Duplex.PermOracle`) sees only the known pairs and the query. Pairs that hold
the adversary's queries fix its output: `run_answerFrom` replays it from them.

* `answerFrom h`, `run_answerFrom`: a computation answered from pairs that hold its queries on
  `σ` returns what it returns on `σ`.
* `mem_or_fresh_of_forward`: a pair of forward queries after known pairs is among them, or its
  answer was fresh and outside its escape set.
* `follows_mem`, `SpongeTree.pathDigestM_trace_subset`: with no late answer of a known input's
  capacity, of a known input's child or of the path's digest, known pairs hold every call of the
  path. It needs a node's children within the rate, `arity · digest ≤ r`, so that a node is one
  call whose rate shows them.
* `SpongeTree.readTree_eq_of_verifiesOn_adversary`: the deterministic form, and
  `SpongeTree.card_readTree_adversary_ne_le`: over a uniform permutation, the path verifies and
  the reader, on the adversary's queries, returns another leaf or none on at most a
  `∑_{k < Q + verifyCalls} ((2k + 1 + #roots) |R| + (k + (k + 1) arity + 1) φ) / (|R||C| − k)`
  share of the permutations.
-/

namespace ProtogaLattice.RoK

open Finset Equiv PermQuery

section Replay

variable {S α : Type*}

namespace PermQuery

/-- The state a query names: its input forwards, its output backwards. -/
def point : PermQuery S → S
  | .inl x => x
  | .inr y => y

end PermQuery

/-- A query whose revealed pair the pairs hold is one they answer. -/
theorem known_of_reveal_mem {h : List (S × S)} {t : PermQuery S} {u : S}
    (hm : reveal t u ∈ h) : Known h t := by
  cases t with
  | inl x => exact List.mem_map.mpr ⟨_, hm, rfl⟩
  | inr y => exact List.mem_map.mpr ⟨_, hm, rfl⟩

variable [DecidableEq S]

/-- The input that `h` gives the output `z`, the first match; `z` itself if there is none. -/
def lookupInv (h : List (S × S)) (z : S) : S := ((h.find? fun p => p.2 = z).map Prod.fst).getD z

/-- A query answered from the pairs `h`. -/
def answerFrom (h : List (S × S)) : PermQuery S → S
  | .inl x => lookup h x
  | .inr y => lookupInv h y

/-- Pairs that agree with `σ` answer the queries they know as `σ` does. -/
theorem answerFrom_eq {σ : Perm S} {h : List (S × S)} (hh : Agrees σ h) {t : PermQuery S}
    (ht : Known h t) : answerFrom h t = answer σ t := by
  cases t with
  | inl x =>
    have hx : x ∈ dom h := List.mem_toFinset.mpr ht
    exact ((agrees_iff_eqOn hh σ).mp hh x hx).symm
  | inr y =>
    obtain ⟨p₀, hp₀, hy⟩ := List.mem_map.mp ht
    obtain ⟨p, hp⟩ : ∃ p, h.find? (fun p => p.2 = y) = some p :=
      Option.isSome_iff_exists.mp (List.find?_isSome.mpr ⟨p₀, hp₀, by simpa using hy⟩)
    have hpy : p.2 = y := by simpa using List.find?_some hp
    have hpσ : σ p.1 = p.2 := hh p (List.mem_of_find?_eq_some hp)
    simp only [answerFrom, lookupInv, hp, Option.map_some, Option.getD_some, answer]
    rw [eq_comm, Equiv.symm_apply_eq, hpσ, hpy]

/-- **Replay.** A computation answered from pairs that agree with `σ` and hold every query of its
run on `σ` returns what that run returns. -/
theorem run_answerFrom {σ : Perm S} {h : List (S × S)} (hh : Agrees σ h) :
    ∀ A : OracleComp (PermQuery S) S α,
      (∀ e ∈ A.trace (answer σ), reveal e.1 e.2 ∈ h) → A.run (answerFrom h) = A.run (answer σ)
  | .pure _, _ => rfl
  | .query t k, hA => by
    have ht : Known h t := known_of_reveal_mem (hA (t, answer σ t) (List.mem_cons_self ..))
    show (k (answerFrom h t)).run (answerFrom h) = (k (answer σ t)).run (answer σ)
    rw [answerFrom_eq hh ht]
    exact run_answerFrom hh _ fun e he => hA e (List.mem_cons_of_mem _ he)

/-- A pair of forward queries to `σ` after the pairs `h`, on a trace with no escape, is in `h`, or
its answer was outside its escape set at pairs that extend `h`. -/
theorem mem_or_fresh_of_forward {σ : Perm S} {esc : List (S × S) → PermQuery S → Finset S} :
    ∀ {h : List (S × S)} {tr : List (S × S)}, (∀ e ∈ tr, e.2 = σ e.1) → Agrees σ h →
      ¬ TraceEscapes esc h (tr.map fun e => (.inl e.1, e.2)) →
        ∀ p ∈ tr, p ∈ h ∨ ∃ h', (∀ q ∈ h, q ∈ h') ∧ Agrees σ h' ∧ p.2 ∉ esc h' (.inl p.1)
  | _, [], _, _, _, _, hp => absurd hp List.not_mem_nil
  | h, e :: tr, htr, hh, hE, p, hp => by
    simp only [List.map_cons, TraceEscapes, not_or] at hE
    have he : e.2 = σ e.1 := htr e (List.mem_cons_self ..)
    have hhead : e ∈ h ∨ ∃ h', (∀ q ∈ h, q ∈ h') ∧ Agrees σ h' ∧ e.2 ∉ esc h' (.inl e.1) := by
      by_cases hk : Known h (.inl e.1)
      · have hm := reveal_mem_of_known hh hk
        rw [show reveal (.inl e.1) (answer σ (.inl e.1)) = e from Prod.ext rfl he.symm] at hm
        exact Or.inl hm
      · exact Or.inr ⟨h, fun _ hq => hq, hh, fun hm => hE.1 ⟨hk, hm⟩⟩
    rcases List.mem_cons.mp hp with rfl | hp
    · exact hhead
    · have hh' : Agrees σ (reveal (.inl e.1) e.2 :: h) := agrees_reveal_cons.mpr ⟨hh, he.symm⟩
      rcases mem_or_fresh_of_forward (fun e' he' => htr e' (List.mem_cons_of_mem _ he')) hh' hE.2
        p hp with hmem | ⟨h', hsub, hag, hf⟩
      · rcases List.mem_cons.mp hmem with hpe | hmem
        · rw [show p = e from hpe]
          exact hhead
        · exact Or.inl hmem
      · exact Or.inr ⟨h', fun q hq => hsub q (List.mem_cons_of_mem _ hq), hag, hf⟩

end Replay

namespace HashTree

section Escapes

variable {F : Type*} {r c : ℕ}

/-- The `i`-th run of `d` elements of a rate, zero past its end: a node's `i`-th child. -/
def chunkOf [Zero F] (d : ℕ) (x : Fin r → F) (i : ℕ) : Fin d → F :=
  fun j => (List.ofFn x).getD (j + d * i) 0

variable [Fintype F] [DecidableEq F] [Zero F]

/-- The escape sets of a node hashed before its child: the states whose digest is one of the
first `a` children in the rate of a known input or of the query. -/
def chunkEsc (a d : ℕ) (h : List (Block F r c × Block F r c)) (t : PermQuery (Block F r c)) :
    Finset (Block F r c) :=
  univ.filter fun s => digestOf d s.1 ∈
    (insert t.point (dom h)).biUnion fun x => (range a).image fun i => chunkOf d x.1 i

/-- The escape sets of a guessed digest: the states whose digest is the one `tgt` reads off the
known pairs. -/
def tgtEsc (d : ℕ) (tgt : List (Block F r c × Block F r c) → Fin d → F)
    (h : List (Block F r c × Block F r c)) (_t : PermQuery (Block F r c)) :
    Finset (Block F r c) :=
  univ.filter fun s => digestOf d s.1 = tgt h

/-- The escape sets of the four events that let a path verify while the reader, on the
adversary's queries, misses its leaf. -/
def openEsc (roots : Finset (Fin c → F)) (a d : ℕ)
    (tgt : List (Block F r c × Block F r c) → Fin d → F) (h : List (Block F r c × Block F r c))
    (t : PermQuery (Block F r c)) : Finset (Block F r c) :=
  treeEsc roots (digestOf d) h t ∪ chunkEsc a d h t ∪ tgtEsc d tgt h t

theorem card_chunkEsc_le (a : ℕ) {d : ℕ} {φ : ℕ}
    (hφ : ∀ g, #{s : Block F r c | digestOf d s.1 = g} ≤ φ)
    (h : List (Block F r c × Block F r c)) (t : PermQuery (Block F r c)) :
    #(chunkEsc a d h t) ≤ (#(dom h) + 1) * a * φ := by
  refine (card_filter_dig_mem_le (digestOf d) hφ _).trans (Nat.mul_le_mul_right _ ?_)
  calc _ ≤ ∑ x ∈ insert t.point (dom h), #((range a).image fun i => chunkOf d x.1 i) :=
        card_biUnion_le
    _ ≤ ∑ _x ∈ insert t.point (dom h), a :=
        sum_le_sum fun x _ => card_image_le.trans (card_range a).le
    _ = #(insert t.point (dom h)) * a := by rw [sum_const, smul_eq_mul]
    _ ≤ (#(dom h) + 1) * a := Nat.mul_le_mul_right _ (card_insert_le _ _)

theorem card_openEsc_le (roots : Finset (Fin c → F)) (a : ℕ) {d : ℕ} {φ : ℕ}
    (hφ : ∀ g, #{s : Block F r c | digestOf d s.1 = g} ≤ φ)
    (tgt : List (Block F r c × Block F r c) → Fin d → F)
    (h : List (Block F r c × Block F r c)) (t : PermQuery (Block F r c)) :
    #(openEsc roots a d tgt h t) ≤ (2 * #(dom h) + 1 + #roots) * Fintype.card (Fin r → F) +
      (#(dom h) + (#(dom h) + 1) * a + 1) * φ := by
  have h₁ := card_treeEsc_le roots (digestOf d) hφ h t
  have h₂ := card_chunkEsc_le a hφ h t
  have h₃ : #(tgtEsc d tgt h t) ≤ φ := hφ (tgt h)
  calc #(openEsc roots a d tgt h t)
      ≤ #(treeEsc roots (digestOf d) h t) + #(chunkEsc a d h t) + #(tgtEsc d tgt h t) :=
        (card_union_le _ _).trans (Nat.add_le_add_right (card_union_le _ _) _)
    _ ≤ ((2 * #(dom h) + 1 + #roots) * Fintype.card (Fin r → F) + #(dom h) * φ) +
          (#(dom h) + 1) * a * φ + φ := Nat.add_le_add (Nat.add_le_add h₁ h₂) h₃
    _ = _ := by ring

end Escapes

section Descent

variable {F : Type*} {r c : ℕ} {O : Block F r c → Block F r c}
  {P₀ : List (Block F r c × Block F r c)}

/-- Calls that follow blocks to a state whose capacity a known input has are all known, when no
call outside the known pairs answers with a known input's capacity. The base's capacity is then
a known input's too. -/
theorem follows_mem [Add F] {s : Block F r c} :
    ∀ {base : Block F r c} {ds : List (Fin r → F)} {tr : List (Block F r c × Block F r c)},
      Duplex.Follows O base ds tr s →
      (∀ p ∈ tr, p ∉ P₀ → ∀ q ∈ P₀, q.1.2 ≠ p.2.2) → (∃ q ∈ P₀, q.1.2 = s.2) →
        (∀ p ∈ tr, p ∈ P₀) ∧ ∃ q ∈ P₀, q.1.2 = base.2
  | _, [], [], hf, _, _ => hf.elim
  | _, _ :: _ :: _, [], hf, _, _ => hf.elim
  | _, [_], [], hf, _, ⟨q, hq, hqs⟩ =>
    ⟨fun _ hp => absurd hp List.not_mem_nil, q, hq, by rw [hqs, hf]⟩
  | _, [], _ :: _, hf, _, _ => hf.elim
  | _, _ :: _, (q, o) :: _, ⟨hq, _, hf⟩, hcap, hs => by
    obtain ⟨hall, q', hq', hq'o⟩ :=
      follows_mem hf (fun p hp => hcap p (List.mem_cons_of_mem _ hp)) hs
    have hmem : (q, o) ∈ P₀ := by
      by_contra hn
      exact hcap (q, o) (List.mem_cons_self ..) hn q' hq' hq'o
    refine ⟨fun p hp => ?_, (q, o), hmem, by rw [hq]⟩
    rcases List.mem_cons.mp hp with rfl | hp
    · exact hmem
    · exact hall p hp

/-- Known pairs hold every call of a hash, when no call outside them answers with a known
input's capacity or with the hash's digest. -/
theorem hashVec_trace_subset [AddMonoid F] {root : Fin c → F} {n : ℕ} (v : Fin n → F) {d : ℕ}
    (hd : 0 < d) (hdr : d ≤ r)
    (hcap : ∀ p ∈ (Duplex.hashVec d root v).trace O, p ∉ P₀ → ∀ q ∈ P₀, q.1.2 ≠ p.2.2)
    (hfin : ∀ p ∈ (Duplex.hashVec d root v).trace O, p ∉ P₀ →
      digestOf d p.2.1 ≠ (Duplex.hashVec d root v).run O) :
    ∀ p ∈ (Duplex.hashVec d root v).trace O, p ∈ P₀ := by
  obtain ⟨tr₁, q, B, htr, hrun, hf, -, -⟩ := hashVec_anatomy O root v hd hdr
  rw [htr] at hcap hfin ⊢
  have hq : (q, O q) ∈ P₀ := by
    by_contra hn
    exact hfin _ (by simp) hn hrun.symm
  have h₁ := (follows_mem hf (fun p hp => hcap p (by simp [hp])) ⟨_, hq, rfl⟩).1
  intro p hp
  rcases List.mem_append.mp hp with hp | hp
  · exact h₁ p hp
  · rw [List.mem_singleton.mp hp]
    exact hq

end Descent

namespace SpongeTree

variable {F : Type*} [AddCommGroup F] {r c : ℕ} (T : SpongeTree F c)

/-- A node within the rate is one call, at its children. -/
theorem nodeHash_anatomy (O : Block F r c → Block F r c) (hd : 0 < T.digest)
    (hdr : T.digest ≤ r) (har : T.arity * T.digest ≤ r) (kids : Fin T.arity → T.Digest) :
    ∃ q : Block F r c, (T.nodeHash kids).trace O = [(q, O q)] ∧
      (T.nodeHash kids).run O = digestOf T.digest (O q).1 ∧
      ∀ i : Fin T.arity, chunkOf T.digest q.1 i = kids i := by
  obtain ⟨tr₁, q, B, htr, hrun, hf, hdec, hone⟩ :=
    hashVec_anatomy O T.nodeRoot (Duplex.flat kids) hd hdr
  obtain rfl := hone har
  refine ⟨q, htr, hrun, fun i => ?_⟩
  match B, hf with
  | [b], hf =>
    funext j
    have hj := congrFun hdec (finProdFinEquiv (i, j))
    have hq : q.1 = b := by rw [hf]; exact zero_add b
    simpa [decodeVec, Duplex.flat, chunkOf, hq] using hj

/-- **The path's calls are known.** With a node's children within the rate, known pairs hold every
call of a path, when no call outside them answers with a known input's capacity, with a child of
a known input, or with the path's digest. -/
theorem pathDigestM_trace_subset {O : Block F r c → Block F r c}
    {P₀ : List (Block F r c × Block F r c)} (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (har : T.arity * T.digest ≤ r) (leaf : T.Leaf) :
    ∀ path : List (Step T.Digest T.arity),
      (∀ p ∈ (T.pathDigestM leaf path).trace O, p ∉ P₀ → ∀ q ∈ P₀, q.1.2 ≠ p.2.2) →
      (∀ p ∈ (T.pathDigestM leaf path).trace O, p ∉ P₀ → ∀ q ∈ P₀, ∀ i < T.arity,
        chunkOf T.digest q.1.1 i ≠ digestOf T.digest p.2.1) →
      (∀ p ∈ (T.pathDigestM leaf path).trace O, p ∉ P₀ →
        digestOf T.digest p.2.1 ≠ (T.pathDigestM leaf path).run O) →
      ∀ p ∈ (T.pathDigestM leaf path).trace O, p ∈ P₀
  | [], hcap, _, hfin => hashVec_trace_subset leaf hd hdr hcap hfin
  | (i, kids) :: path, hcap, hch, hfin => by
    simp only [pathDigestM, OracleComp.bind_eq, OracleComp.trace_bind, OracleComp.run_bind]
      at hcap hch hfin ⊢
    obtain ⟨q, htr, hrun, hkids⟩ := T.nodeHash_anatomy O hd hdr har
      (Function.update kids i ((T.pathDigestM leaf path).run O))
    rw [htr] at hcap hch hfin ⊢
    have hq : (q, O q) ∈ P₀ := by
      by_contra hn
      exact hfin _ (by simp) hn hrun.symm
    have hsub := pathDigestM_trace_subset hd hdr har leaf path
      (fun p hp => hcap p (List.mem_append_left _ hp))
      (fun p hp => hch p (List.mem_append_left _ hp))
      (fun p hp hn he => hch p (List.mem_append_left _ hp) hn (q, O q) hq i i.isLt (by
        rw [hkids i, Function.update_self, he]))
    intro p hp
    rcases List.mem_append.mp hp with hp | hp
    · exact hsub p hp
    · rw [List.mem_singleton.mp hp]
      exact hq

variable [DecidableEq F] [Fintype F]

/-- **Extraction on the adversary's queries, deterministic form.** Let `trA` be a trace of
forward and backward queries to `σ`, followed by the calls of a path that verifies against `rt`.
If on the whole no fresh answer has a known capacity, a known output's digest, or a child of a
known input, and after `trA` none has the digest `rt`, the reader on `trA` alone returns the
path's leaf at its position. -/
theorem readTree_eq_of_verifiesOn_adversary {roots : Finset (Fin c → F)}
    (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest)
    (hdr : T.digest ≤ r) (har : T.arity * T.digest ≤ r) {σ : Perm (Block F r c)}
    {trA : List (PermQuery (Block F r c) × Block F r c)} (htr : ∀ e ∈ trA, e.2 = answer σ e.1)
    {esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c)}
    (hcapE : ∀ h t, capEsc roots h t ⊆ esc h t)
    (hdigE : ∀ h t, digEsc (digestOf T.digest) h t ⊆ esc h t)
    (hchE : ∀ h t, chunkEsc T.arity T.digest h t ⊆ esc h t)
    {rt : T.Digest} {leaf : T.Leaf} {path : List (Step T.Digest T.arity)}
    (htgt : ∀ h', (∀ q ∈ known [] trA, q ∈ h') → Agrees σ h' → ∀ t,
      (univ.filter fun s : Block F r c => digestOf T.digest s.1 = rt) ⊆ esc h' t)
    (hE : ¬ TraceEscapes esc [] (trA ++
      ((T.pathDigestM leaf path).trace σ).map fun e => (.inl e.1, e.2)))
    (hv : T.VerifiesOn σ rt leaf path) :
    T.readTree trA rt (path.map Prod.fst) = some leaf := by
  rw [traceEscapes_append, not_or] at hE
  obtain ⟨hEA, hEV⟩ := hE
  have hag : Agrees σ (known [] trA) := agrees_known htr (by simp [Agrees])
  have hrun : (T.pathDigestM leaf path).run σ = rt := (T.run_pathDigestM σ leaf path).trans hv
  have hfresh := mem_or_fresh_of_forward (σ := σ) (esc := esc)
    (tr := (T.pathDigestM leaf path).trace σ) (fun _ he => OracleComp.eq_of_mem_trace he) hag hEV
  have hall : ∀ p ∈ (T.pathDigestM leaf path).trace σ, p ∈ known [] trA := by
    refine T.pathDigestM_trace_subset hd hdr har leaf path (fun p hp hn q hq hqe => ?_)
      (fun p hp hn q hq i hi hqe => ?_) (fun p hp hn he => ?_)
    · obtain ⟨h', hsub, hag', hf⟩ := (hfresh p hp).resolve_left hn
      have hc : p.2.2 ∉ knownCaps roots h' (.inl p.1) := fun hm =>
        hf (hcapE h' _ (by simp [capEsc, hm]))
      exact ((not_mem_knownCaps hag' hc).2.2 q (hsub q hq)).1 hqe
    · obtain ⟨h', hsub, hag', hf⟩ := (hfresh p hp).resolve_left hn
      refine hf (hchE h' _ ?_)
      simp only [chunkEsc, mem_filter, mem_univ, true_and, mem_biUnion, mem_insert, mem_image,
        mem_range]
      exact ⟨q.1, Or.inr (lookup_of_mem hag' (hsub q hq)).1, i, hi, hqe⟩
    · obtain ⟨h', hsub, hag', hf⟩ := (hfresh p hp).resolve_left hn
      exact hf (htgt h' hsub hag' _ (by simp [he, hrun]))
  have hu : ChainsUnique roots (known [] trA) :=
    chainsUnique_known htr (by simp [Agrees]) chainsUnique_nil fun h =>
      hEA (traceEscapes_mono hcapE h)
  have hdu : DigestsUnique (digestOf T.digest) roots (known [] trA) :=
    digestsUnique_known hcapE hdigE htr (by simp [Agrees]) digestsUnique_nil hEA
  rw [readTree, ← hrun]
  exact T.read_pathDigestM hleaf hnode hu hdu σ hd hdr leaf path hall

/-- A permutation on which a path verifies and the reader, on the adversary's queries, misses its
leaf draws one of the four events. -/
theorem permEscapes_of_readTree_adversary_ne {roots : Finset (Fin c → F)}
    (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest)
    (hdr : T.digest ≤ r) (har : T.arity * T.digest ≤ r)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) T.Claim) {σ : Perm (Block F r c)}
    (hv : T.VerifiesOn σ (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2)
    (hne : T.readTree (A.trace (answer σ)) (A.run (answer σ)).1
      ((A.run (answer σ)).2.2.map Prod.fst) ≠ some (A.run (answer σ)).2.1) :
    PermEscapes (openEsc roots T.arity T.digest fun h => (A.run (answerFrom h)).1)
      (T.openGame A) [] σ := by
  rw [permEscapes_iff_traceEscapes, trace_openGame]
  by_contra hE
  refine hne (T.readTree_eq_of_verifiesOn_adversary hleaf hnode hd hdr har
    (fun _ he => OracleComp.eq_of_mem_trace he)
    (fun _ _ => subset_union_left.trans (subset_union_left.trans subset_union_left))
    (fun _ _ => subset_union_right.trans (subset_union_left.trans subset_union_left))
    (fun _ _ => subset_union_right.trans subset_union_left)
    (fun h' hsub hag' t => ?_) hE hv)
  have hreplay : (A.run (answerFrom h')).1 = (A.run (answer σ)).1 := by
    rw [run_answerFrom hag' A fun e he => hsub _ (mem_known.mpr (Or.inr ⟨e, he, rfl⟩))]
  refine Subset.trans (fun s hs => ?_) subset_union_right
  simpa [tgtEsc, hreplay] using hs

/-- **Extraction on the adversary's queries, over a uniform permutation.** An adversary of at
most `Q` forward and backward queries outputs a root, a leaf and a path of at most `H` levels, for
a tree whose nodes' children are within the rate. On at most a
`∑_{k < Q + verifyCalls} ((2k + 1 + #roots) |R| + (k + (k + 1) arity + 1) φ) / (|R||C| − k)` share
of the permutations of the sponge's states `R × C`, the path verifies and the reader, on the
adversary's queries alone, returns another leaf or none at the path's position. This counts a
verifying path whose calls the adversary did not all make. Here `φ = |F|^(r - d) · |F|^c`. -/
theorem card_readTree_adversary_ne_le {roots : Finset (Fin c → F)}
    (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest)
    (hdr : T.digest ≤ r) (har : T.arity * T.digest ≤ r)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) T.Claim} {Q H : ℕ}
    (hA : A.QueryBound Q) (hH : A.Ensures fun cl => cl.2.2.length ≤ H) :
    (#{σ : Perm (Block F r c) |
        T.VerifiesOn σ (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2 ∧
        T.readTree (A.trace (answer σ)) (A.run (answer σ)).1
          ((A.run (answer σ)).2.2.map Prod.fst) ≠ some (A.run (answer σ)).2.1} : ℚ) ≤
      permEscapeSum (fun k => (2 * k + 1 + #roots) * Fintype.card (Fin r → F) +
          (k + (k + 1) * T.arity + 1) * (Fintype.card F ^ (r - T.digest) * Fintype.card F ^ c))
        (Fintype.card (Block F r c)) 0 (Q + T.verifyCalls r H) *
        (Fintype.card (Block F r c)).factorial := by
  refine le_trans ?_ (card_permEscapes_le _ _
    (fun h t _ => card_openEsc_le roots T.arity (fun g => card_digestOf_eq_le hdr g)
      (fun h => (A.run (answerFrom h)).1) h t) (T.queryBound_openGame hA hH))
  exact_mod_cast card_le_card fun σ hσ => by
    simp only [mem_filter, mem_univ, true_and] at hσ ⊢
    exact T.permEscapes_of_readTree_adversary_ne hleaf hnode hd hdr har A hσ.1 hσ.2

end SpongeTree

end HashTree

end ProtogaLattice.RoK
