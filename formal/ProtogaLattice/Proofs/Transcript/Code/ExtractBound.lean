import ProtogaLattice.Proofs.Transcript.Code.Extract
import ProtogaLattice.Proofs.Transcript.HashTree.Closed

/-!
# The code extractor over a uniform permutation

`paper/decisions/DR-041-refresh-certificate.md`, section 3, for one tree: the probabilistic form
of `SpongeTree.extract_eq_of_verifiesOn_adversary` (`Proofs.Transcript.Code.Extract`). An
adversary of at most `Q` forward and backward queries outputs a root, a set `S` of positions and
an opening for each position. The extractor reads the adversary's queries alone
(ePrint 2025/753, Section 2.7).

One escape event covers every opening. The game runs the adversary and then checks each opening
of `S` in turn, and the event is an escape of `openEsc`
(`Proofs.Transcript.HashTree.Unqueried`) on that one trace: a fresh answer of a known capacity,
of a known output's digest, of a child of a known input, or of the root the adversary outputs.
With no escape, the calls of every checked path are among the adversary's queries, by induction
over the checked paths, so the reader has every opened symbol.

* `SpongeTree.Openings n`: the adversary's output. `SpongeTree.OpensAll σ h cl`: every opening of
  `S` is a path to its position that verifies against the root on `σ`.
* `SpongeTree.checked h cl`, `SpongeTree.checkAll`, `SpongeTree.openAllGame h A`: the openings
  that the game checks, their check, and the game. `queryBound_openAllGame`: it makes at most
  `Q + n · verifyCalls r h` queries, whatever the adversary outputs.
* `SpongeTree.pathDigestM_trace_subset_of_agrees`, `checkTrace_subset_of_agrees`,
  `readTree_eq_of_checked_adversary`: the deterministic form for many paths.
* `SpongeTree.card_readWord_adversary_ne_le`, `readWord_adversary_ne_le`: on at most a
  `(N² + #roots · N)/(|F|^c − 1) + (arity + 1) (N (N − 1) + 2 N)/|F|^d` share of the
  permutations, with `N = Q + n · verifyCalls r h`, every opening of `S` verifies and the word
  read from the adversary's queries misses an opened symbol.
* `SpongeTree.extract_adversary_ne_le`: the same share bounds the permutations on which every
  opening of `S` verifies, `S` misses fewer than `d` positions, and the extractor fails: a
  codeword has every opened symbol and the extractor does not return it, or the extractor
  returns a word that is not a codeword with every opened symbol.

The bound is for one root and one set of openings. It does not say that the opened symbols are
those of a codeword: when they are not, the extractor returns `none`, which the event does not
count. Positions outside `S` are not constrained.
-/

namespace ProtogaLattice.RoK.HashTree

open Finset Equiv PermQuery Code

/-- A position of a tree of height `h` has at most `h` digits. -/
theorem length_digits_le (a : ℕ) : ∀ h j : ℕ, (digits a h j).length ≤ h
  | 0, _ => le_rfl
  | h + 1, j => by
    unfold digits
    split_ifs
    · exact Nat.succ_le_succ (length_digits_le a h _)
    · exact Nat.zero_le _

namespace SpongeTree

section Game

variable {F : Type*} [Add F] [Zero F] {r c : ℕ} (T : SpongeTree F c) {n : ℕ}

/-- A root, a set of positions and an opening, a row and a path, for each position: what an
adversary against the code commitment outputs. The openings outside the set are not read. -/
abbrev Openings (n : ℕ) : Type _ :=
  T.Digest × Finset (Fin n) × (Fin n → T.Leaf × List (Step T.Digest T.arity))

/-- The openings that the game checks, in the order of the positions: those of the set whose
path is a path to its position in a tree of height `h`. -/
def checked (h : ℕ) (cl : T.Openings n) : List (T.Leaf × List (Step T.Digest T.arity)) :=
  ((List.finRange n).filter fun j =>
    j ∈ cl.2.1 ∧ (cl.2.2 j).2.map Prod.fst = digits T.arity h j).map cl.2.2

/-- The check of each opening in turn. -/
def checkAll : List (T.Leaf × List (Step T.Digest T.arity)) → BlockComp F r c Unit
  | [] => .pure ()
  | p :: L => (T.pathDigestM p.1 p.2).bind fun _ => checkAll L

/-- The calls of the checks of the openings `L` on `O`, oldest first. -/
def checkTrace (O : Block F r c → Block F r c) (L : List (T.Leaf × List (Step T.Digest T.arity))) :
    List (Block F r c × Block F r c) :=
  L.flatMap fun p => (T.pathDigestM p.1 p.2).trace O

theorem trace_checkAll (O : Block F r c → Block F r c) :
    ∀ L : List (T.Leaf × List (Step T.Digest T.arity)),
      (T.checkAll L).trace O = T.checkTrace O L
  | [] => rfl
  | p :: L => by
    rw [checkAll, OracleComp.trace_bind, trace_checkAll O L, checkTrace, checkTrace,
      List.flatMap_cons]

theorem queryBound_checkAll {H : ℕ} :
    ∀ L : List (T.Leaf × List (Step T.Digest T.arity)), (∀ p ∈ L, p.2.length ≤ H) →
      (T.checkAll (r := r) L).QueryBound (L.length * T.verifyCalls r H)
  | [], _ => .pure () _
  | p :: L, hL => by
    have hp : (T.pathDigestM (r := r) p.1 p.2).QueryBound (T.verifyCalls r H) :=
      (T.queryBound_pathDigestM p.1 p.2).mono
        (Nat.add_le_add_left (Nat.mul_le_mul_right _ (hL p (List.mem_cons_self ..))) _)
    have h := hp.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
      (fun _ (_ : True) => queryBound_checkAll L fun q hq => hL q (List.mem_cons_of_mem _ hq))
    refine h.mono (le_of_eq ?_)
    rw [List.length_cons]
    ring

omit [Add F] [Zero F] in
theorem length_checked_le (h : ℕ) (cl : T.Openings n) : (T.checked h cl).length ≤ n := by
  rw [checked, List.length_map]
  exact (List.length_filter_le _ _).trans (List.length_finRange).le

omit [Add F] [Zero F] in
theorem length_le_of_mem_checked {h : ℕ} {cl : T.Openings n}
    {p : T.Leaf × List (Step T.Digest T.arity)} (hp : p ∈ T.checked h cl) : p.2.length ≤ h := by
  obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hp
  have hpos := (of_decide_eq_true (List.mem_filter.mp hj).2).2
  have hlen := congrArg List.length hpos
  rw [List.length_map] at hlen
  rw [hlen]
  exact length_digits_le _ _ _

/-- The adversary `A`, then the check of each opening of its set that is a path to its position,
its calls forward queries. The result is the adversary's output. -/
def openAllGame (h : ℕ)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (T.Openings n)) :
    OracleComp (PermQuery (Block F r c)) (Block F r c) (T.Openings n) :=
  A.bind fun cl => ((T.checkAll (T.checked h cl)).mapQuery Sum.inl).bind fun _ => .pure cl

/-- The game makes at most `Q + n · verifyCalls r h` queries, whatever the adversary outputs. -/
theorem queryBound_openAllGame (h : ℕ)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (T.Openings n)} {Q : ℕ}
    (hA : A.QueryBound Q) : (T.openAllGame h A).QueryBound (Q + n * T.verifyCalls r h) :=
  hA.bind (OracleComp.Ensures.of_forall (fun _ => trivial) A) fun cl (_ : True) =>
    ((((T.queryBound_checkAll (T.checked h cl) fun _ hp => T.length_le_of_mem_checked hp).mono
      (Nat.mul_le_mul_right _ (T.length_checked_le h cl))).mapQuery Sum.inl).bind
        (OracleComp.Ensures.of_forall (fun _ => trivial) _)
        (fun _ (_ : True) => .pure cl 0)).mono (Nat.add_zero _).le

/-- The game's trace on `σ`: the adversary's, then the checks' calls as forward queries. -/
theorem trace_openAllGame (h : ℕ)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (T.Openings n))
    (σ : Perm (Block F r c)) :
    (T.openAllGame h A).trace (answer σ) = A.trace (answer σ) ++
      (T.checkTrace σ (T.checked h (A.run (answer σ)))).map fun e => (.inl e.1, e.2) := by
  simp only [openAllGame, OracleComp.trace_bind, OracleComp.trace_mapQuery, trace_checkAll]
  exact congrArg _ (List.append_nil _)

variable [DecidableEq F]

/-- Every opening of the adversary's set is a path to its position in a tree of height `h` that
verifies against the adversary's root on `σ`. -/
def OpensAll (σ : Perm (Block F r c)) (h : ℕ) (cl : T.Openings n) : Prop :=
  ∀ j ∈ cl.2.1, (cl.2.2 j).2.map Prod.fst = digits T.arity h j ∧
    T.VerifiesOn σ cl.1 (cl.2.2 j).1 (cl.2.2 j).2

instance (σ : Perm (Block F r c)) (h : ℕ) (cl : T.Openings n) : Decidable (T.OpensAll σ h cl) :=
  inferInstanceAs (Decidable (∀ j ∈ cl.2.1, _))

end Game

section Deterministic

variable {F : Type*} [AddCommGroup F] {r c : ℕ} (T : SpongeTree F c)

/-- **One path's calls after known pairs.** Let the pairs `P₀` agree with `σ`, and let a path
verify against `rt`. If among its calls after `P₀` no fresh answer has a known input's capacity,
a child of a known input or the digest `rt`, then `P₀` holds every call of the path. -/
theorem pathDigestM_trace_subset_of_agrees [DecidableEq F] [Fintype F]
    {roots : Finset (Fin c → F)} (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (har : T.arity * T.digest ≤ r) {σ : Perm (Block F r c)}
    {P₀ : List (Block F r c × Block F r c)} (hag : Agrees σ P₀)
    {esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c)}
    (hcapE : ∀ h t, capEsc roots h t ⊆ esc h t)
    (hchE : ∀ h t, chunkEsc T.arity T.digest h t ⊆ esc h t)
    {rt : T.Digest} {leaf : T.Leaf} {path : List (Step T.Digest T.arity)}
    (htgt : ∀ h', (∀ q ∈ P₀, q ∈ h') → Agrees σ h' → ∀ t,
      (univ.filter fun s : Block F r c => digestOf T.digest s.1 = rt) ⊆ esc h' t)
    (hE : ¬ TraceEscapes esc P₀
      (((T.pathDigestM leaf path).trace σ).map fun e => (.inl e.1, e.2)))
    (hv : T.VerifiesOn σ rt leaf path) :
    ∀ p ∈ (T.pathDigestM leaf path).trace σ, p ∈ P₀ := by
  have hrun : (T.pathDigestM leaf path).run σ = rt := (T.run_pathDigestM σ leaf path).trans hv
  have hfresh := mem_or_fresh_of_forward (σ := σ) (esc := esc)
    (tr := (T.pathDigestM leaf path).trace σ) (fun _ he => OracleComp.eq_of_mem_trace he) hag hE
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

/-- **Many paths' calls after known pairs.** Let the pairs `P₀` agree with `σ`, and let each
opening of `L` verify against `rt`. If among the calls of their checks after `P₀`, in turn, no
fresh answer has a known input's capacity, a child of a known input or the digest `rt`, then
`P₀` holds every call of every check. -/
theorem checkTrace_subset_of_agrees [DecidableEq F] [Fintype F] {roots : Finset (Fin c → F)}
    (hd : 0 < T.digest) (hdr : T.digest ≤ r) (har : T.arity * T.digest ≤ r)
    {σ : Perm (Block F r c)}
    {esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c)}
    (hcapE : ∀ h t, capEsc roots h t ⊆ esc h t)
    (hchE : ∀ h t, chunkEsc T.arity T.digest h t ⊆ esc h t) {rt : T.Digest}
    (L : List (T.Leaf × List (Step T.Digest T.arity)))
    {P₀ : List (Block F r c × Block F r c)} (hag : Agrees σ P₀)
    (htgt : ∀ h', (∀ q ∈ P₀, q ∈ h') → Agrees σ h' → ∀ t,
      (univ.filter fun s : Block F r c => digestOf T.digest s.1 = rt) ⊆ esc h' t)
    (hE : ¬ TraceEscapes esc P₀ ((T.checkTrace σ L).map fun e => (.inl e.1, e.2)))
    (hv : ∀ p ∈ L, T.VerifiesOn σ rt p.1 p.2) :
    ∀ p ∈ L, ∀ q ∈ (T.pathDigestM p.1 p.2).trace σ, q ∈ P₀ := by
  induction L generalizing P₀ with
  | nil => exact fun p hp => absurd hp List.not_mem_nil
  | cons p₀ L ih =>
    rw [checkTrace, List.flatMap_cons, List.map_append, traceEscapes_append, not_or] at hE
    have hhead := T.pathDigestM_trace_subset_of_agrees hd hdr har hag hcapE hchE htgt hE.1
      (hv p₀ (List.mem_cons_self ..))
    have hV : ∀ e ∈ ((T.pathDigestM p₀.1 p₀.2).trace σ).map
        (fun e => ((.inl e.1, e.2) : PermQuery (Block F r c) × Block F r c)),
        e.2 = answer σ e.1 := fun e he => by
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp he
      exact (OracleComp.eq_of_mem_trace hq : q.2 = σ q.1)
    have hback : ∀ q ∈ known P₀ (((T.pathDigestM p₀.1 p₀.2).trace σ).map
        fun e => ((.inl e.1, e.2) : PermQuery (Block F r c) × Block F r c)), q ∈ P₀ :=
      fun q hq => by
        rcases mem_known.mp hq with hq | ⟨e, he, rfl⟩
        · exact hq
        · obtain ⟨q', hq', rfl⟩ := List.mem_map.mp he
          exact hhead q' hq'
    intro p hp q hq
    rcases List.mem_cons.mp hp with rfl | hp
    · exact hhead q hq
    · exact hback q (ih (agrees_known hV hag)
        (fun h' hsub => htgt h' fun q hq => hsub q (mem_known.mpr (Or.inl hq))) hE.2
        (fun p hp => hv p (List.mem_cons_of_mem _ hp)) p hp q hq)

/-- **Extraction of many openings on the adversary's queries, deterministic form.** Let `trA` be
a trace of forward and backward queries to `σ`, followed by the calls of the checks of the
openings `L`, each of which verifies against `rt`. If on the whole no fresh answer has a known
capacity, a known output's digest or a child of a known input, and after `trA` none has the
digest `rt`, the reader on `trA` alone returns each opening's leaf at its path's position. -/
theorem readTree_eq_of_checked_adversary [DecidableEq F] [Fintype F]
    {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots)
    (hd : 0 < T.digest) (hdr : T.digest ≤ r) (har : T.arity * T.digest ≤ r)
    {σ : Perm (Block F r c)} {trA : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ trA, e.2 = answer σ e.1)
    {esc : List (Block F r c × Block F r c) → PermQuery (Block F r c) → Finset (Block F r c)}
    (hcapE : ∀ h t, capEsc roots h t ⊆ esc h t)
    (hdigE : ∀ h t, digEsc (digestOf T.digest) h t ⊆ esc h t)
    (hchE : ∀ h t, chunkEsc T.arity T.digest h t ⊆ esc h t) {rt : T.Digest}
    (htgt : ∀ h', (∀ q ∈ known [] trA, q ∈ h') → Agrees σ h' → ∀ t,
      (univ.filter fun s : Block F r c => digestOf T.digest s.1 = rt) ⊆ esc h' t)
    {L : List (T.Leaf × List (Step T.Digest T.arity))}
    (hE : ¬ TraceEscapes esc [] (trA ++ (T.checkTrace σ L).map fun e => (.inl e.1, e.2)))
    (hv : ∀ p ∈ L, T.VerifiesOn σ rt p.1 p.2) :
    ∀ p ∈ L, T.readTree trA rt (p.2.map Prod.fst) = some p.1 := by
  rw [traceEscapes_append, not_or] at hE
  obtain ⟨hEA, hEV⟩ := hE
  have hag : Agrees σ (known [] trA) := agrees_known htr (by simp [Agrees])
  have hu : ChainsUnique roots (known [] trA) :=
    chainsUnique_known htr (by simp [Agrees]) chainsUnique_nil fun h =>
      hEA (traceEscapes_mono hcapE h)
  have hdu : DigestsUnique (digestOf T.digest) roots (known [] trA) :=
    digestsUnique_known hcapE hdigE htr (by simp [Agrees]) digestsUnique_nil hEA
  intro p hp
  have hall := T.checkTrace_subset_of_agrees hd hdr har hcapE hchE L hag htgt hEV hv p hp
  have hrun : (T.pathDigestM p.1 p.2).run σ = rt :=
    (T.run_pathDigestM σ p.1 p.2).trans (hv p hp)
  rw [readTree, ← hrun]
  exact T.read_pathDigestM hleaf hnode hu hdu σ hd hdr p.1 p.2 hall

end Deterministic

section Bound

variable {F : Type*} [AddCommGroup F] [DecidableEq F] [Fintype F] {r c : ℕ} (T : SpongeTree F c)
  {n : ℕ}

/-- A permutation on which every opening of the set verifies at its position and the word read
from the adversary's queries misses an opened symbol draws one of the four events. -/
theorem permEscapes_of_readWord_adversary_ne {roots : Finset (Fin c → F)}
    (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest)
    (hdr : T.digest ≤ r) (har : T.arity * T.digest ≤ r) (h : ℕ)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (T.Openings n))
    {σ : Perm (Block F r c)} (hv : T.OpensAll σ h (A.run (answer σ)))
    (hne : ∃ j ∈ (A.run (answer σ)).2.1,
      T.readWord n h (A.trace (answer σ)) (A.run (answer σ)).1 j ≠
        some ((A.run (answer σ)).2.2 j).1) :
    PermEscapes (openEsc roots T.arity T.digest fun g => (A.run (answerFrom g)).1)
      (T.openAllGame h A) [] σ := by
  rw [permEscapes_iff_traceEscapes, trace_openAllGame]
  by_contra hE
  obtain ⟨j, hj, hne⟩ := hne
  refine hne ?_
  have hread := T.readTree_eq_of_checked_adversary hleaf hnode hd hdr har
    (fun _ he => OracleComp.eq_of_mem_trace he)
    (fun _ _ => subset_union_left.trans (subset_union_left.trans subset_union_left))
    (fun _ _ => subset_union_right.trans (subset_union_left.trans subset_union_left))
    (fun _ _ => subset_union_right.trans subset_union_left)
    (rt := (A.run (answer σ)).1) (fun h' hsub hag' t => ?_) hE (fun p hp => ?_)
    ((A.run (answer σ)).2.2 j)
    (List.mem_map.mpr ⟨j, List.mem_filter.mpr ⟨List.mem_finRange j,
      decide_eq_true ⟨hj, (hv j hj).1⟩⟩, rfl⟩)
  · rw [readWord, ← (hv j hj).1]
    exact hread
  · have hreplay : (A.run (answerFrom h')).1 = (A.run (answer σ)).1 := by
      rw [run_answerFrom hag' A fun e he => hsub _ (mem_known.mpr (Or.inr ⟨e, he, rfl⟩))]
    refine Subset.trans (fun s hs => ?_) subset_union_right
    simpa [tgtEsc, hreplay] using hs
  · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hp
    exact (hv i (of_decide_eq_true (List.mem_filter.mp hi).2).1).2

/-- **Extraction of a word on the adversary's queries, over a uniform permutation.** An
adversary of at most `Q` forward and backward queries outputs a root, a set of positions and an
opening for each, for a tree whose nodes' children are within the rate. On at most a
`∑_{k < Q + n · verifyCalls} ((2k + 1 + #roots) |R| + (k + (k + 1) arity + 1) φ) / (|R||C| − k)`
share of the permutations of the sponge's states `R × C`, every opening of the set verifies at
its position and the word read from the adversary's queries alone has another symbol or none at
a position of the set. Here `φ = |F|^(r - d) · |F|^c`. -/
theorem card_readWord_adversary_ne_le {roots : Finset (Fin c → F)}
    (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest)
    (hdr : T.digest ≤ r) (har : T.arity * T.digest ≤ r) (h : ℕ)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (T.Openings n)} {Q : ℕ}
    (hA : A.QueryBound Q) :
    (#{σ : Perm (Block F r c) | T.OpensAll σ h (A.run (answer σ)) ∧
        ∃ j ∈ (A.run (answer σ)).2.1,
          T.readWord n h (A.trace (answer σ)) (A.run (answer σ)).1 j ≠
            some ((A.run (answer σ)).2.2 j).1} : ℚ) ≤
      permEscapeSum (fun k => (2 * k + 1 + #roots) * Fintype.card (Fin r → F) +
          (k + (k + 1) * T.arity + 1) * (Fintype.card F ^ (r - T.digest) * Fintype.card F ^ c))
        (Fintype.card (Block F r c)) 0 (Q + n * T.verifyCalls r h) *
        (Fintype.card (Block F r c)).factorial := by
  refine le_trans ?_ (card_permEscapes_le _ _
    (fun g t _ => card_openEsc_le roots T.arity (fun g => card_digestOf_eq_le hdr g)
      (fun g => (A.run (answerFrom g)).1) g t) (T.queryBound_openAllGame h hA))
  exact_mod_cast card_le_card fun σ hσ => by
    simp only [mem_filter, mem_univ, true_and] at hσ ⊢
    exact T.permEscapes_of_readWord_adversary_ne hleaf hnode hd hdr har h A hσ.1 hσ.2

/-- **Extraction of a word on the adversary's queries, closed form.** For a tree whose nodes'
children are within the rate, with `N = Q + n · verifyCalls r h` at most `|F|^r` and at least two
capacities: every opening of the adversary's set verifies at its position and the word read from
the adversary's queries alone misses an opened symbol on at most a
`(N² + #roots · N)/(|F|^c − 1) + (arity + 1) (N (N − 1) + 2 N)/|F|^d` share of the
permutations. -/
theorem readWord_adversary_ne_le {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (har : T.arity * T.digest ≤ r) (h : ℕ)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (T.Openings n)} {Q : ℕ}
    (hA : A.QueryBound Q) (hN : Q + n * T.verifyCalls r h ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) :
    (#{σ : Perm (Block F r c) | T.OpensAll σ h (A.run (answer σ)) ∧
        ∃ j ∈ (A.run (answer σ)).2.1,
          T.readWord n h (A.trace (answer σ)) (A.run (answer σ)).1 j ≠
            some ((A.run (answer σ)).2.2 j).1} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      (((Q + n * T.verifyCalls r h) ^ 2 + #roots * (Q + n * T.verifyCalls r h) : ℕ) : ℚ) /
          (Fintype.card F ^ c - 1 : ℕ) +
        (((T.arity + 1) * ((Q + n * T.verifyCalls r h) * (Q + n * T.verifyCalls r h - 1)) +
            2 * (T.arity + 1) * (Q + n * T.verifyCalls r h) : ℕ) : ℚ) /
          (Fintype.card F ^ T.digest : ℕ) := by
  have hfact : (0 : ℚ) < (Fintype.card (Block F r c)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  rw [div_le_iff₀ hfact]
  refine (T.card_readWord_adversary_ne_le hleaf hnode hd hdr har h hA).trans
    (mul_le_mul_of_nonneg_right ?_ hfact.le)
  have hcard : Fintype.card (Block F r c) = Fintype.card F ^ r * Fintype.card F ^ c := by simp
  have hR : Fintype.card (Fin r → F) = Fintype.card F ^ r := by simp
  have hg : (fun k => (2 * k + 1 + #roots) * Fintype.card F ^ r +
      (k + (k + 1) * T.arity + 1) * (Fintype.card F ^ (r - T.digest) * Fintype.card F ^ c)) =
      fun k => (2 * k + 1 + #roots) * Fintype.card F ^ r +
        ((T.arity + 1) * k + (T.arity + 1)) *
          (Fintype.card F ^ (r - T.digest) * Fintype.card F ^ c) := by
    funext k
    ring
  have hb := permEscapeSum_digest_le #roots (T.arity + 1) (T.arity + 1)
    (digest_fiber_mul (c := c) hdr) hN hC
    (pow_pos (pos_of_two_le_pow hC) T.digest)
  rw [hcard, hR, hg]
  exact_mod_cast hb

open Classical in
/-- **The code extractor over a uniform permutation.** Let `ec` correct fewer than `d` erasures
of a code `C` over the tree's rows, for a tree whose nodes' children are within the rate, and let
an adversary of at most `Q` forward and backward queries output a root, a set `S` of positions
and an opening for each. With `N = Q + n · verifyCalls r h` at most `|F|^r` and at least two
capacities, on at most a
`(N² + #roots · N)/(|F|^c − 1) + (arity + 1) (N (N − 1) + 2 N)/|F|^d` share of the permutations
every opening of `S` verifies at its position, `S` misses fewer than `d` positions, and the
extractor on the adversary's queries alone fails in one of two ways:

* a codeword `U` has every opened symbol on `S`, and the extractor does not return `U`;
* the extractor returns a word that is not a codeword or that misses an opened symbol on `S`.

Outside that share, when a codeword has the opened symbols the extractor returns it, and
otherwise the extractor returns `none`. -/
theorem extract_adversary_ne_le {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (har : T.arity * T.digest ≤ r) (h : ℕ) {C : Set (Fin n → T.Leaf)} {d : ℕ}
    {ec : (Fin n → Option T.Leaf) → Option (Fin n → T.Leaf)} (hec : IsErasureCorrector C d ec)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (T.Openings n)} {Q : ℕ}
    (hA : A.QueryBound Q) (hN : Q + n * T.verifyCalls r h ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) :
    (#{σ : Perm (Block F r c) | T.OpensAll σ h (A.run (answer σ)) ∧
        #(A.run (answer σ)).2.1ᶜ < d ∧
        ((∃ U ∈ C, (∀ j ∈ (A.run (answer σ)).2.1, ((A.run (answer σ)).2.2 j).1 = U j) ∧
            T.extract ec h (A.run (answer σ)).2.1 (A.trace (answer σ)) (A.run (answer σ)).1 ≠
              some U) ∨
          ∃ U, T.extract ec h (A.run (answer σ)).2.1 (A.trace (answer σ))
              (A.run (answer σ)).1 = some U ∧
            ¬ (U ∈ C ∧ ∀ j ∈ (A.run (answer σ)).2.1, ((A.run (answer σ)).2.2 j).1 = U j))} :
          ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      (((Q + n * T.verifyCalls r h) ^ 2 + #roots * (Q + n * T.verifyCalls r h) : ℕ) : ℚ) /
          (Fintype.card F ^ c - 1 : ℕ) +
        (((T.arity + 1) * ((Q + n * T.verifyCalls r h) * (Q + n * T.verifyCalls r h - 1)) +
            2 * (T.arity + 1) * (Q + n * T.verifyCalls r h) : ℕ) : ℚ) /
          (Fintype.card F ^ T.digest : ℕ) := by
  refine le_trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr (card_le_card fun σ hσ => ?_))
    (Nat.cast_nonneg _)) (T.readWord_adversary_ne_le hleaf hnode hd hdr har h hA hN hC)
  simp only [mem_filter, mem_univ, true_and] at hσ ⊢
  obtain ⟨hv, hS, hfail⟩ := hσ
  refine ⟨hv, ?_⟩
  by_contra hmiss
  have hall : ∀ j ∈ (A.run (answer σ)).2.1,
      T.readWord n h (A.trace (answer σ)) (A.run (answer σ)).1 j =
        some ((A.run (answer σ)).2.2 j).1 :=
    fun j hj => by_contra fun hne => hmiss ⟨j, hj, hne⟩
  rcases hfail with ⟨U, hU, hsym, hx⟩ | ⟨U, hx, hbad⟩
  · exact hx (hec.agreement hU hS fun j hj => by rw [hall j hj, hsym j hj]).1
  · obtain ⟨hU, -, hsym⟩ := hec.of_restrict_eq_some hx
    exact hbad ⟨hU, fun j hj => (hsym j hj _ (hall j hj)).symm⟩

end Bound

end SpongeTree

end ProtogaLattice.RoK.HashTree
