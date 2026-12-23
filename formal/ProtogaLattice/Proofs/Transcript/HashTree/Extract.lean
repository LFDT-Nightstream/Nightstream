import ProtogaLattice.Proofs.Transcript.HashTree.Anatomy
import ProtogaLattice.Proofs.Transcript.HashTree.Complete
import ProtogaLattice.Proofs.Transcript.HashTree.Reader

/-!
# The reader returns every leaf a verifying path opens

`paper/decisions/DR-041-refresh-certificate.md`, section 3, for one tree. The reader
(`Proofs.Transcript.HashTree.Reader`) is right on a trace of a permutation that has neither of two
events, both of the form `TraceEscapes` (`Proofs.Security.Oracle.Trace`):

* a fresh answer whose capacity is known, `capEsc` (Chiesa and Orrù, ePrint 2025/536, Lemma 5.8;
  `Proofs.Transcript.Duplex.Capacity`). Backwards, this covers an answer whose capacity is a
  leaf or node capacity, the way to a preimage of a chosen digest;
* a fresh answer whose rate has the digest of a known output, `digEsc`. A digest is part of the
  rate, so `capEsc` does not cover two outputs with one digest.

`treeEsc` is their union.

* `DigestsUnique dig roots P`: among the pairs of `P` whose input has a backtracking chain to a
  root, no two outputs have one digest. `digestsUnique_known`: it holds after a trace with
  neither event. A fresh forward answer has a new digest, and a fresh backward answer's input has
  no chain.
* `readVec_hashVec`: where chains and digests are unique among pairs that hold a hash's calls,
  `readVec` at its digest returns its input.
* `SpongeTree.read_pathDigestM`: so the reader returns the leaf of a path whose calls the pairs
  hold. `SpongeTree.readTree_eq_of_verifiesOn` is the same on a trace, and
  `SpongeTree.leaf_unique_of_verifiesOn` says two verifying paths to one position open one leaf.
-/

namespace ProtogaLattice.RoK

open Finset Equiv PermQuery

/-- A trace that escapes smaller sets escapes larger ones. -/
theorem traceEscapes_mono {S : Type*} {esc₁ esc₂ : List (S × S) → PermQuery S → Finset S}
    (hsub : ∀ h t, esc₁ h t ⊆ esc₂ h t) :
    ∀ {h : List (S × S)} {tr : List (PermQuery S × S)},
      TraceEscapes esc₁ h tr → TraceEscapes esc₂ h tr
  | _, [], h => h
  | _, (_, _) :: _, h => h.imp (fun h' => ⟨h'.1, hsub _ _ h'.2⟩) (traceEscapes_mono hsub)

/-- A chain to one of fewer roots is a chain to one of more. -/
theorem btChain_roots_mono {R C : Type*} {roots roots' : Finset C} (hr : roots ⊆ roots')
    {P : List ((R × C) × (R × C))} :
    ∀ {s : R × C} {ch : List ((R × C) × (R × C))}, BTChain roots P s ch → BTChain roots' P s ch
  | _, [], h => hr h
  | _, _ :: _, ⟨hp, hcap, h⟩ => ⟨hp, hcap, btChain_roots_mono hr h⟩

/-- A pair of consistent pairs has a known input, which `lookup` sends to its output. -/
theorem lookup_of_mem {S : Type*} [DecidableEq S] {σ : Perm S} {h : List (S × S)}
    (hh : Agrees σ h) {q : S × S} (hq : q ∈ h) : q.1 ∈ dom h ∧ lookup h q.1 = q.2 := by
  have hin : q.1 ∈ dom h := by
    simp only [dom, List.mem_toFinset, List.mem_map]
    exact ⟨q, hq, rfl⟩
  exact ⟨hin, by rw [← (agrees_iff_eqOn hh σ).mp hh q.1 hin, hh q hq]⟩

namespace HashTree

section Digests

variable {R C D : Type*} {dig : R → D} {roots : Finset C} {P : List ((R × C) × (R × C))}

/-- Among the pairs of `P` whose input has a backtracking chain to a root, no two outputs have
one digest. -/
def DigestsUnique (dig : R → D) (roots : Finset C) (P : List ((R × C) × (R × C))) : Prop :=
  ∀ p ∈ P, ∀ p' ∈ P, ∀ ch ch', BTChain roots P p.1 ch → BTChain roots P p'.1 ch' →
    dig p.2.1 = dig p'.2.1 → p = p'

theorem digestsUnique_nil : DigestsUnique dig roots ([] : List ((R × C) × (R × C))) :=
  fun _ hp => absurd hp List.not_mem_nil

theorem digestsUnique_cons_of_mem {p : (R × C) × (R × C)} (hp : p ∈ P)
    (hu : DigestsUnique dig roots P) : DigestsUnique dig roots (p :: P) := by
  have hsub : ∀ q ∈ p :: P, q ∈ P := fun q hq => by
    rcases List.mem_cons.mp hq with rfl | hq
    · exact hp
    · exact hq
  exact fun p₁ h₁ p₂ h₂ ch₁ ch₂ c₁ c₂ hd =>
    hu p₁ (hsub _ h₁) p₂ (hsub _ h₂) ch₁ ch₂ (btChain_mono hsub c₁) (btChain_mono hsub c₂) hd

/-- A pair whose output has a new capacity and a new digest keeps digests unique. -/
theorem digestsUnique_cons_newOut {p : (R × C) × (R × C)} (hroot : p.2.2 ∉ roots)
    (hself : p.1.2 ≠ p.2.2) (hP : ∀ q ∈ P, q.1.2 ≠ p.2.2 ∧ q.2.2 ≠ p.2.2)
    (hdig : ∀ q ∈ P, dig q.2.1 ≠ dig p.2.1) (hu : DigestsUnique dig roots P) :
    DigestsUnique dig roots (p :: P) := by
  intro p₁ h₁ p₂ h₂ ch₁ ch₂ c₁ c₂ hd
  rcases List.mem_cons.mp h₁ with e₁ | h₁ <;> rcases List.mem_cons.mp h₂ with e₂ | h₂
  · rw [e₁, e₂]
  · rw [e₁] at hd
    exact absurd hd.symm (hdig p₂ h₂)
  · rw [e₂] at hd
    exact absurd hd (hdig p₁ h₁)
  · exact hu p₁ h₁ p₂ h₂ ch₁ ch₂ ((btChain_cons_newOut hroot hself hP c₁).1 (hP p₁ h₁).1)
      ((btChain_cons_newOut hroot hself hP c₂).1 (hP p₂ h₂).1) hd

/-- A pair whose input has a new capacity has no chain to its input, and keeps digests unique. -/
theorem digestsUnique_cons_newIn {p : (R × C) × (R × C)} (hroot : p.1.2 ∉ roots)
    (hself : p.1.2 ≠ p.2.2) (hP : ∀ q ∈ P, q.1.2 ≠ p.1.2 ∧ q.2.2 ≠ p.1.2)
    (hu : DigestsUnique dig roots P) : DigestsUnique dig roots (p :: P) := by
  have hnone : ∀ ch, ¬ BTChain roots (p :: P) p.1 ch := by
    intro ch hch
    have hold := btChain_cons_newIn hroot hself hP hch
    cases ch with
    | nil => exact hroot hold
    | cons q ch => exact (hP q hold.1).2 hold.2.1
  intro p₁ h₁ p₂ h₂ ch₁ ch₂ c₁ c₂ hd
  rcases List.mem_cons.mp h₁ with e₁ | h₁
  · rw [e₁] at c₁
    exact absurd c₁ (hnone ch₁)
  rcases List.mem_cons.mp h₂ with e₂ | h₂
  · rw [e₂] at c₂
    exact absurd c₂ (hnone ch₂)
  exact hu p₁ h₁ p₂ h₂ ch₁ ch₂ (btChain_cons_newIn hroot hself hP c₁)
    (btChain_cons_newIn hroot hself hP c₂) hd

variable [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C] [DecidableEq D]

/-- The escape sets of a digest collision: the states whose rate has the digest of a known
output. -/
def digEsc (dig : R → D) (h : List ((R × C) × (R × C))) (_t : PermQuery (R × C)) :
    Finset (R × C) :=
  univ.filter fun s => dig s.1 ∈ ((dom h).image (lookup h)).image fun y => dig y.1

/-- The escape sets of the tree's two events: a known capacity, or a known output's digest. -/
def treeEsc (roots : Finset C) (dig : R → D) (h : List ((R × C) × (R × C)))
    (t : PermQuery (R × C)) : Finset (R × C) :=
  capEsc roots h t ∪ digEsc dig h t

/-- An answer outside `digEsc` has the digest of no known output. -/
theorem digest_ne_of_not_mem_digEsc {σ : Perm (R × C)} {h : List ((R × C) × (R × C))}
    (hh : Agrees σ h) {t : PermQuery (R × C)} {u : R × C} (hu : u ∉ digEsc dig h t) :
    ∀ q ∈ h, dig q.2.1 ≠ dig u.1 := by
  intro q hq hd
  refine hu ?_
  simp only [digEsc, mem_filter, mem_univ, true_and, mem_image]
  exact ⟨q.2, ⟨q.1, (lookup_of_mem hh hq).1, (lookup_of_mem hh hq).2⟩, hd⟩

/-- **Unique digests.** After a trace of the permutation `σ` in which no entry the earlier pairs
do not answer has an answer of a known capacity or of a known output's digest, the pairs whose
input has a chain to a root have distinct output digests. -/
theorem digestsUnique_known {σ : Perm (R × C)}
    {esc : List ((R × C) × (R × C)) → PermQuery (R × C) → Finset (R × C)}
    (hcap : ∀ h t, capEsc roots h t ⊆ esc h t) (hdg : ∀ h t, digEsc dig h t ⊆ esc h t) :
    ∀ {h : List ((R × C) × (R × C))} {tr : List (PermQuery (R × C) × (R × C))},
      (∀ e ∈ tr, e.2 = answer σ e.1) → Agrees σ h → DigestsUnique dig roots h →
        ¬ TraceEscapes esc h tr → DigestsUnique dig roots (known h tr)
  | _, [], _, _, hu, _ => hu
  | h, (t, u) :: tr, htr, hh, hu, hE => by
    have hu' : u = answer σ t := htr (t, u) (List.mem_cons_self ..)
    subst hu'
    simp only [TraceEscapes, not_or] at hE
    show DigestsUnique dig roots (known (reveal t (answer σ t) :: h) tr)
    refine digestsUnique_known hcap hdg (h := reveal t (answer σ t) :: h) (tr := tr)
      (fun e he => htr e (List.mem_cons_of_mem _ he)) (agrees_reveal_cons.mpr ⟨hh, rfl⟩) ?_ hE.2
    by_cases hk : Known h t
    · exact digestsUnique_cons_of_mem (reveal_mem_of_known hh hk) hu
    · have hnot : answer σ t ∉ esc h t := fun hm => hE.1 ⟨hk, hm⟩
      have hc : (answer σ t).2 ∉ knownCaps roots h t := fun hm =>
        hnot (hcap h t (by simp [capEsc, hm]))
      obtain ⟨hr, hcp, hP⟩ := not_mem_knownCaps hh hc
      cases t with
      | inl x =>
        exact digestsUnique_cons_newOut hr (Ne.symm hcp) hP
          (digest_ne_of_not_mem_digEsc hh fun hm => hnot (hdg h _ hm)) hu
      | inr y => exact digestsUnique_cons_newIn hr hcp hP hu

end Digests

section ReadVec

variable {F : Type*} {r c : ℕ}

theorem getD_take_of_lt {l : List F} {i n : ℕ} (h : i < n) (x : F) :
    (l.take n).getD i x = l.getD i x := by
  simp [List.getD_eq_getElem?_getD, h]

/-- **One hash's calls, for a vector.** `hash_anatomy` with the digest and the input as
vectors. -/
theorem hashVec_anatomy [AddMonoid F] (O : Block F r c → Block F r c) (root : Fin c → F)
    {n : ℕ} (v : Fin n → F) {d : ℕ} (hd : 0 < d) (hdr : d ≤ r) :
    ∃ (tr₁ : List (Block F r c × Block F r c)) (q : Block F r c) (B : List (Fin r → F)),
      (Duplex.hashVec d root v).trace O = tr₁ ++ [(q, O q)] ∧
      (Duplex.hashVec d root v).run O = digestOf d (O q).1 ∧
      Duplex.Follows O (0, root) B tr₁ q ∧
      decodeVec n B = v ∧
      (n ≤ r → tr₁ = []) := by
  obtain ⟨tr₁, q, B, htr, hrun, hf, hdec, hone⟩ :=
    Duplex.hash_anatomy O root (List.ofFn v) hd hdr
  refine ⟨tr₁, q, B, by simpa [Duplex.hashVec] using htr, ?_, hf, ?_, fun hn => hone (by simpa)⟩
  · simp only [Duplex.hashVec, OracleComp.run_map, hrun]
    funext i
    exact getD_take_of_lt i.isLt 0
  · funext i
    have hi : i.val < (List.ofFn v).length := by simp
    rw [decodeVec, ← getD_take_of_lt hi, hdec, List.getD_eq_getElem _ _ hi, List.getElem_ofFn]

variable [AddCommGroup F] [DecidableEq F]

/-- **Reading one hash.** Where chains and digests are unique among pairs `P` that hold a hash's
calls on `O`, `readVec` at the hash's digest returns its input. -/
theorem readVec_hashVec {roots : Finset (Fin c → F)} {root : Fin c → F} (hroot : root ∈ roots)
    {P : List (Block F r c × Block F r c)} {d : ℕ} (hu : ChainsUnique roots P)
    (hdu : DigestsUnique (digestOf d) roots P) (O : Block F r c → Block F r c) {n : ℕ}
    (v : Fin n → F) (hd : 0 < d) (hdr : d ≤ r)
    (hP : ∀ p ∈ (Duplex.hashVec d root v).trace O, p ∈ P) :
    readVec P root d n ((Duplex.hashVec d root v).run O) = some v := by
  obtain ⟨tr₁, q, B, htr, hrun, hf, hdec, -⟩ := hashVec_anatomy O root v hd hdr
  have hq : (q, O q) ∈ P := hP _ (by rw [htr]; simp)
  have hch : BTChain {root} P q (tr₁.reverse ++ []) :=
    Duplex.btChain_follows hf (fun p hp => hP p (by rw [htr]; simp [hp]))
      (by simp [BTChain])
  have hblocks : chainBlocks q (tr₁.reverse ++ []) = B.reverse ++ [] :=
    Duplex.chainBlocks_follows (ch₀ := []) (T := []) hf fun x => by simp [chainBlocks]
  have hlen : (tr₁.reverse ++ []).length ≤ Duplex.hashCalls r n d := by
    have h := OracleComp.length_trace_le (Duplex.queryBound_hash (r := r) root (List.ofFn v) d) O
    have h' : ((Duplex.hashVec d root v).trace O).length ≤ Duplex.hashCalls r n d := by
      simpa [Duplex.hashVec] using h
    rw [htr] at h'
    simp at h' ⊢
    omega
  have hsub : ({root} : Finset (Fin c → F)) ⊆ roots := singleton_subset_iff.mpr hroot
  have hall : ∀ x ∈ (P.filter fun p => digestOf d p.2.1 = digestOf d (O q).1).flatMap fun p =>
      (chainsUpTo P root (Duplex.hashCalls r n d) p.1).map fun ch =>
        decodeVec n (chainBlocks p.1 ch).reverse, x = v := by
    intro x hx
    simp only [List.mem_flatMap, List.mem_filter, List.mem_map, decide_eq_true_eq] at hx
    obtain ⟨p, ⟨hp, hpd⟩, ch, hpch, rfl⟩ := hx
    have hpc := (mem_chainsUpTo.mp hpch).1
    obtain rfl : p = (q, O q) :=
      hdu p hp _ hq ch _ (btChain_roots_mono hsub hpc) (btChain_roots_mono hsub hch) hpd
    rw [hu q _ _ (btChain_roots_mono hsub hpc) (btChain_roots_mono hsub hch), hblocks]
    simpa using hdec
  have hmem : v ∈ (P.filter fun p => digestOf d p.2.1 = digestOf d (O q).1).flatMap fun p =>
      (chainsUpTo P root (Duplex.hashCalls r n d) p.1).map fun ch =>
        decodeVec n (chainBlocks p.1 ch).reverse := by
    simp only [List.mem_flatMap, List.mem_filter, List.mem_map, decide_eq_true_eq]
    refine ⟨(q, O q), ⟨hq, rfl⟩, tr₁.reverse ++ [], mem_chainsUpTo.mpr ⟨hch, hlen⟩, ?_⟩
    rw [hblocks]
    simpa using hdec
  rw [readVec, hrun]
  generalize (P.filter fun p => digestOf d p.2.1 = digestOf d (O q).1).flatMap (fun p =>
    (chainsUpTo P root (Duplex.hashCalls r n d) p.1).map fun ch =>
      decodeVec n (chainBlocks p.1 ch).reverse) = l at hall hmem
  cases l with
  | nil => simp at hmem
  | cons x l => simp [hall x (List.mem_cons_self ..)]

end ReadVec

namespace SpongeTree

variable {F : Type*} [AddCommGroup F] [DecidableEq F] {r c : ℕ} (T : SpongeTree F c)

/-- **The reader on pairs.** Where chains and digests are unique among pairs `P` that hold every
call a path makes on `O`, the reader at the path's digest and position returns the path's
leaf. -/
theorem read_pathDigestM {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) {P : List (Block F r c × Block F r c)}
    (hu : ChainsUnique roots P) (hdu : DigestsUnique (digestOf T.digest) roots P)
    (O : Block F r c → Block F r c) (hd : 0 < T.digest) (hdr : T.digest ≤ r) (leaf : T.Leaf) :
    ∀ path : List (Step T.Digest T.arity),
      (∀ p ∈ (T.pathDigestM leaf path).trace O, p ∈ P) →
        read (T.readLeaf P) (T.readNode P) ((T.pathDigestM leaf path).run O)
          (path.map Prod.fst) = some leaf
  | [], hP => readVec_hashVec hleaf hu hdu O leaf hd hdr hP
  | (i, kids) :: path, hP => by
    simp only [pathDigestM, OracleComp.bind_eq, OracleComp.trace_bind, OracleComp.run_bind]
      at hP ⊢
    have ih := read_pathDigestM hleaf hnode hu hdu O hd hdr leaf path
      fun p hp => hP p (List.mem_append_left _ hp)
    have hn := readVec_hashVec hnode hu hdu O
      (Duplex.flat (Function.update kids i ((T.pathDigestM leaf path).run O))) hd hdr
      fun p hp => hP p (List.mem_append_right _ hp)
    simp only [List.map_cons, read, readNode]
    rw [show T.nodeHash (Function.update kids i ((T.pathDigestM leaf path).run O)) =
      Duplex.hashVec T.digest T.nodeRoot
        (Duplex.flat (Function.update kids i ((T.pathDigestM leaf path).run O))) from rfl, hn]
    simpa using ih

variable [Fintype F]

/-- **Extraction, deterministic form.** Let `tr` be a trace of forward and backward queries to a
permutation `σ` in which no fresh answer has a known capacity or a known output's digest
(`treeEsc`), for roots that include the leaf and node capacities. If `tr` holds every call a path
makes, and the path verifies against `rt`, the reader returns the path's leaf at its position. -/
theorem readTree_eq_of_verifiesOn {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    {σ : Perm (Block F r c)} {tr : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr)
    {rt : T.Digest} {leaf : T.Leaf} {path : List (Step T.Digest T.arity)}
    (hin : ∀ p ∈ (T.pathDigestM leaf path).trace σ, p ∈ known [] tr)
    (hv : T.VerifiesOn σ rt leaf path) :
    T.readTree tr rt (path.map Prod.fst) = some leaf := by
  have hu : ChainsUnique roots (known [] tr) :=
    chainsUnique_known htr (by simp [Agrees]) chainsUnique_nil fun h =>
      hE (traceEscapes_mono (fun _ _ => subset_union_left) h)
  have hdu : DigestsUnique (digestOf T.digest) roots (known [] tr) :=
    digestsUnique_known (fun _ _ => subset_union_left) (fun _ _ => subset_union_right) htr
      (by simp [Agrees]) digestsUnique_nil hE
  have hrun : (T.pathDigestM leaf path).run σ = rt := (T.run_pathDigestM σ leaf path).trans hv
  rw [readTree, ← hrun]
  exact T.read_pathDigestM hleaf hnode hu hdu σ hd hdr leaf path hin

/-- **Binding.** On such a trace, two paths to one position that verify against one root, with
all their calls in the trace, open the same leaf. -/
theorem leaf_unique_of_verifiesOn {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    {σ : Perm (Block F r c)} {tr : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr)
    {rt : T.Digest} {leaf₁ leaf₂ : T.Leaf} {path₁ path₂ : List (Step T.Digest T.arity)}
    (hpos : path₁.map Prod.fst = path₂.map Prod.fst)
    (hin₁ : ∀ p ∈ (T.pathDigestM leaf₁ path₁).trace σ, p ∈ known [] tr)
    (hin₂ : ∀ p ∈ (T.pathDigestM leaf₂ path₂).trace σ, p ∈ known [] tr)
    (hv₁ : T.VerifiesOn σ rt leaf₁ path₁) (hv₂ : T.VerifiesOn σ rt leaf₂ path₂) :
    leaf₁ = leaf₂ := by
  have h₁ := T.readTree_eq_of_verifiesOn hleaf hnode hd hdr htr hE hin₁ hv₁
  have h₂ := T.readTree_eq_of_verifiesOn hleaf hnode hd hdr htr hE hin₂ hv₂
  rw [hpos, h₂] at h₁
  exact (Option.some.inj h₁).symm

end SpongeTree

end HashTree

end ProtogaLattice.RoK
