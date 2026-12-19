import W24DuplexJob
import W24ShortResolution
import W24ShortCalls
import W24LinkedHeader
import W24LinkedCalls

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.AddressBinding

open NightstreamFPrime.Spec.Compression.Akita
open Factored.Small.Ideal
open Short (Job Point masked erase page DigestValue)
open W24Link.Work.Law (Stage stage)
open Transaction.Wire.Native.Responses
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id : Type}

/-- Akita (ePrint 2026/1983), message keys preceding Definition 10.15 and Lemma 10.47. -/
structure Transcript (Id : Type) where
  submission : Factored.Small.Submission Id
  e : DigestValue
  t : DigestValue

def header (i : Fin 75) : Fin 568 := ⟨i.val, by omega⟩
def opening (i : Stage) : Fin 568 := ⟨stage i, by unfold stage; omega⟩

def encode (x : Transcript Id) (i : Fin 568) : Point Id :=
  masked (request x.submission i.val) x.e x.t

theorem rank_eq (x : Transcript Id) (i : Fin 568) :
    (encode x i).base.rest.length = i.val := by
  rw [encode, masked, Short.mapKey_length, rank _ i.isLt.le]

theorem page_eq (x : Transcript Id) (i : Fin 568) {j : ℕ} (h : j ≤ i.val) :
    page (encode x i).base j = erase j (x.submission.pages j) := by
  rw [encode, masked, Short.page_mapKey _ _ (by rw [rank _ i.isLt.le]; exact h)]
  exact congrArg (erase j) (Short.page_request _ i.isLt.le h)

theorem encode_eq_iff (x y : Transcript Id) (i k : Fin 568) :
    encode x i = encode y k ↔
      i = k ∧
      (∀ j ≤ i.val, erase j (x.submission.pages j) = erase j (y.submission.pages j)) ∧
      (567 ≤ i.val → x.e = y.e) ∧ (474 ≤ i.val → x.t = y.t) := by
  constructor
  · intro eq
    have same : i = k := Fin.ext (by rw [← rank_eq x i, ← rank_eq y k, eq])
    subst k
    refine ⟨rfl, fun j hj => ?_, fun he => ?_, fun ht => ?_⟩
    · rw [← page_eq x i hj, ← page_eq y i hj, eq]
    · simpa only [encode, masked, rank _ i.isLt.le, ite_eq_left he, Option.some.injEq]
        using congrArg Point.tagE eq
    · simpa only [encode, masked, rank _ i.isLt.le, ite_eq_left ht, Option.some.injEq]
        using congrArg Point.tagT eq
  · rintro ⟨rfl, pages, he, ht⟩
    exact Short.masked_congr _ _ i.val i.isLt.le pages he ht

theorem earlier {x y : Transcript Id} {i k : Fin 568} (eq : encode x i = encode y k)
    (j : Fin 568) (le : j ≤ i) : encode x j = encode y j := by
  obtain ⟨_, pages, he, ht⟩ := (encode_eq_iff _ _ _ _).mp eq
  exact (encode_eq_iff _ _ _ _).mpr ⟨rfl, fun a h => pages a (h.trans le),
    fun h => he (h.trans le), fun h => ht (h.trans le)⟩

theorem prior_answers {B : Type} {x y : Transcript Id} {i k : Fin 568}
    (eq : encode x i = encode y k) {fs gs : Point Id → B}
    (agree : ∀ p, p.base.rest.length < i.val → fs p = gs p)
    (j : Fin 568) (lt : j < i) : fs (encode x j) = gs (encode y j) := by
  rw [agree _ (by rw [rank_eq]; exact lt), earlier eq j lt.le]

theorem domains (x y : Transcript Id) (i : Fin 75) (j : Stage) :
    encode x (header i) ≠ encode y (opening j) := by
  intro eq
  have h := (encode_eq_iff _ _ _ _).mp eq |>.1
  have bad : i.val = 75 + j.val := congrArg Fin.val h
  omega

theorem distinct (x : Transcript Id) : (List.ofFn (encode x)).Nodup :=
  List.nodup_ofFn.mpr fun _ _ h => ((encode_eq_iff _ _ _ _).mp h).1

def Effective (p : Point Id) := ∃ x : Transcript Id, ∃ i, encode x i = p

theorem uniform [Finite Id] {B : Type} [Fintype B] (score : (Point Id → B) → ℝ) :
    (𝔼 fs : Point Id → B, score fs) =
      𝔼 valid : {p : Point Id // Effective p} → B,
      𝔼 other : {p : Point Id // ¬ Effective p} → B,
        score (fun p => if h : Effective p then valid ⟨p, h⟩ else other ⟨p, h⟩) := by
  let split := Equiv.piEquivPiSubtypeProd (Effective (Id := Id)) (fun _ => B)
  rw [Fintype.expect_equiv split _ (fun pair => score (split.symm pair))
    (fun fs => by rw [split.symm_apply_apply]), NightstreamFPrime.Spec.Checkpoint.expect_pair]
  rfl

def replay (x : Job Id) (y : W24Link.Coupling.Y) (e t : DigestValue) : Transcript Id :=
  ⟨x.restored (Job.replies e t) y, e, t⟩

theorem commitment (x : Job Id) (y : W24Link.Coupling.Y) (e t : DigestValue) (i : Fin 568) :
    (encode (replay x y e t) i).base.first.data.1 = (x.entry, x.payload) := rfl

theorem snapshots (x : Job Id) (d d' : ByteArray → ByteArray)
    (u u' : W24Link.Coupling.Y) (i i' : Stage) (j : Stage) (le : j ≤ i) (le' : j ≤ i') :
    (page (x.suffix d i u).base (stage j)).requests =
      (page (x.suffix d' i' u').base (stage j)).requests := by
  have atJob (q : ByteArray → ByteArray) (v : W24Link.Coupling.Y) (k : Stage) (h : j ≤ k) :
      (page (x.suffix q k v).base (stage j)).requests =
        ((x.pending q v []).pages (stage j)).requests := by
    have hi : stage k ≤ 568 := (opening k).isLt.le
    have hj : stage j ≤ stage k := Nat.add_le_add_left h 75
    rw [Job.suffix, masked, Short.page_mapKey _ _ (by rw [rank _ hi]; exact hj)]
    rw [request, Short.page_request _ hi hj]
    rfl
  rw [atJob d u i le, atJob d' u' i' le']
  simp only [Job.pending, ite_eq_right (show ¬ stage j < 75 by unfold stage; omega)]
  rfl

theorem replay_prefix (x : Job Id) {y y' : W24Link.Coupling.Y} {e t e' t' : DigestValue}
    (ok : Replay.verifyProof (x.publicFor (Job.replies e t) y) x.proof = .verdict .accept)
    (ok' : Replay.verifyProof (x.publicFor (Job.replies e' t') y') x.proof = .verdict .accept)
    (i : Stage) (prior : ∀ j : Stage, j < i → y j = y' j) :
    encode (replay x y e t) (opening i) = encode (replay x y' e' t') (opening i) := by
  let d := Job.replies e t
  exact (x.suffix_key d y e t ok i y (fun _ _ => rfl)).symm.trans
    (x.suffix_key d y' e' t' ok' i y prior)

theorem nonce (x : Job Id) (y : W24Link.Coupling.Y) (e t : DigestValue)
    (ok : Replay.verifyProof (x.publicFor (Job.replies e t) y) x.proof = .verdict .accept)
    (i : Stage) :
    nonceAt (encode (replay x y e t) (opening i)) = some (replayNonce x (Job.replies e t) y i) := by
  have eq := x.suffix_key (Job.replies e t) y e t ok i y (fun _ _ => rfl)
  rw [← show x.suffix (Job.replies e t) i y = encode (replay x y e t) (opening i) from eq]
  exact suffix_workNonce _ _ _ ok _ _ _

theorem earlier_nonce {x x' : Job Id} {y y' : W24Link.Coupling.Y}
    {e t e' t' : DigestValue} {i k : Fin 568}
    (ok : Replay.verifyProof (x.publicFor (Job.replies e t) y) x.proof = .verdict .accept)
    (ok' : Replay.verifyProof (x'.publicFor (Job.replies e' t') y') x'.proof = .verdict .accept)
    (eq : encode (replay x y e t) i = encode (replay x' y' e' t') k)
    (j : Stage) (le : opening j ≤ i) :
    replayNonce x (Job.replies e t) y j = replayNonce x' (Job.replies e' t') y' j := by
  apply Option.some.inj
  rw [← nonce _ _ _ _ ok j, ← nonce _ _ _ _ ok' j, earlier eq _ le]

abbrev Call (Id : Type) := Point Id ⊕ Short.Input

def expected (x : Transcript Id) (e : Short.Atom) (t : Short.Stripe) : List (Call Id) :=
  (List.ofFn (encode x)).map Sum.inl ++ [.inr (.inl e), .inr (.inr t)]

theorem no_repeats (x : Transcript Id) (e : Short.Atom) (t : Short.Stripe) :
    (expected x e t).Nodup := by
  rw [expected, List.nodup_append]
  refine ⟨(distinct x).map Sum.inl_injective, by simp, ?_⟩
  rintro a ha b hb rfl
  obtain ⟨p, _, rfl⟩ := List.mem_map.mp ha
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hb
  rcases hb with h | h <;> cases h

private theorem coverage {x : Transcript Id} {e : Short.Atom} {t : Short.Stripe} {tr : List (Call Id)}
    (size : tr.length = 570) (he : Sum.inr (.inl e) ∈ tr) (ht : Sum.inr (.inr t) ∈ tr)
    (early : ∀ i, Sum.inl (encode x (header i)) ∈ tr)
    (late : ∀ i, Sum.inl (encode x (opening i)) ∈ tr) :
    (expected x e t).Perm tr := by
  have count : tr.length ≤ (expected x e t).length := by
    rw [size, expected, List.length_append, List.length_map, List.length_ofFn]
    exact le_rfl
  refine List.Subperm.perm_of_length_le ((no_repeats x e t).subperm ?_) count
  intro a h
  rcases List.mem_append.mp h with h | h
  · obtain ⟨p, hp, rfl⟩ := List.mem_map.mp h
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hp
    by_cases low : i.val < 75
    · exact early ⟨i.val, low⟩
    obtain ⟨j, same⟩ := W24Link.Work.Law.covered i.val (by omega) i.isLt
    rw [← show opening j = i from Fin.ext same]
    exact late j
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl | rfl
    · exact he
    · exact ht

theorem small_queries {cfg : Protocol Id} (p : Raw.Packet Id) (fs : Short.Oracle Id) (hash : Short.Hash)
    {v : Short.Result cfg} (found : (Short.verify cfg p).eval fs hash = some v) (ok : v.Accepted) :
    let x := replay (Short.job v.packet v.reading.draws) v.reading.opening v.e v.t
    (expected x v.reading.blocks.1 v.reading.blocks.2).Perm ((Short.verify cfg p).trace fs hash) ∧
    (∀ i, v.reading.fields i = (fs (encode x (header i))).1 i) ∧
    ∀ i, v.reading.opening i = (fs (encode x (opening i))).2 i := by
  intro x
  have sub : x.submission = v.submission :=
    Short.job_restored v.packet v.reading.draws v.reading.opening
  have key (i : Fin 568) : encode x i = v.address i.val := by
    rw [encode, sub]
    rfl
  obtain ⟨he, ht, early, late⟩ := Short.calls cfg (.done p) fs hash found
  have len := Short.trace_found cfg (.done p) fs hash found
  have size : ((Short.check cfg (.done p)).trace fs hash).length = 570 := by
    rw [len]
    simp only [List.length_append, List.length_map, Short.inspect_queries]
    rfl
  have first (i : Fin 75) : v.reading.fields i = (fs (encode x (header i))).1 i ∧
      Sum.inl (encode x (header i)) ∈ (Short.verify cfg p).trace fs hash := by
    obtain ⟨u, prior, value, mem⟩ := early i
    rw [v.header_key i u prior] at value mem
    rw [key]
    exact And.intro value mem
  have second (i : Stage) : v.reading.opening i = (fs (encode x (opening i))).2 i ∧
      Sum.inl (encode x (opening i)) ∈ (Short.verify cfg p).trace fs hash := by
    obtain ⟨u, prior, value, mem⟩ := late i
    rw [Short.suffix_key v ok i u prior] at value mem
    rw [key]
    exact And.intro value mem
  exact ⟨coverage (x := x) size he ht (fun i => (first i).2) (fun i => (second i).2),
    fun i => (first i).1, fun i => (second i).1⟩

open Pieces.V2.Linked in
theorem linked_queries {cfg : Verifier.Protocol Id} (p : Raw.Packet Id) (fs : Verifier.Oracle Id)
    (hash : Short.Hash) {v : Verifier.Result cfg}
    (found : (Verifier.verify cfg p).eval fs hash = some v) (ok : v.Accepted) :
    let x := replay v.reading.job v.reading.opening v.e v.t
    (expected x v.reading.blocks.1 v.reading.blocks.2).Perm ((Verifier.verify cfg p).trace fs hash) ∧
    (∀ i, v.reading.fields i = Law.read i (fs (encode x (header i))).1) ∧
    ∀ i, v.reading.opening i = (fs (encode x (opening i))).2 i := by
  intro x
  obtain ⟨he, ht, early, late⟩ := Verifier.calls cfg (.done p) fs hash found
  have len := Verifier.trace_found cfg (.done p) fs hash found
  have size : ((Verifier.check cfg (.done p)).trace fs hash).length = 570 := by
    rw [len]
    simp only [List.length_append, List.length_map, Verifier.inspect_queries]
    rfl
  have first (i : Fin 75) : v.reading.fields i = Law.read i (fs (encode x (header i))).1 ∧
      Sum.inl (encode x (header i)) ∈ (Verifier.verify cfg p).trace fs hash := by
    obtain ⟨u, prior, value, mem⟩ := early i
    rw [v.header_key i u prior] at value mem
    exact And.intro value mem
  have second (i : Stage) : v.reading.opening i = (fs (encode x (opening i))).2 i ∧
      Sum.inl (encode x (opening i)) ∈ (Verifier.verify cfg p).trace fs hash := by
    obtain ⟨u, prior, value, mem⟩ := late i
    have eq : Verifier.suffix v.reading.packet v.reading.draws i u = v.address (stage i) :=
      v.reading.job.suffix_key Replay.Keccak.sha3_256 v.reading.opening v.e v.t ok.2.2 i u prior
    rw [eq] at value mem
    exact And.intro value mem
  exact ⟨coverage (x := x) size he ht (fun i => (first i).2) (fun i => (second i).2),
    fun i => (first i).1, fun i => (second i).1⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.rank_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.page_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.encode_eq_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.earlier
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.prior_answers
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.domains
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.distinct
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.uniform
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.commitment
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.snapshots
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.replay_prefix
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.nonce
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.earlier_nonce
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.no_repeats
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.small_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.AddressBinding.linked_queries

end
end ProtogaLattice.Akita.Fresh24.AddressBinding
