import ProtogaLattice.Proofs.Transcript.Code.Agreement
import ProtogaLattice.Proofs.Transcript.Code.Extract
import ProtogaLattice.Proofs.Transcript.Code.ReedSolomon
import tests.Meta.AxiomAudit
import tests.V1.HashTree

/-!
# The code commitment: a Reed-Solomon code, a committed interleaved word, and its extractor

The layer of `paper/decisions/DR-041-refresh-certificate.md`, sections 1 and 3, above the hash
tree: a Reed-Solomon code on a geometric progression (`Proofs.Transcript.Code.ReedSolomon`), an
interleaved word committed in one tree (`Spec.Transcript.Code.Commit`), and the extractor that
reads the tree from a trace of permutation queries and corrects erasures
(`Proofs.Transcript.Code.Extract`).

* `V1ReedSolomon`: at v1's field, on the points `1, 2, …, 2^(n-1)` for any `n ≤ 2^25` and any
  `k ≤ n`, the points are distinct, the code has distance `n − k + 1`, and interpolation
  corrects fewer than `n − k + 1` erasures.
* `CodeCommitmentComplete`: an honest opening of a committed word verifies.
* `CodeCommitmentExtracts`: the extraction theorem, for any code with an erasure corrector.
* `ToyCodeExtracts`: its hypotheses hold on a toy: three messages of three symbols over
  `F_251`, encoded on eight points, committed in a tree of height three over the toy permutation
  of `tests.V1.HashTree`, and opened at four of the eight positions. Given that the trace of
  those openings has no collision, which a `#guard` computes, the extractor returns the
  messages.

The `#guard`s run the toy: the extractor returns the messages from four openings, the corrector
rejects a word with too many erasures or with an error, and for a committed word that differs
from a codeword at one position the extractor on every position returns `none` and on the other
seven returns the codeword's messages.
-/

namespace ProtogaLattice.Tests.CodeCommitment

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.HashTree ProtogaLattice.RoK.Code
  ProtogaLattice.Tests.HashTree

universe u

/-- DR-041's code at v1: on the points `1, 2, …, 2^(n-1)` of `F_q`, for a length `n ≤ 2^25` and
a message length `k ≤ n`, the points are distinct, two codewords differ in at least `n − k + 1`
positions, and `ReedSolomon.correct` is an erasure corrector up to that distance
(`RoK.Code.IsErasureCorrector`). -/
def V1ReedSolomon : Prop :=
  ∀ k n : ℕ, k ≤ n → n ≤ 2 ^ 25 →
    Function.Injective (ReedSolomon.geomPoints (2 : ZMod Params.v1Modulus) n) ∧
      HasDist (ReedSolomon.words (ReedSolomon.geomPoints (2 : ZMod Params.v1Modulus) n) k :
        Set (Fin n → ZMod Params.v1Modulus)) (n - k + 1) ∧
      IsErasureCorrector (ReedSolomon.words (ReedSolomon.geomPoints (2 : ZMod Params.v1Modulus) n)
        k : Set (Fin n → ZMod Params.v1Modulus)) (n - k + 1)
        (ReedSolomon.correct (ReedSolomon.geomPoints 2 n) k)

theorem v1ReedSolomon : V1ReedSolomon := fun _ _ hk hn =>
  ⟨Params.v1_geomPoints_injective_of_le hn,
    ReedSolomon.hasDist_words (Params.v1_geomPoints_injective_of_le hn),
    ReedSolomon.isErasureCorrector_correct (Params.v1_geomPoints_injective_of_le hn) hk⟩

/-- Whatever answers the permutation's calls, the honest opening of symbol `j` of a word of at
most `arity ^ h` symbols verifies against the word's commitment, at the `j`-th position. -/
def CodeCommitmentComplete : Prop :=
  ∀ (F : Type u) [Add F] [Zero F] (r c : ℕ) (T : SpongeTree F c)
    (O : Block F r c → Block F r c) (n h : ℕ) (W : Fin n → T.Leaf) (j : Fin n),
    n ≤ T.arity ^ h →
    T.VerifiesOn O (T.commit O h W) (W j) (T.openAt O h W j) ∧
      (T.openAt O h W j).map Prod.fst = digits T.arity h j

theorem codeCommitmentComplete : CodeCommitmentComplete.{u} :=
  fun _ _ _ _ _ T O _ _ W j hn => ⟨T.verifiesOn_openAt O hn W j, T.map_fst_openAt O hn W j⟩

/-- Extraction of an exact codeword. Let `tr` be a list of queries to a permutation `σ` as in
`Tests.HashTree.HashTreeReads`, with no escape, and let `ec` correct fewer than `d` erasures of a
code `C` of words of `n` rows. If the rows of a codeword `U` have openings that verify against
`rt`, with their calls in `tr`, at a set `S` of positions that misses fewer than `d`, then the
extractor, a function of `tr` and `rt`, returns `U`; no other codeword has those rows on `S`; and
every row with such an opening at any position is `U`'s or lies among the fewer than `d`
positions, none in `S`, where the word read from the trace differs from `U`. -/
def CodeCommitmentExtracts : Prop :=
  ∀ (F : Type u) [AddCommGroup F] [DecidableEq F] [Fintype F] (r c : ℕ) (T : SpongeTree F c)
    (roots : Finset (Fin c → F)) (σ : Perm (Block F r c))
    (tr : List (PermQuery (Block F r c) × Block F r c)) (rt : T.Digest) (n h d : ℕ)
    (C : Set (Fin n → T.Leaf)) (ec : (Fin n → Option T.Leaf) → Option (Fin n → T.Leaf))
    (U : Fin n → T.Leaf) (S : Finset (Fin n)),
    T.leafRoot ∈ roots → T.nodeRoot ∈ roots → 0 < T.digest → T.digest ≤ r →
    (∀ e ∈ tr, e.2 = PermQuery.answer σ e.1) →
    ¬ TraceEscapes (treeEsc roots (digestOf T.digest)) [] tr →
    IsErasureCorrector C d ec → U ∈ C → #Sᶜ < d →
    (∀ j ∈ S, T.OpensOn σ tr h rt j (U j)) →
    T.extract ec h S tr rt = some U ∧ (∀ U' ∈ C, (∀ j ∈ S, U' j = U j) → U' = U) ∧
      Disjoint S (disagree (T.readWord n h tr rt) U) ∧
      #(disagree (T.readWord n h tr rt) U) < d ∧
      ∀ (j : Fin n) (leaf : T.Leaf), T.OpensOn σ tr h rt j leaf →
        leaf = U j ∨ j ∈ disagree (T.readWord n h tr rt) U

theorem codeCommitmentExtracts : CodeCommitmentExtracts.{u} :=
  fun _ _ _ _ _ _ T _ _ _ _ _ _ _ _ _ _ _ hleaf hnode hd hdr htr hE hec hU hS hopen =>
    T.extract_eq_of_verifiesOn hleaf hnode hd hdr htr hE hec hU hS hopen

/-! ## A toy code and its commitment -/

/-- The toy field as a field. `Tests.HashTree.K` is the same type. -/
abbrev Kf := ZMod 251

instance : Fact (Nat.Prime 251) := ⟨by norm_num⟩

/-- Eight points of a geometric progression of ratio `6`. -/
def toyPoints : Fin 8 → Kf := ReedSolomon.geomPoints 6 8

theorem toyPoints_injective : Function.Injective toyPoints := by decide

/-- The toy code: messages of three symbols on eight points, of distance six. -/
def toyCode : LinearCode Kf 3 8 := ReedSolomon.code toyPoints toyPoints_injective (by decide)

/-- The toy tree: two children a node, rows of three elements, digests of two. -/
abbrev codeTree : SpongeTree Kf 2 := ⟨2, 3, 2, fun _ => 1, fun _ => 2⟩

def codeRoots : Finset (Fin 2 → Kf) := {codeTree.leafRoot, codeTree.nodeRoot}

def codePerm : Perm (Block Kf 4 2) := toy

def codeFn : Block Kf 4 2 → Block Kf 4 2 := toyFn

theorem codeFn_eq : codeFn = codePerm := toyFn_eq

def toyMsgs : Fin 3 → Fin 3 → Kf :=
  fun i s => ((17 * i.val * i.val + 29 * s.val + 5 * i.val * s.val * s.val + 3 : ℕ) : Kf)

/-- The interleaved codeword of the three messages, computed once. -/
def toyWord : Fin 8 → Fin 3 → Kf :=
  let rows := List.ofFn fun j => List.ofFn (toyCode.encodeRows toyMsgs j)
  fun j i => (rows.getD j []).getD i 0

theorem toyWord_eq : toyWord = toyCode.encodeRows toyMsgs := by
  funext j i
  fin_cases j <;> fin_cases i <;> rfl

/-- The four positions opened, of eight. -/
def openedList : List (Fin 8) := [1, 2, 5, 7]

def opened : Finset (Fin 8) := openedList.toFinset

/-- The trace on `O` of the honest openings of `W` at the positions `js`, as forward queries. -/
def openTrace (O : Block Kf 4 2 → Block Kf 4 2) (W : Fin 8 → Fin 3 → Kf) (js : List (Fin 8)) :
    List (PermQuery (Block Kf 4 2) × Block Kf 4 2) :=
  js.flatMap fun j =>
    ((codeTree.pathDigestM (r := 4) (W j) (codeTree.openAt O 3 W j)).trace O).map
      fun e => (.inl e.1, e.2)

/-- The hypotheses of `SpongeTree.extractMessages_eq_of_verifiesOn` hold on the toy, given that
the trace of the four honest openings has no collision: from that trace and the commitment, the
extractor returns the three messages. -/
def ToyCodeExtracts : Prop :=
  collides codeRoots 2 [] (openTrace codeFn toyWord openedList) = false →
    codeTree.extractMessages toyCode (ReedSolomon.correct toyPoints 3) 3 opened
      (openTrace codeFn toyWord openedList) (codeTree.commit codeFn 3 toyWord) = some toyMsgs

theorem toyCodeExtracts : ToyCodeExtracts := by
  intro hcol
  rw [codeFn_eq] at hcol ⊢
  have hE : ¬ TraceEscapes (treeEsc codeRoots (digestOf codeTree.digest)) []
      (openTrace codePerm toyWord openedList) := by
    rw [traceEscapes_iff_collides, hcol]
    simp
  have htr : ∀ e ∈ openTrace codePerm toyWord openedList,
      e.2 = PermQuery.answer codePerm e.1 := by
    intro e he
    simp only [openTrace, List.mem_flatMap, List.mem_map] at he
    obtain ⟨_, _, e', he', rfl⟩ := he
    exact (OracleComp.eq_of_mem_trace he' : e'.2 = codePerm e'.1)
  have hec : IsErasureCorrector (toyCode.words : Set (Fin 8 → Kf)) (8 - 3 + 1)
      (ReedSolomon.correct toyPoints 3) := by
    rw [toyCode, ReedSolomon.words_code]
    exact ReedSolomon.isErasureCorrector_correct toyPoints_injective (by decide)
  refine codeTree.extractMessages_eq_of_verifiesOn (r := 4) (roots := codeRoots)
    (by simp [codeRoots]) (by simp [codeRoots]) (by decide) (by decide) htr hE toyCode hec
    (by decide) toyMsgs (by decide) fun j hj => ?_
  rw [← toyWord_eq]
  exact ⟨codeTree.openAt codePerm 3 toyWord j,
    codeTree.map_fst_openAt codePerm (by decide) toyWord j,
    fun p hp => mem_known.mpr (Or.inr ⟨(.inl p.1, p.2),
      List.mem_flatMap.mpr ⟨j, List.mem_toFinset.mp hj, List.mem_map_of_mem hp⟩, rfl⟩),
    codeTree.verifiesOn_openAt codePerm (by decide) toyWord j⟩

/-- `MutualCorrelatedAgreement` typechecks for the toy code with the generator of two words, and
holds at the trivial error `1`. -/
theorem toyAgreement_one :
    MutualCorrelatedAgreement (toyCode.words : Set (Fin 8 → Kf)) (pairGen (F := Kf)) 2 1 :=
  mutualCorrelatedAgreement_one _ _ _

def showMsgs (M : Option (Fin 3 → Fin 3 → Kf)) : Option (List (List ℕ)) :=
  M.map fun M => List.ofFn fun i => List.ofFn fun s => (M i s).val

def toyRoot : Fin 2 → Kf :=
  let rt := List.ofFn (codeTree.commit codeFn 3 toyWord)
  fun i => rt.getD i 0

#guard collides codeRoots 2 [] (openTrace codeFn toyWord openedList) == false

#guard (List.finRange 8).all fun j =>
  decide (codeTree.VerifiesOn codeFn toyRoot (toyWord j) (codeTree.openAt codeFn 3 toyWord j))

#guard showMsgs (codeTree.extractMessages toyCode (ReedSolomon.correct toyPoints 3) 3 opened
    (openTrace codeFn toyWord openedList) toyRoot) == showMsgs (some toyMsgs)

#guard (List.finRange 8).map (fun j =>
    (codeTree.readWord 8 3 (openTrace codeFn toyWord openedList) toyRoot j).isSome) ==
  [false, true, true, false, false, true, false, true]

#guard showMsgs (codeTree.extractMessages toyCode (ReedSolomon.correct toyPoints 3) 3
    (opened.erase 1) (openTrace codeFn toyWord openedList) toyRoot) == showMsgs (some toyMsgs)

#guard (codeTree.extractMessages toyCode (ReedSolomon.correct toyPoints 3) 3
    ((opened.erase 1).erase 2) (openTrace codeFn toyWord openedList) toyRoot).isNone

/-- The first toy codeword with erasures outside `keep` and the symbol at `bad` changed. -/
def toyRow (keep : List (Fin 8)) (bad : Option (Fin 8)) : Fin 8 → Option Kf :=
  fun j => if j ∈ keep then some (if bad = some j then toyWord j 0 + 1 else toyWord j 0) else none

#guard (ReedSolomon.correct toyPoints 3 (toyRow [0, 4, 6] none)).map List.ofFn ==
  some (List.ofFn fun j => toyWord j 0)

#guard (ReedSolomon.correct toyPoints 3 (toyRow [0, 4] none)).isNone

#guard (ReedSolomon.correct toyPoints 3 (toyRow [0, 2, 4, 6] (some 4))).isNone

#guard hammingDist (toyCode.enc (toyMsgs 0)) (toyCode.enc (toyMsgs 1)) ≥ 6

/-- The toy codeword with the row at position `5` changed: not a codeword, at distance one. -/
def badWord : Fin 8 → Fin 3 → Kf :=
  Function.update toyWord 5 fun i => toyWord 5 i + 1

def badRoot : Fin 2 → Kf :=
  let rt := List.ofFn (codeTree.commit codeFn 3 badWord)
  fun i => rt.getD i 0

def badTrace : List (PermQuery (Block Kf 4 2) × Block Kf 4 2) :=
  openTrace codeFn badWord (List.finRange 8)

#guard collides codeRoots 2 [] badTrace == false

#guard (codeTree.extractMessages toyCode (ReedSolomon.correct toyPoints 3) 3 univ badTrace
  badRoot).isNone

#guard showMsgs (codeTree.extractMessages toyCode (ReedSolomon.correct toyPoints 3) 3
    (univ.erase 5) badTrace badRoot) == showMsgs (some toyMsgs)

#guard (List.finRange 8).filter (fun j => decide (j ∈ disagree (codeTree.readWord 8 3 badTrace
  badRoot) toyWord)) == [5]

#audit_axioms ProtogaLattice.Tests.CodeCommitment.v1ReedSolomon
#audit_axioms ProtogaLattice.Tests.CodeCommitment.codeCommitmentComplete
#audit_axioms ProtogaLattice.Tests.CodeCommitment.codeCommitmentExtracts
#audit_axioms ProtogaLattice.Tests.CodeCommitment.toyPoints_injective
#audit_axioms ProtogaLattice.Tests.CodeCommitment.codeFn_eq
#audit_axioms ProtogaLattice.Tests.CodeCommitment.toyWord_eq
#audit_axioms ProtogaLattice.Tests.CodeCommitment.toyCodeExtracts
#audit_axioms ProtogaLattice.Tests.CodeCommitment.toyAgreement_one

end ProtogaLattice.Tests.CodeCommitment
