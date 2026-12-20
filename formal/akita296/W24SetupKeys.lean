import W24ReplayFoldRoot
import W24ReplayFoldTrace
import W24SetupSlices

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Akita.Setup (Instance view shared)
open Replayer

noncomputable section

def FoldMatch (s : Supply) (pub : Public) (level : Fin 6) : Prop :=
  ∀ i : Fin (2 ^ 20), i.val < (fold24 level).setupCount →
    s i = (Poly.get (foldSetup pub level) i.val).toZq

namespace FoldMatch

variable {s : Supply} {pub : Public} {level : Fin 6} (h : FoldMatch s pub level)

local notation "a" => flatOf (foldSetup pub level)
local notation "ncoeff" => Fold.setupCount (fold24 level)

include h

theorem view_eq (I : Instance) (fits : I.size ≤ ncoeff) : view I a = view I s := by
  have cap : ncoeff ≤ 2 ^ 20 := by fin_cases level <;> decide
  ext r c
  refine ext_coeff fun l small => ?_
  have lt := (I.index_lt r c small).trans_le fits
  rw [view_flatOf, Poly.coeff_toRq _ small, viewEntry, Poly.ring, Poly.get_ofFn _ small,
    view, Matrix.of_apply, coeff_ofCoeffs _ small, dite_eq_left (lt.trans_le cap)]
  exact (h ⟨_, lt.trans_le cap⟩ lt).symm

theorem shared_eq (d n width : ℕ) [NeZero d] {cols : Type} (code : cols → Fin width)
    (fits : n * width * d ≤ ncoeff) :
    shared a d n width code = shared s d n width code := by
  unfold shared
  rw [h.view_eq ⟨d, n, width, false, 0⟩ fits]

theorem path_eq (chain : Option ChainShape) (fits : ∀ I ∈ pathInstances chain, I.size ≤ ncoeff) :
    PathKey.ofSetup a chain = PathKey.ofSetup s chain := by
  cases chain with
  | none => rfl
  | some c =>
    simp only [pathInstances, List.forall_mem_cons] at fits
    simp only [PathKey.ofSetup, h.view_eq _ fits.1, h.view_eq _ fits.2.1]
    rfl

theorem key_eq (T : Shape) (fits : ∀ I ∈ T.instances false 0, I.size ≤ ncoeff) :
    Key.ofSetup a T = Key.ofSetup s T := by
  simp only [Shape.instances, List.forall_mem_cons] at fits
  unfold Key.ofSetup
  rw [h.shared_eq T.innerDegree T.innerRank _ T.innerSetupCode fits.1,
    h.shared_eq T.outerDegree T.outerRank _ T.outerSetupCode fits.2.1,
    h.path_eq T.chain fits.2.2]

theorem opening_eq {T : Shape} (O : OpeningShape T) (fits : ∀ I ∈ O.instances, I.size ≤ ncoeff) :
    OpeningKey.ofSetup a O = OpeningKey.ofSetup s O := by
  simp only [OpeningShape.instances, List.forall_mem_cons] at fits
  unfold OpeningKey.ofSetup
  rw [h.shared_eq O.openDegree O.openRank _ O.openSetupCode fits.1, h.path_eq O.chain fits.2]

theorem batch_eq {n : ℕ} (B : Batch (Fin n)) (fits : ∀ I ∈ B.openInstances, I.size ≤ ncoeff) :
    Batch.OpenKey.ofSetup a B = Batch.OpenKey.ofSetup s B := by
  simp only [Batch.openInstances, List.forall_mem_cons] at fits
  unfold Batch.OpenKey.ofSetup
  rw [h.shared_eq B.openDegree B.openRank _ B.openSetupCode fits.1, h.path_eq B.chain fits.2]

end FoldMatch

variable (s : Supply) (pub : Public) (proof : ByteArray) (messages : Array Message)

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]

theorem rootChain_of_match (h : FoldMatch s pub 0) (g : Fin 1) :
    ((rootStatementIn pub proof messages E).key g).chain = (keys s g).chain :=
  h.path_eq (root.shape g).chain (by fin_cases g; decide)

theorem rootOpenChain_of_match (h : FoldMatch s pub 0) :
    (rootStatementIn pub proof messages E).openKey.chain = (Batch.OpenKey.ofSetup s root).chain :=
  h.path_eq root.chain (by decide)

theorem rootOver_of_match (h : FoldMatch s pub 0) :
    ((rootStatementIn pub proof messages E).over s).key = keys s ∧
    ((rootStatementIn pub proof messages E).over s).openKey = Batch.OpenKey.ofSetup s root := by
  constructor
  · funext g
    exact congrArg (fun path => (⟨(keys s g).inner, (keys s g).outer, path⟩ : Key (root.shape g)))
      (rootChain_of_match s pub proof messages E h g)
  · exact congrArg (fun path => (⟨(Batch.OpenKey.ofSetup s root).matrix, path⟩ : root.OpenKey))
      (rootOpenChain_of_match s pub proof messages E h)

open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "K" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

theorem rootKeys_of_match (h : FoldMatch s pub 0) : RootKeys s pub proof messages :=
  let eq := rootOver_of_match s pub proof messages K h
  ⟨eq.1, eq.2⟩

theorem view_requires_match (I : Instance) (arr : Array Fq)
    (eq : view I (flatOf arr) = view I s) (p : Fin (2 ^ 20)) (inside : p.val < I.size) :
    s p = (Poly.get arr p.val).toZq := by
  let r : Fin I.rows := ⟨p / I.degree / I.cols, I.row_lt inside⟩
  let c : Fin I.cols := ⟨p / I.degree % I.cols, Nat.mod_lt _ (I.cols_pos inside)⟩
  have index : (r.val * I.cols + c.val) * I.degree + p.val % I.degree = p.val := by
    dsimp only [r, c]
    rw [Nat.div_add_mod', Nat.div_add_mod']
  have small := Nat.mod_lt p.val (NeZero.pos I.degree)
  have entry := congrArg (fun M => coeff (M r c) (p.val % I.degree)) eq
  rw [view_flatOf, Poly.coeff_toRq _ small, viewEntry, Poly.ring, Poly.get_ofFn _ small,
    view, Matrix.of_apply, coeff_ofCoeffs _ small, index, dite_eq_left p.isLt] at entry
  exact entry.symm

theorem key_requires_match (T : Shape) (arr : Array Fq)
    (eq : Key.ofSetup (flatOf arr) T = Key.ofSetup s T)
    (p : Fin (2 ^ 20)) (inside : p.val < (T.innerInstance false 0).size) :
    s p = (Poly.get arr p.val).toZq := by
  refine view_requires_match s (T.innerInstance false 0) arr ?_ p inside
  ext r c
  obtain ⟨col, rfl⟩ := T.innerSetupCode.surjective c
  exact congrArg (fun k : Key T => k.inner r col) eq

theorem rootKey_ne_of_nonzero_tail (i : Fin (2 ^ 20))
    (outside : (foldSetup pub 0).size ≤ i.val) (nonzero : s i ≠ 0) :
    (rootStatementIn pub proof messages E).key ≠ keys s := by
  intro eq
  have atIndex := key_requires_match s (root.shape 0) (foldSetup pub 0) (congrFun eq 0) i i.isLt
  simp only [Poly.get, Array.getD, dite_eq_right (Nat.not_lt.mpr outside), Fq.toZq_zero] at atIndex
  exact nonzero atIndex

theorem rootPrefix_is_insufficient :
    ∃ t : Supply, FoldMatch t pub 0 ∧ (rootStatementIn pub proof messages E).key ≠ keys t := by
  let i : Fin (2 ^ 20) := ⟨32768, by decide⟩
  let t : Supply := fun j => (Poly.get (foldSetup pub 0) j.val).toZq + if j = i then 1 else 0
  refine ⟨t, ?_, ?_⟩
  · intro j small
    have ne : j ≠ i := by rintro rfl; exact (by decide : ¬ i.val < (fold24 0).setupCount) small
    simp [t, ne]
  · intro eq
    have atIndex := key_requires_match t (root.shape 0) (foldSetup pub 0) (congrFun eq 0) i i.isLt
    simp [t] at atIndex

theorem firstKeys_of_match (h : FoldMatch s pub 1) :
    (firstStatementIn pub proof messages E).key = keys₁ s ∧
    (firstStatementIn pub proof messages E).openKey = Batch.OpenKey.ofSetup s offload := by
  constructor
  · funext g
    exact h.key_eq (offload.shape g) (by fin_cases g <;> decide)
  · exact h.batch_eq offload (by
      simp only [Batch.openInstances, Batch.openInstance, Fin.sum_univ_two]
      decide)

theorem secondKeys_of_match (h : FoldMatch s pub 2) :
    (secondStatementIn pub proof messages E).key = Key.ofSetup s packing.shape ∧
    (secondStatementIn pub proof messages E).openKey = OpeningKey.ofSetup s packing.opening :=
  ⟨h.key_eq packing.shape (by decide), h.opening_eq packing.opening (by decide)⟩

theorem traceKeys_of_match (stage : TraceStage) (h : FoldMatch s pub stage.level) :
    (traceStatementIn pub proof messages E stage).key = Key.ofSetup s stage.spec.shape ∧
    (traceStatementIn pub proof messages E stage).openKey = OpeningKey.ofSetup s stage.spec.opening :=
  ⟨h.key_eq stage.spec.shape (by cases stage <;> decide),
    h.opening_eq stage.spec.opening (by cases stage <;> decide)⟩

theorem firstPayload :
    (firstStatementIn pub proof messages E).payload 0 = selectedPayload pub.setupRows := by
  rfl

theorem firstRegistered_of_match (h : FoldMatch s pub 1)
    (rows : selectedPayload pub.setupRows = (reg s).1) :
    Batch.Registered ((firstStatementIn pub proof messages E).key 0)
      ((firstStatementIn pub proof messages E).payload 0) (flat s) (reg s).2 := by
  rw [(firstKeys_of_match s pub proof messages E h).1, firstPayload, rows]
  exact pinned s

structure ReplayKeys : Prop where
  rootKeys : RootKeys s pub proof messages
  first : (firstStatementIn pub proof messages E).key = keys₁ s ∧
    (firstStatementIn pub proof messages E).openKey = Batch.OpenKey.ofSetup s offload
  second : (secondStatementIn pub proof messages E).key = Key.ofSetup s packing.shape ∧
    (secondStatementIn pub proof messages E).openKey = OpeningKey.ofSetup s packing.opening
  traces : ∀ stage : TraceStage,
    (traceStatementIn pub proof messages E stage).key = Key.ofSetup s stage.spec.shape ∧
    (traceStatementIn pub proof messages E stage).openKey = OpeningKey.ofSetup s stage.spec.opening

theorem replayKeys (output : Pages.replay pub.seed = some s) :
    ReplayKeys s pub.sealed proof messages E :=
  ⟨rootKeys_of_match s pub.sealed proof messages (Pages.fold_match pub output 0),
    firstKeys_of_match s pub.sealed proof messages E (Pages.fold_match pub output 1),
    secondKeys_of_match s pub.sealed proof messages E (Pages.fold_match pub output 2),
    fun stage => traceKeys_of_match s pub.sealed proof messages E stage
      (Pages.fold_match pub output stage.level)⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.replayKeys
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FoldMatch.view_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FoldMatch.shared_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FoldMatch.path_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FoldMatch.key_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FoldMatch.opening_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FoldMatch.batch_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rootChain_of_match
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rootOpenChain_of_match
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rootOver_of_match
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rootKeys_of_match
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.view_requires_match
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.key_requires_match
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rootKey_ne_of_nonzero_tail
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rootPrefix_is_insufficient
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.firstKeys_of_match
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.secondKeys_of_match
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.traceKeys_of_match
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.firstPayload
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.firstRegistered_of_match

end

end ProtogaLattice.Akita.Fresh24.W24Link
