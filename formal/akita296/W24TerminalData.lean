import W24TerminalReplay

/-! W24 terminal bridge adapted from Replay.Resolve,
SuperNeo #296 (`68b0b0d`, Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
namespace ProtogaLattice.Akita.Fresh24.W24Terminal

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Link

noncomputable section

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq} {z : Array ℤ}

variable {s : Replayer} {b : Last} {supply : Supply}

def supplyOf (full : Array Fq) : Supply := fun i => (Poly.get full i).toZq

def Matches (supply : Supply) (full : Array Fq) : Prop :=
  ∀ i : Fin (2 ^ 20), i.val < 131072 → supply i = (Poly.get full i).toZq

theorem matchesSupply (full : Array Fq) : Matches (supplyOf full) full := fun _ _ => rfl

theorem matrix_eq (same : Matches supply full) :
    (NightstreamFPrime.Spec.Compression.Akita.Key.ofSetup supply terminal).inner = matrixOf terminal full := by
  ext r xu
  refine ext_coeff fun k hk => ?_
  simp only [NightstreamFPrime.Spec.Compression.Akita.Key.ofSetup, Setup.shared, Matrix.submatrix_apply, id, Setup.view,
    Matrix.of_apply, coeff_ofCoeffs _ hk, matrixOf, Poly.toRq_ring_coeff _ _ hk]
  have code : (terminal.innerSetupCode xu).val = xu.1.val * terminal.sourceDigits + xu.2.val := by
    change xu.2.val + terminal.sourceDigits * xu.1.val = _
    rw [Nat.add_comm, Nat.mul_comm]
  rw [code]
  let i := (r.val * (terminal.blockLength * terminal.sourceDigits) +
    (xu.1.val * terminal.sourceDigits + xu.2.val)) * terminal.innerDegree + k
  have small : i < 131072 := by
    have hr : r.val < 8 := r.isLt
    have hx : xu.1.val < 256 := xu.1.isLt
    have hu : xu.2.val < 1 := xu.2.isLt
    change k < 64 at hk
    change (r.val * (256 * 1) + (xu.1.val * 1 + xu.2.val)) * 64 + k < 131072
    omega
  have inside : i < 2 ^ 20 := small.trans (by decide)
  change (if h : i < 2 ^ 20 then supply ⟨i, h⟩ else 0) = (Poly.get full i).toZq
  rw [dite_eq_left inside]
  exact same _ small

def row (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (s : Replayer) : Row E 5 0 8 3 :=
  ⟨fun i => ((packPoint terminal (rho s)).map Ext.into).getD i 0, Fin.elim0,
    fun i => ((positionPoint terminal (rho s)).map Ext.into).getD i 0,
    fun i => ((blockPoint terminal (rho s)).map Ext.into).getD i 0, target E s⟩

theorem row_parts (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (len : (rho s).length = 16) :
    List.ofFn (row E s).pack = (packPoint terminal (rho s)).map Ext.into ∧
    List.ofFn (row E s).position = (positionPoint terminal (rho s)).map Ext.into ∧
    List.ofFn (row E s).block = (blockPoint terminal (rho s)).map Ext.into := by
  obtain ⟨a, c, d⟩ := segments_length terminal (rho s) (by rw [len]; decide)
  rw [len] at d
  exact ⟨Extract.ofFn_getD (by rw [List.length_map]; exact a) 0,
    Extract.ofFn_getD (by rw [List.length_map]; exact c) 0, Extract.ofFn_getD (by rw [List.length_map]; exact d) 0⟩

theorem row_tensor (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (len : (rho s).length = 16) :
    (row E s).tensor (factor E s) = ((rho s).map Ext.into, factor E s, target E s) := by
  obtain ⟨a, c, d⟩ := row_parts E len
  rw [Row.tensor, a, c, d, ← List.map_append, ← List.map_append, segments_append]
  rfl

def fill (s : Replayer) (b : Last) (v : Data E) : Data E :=
  { v with state := stateOf terminal (terminalMessagesIn s 6) b.t
           rowL := row E s
           scaleL := factor E s
           partials := partialsOf terminal (terminalMessagesIn s 6) b.e }

structure Reads (s : Replayer) (b : Last) (v : Data E) : Prop where
  state : v.state = stateOf terminal (terminalMessagesIn s 6) b.t
  point : v.rowL = row E s
  scale : v.scaleL = factor E s
  partials : v.partials = partialsOf terminal (terminalMessagesIn s 6) b.e

omit [Fintype E] [DecidableEq E] in
theorem fill_reads (s : Replayer) (b : Last) (v : Data E) : Reads s b (fill s b v) :=
  ⟨rfl, rfl, rfl, rfl⟩

omit [Fintype E] [DecidableEq E] in
theorem statement_eq {Wire : Type} {d : Wire → Data E} {x : Wire}
    (same : Matches supply full) (len : (rho s).length = 16) (reads : Reads s b (d x)) :
    finalStatement supply d x = statement E s full b := by
  obtain ⟨a, c, k⟩ := row_parts E len
  unfold finalStatement
  dsimp only
  rw [matrix_eq same, reads.state, reads.point, reads.scale, a, c, k]
  rfl

abbrev Log := List (ByteArray × ByteArray)

def Listed (log : Log) (s : Replayer) (b : Last) : Prop :=
  (eInput b.e, (terminalMessagesIn s 6).eDigest) ∈ log ∧
    (tInput terminal b.t, (terminalMessagesIn s 6).tDigest) ∈ log

def Collision (log : Log) : Prop :=
  ∃ x y h, (x, h) ∈ log ∧ (y, h) ∈ log ∧ x.size = y.size ∧ x ≠ y

def lookup (log : Log) (s : Replayer) : Last :=
  ⟨eFound log (terminalMessagesIn s 6).eDigest, tFound log (terminalMessagesIn s 6).tDigest⟩

theorem listed_of_queries {log : Log} (recovered : Reconstructed pub s full b)
    (digests : Digests pub s b)
    (recorded : ∀ e t, lastBlocks terminal pub.layout.terminal.limit pub.layout.terminal.params full
      (terminalMessagesIn s 6) (terminalChallengesIn s 6) = some (e, t) →
      (eBytes terminal e, pub.digest (eBytes terminal e)) ∈ log ∧
      (tBytes terminal t, pub.digest (tBytes terminal t)) ∈ log) : Listed log s b := by
  obtain ⟨e, t, found, he, ht⟩ := recovered
  rw [Listed, ← digests.1, ← digests.2, he, ht]
  exact recorded e t found

theorem lookup_or_collision {log : Log} (listed : Listed log s b) :
    ((lookup log s).e = b.e ∧ stateOf terminal (terminalMessagesIn s 6) (lookup log s).t =
      stateOf terminal (terminalMessagesIn s 6) b.t) ∨ Collision log := by
  by_cases bad : Collision log
  · exact .inr bad
  have single : ∀ a c h, (a, h) ∈ log → (c, h) ∈ log → a.size = c.size → a = c :=
    fun a c h ha hc size => Classical.byContradiction fun ne => bad ⟨a, c, h, ha, hc, size, ne⟩
  refine .inl ⟨?_, ?_⟩
  · have member : ∃ y : Rq Key20.terminal.innerDegree,
        (eInput y, (terminalMessagesIn s 6).eDigest) ∈ log := ⟨b.e, listed.1⟩
    simp only [lookup, eFound, dite_eq_left member]
    exact eInput_injective (single _ _ _ (Classical.choose_spec member) listed.1
      ((size_eInput20 _).trans (size_eInput20 _).symm))
  · have member : ∃ t, (tInput Key20.terminal t, (terminalMessagesIn s 6).tDigest) ∈ log :=
      ⟨b.t, listed.2⟩
    have same := single _ _ _ (Classical.choose_spec member) listed.2
      (by rw [size_tInput, size_tInput]; rfl)
    have rows := rowsOf_of_input (S := terminal) (rows := member.choose) (rows' := b.t) same
    simp only [lookup, tFound, dite_eq_left member]
    exact (congrArg (stateOf terminal (terminalMessagesIn s 6)) rows).trans
      (stateOf_rows (S := terminal) _ _)

def completion (pub : Public) (s : Replayer) (full : Array Fq) : Log :=
  match lastBlocks terminal pub.layout.terminal.limit pub.layout.terminal.params full
      (terminalMessagesIn s 6) (terminalChallengesIn s 6) with
  | none => []
  | some (e, t) =>
    [(eBytes terminal e, pub.digest (eBytes terminal e)),
      (tBytes terminal t, pub.digest (tBytes terminal t))]

private theorem uniquePair {e t d₁ d₂ : ByteArray} (sizes : e.size ≠ t.size) :
    ¬ Collision [(e, d₁), (t, d₂)] := by
  rintro ⟨x, y, d, hx, hy, eq, ne⟩
  simp only [List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hx hy
  rcases hx with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> rcases hy with ⟨rfl, _⟩ | ⟨rfl, _⟩
  · exact ne rfl
  · exact sizes eq
  · exact sizes eq.symm
  · exact ne rfl

theorem completed (found : Reconstructed pub s full b) (digests : Digests pub s b) :
    Listed (completion pub s full) s b ∧ ¬ Collision (completion pub s full) := by
  obtain ⟨e, t, blocks, he, ht⟩ := found
  have sizes : (eInput b.e).size ≠ (tInput terminal b.t).size := by
    rw [size_eInput, size_tInput]
    decide
  have spec : completion pub s full =
      [(eInput b.e, (terminalMessagesIn s 6).eDigest),
        (tInput terminal b.t, (terminalMessagesIn s 6).tDigest)] := by
    unfold completion
    rw [blocks]
    dsimp only
    rw [← he, ← ht, digests.1, digests.2]
  rw [spec]
  exact ⟨⟨List.mem_cons_self, List.mem_cons_of_mem _ List.mem_cons_self⟩, uniquePair sizes⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.completed
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.matchesSupply
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.matrix_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.row_tensor
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.statement_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.fill_reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.listed_of_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.lookup_or_collision

end
end ProtogaLattice.Akita.Fresh24.W24Terminal
