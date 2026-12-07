import ProtogaLattice.Proofs.Compression.Akita.Terminal.Transcript.Absorption
import ProtogaLattice.Proofs.Compression.Akita.Physical.StageTwo
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Physical.Range
import ProtogaLattice.Proofs.Compression.Akita.Extension.Permutation

/-! # One-bit targets for the two terminal batching draws
Akita d50f700, `stages/{physical_l2_norm,stage2}.rs`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalBatchRoots
open Compression.Lib Finset CompressedArgument AkitaPhysicalNorm AkitaPhysicalStageTwo AkitaExtensionPermutation
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable def line (a b : E) : Pick :=
  ⟨.batching, zeros (linePoly a b), zeros_card_le_of_natDegree_le (linePoly_natDegree a b)⟩

noncomputable def choose (a b c : E) : Pick ⊕ (E → Pick) :=
  if c = 0 then .inl (line a b) else .inr fun eta => line (a+eta*b) c

def Landed (eta beta : E) : Pick ⊕ (E → Pick) → Prop
  | .inl pick => eta ∈ pick.roots
  | .inr afterEta => beta ∈ (afterEta eta).roots

theorem line_hit (a b x : E) (slope : b ≠ 0) (root : a+x*b = 0) : x ∈ (line a b).roots := by
  change x ∈ zeros (linePoly a b)
  rw [zeros,ite_eq_right (linePoly_ne_zero (Or.inr slope))]
  simp only [mem_filter,mem_univ,true_and,linePoly_eval]
  exact root

theorem selected (a b c eta beta : E) (nonzero : b ≠ 0 ∨ c ≠ 0)
    (root : a + eta*b + beta*c = 0) : Landed eta beta (choose a b c) := by
  by_cases zero : c = 0
  · rw [choose,ite_eq_left zero]
    exact line_hit _ _ _ (nonzero.resolve_right (fun h => h zero)) (by simpa [zero] using root)
  · rw [choose,ite_eq_right zero]
    exact line_hit _ _ _ zero root

noncomputable def schedule (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (p : List E) (claims : Claims) :=
  choose (claims.relation + claims.opening - AkitaStageTwoRelation.otherClaim t p.length)
    (claims.virtual - mle p (virtualTable shape stride t.witness))
    (claims.image - mle p (fun j => AkitaDigitRange.image (t.witness j)))

theorem masked_hit (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (p : List E) (claims : Claims)
    (eta beta : E) (fits : shape.count ≤ 2^p.length)
    (inside : ∀ (i : Fin shape.count) (d : Fin shape.digits), address stride shape.digits i d < 2^p.length)
    (hit : (eta,beta) ∈ masked t shape stride p claims) :
    Landed eta beta (schedule t shape stride p claims) := by
  classical
  by_cases bad : Wrong t shape stride p claims
  · rw [masked,ite_eq_left bad] at hit
    simp only [mem_filter,mem_univ,true_and] at hit
    have eqn := hit
    change claims.input eta beta = AkitaStageTwoRelation.truth (augmented t shape stride p eta) p beta [] at eqn
    rw [initial _ _ _ _ _ _ fits inside] at eqn
    unfold Claims.input AkitaStageTwoRelation.input at eqn
    apply selected
    · exact bad.elim (fun h => Or.inr (sub_ne_zero.mpr h)) (fun h => Or.inl (sub_ne_zero.mpr h))
    · linear_combination eqn
  · simp [masked,bad] at hit

open AkitaTerminalPhysicalRange AkitaOrdinaryChild AkitaTerminalPoolGrinding

theorem decoded (bits : Nat) (cursor : Cursor) (raw : List UInt8) (d : Draw)
    (parsed : draw bits cursor raw = some d) :
    ∃ n : Fin (2^(bits+7)), AkitaFoldResponseNonce.read (2^(bits+7)) raw = some (n,d.remaining) ∧
      Keccak.keccakF (cursor.word n.val.toUInt64).state = d.state ∧
      AkitaRingSwitch.workPasses bits d.state = true ∧ AkitaSuccessor.alphaAt d.state = some d.challenge := by
  obtain ⟨⟨n,tail⟩,nonce,next⟩ := Option.bind_eq_some_iff.mp parsed
  obtain ⟨_,passed,next⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨challenge,alpha,done⟩ := Option.bind_eq_some_iff.mp next
  cases done
  refine ⟨n,nonce,rfl,?_,alpha⟩
  by_contra h
  simp [guard,h] at passed

def NativeLanded (eta beta : Array UInt64) (challenge : E) : Pick ⊕ (E → Pick) → Prop
  | .inl pick => stateBytes eta ∈ targets 1 pick.roots
  | .inr afterEta => stateBytes beta ∈ targets 1 (afterEta challenge).roots

attribute [local irreducible] targets AkitaExtensionSampler.outputs AkitaSuccessor.alphaAt AkitaRingSwitch.workPasses

theorem native_mask (t : AkitaStageTwoRelation.Tables E) (shape : Shape) (stride : Nat) (leaf : Leaf) (cap : Nat)
    (r : DirectRange) (batch : AkitaStageTwoInput.WorkDraw) (relation opening : E)
    (parsed : readDirectRange 8 leaf cap = some r)
    (batched : AkitaStageTwoInput.draw .stageTwoBatch r.eta.state r.eta.remaining = some batch)
    (fits : shape.count ≤ 2^r.point.length)
    (inside : ∀ (i : Fin shape.count) (d : Fin shape.digits), address stride shape.digits i d < 2^r.point.length)
    (hit : (r.eta.challenge,batch.challenge) ∈ masked t shape stride r.point ⟨r.image,r.virtual,relation,opening⟩) :
    NativeLanded r.eta.state batch.state r.eta.challenge
        (schedule t shape stride r.point ⟨r.image,r.virtual,relation,opening⟩) := by
  obtain ⟨_,_,_,d,tr,v,tail,_,_,_,_,_,_,_,_,eta,_,ed⟩ := direct_range_checked _ _ _ _ parsed
  rw [← ed] at eta
  obtain ⟨n,_,eo,epass,ech⟩ := decoded _ _ _ _ eta
  obtain ⟨_,_,bo,bpass,bch⟩ := (AkitaStageTwoInput.draw_iff ..).mp batched
  have eh : r.eta.state.size = 25 := eo ▸ AkitaTerminalAbsorption.output_size _
  have bh : batch.state.size = 25 := bo ▸ AkitaTerminalAbsorption.output_size _
  have landed := masked_hit _ _ _ _ _ _ _ fits inside hit
  cases choice : schedule t shape stride r.point ⟨r.image,r.virtual,relation,opening⟩ with
  | inl p =>
    rw [choice] at landed
    change stateBytes r.eta.state ∈ targets 1 p.roots
    exact (target_native r.eta.state eh 1 p.roots).mpr ⟨epass,r.eta.challenge,landed,ech⟩
  | inr afterEta =>
    rw [choice] at landed
    change stateBytes batch.state ∈ targets 1 (afterEta r.eta.challenge).roots
    exact (target_native batch.state bh 1 (afterEta r.eta.challenge).roots).mpr ⟨bpass,batch.challenge,landed,bch⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalBatchRoots
