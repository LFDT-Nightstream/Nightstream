import ProtogaLattice.Proofs.History.Extraction.Adaptive.HistorySelection
import ProtogaLattice.Proofs.History.Extraction.ZeroDepth
import ProtogaLattice.Implementation.IVC.Verifier.Clear.ProofBytes

/-!
# Witness extraction at budgets below the clear proof length

The game frames a proof-free application, step count and endpoints before the canonical
tagged clear proof. The decoder reads the suffix with the selected application and setup.
A history of zero steps has an empty encoding.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ClearHistoryBudget

open Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Statement (seed : List UInt8) := (a : Application) × Claim (a.lane seed).types (a.lane seed).types.RunningWitness

def suffix {seed : List UInt8} (v : Statement seed) : List Bool :=
  seedBits (CompilerModel.optionalBytes (v.1.lane seed).clearProofBytes v.2.proof)

structure Header where
  app : Application
  steps : ℕ
  z0 : Fin 4 → Fin Params.v1Modulus
  zn : Fin 4 → Fin Params.v1Modulus

def fields {seed : List UInt8} (v : Statement seed) : Header := ⟨v.1,v.2.steps,v.2.z0,v.2.zn⟩

def encode {seed : List UInt8} (header : Encoding Header) (v : Statement seed) :=
  FoldProjectionMachine.frame (header.encode (fields v)) (suffix v)

def decode (seed : List UInt8) (header : Encoding Header) (bits : List Bool) : Option (Statement seed) := do
  let (h,t) ← StageProjection.unframe bits
  let v ← header.decode h
  let bs ← readOctets t
  let p ← ClearProofCodec.tagged (v.app.lane seed) (by decide) bs
  return ⟨v.app,⟨v.steps,v.z0,v.zn,p⟩⟩

attribute [local irreducible] ClearProofCodec.tagged seedBits readOctets

theorem canonical (seed : List UInt8) (header : Encoding Header) (bits : List Bool) (v : Statement seed) :
    decode seed header bits = some v ↔ encode header v = bits := by
  constructor
  · intro ok
    obtain ⟨⟨h,t⟩,framed,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨v,decoded,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨bs,octets,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨proof,tagged,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    change FoldProjectionMachine.frame (header.encode v) (seedBits (CompilerModel.optionalBytes _ proof)) = _
    rw [(ClearProofCodec.tagged_canonical ..).mp tagged,seedBits_readOctets octets,(header.canonical _ _).mp decoded]
    exact StageProjection.frame_of_unframe _ _ _ framed
  · obtain ⟨a,n,z0,zn,p⟩ := v
    rintro rfl
    let h : Header := ⟨a,n,z0,zn⟩
    change decode seed header (FoldProjectionMachine.frame (header.encode h) (seedBits (CompilerModel.optionalBytes _ p))) = _
    rw [decode,StageProjection.unframe_frame]
    simp only [Option.bind_eq_bind,Option.bind_some,(header.canonical _ _).mpr rfl,readOctets_seedBits]
    change ((ClearProofCodec.tagged (a.lane seed) _ (CompilerModel.optionalBytes _ p)).bind _) = _
    rw [(ClearProofCodec.tagged_canonical ..).mpr rfl]
    rfl

def wire (base : Wire) (header : Encoding Header) : Wire :=
  { ZeroDepth.wire base with statement := fun seed =>
    ⟨encode header,decode seed header,canonical seed header⟩ }

def Positive (base : Wire) (header : Encoding Header) (depth : ℕ) (seed : List UInt8) (raw : List Bool) : Prop :=
  ∃ (v : Statement seed) (p : FinalProof (v.1.lane seed).types (v.1.lane seed).types.RunningWitness), ((wire base header).statement seed).decode raw = some v ∧ v.2.steps ≤ depth ∧
    clearAccepts v.1 seed v.2 ∧ 0 < v.2.steps ∧ v.2.proof = some p

theorem miss_iff (base : Wire) (header : Encoding Header) (depth : ℕ) (seed : List UInt8) (raw : List Bool) :
    missingHistory (wire base header) depth seed raw [] ↔ Positive base header depth seed raw := by
  constructor
  · rintro ⟨a,c,decoded,within,accepted,missing⟩
    cases h : c.proof with
    | none =>
      rw [h] at accepted
      by_cases empty : c.steps = 0 ∧ c.zn = c.z0
      · exact False.elim (missing ⟨[],rfl,empty.1.symm,trivial,empty.2.symm⟩)
      · simp only [LaneIVC.verify,ite_eq_right empty] at accepted
        cases accepted
    | some p =>
      refine ⟨⟨a,c⟩,p,decoded,within,accepted,?_,h⟩
      by_contra! zero
      have steps : c.steps = 0 := Nat.eq_zero_of_le_zero zero
      simp only [steps,h,LaneIVC.verify,ite_true] at accepted
      cases accepted
  · rintro ⟨⟨a,c⟩,_,decoded,within,accepted,pos,_⟩
    refine ⟨a,c,decoded,within,accepted,?_⟩
    rintro ⟨ws,found,len,_⟩
    have eq : some ([] : List (a.lane seed).types.Witness) = some ws := found
    cases Option.some.inj eq
    exact (Nat.ne_of_gt pos) len.symm

def payloadBits : ℕ := 268466001 * 8

theorem minimum_bits (base : Wire) (header : Encoding Header) (depth : ℕ) (seed : List UInt8) (raw : List Bool)
    (bad : Positive base header depth seed raw) : payloadBits ≤ raw.length := by
  obtain ⟨⟨a,c⟩,p,decoded,_,_,_,proof⟩ := bad
  change c.proof = some p at proof
  have size : ((a.lane seed).clearProofBytes p).length = 268466000 :=
    CompilerModel.clear_size_v1 a.room seed a.block a.spans p
  rw [← (((wire base header).statement seed).canonical ..).mp decoded]
  change payloadBits ≤ (FoldProjectionMachine.frame (header.encode (fields ⟨a,c⟩)) (suffix ⟨a,c⟩)).length
  rw [FramedMSIS.frame_length]
  change payloadBits ≤ 2 * _ + 1 + (seedBits (CompilerModel.optionalBytes (a.lane seed).clearProofBytes c.proof)).length
  rw [proof,seedBits_length]
  change payloadBits ≤ 2 * _ + 1 + (((a.lane seed).clearProofBytes p).length + 1) * 8
  rw [size,payloadBits]
  omega

theorem exact_loss {b : ℕ → ℕ} (base : Wire) (header : Encoding Header) (depth : ℕ) (A : Run b) :
    advantage 32 (missingHistory (wire base header) depth) A ZeroDepth.extractor = evidenceChance 32 A (Positive base header depth) := by
  classical
  rw [← FoldSelection.ignores_extractor A ZeroDepth.extractor (Positive base header depth)]
  unfold advantage loss ZeroDepth.extractor
  simp only [miss_iff]

theorem mean (base : Wire) (header : Encoding Header) (depth : ℕ) (attack : MachineProfile) :
    ∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A →
      ∃ (e : ℕ → ℕ) (E : Run e), ZeroDepth.profile.Admits e E ∧
        advantage 32 (missingHistory (wire base header) depth) A E ≤ (meanOutputBudget attack 256 : ℚ) / payloadBits := by
  intro b A admitted
  refine ⟨_,ZeroDepth.extractor,ZeroDepth.extractor_admitted,?_⟩
  rw [exact_loss]
  exact evidence_of_output_length _ payloadBits (by decide) (minimum_bits base header depth) attack b A admitted

theorem short (base : Wire) (header : Encoding Header) (depth : ℕ) (attack : MachineProfile) (small : OutputSupport.cap attack < payloadBits) :
    ∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A →
      ∃ (e : ℕ → ℕ) (E : Run e), ZeroDepth.profile.Admits e E ∧
        advantage 32 (missingHistory (wire base header) depth) A E ≤ 0 := by
  classical
  intro b A admitted
  refine ⟨_,ZeroDepth.extractor,ZeroDepth.extractor_admitted,?_⟩
  rw [exact_loss]
  have none (z : OutputSupport.Seed) : (Finset.univ.filter fun r : Coins (b (seedBits (List.ofFn z)).length) =>
      Positive base header depth (List.ofFn z) (A (seedBits (List.ofFn z)) r)) = ∅ :=
    Finset.filter_false_of_mem fun r _ bad =>
      (Nat.not_le_of_gt small) ((minimum_bits base header depth _ _ bad).trans (OutputSupport.output_le admitted _ List.length_ofFn r))
  simp only [evidenceChance,none,Finset.card_empty,Nat.cast_zero,zero_div,Finset.sum_const_zero,le_refl]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ClearHistoryBudget
