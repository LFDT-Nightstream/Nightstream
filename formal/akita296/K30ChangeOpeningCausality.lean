import K30ChangeOpeningSemantic

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
attribute [local instance] fieldAlgebra K30.quadratic

noncomputable section

open K30V29W29

variable {raw raw' : Written} {answers answers' : Replies} {k : ℕ}
  (frames : ∀ j, j ≤ k → raw.atStage j = raw'.atStage j)
  (earlier : ∀ j, j < k → answers j = answers' j)

include earlier in
theorem coords_eq {a n : ℕ} (endAt : a+n ≤ k) : coords answers a n = coords answers' a n := by
  unfold coords
  congr 1
  funext i
  unfold drawE
  rw [earlier _ (by omega)]

include frames earlier in
theorem packedAt_eq {a n : ℕ} (endAt : a+n ≤ k) (name : String)
    {S : Shape} (O : OpeningShape S) :
    packedAt raw answers a n name O = packedAt raw' answers' a n name O := by
  unfold packedAt scalarAt
  rw [coords_eq earlier endAt, frames _ endAt]

include frames earlier in
theorem tensorAt_eq {a n : ℕ} (endAt : a+1+n ≤ k) (S : Shape) :
    tensorAt raw answers a n S = tensorAt raw' answers' a n S := by
  unfold tensorAt tensorScale tensorPoint scalarAt drawE
  rw [coords_eq earlier endAt,coords_eq earlier (by omega : a-n+n ≤ k),
    earlier a (by omega),frames _ endAt]

include frames earlier in
theorem offloadRow_eq (ready : 251 ≤ k) : offloadRow raw answers = offloadRow raw' answers' := by
  funext g
  fin_cases g
  · exact packedAt_eq frames earlier (a := 228) (n := 23) ready _ _
  · exact packedAt_eq frames earlier (a := 200) (n := 28) (by omega) _ _

include frames earlier in
theorem foldRow_eq (i : Fin 5) (ready : openAt i ≤ k) :
    foldRow raw answers i = foldRow raw' answers' i := by
  fin_cases i
  · exact packedAt_eq frames earlier (a := 283) (n := 25) ready _ _
  · exact tensorAt_eq frames earlier (a := 358) (n := 21) ready _
  · exact tensorAt_eq frames earlier (a := 446) (n := 18) ready _
  · exact tensorAt_eq frames earlier (a := 528) (n := 17) ready _
  · exact tensorAt_eq frames earlier (a := 623) (n := 16) ready _

variable {req req' : Requests} {lastT lastT' : LastT} {lastE lastE' : LastE} {z z' : Response}

theorem rootCommitment_eq (g : Fin 3) (same : (req g).commitment = (req' g).commitment) :
    rootCommitment req g = rootCommitment req' g := by
  fin_cases g <;> simp only [rootCommitment,same] <;> rfl

attribute [local irreducible] Replay.payloadOf drawBatch offloadRow foldRow tensorAt tensorScale
  rootCommitment rootRow terminalT terminalE Written.atStage

private theorem release {α : Type} {P : Prop} [Decidable P] {a b c : α} (same : P → a = b) :
    (if P then a else c) = (if P then b else c) := by split <;> simp_all

include frames earlier in
theorem visible_semantic
    (commits : ∀ g, (g = 2 → 109 ≤ k) → (req g).commitment = (req' g).commitment)
    (requests : 165 ≤ k → req = req') (state : 641 ≤ k → lastT = lastT')
    (partials : 734 ≤ k → lastE = lastE') (response : 735 ≤ k → z = z') :
    visible (semantic req raw answers lastT lastE z) k =
      visible (semantic req' raw' answers' lastT' lastE' z') k := by
  simp only [visible,semantic]
  rw [Readers.Message.mk.injEq]
  refine ⟨?_,release ?_,release ?_,release ?_,release ?_,release ?_,release ?_,
    release ?_,?_,release ?_,release ?_,release ?_,release ?_,release response⟩
  · funext g
    apply ite_congr rfl (fun _ => rfl)
    intro no
    exact rootCommitment_eq g (commits g (by intro h; by_contra ne; exact no ⟨h,by omega⟩))
  · intro h; rw [frames _ h]
  · intro h; rw [requests h]
  · intro h; unfold drawBatch; rw [earlier 165 (by omega)]
  · intro h; rw [frames _ h]
  · intro h; rw [frames _ h]
  · exact offloadRow_eq frames earlier
  · intro h; unfold drawBatch; rw [earlier 251 (by omega)]
  · funext i
    rw [Readers.Fold.mk.injEq]
    refine ⟨release ?_,release ?_,release (foldRow_eq frames earlier i)⟩
    · intro h; rw [frames _ h]
    · intro h; rw [frames _ h]
  · intro h; unfold terminalT; rw [frames _ h,state h]
  · intro h; rw [tensorAt_eq frames earlier (a := 717) (n := 16) h]
  · intro h; unfold tensorScale tensorPoint drawE
    rw [coords_eq earlier (a := 717+1) (n := 16) h,
      coords_eq earlier (a := 717-16) (n := 16) (by omega),earlier 717 (by omega)]
  · intro h; unfold terminalE; rw [frames _ h,partials h]

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.coords_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.packedAt_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tensorAt_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.offloadRow_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.foldRow_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.rootCommitment_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.visible_semantic
