import W24LinkPlayable

/-! The honest response assumptions of Akita Definition 10.5. Adapted from
SuperNeo #296 Key30Accept, 68b0b0d (Apache-2.0), for the W24 sizes and routes. -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

open NightstreamFPrime.Spec (fieldModulus)

theorem rootHonest (g : Fin 1) : (root.shape g).Honest := by
  fin_cases g
  exact ⟨⟨by decide, by decide, by decide, by decide⟩,
    ⟨by decide, by decide, by decide, by decide⟩, le_rfl, by decide,
    pathFits_of (by decide) (by decide)⟩

theorem bounded₁ : witnessShape.Bounded :=
  ⟨⟨by decide, by decide, by decide, by decide⟩, by decide, by decide, by decide,
    pathFits_of (by decide) (by decide)⟩

theorem bounded₂ : packing.shape.Bounded :=
  ⟨⟨by decide, by decide, by decide, by decide⟩, by decide, by decide, by decide,
    pathFits_of (by decide) (by decide)⟩

theorem offOpen (g : Fin 2) :
    Base (offload.shape g).openingBase (offload.shape g).openingDigits := by
  fin_cases g <;> exact ⟨by decide, by decide, by decide, by decide⟩

theorem offBase (g : Fin 2) : (offload.shape g).openingBase ≤ (offload.shape g).certifiedBase :=
  by fin_cases g <;> decide

theorem offRadix (g : Fin 2) : Radix (offload.fold g).responseBase := by
  fin_cases g <;> exact ⟨by decide, by decide, by decide⟩

theorem offCertified (g : Fin 2) : (offload.fold g).responseBase ≤ (offload.shape g).certifiedBase :=
  by fin_cases g <;> decide

theorem source₃ : SourceSized trace₃.shape 32 6 9 4 :=
  ⟨⟨⟨by decide, by decide, by decide, by decide⟩, by decide, by decide, by decide,
    pathFits_of (by decide) (by decide)⟩,
    (ZMod.isUnit_iff_coprime _ _).mpr (by decide), by decide, by decide, by decide⟩

theorem sized₃ : FoldSized trace₃.shape trace₃.opening trace₃.fold 33 :=
  ⟨⟨by decide, by decide, by decide⟩, by decide, pathFits_of (by decide) (by decide), by decide,
    by decide, by decide, by decide⟩

theorem source₄ : SourceSized trace₄.shape 32 6 8 4 :=
  ⟨⟨⟨by decide, by decide, by decide, by decide⟩, by decide, by decide, by decide,
    trivial⟩,
    (ZMod.isUnit_iff_coprime _ _).mpr (by decide), by decide, by decide, by decide⟩

theorem sized₄ : FoldSized trace₄.shape trace₄.opening trace₄.fold 33 :=
  ⟨⟨by decide, by decide, by decide⟩, by decide, trivial, by decide,
    by decide, by decide, by decide⟩

theorem source₅ : SourceSized trace₅.shape 16 5 9 3 :=
  ⟨⟨⟨by decide, by decide, by decide, by decide⟩, by decide, by decide, by decide,
    trivial⟩,
    (ZMod.isUnit_iff_coprime _ _).mpr (by decide), by decide, by decide, by decide⟩

theorem sized₅ : FoldSized trace₅.shape trace₅.opening trace₅.fold 33 :=
  ⟨⟨by decide, by decide, by decide⟩, by decide, trivial, by decide,
    by decide, by decide, by decide⟩

theorem sourceL : SourceSized terminal 16 5 8 3 :=
  ⟨⟨⟨by decide, by decide, by decide, by decide⟩, by decide, by decide, by decide,
    trivial⟩,
    (ZMod.isUnit_iff_coprime _ _).mpr (by decide), by decide, by decide, by decide⟩


variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (s : Supply)

local notation "op128" => Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits
local notation "op64" => Replay.CodeSlot.open (E := E) Key20.open64 Key20.open64_fits
local notation "keep128" => Replay.CodeSlot.kept128 (E := E)
local notation "keep64" => Replay.CodeSlot.kept64 (E := E)

def FitsL (w : Table) : Prop :=
  ∀ c : Fin terminal.blocks → Rq terminal.innerDegree,
    (∀ i, ∃ slot, keep64 slot = some (c i)) →
    vecNormSq (traceResponse c (traceSource (S := terminal) (by decide : 4 * 16 = terminal.innerDegree) (packed w : ℕ → E))) ≤ normTerminal.limit

def Fits₅ (w : Table) : Prop :=
  TraceFit (E := E) (m := 16) rfl (Key.ofSetup s trace₅.shape) (OpeningKey.ofSetup s trace₅.opening)
    trace₅.fold (fun _ => keep64) (fun z => vecNormSq z ≤ norm₅.limit)
    (packed w) (FitsL E)

def Fits₄ (w : Table) : Prop :=
  TraceFit (E := E) (m := 32) rfl (Key.ofSetup s trace₄.shape) (OpeningKey.ofSetup s trace₄.opening)
    trace₄.fold (fun _ => op128) (fun _ => True)
    (packed w) (Fits₅ E s)

def Fits₃ (w : Table) : Prop :=
  TraceFit (E := E) (m := 32) rfl (Key.ofSetup s trace₃.shape) (OpeningKey.ofSetup s trace₃.opening)
    trace₃.fold (fun _ => keep128) (fun z => vecNormSq z ≤ norm₃.limit)
    (packed w) (Fits₄ E s)

def Fits₂ (w : Table) : Prop :=
  LiftFit (Replay.basis20 E) (Key.ofSetup s packing.shape) (OpeningKey.ofSetup s packing.opening)
    packing.fold 20 (by decide) 16 op64 (fun i => packing.shape.embed (packing.shape.pack w i))
      (Fits₃ E s)

def states (w : Table) :=
  offState (B := offload) (keys₁ s 1) (reg s).1 (reg s).2 w

def Fits₁ (w : Table) : Prop :=
  StateFit (B := offload) (fun _ => Replay.basis20 E) (keys₁ s) (Batch.OpenKey.ofSetup s offload)
    22 (by decide) 16 16 (fun _ => op128) (states s w) (Fits₂ E s)

/-- Every response at the current and all subsequent levels fits its digit
encoding and the norm bound on each Euclidean route (Akita Definition 10.5). -/
def Fits (w : Table) : Prop :=
  BatchFit (B := root) (fun _ => Replay.basis20 E) (keys s) (Batch.OpenKey.ofSetup s root)
    24 (by decide) 8 22 (fun _ => op128) (fun _ => w) (Fits₁ E s)

theorem statesOpen (w : Table) (g : Fin 2) :
    ∃ t, (states s w g).2.Opens (keys₁ s g) (states s w g).1 t := by
  fin_cases g
  · exact ⟨_, (pinned s).opens⟩
  · exact ⟨_, commitSource_opens bounded₁ (keys₁ s 1) _⟩

private theorem zeroDigits (g : Fin 2) :
    (states 0 0 g).2.source = 0 ∧ (states 0 0 g).2.inner = 0 ∧
    PathDigits.firstTable (offload.shape g).chain (states 0 0 g).2.chain = 0 ∧
    PathDigits.secondTable (offload.shape g).chain (states 0 0 g).2.chain = 0 := by
  fin_cases g
  · have zero : flat 0 = 0 := funext fun i => by simp [flat]
    dsimp only [states, offState, reg, Batch.pairOf_zero]
    rw [zero]
    exact commit_zero (by decide) (by decide) _
  · dsimp only [states, offState, Batch.pairOf_one]
    rw [Shape.embed_pack_zero]
    exact ⟨rfl, commitSource_zero (by decide) (keys₁ 0 1)⟩

theorem fits_zero : Fits E 0 0 := by
  unfold Fits
  refine batchFit_zero rootHonest (fun _ => ⟨by decide +revert, by decide +revert, by decide +revert⟩)
    (fun _ => by decide +revert) (pathFits_of (by decide) (by decide)) (by decide) ?_
  unfold Fits₁
  refine stateFit_zero offOpen offBase offRadix offCertified (pathFits_of (by decide) (by decide))
    (statesOpen 0 0) zeroDigits (by decide) ?_
  unfold Fits₂
  refine liftFit_zero bounded₂ ⟨by decide, by decide, by decide⟩ (by decide)
    (pathFits_of (by decide) (by decide)) (by decide) ?_
  unfold Fits₃
  refine traceFit_zero rfl (by decide) (by decide) (by rw [vecNormSq_zero]; exact Nat.zero_le _) ?_
  unfold Fits₄
  refine traceFit_zero rfl (by decide) (by decide) trivial ?_
  unfold Fits₅
  refine traceFit_zero rfl (by decide) (by decide) (by rw [vecNormSq_zero]; exact Nat.zero_le _) ?_
  intro c _
  erw [packed_zero, traceSource_zero, traceResponse_zero, vecNormSq_zero]
  exact Nat.zero_le _

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.fits_zero
end
end ProtogaLattice.Akita.Fresh24.W24Link
