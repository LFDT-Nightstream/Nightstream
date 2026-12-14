import ProtogaLattice.Spec.Parameters.Memory
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CompactDirect
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Wire
import ProtogaLattice.Implementation.Circuits.Gadgets.CompactAssembly

/-! # Compact three-run layouts for the carry registration -/

namespace ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun

open ProtogaLattice.Exec.IVC.DirectFresh ThreeRunCreate ProtogaLattice.Exec.IVC.HeterogeneousFresh
  ProtogaLattice.Exec.IVC.HeterogeneousCreate ProtogaLattice.Exec.Memory ProtogaLattice.Math
  ProtogaLattice.Protocols.Memory ProtogaLattice.Protocols.IVC ProtogaLattice.Compression
  ProtogaLattice.Compression.Game ProtogaLattice.Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxHeartbeats 450000
set_option maxRecDepth 16000
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
open Fin.CommRing
local notation "Q" => fieldModulus
local notation "E" => Fq2 Q 2

variable (C : WholeRunClaims)

def base (c : Fin 3) :=
  Circuit.CompactLane.base (C.run c).colFits C.seed (C.run c).block (C.run c).spans

def rows : RowFrame :=
  ⟨C.cols, fun c => Circuit.CompactLane.assembled (base C c) (C.run c).colFits⟩

abbrev link : HeaderLink (rows C) := fun c z0 zn =>
  compactStateHash (lanes (rows C) c) ⟨(lanes (rows C) c).ppElems, 1, z0, zn,
    Exec.CompactLane.project laneInitAcc⟩

abbrev Input := (c : Fin 3) → Fin (lanes (rows C) c).dk.cs.w → Fin Q

def header (input : Input C) (c : Fin 3) : DirectProfile.DirectHeader (lanes (rows C) c) (link C c) where
  z0 := (C.claim c).z0
  zn := (C.claim c).zn
  state := directPublicState (L := lanes (rows C)) c (input c) (C.claim c).z0 (C.claim c).zn
  binds := funext fun j => Fin.addCases_right j

structure SmallProfile (geom : RowFrame) where
  profile : DirectProfile (lanes geom)
  packed : ∀ c, profile.chunkOffset c * 2 ^ profile.chunkVars + profile.directCols c ≤ 2 ^ profile.wVars
  support : Supports geom profile small512
  hasUncovered : ∀ c, ∃ col, profile.isLane c col = true
  arity : ∀ c t, t ∈ (lanes geom c).dk.cs.terms → t.2.length ≤ 7

def Fits (claims : WholeRunClaims) := ∀ c, Circuit.CompactLane.Fits (ℓz := claims.cols c)
  (claims.run c).block (claims.run c).spans

def Registered := (claims : { C : WholeRunClaims // Fits C }) ×
  (SmallProfile (rows claims.val) × Input claims.val)

namespace Registered

variable (r : Registered)

abbrev claims := r.1.val
abbrev geometry := r.2.1
abbrev input := r.2.2

abbrev geom := rows r.claims
abbrev profile := r.geometry.profile
abbrev lane := lanes r.geom
abbrev read (c : Fin 3) := Circuit.CompactLane.layout (base r.claims c) (r.claims.run c).colFits
abbrev hdr := header r.claims r.input
noncomputable abbrev batches := batch r.geom r.profile r.hdr small512
noncomputable abbrev game :=
  openingGame r.geom r.profile r.batches small512.group (weights r.geom r.profile small512)

noncomputable def evidence (W : ℕ → ZMod Q) (c : Fin 3) : OneStepEvidence (compactTypes (r.lane c)) :=
  oneStepEvidence (compactScheme (r.lane c)) (relations (r.lane c) (r.read c) (fun _ => 0) ((r.lane c).b - 1) 0)
    (r.claims.claim c).z0 (r.claims.claim c).zn (compactScheme (r.lane c)).default
    (r.profile.directW W c (r.hdr c).state)

def memoryOutcome {cols : ℕ} (R : Run cols) (seed : List UInt8) (m : R.Checked 1)
    (w : Fin (4 + R.block.k) → Fin Q) : Prop :=
  PieceMemoryOutcome (R.memoryData seed m) [w]

theorem memoryOutcome_of_step {cols : ℕ} (R : Run cols) (seed : List UInt8) (m : R.Checked 1)
    (w : Fin (4 + R.block.k) → Fin Q) (ok : R.block.valid m.start w ∧ R.block.step m.start w = m.final) :
    memoryOutcome R seed m w := R.onePiece seed m ok

def Joined (W : ℕ → ZMod Q) : Prop :=
  JoinedPieces (fun c => compactScheme (r.lane c))
    (fun c w => memoryOutcome (r.claims.run c) r.claims.seed (r.claims.frame.checked c) w) (r.evidence W)

theorem joined (W : ℕ → ZMod Q) (clear : Cleared r.batches (weights r.geom r.profile small512)
    (fun i => algebraMap (ZMod Q) E (W i)) r.profile.wVars) : r.Joined W := by
  have hr := rowBinding r.geom r.profile r.hdr small512 (packed_of_bounds _ _ r.geometry.packed) r.geometry.support
  have valid (c : Fin 3) : evidenceValid (compactScheme (r.lane c))
      (r.claims.claim c).z0 (r.claims.claim c).zn (r.evidence W c) := by
    obtain ⟨cs, ternary⟩ := hr.assignment _ _ _ _ _ _ W clear c
    exact directFresh_valid r.profile c (r.read c)
      (Circuit.CompactLane.sound _ _ _ _ (r.1.property c)) W (r.input c) _ _ cs ternary
  apply joinPieces (fun c => compactScheme (r.lane c)) _ (r.evidence W) valid
  intro c w ok
  exact memoryOutcome_of_step (r.claims.run c) r.claims.seed (r.claims.frame.checked c) w ok

def failed (out : Option (Option (Option (ℕ → ZMod Q)))) : Prop :=
  out = some (some none) ∨ ∃ W, out = some (some (some W)) ∧ ¬ r.Joined W

theorem degrees (g : Fin 2) : (r.batches g).Degree :=
  degree r.geom r.profile r.hdr small512 g (by change 5 ≤ 8; decide)
    (fun j t ht => Nat.lt_succ_of_le (r.geometry.arity _ t ht))

theorem avoids : r.game.Avoids (fun out => ¬ r.failed (some out)) := by
  intro W
  rw [avoids_bind]
  refine (jointGame_avoids r.batches small512.group _ _ r.degrees small512.routes).mono ?_
  rintro (_ | _) clear
  · simp [Avoids, failed]
  · rintro (none | ⟨W', h, bad⟩)
    · simp at none
    cases h
    exact bad (r.joined W (clear rfl))

theorem density : r.game.DensityLe (32 / (Fintype.card E : ℝ)) := by
  have denom : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  apply opening_densityLe _ _ _ _ _ r.degrees
  · intro; change 1 ≤ 8; decide
  · intro g
    apply div_le_div_of_nonneg_right _ denom.le
    fin_cases g <;> norm_num [batches, batch, small512]
  · exact div_le_div_of_nonneg_right (by norm_num) denom.le

end Registered

def CheckpointBound {R : Type} (register : R → Registered) : Prop :=
    ∀ {Real Certificate Break : Type} (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening (gameFor fun r => (register r).game) queries Certificate Break)
    (_ : ∀ real, wins real = @chance _ (couple real).finite
      (fun ω => failureFor (fun r => (register r).failed) ((couple real).actual ω)))
    {miss collision : ℝ}
    (_ : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss)
    (_ : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision)
    (real : Real), wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision)

theorem checkpoint_bound {R : Type} (register : R → Registered) : CheckpointBound register := by
  intro Real Certificate Break wins queries couple law miss collision hm hc real
  exact (OpeningKnowledge.of_checkpoint couple (by exact id : ¬ failureFor _ none) law hm hc).transfer
    (fun s => registered_ideal_of_checks _ _ (fun r => (register r).avoids)
      (fun r => (register r).density) s queries) real

theorem registered_checkpoint_bound : CheckpointBound id :=
  checkpoint_bound id

end ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun
