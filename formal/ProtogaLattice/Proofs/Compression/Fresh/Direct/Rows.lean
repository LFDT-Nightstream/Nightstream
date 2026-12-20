import ProtogaLattice.Proofs.Compression.Fresh.Direct.ThreeRun
import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisteredRows

/-! # Direct-assignment rows for the 512-row Small create

`small512_checkpoint_bound` specializes the DR-034 extraction game to the two WASM runs and
interleaving. It takes the registered CCS row support, geometry, endpoint alignment, and a
checkpoint coupling with its extractor-miss and collision bounds.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate

open ProtogaLattice.Compression ProtogaLattice.Compression.Game Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Compression.Lib ProtogaLattice.Exec ProtogaLattice.Exec.IVC.HeterogeneousFresh
  ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.Memory

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => fieldModulus
local notation "E" => Fq2 Q 2

export RegisteredLanes (Packed packed_of_bounds evalCell evalForm evalMatrix slots_mat weights batch
  namedMatrix realRow namedLane realLane list_degree prod_vars_degree ccs_degree lane_degree degree)

abbrev GroupingN := RegisteredLanes.Grouping
abbrev Grouping := GroupingN 3

namespace Grouping
variable {groups : ℕ} (S : Grouping groups)
abbrev mk := @RegisteredLanes.Grouping.mk 3 groups
abbrev n := RegisteredLanes.Grouping.n S
abbrev d := RegisteredLanes.Grouping.d S
abbrev m := RegisteredLanes.Grouping.m S
abbrev run := RegisteredLanes.Grouping.run S
abbrev group := RegisteredLanes.Grouping.group S
abbrev localIndex := RegisteredLanes.Grouping.localIndex S
abbrev routes := RegisteredLanes.Grouping.routes S
abbrev covers := RegisteredLanes.Grouping.covers S
abbrev hasLane := RegisteredLanes.Grouping.hasLane S
end Grouping

section Rows

variable {k : ℕ} (C : RowFrameN k) (P : DirectProfile (lanes C)) {link : HeaderLink C}
  (hdr : ∀ c, DirectProfile.DirectHeader (lanes C c) (link c))

variable {groups : ℕ} (S : GroupingN k groups)

/-- Public support checks for dropping zero rows and omitting the optional lane slot. -/
structure Supports : Prop where
  matrix : ∀ c l cell, cell ∈ (lanes C c).dk.cs.mats l → cell.row.val < 2 ^ S.n (S.group c)
  terms : ∀ c t, t ∈ (lanes C c).dk.cs.terms → t.2 ≠ []
  lane : ∀ c i, P.isLane c i = true → S.hasLane c = true ∧ i < 2 ^ S.n (S.group c)

theorem Supports.registered (support : Supports C P S) : RegisteredLanes.Supports C P S :=
  ⟨support.matrix, support.terms, fun c i _ => support.lane c i⟩

theorem rowBinding (fits : Packed C P) (support : Supports C P S) :
    C.RowBinding P hdr (batch C P hdr S) S.group (weights C P S) :=
  RegisteredLanes.rowBinding C P hdr S fits (support.registered C P S)

end Rows

def linked512 : GroupingN 5 2 where
  n := ![23, 21]
  d := fun _ => 8
  m := ![4, 1]
  run := fun g => Fin.cases (fun j : Fin 4 => j.castSucc)
    (fun i => Fin.cases (fun _ : Fin 1 => (4 : Fin 5)) (fun v => v.elim0) i) g
  group := ![0, 0, 0, 0, 1]
  localIndex := fun c => ⟨c.val % 4, by fin_cases c <;> decide⟩
  routes := by intro g; fin_cases g <;> intro j <;> fin_cases j <;> rfl
  covers := by intro c; fin_cases c <;> rfl
  hasLane := fun _ => true

def small512 : Grouping 2 where
  n := ![22, 21]
  d := fun _ => 8
  m := ![2, 1]
  run := fun g => Fin.cases (fun j : Fin 2 => j.castSucc)
    (fun i => Fin.cases (fun _ : Fin 1 => (2 : Fin 3)) (fun v => v.elim0) i) g
  group := ![0, 0, 1]
  localIndex := fun c => Fin.cases (0 : Fin 2)
    (fun j => Fin.cases (1 : Fin 2) (fun i => Fin.cases (0 : Fin 1) (fun v => v.elim0) i) j) c
  routes := by intro g; fin_cases g <;> intro j <;> fin_cases j <;> rfl
  covers := by intro c; fin_cases c <;> rfl
  hasLane := fun _ => true

theorem small512_density_lt : 32 / (Fintype.card E : ℝ) < (2 : ℝ) ^ (-120 : ℤ) := by
  have hcard : (Fintype.card E : ℝ) = (Q : ℝ) ^ 2 := by
    exact_mod_cast (Fq2.card Q 2)
  have hQ : (Q : ℝ) = 2 ^ 64 - 59 := by norm_num [fieldModulus, Params.v1Modulus]
  rw [hcard, hQ]
  norm_num

variable (C : RowFrame) (P : DirectProfile (lanes C))

def Small512Layout : Prop :=
  P.wVars = 24 ∧ P.chunkVars = 15 ∧ P.chunkOffset = ![0, 108, 216] ∧
    P.directCols = ![3515354, 3515354, 1723020]

theorem small512_packed (layout : Small512Layout C P) : Packed C P := by
  rintro c col ⟨_, _, _, lt⟩
  change P.chunkOffset c * 2 ^ P.chunkVars + _ < 2 ^ P.wVars
  rw [layout.1, layout.2.1, layout.2.2.1]
  rw [layout.2.2.2] at lt
  fin_cases c <;> simp at lt ⊢ <;> omega

private theorem small512_degree {link : HeaderLink C}
    (hdr : ∀ c, DirectProfile.DirectHeader (lanes C c) (link c))
    (ccsDeg : ∀ c t, t ∈ (lanes C c).dk.cs.terms → t.2.length ≤ 7) (g : Fin 2) :
    (batch C P hdr small512 g).Degree :=
  degree C P hdr small512 g (by change 5 ≤ 8; decide)
    (fun j t ht => Nat.lt_succ_of_le (ccsDeg (small512.run g j) t ht))

noncomputable abbrev small512Batches (C : Frame) (P : DirectProfile (lanes C))
    (hdr : ∀ c, DirectProfile.DirectHeader (lanes C c)) :=
  batch C P hdr small512

theorem small512_checkpoint_bound (C : Frame) (P : DirectProfile (lanes C))
    (hdr : ∀ c, DirectProfile.DirectHeader (lanes C c)) {Real Certificate Break : Type} (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening (openingGame C P (small512Batches C P hdr)
      small512.group (weights C P small512)) queries Certificate Break)
    (law : ∀ real, wins real = @chance _ (couple real).finite
      (fun ω => OpeningFailed C P hdr ((couple real).actual ω)))
    {miss collision : ℝ}
    (hm : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss)
    (hc : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision)
    (layout : Small512Layout C P)
    (support : Supports C P small512)
    (ccsDeg : ∀ c t, t ∈ (lanes C c).dk.cs.terms → t.2.length ≤ 7)
    (aligned : ∀ c, (hdr c).z0 = (C.checked c).start ∧ (hdr c).zn = (C.checked c).final)
    (real : Real) : wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision) := by
  have denom : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  apply checkpoint_sound C P hdr (small512Batches C P hdr) small512.group (weights C P small512)
    wins queries couple law hm hc
  · exact small512_degree C P hdr ccsDeg
  · intro g; change 1 ≤ 8; decide
  · exact small512.routes
  · exact rowBinding C P hdr small512 (small512_packed C P layout) support
  · exact aligned
  · positivity
  · intro g
    apply div_le_div_of_nonneg_right _ denom.le
    fin_cases g <;> norm_num [small512Batches, batch, small512]
  · exact div_le_div_of_nonneg_right (by norm_num) denom.le

/-- Each registered one-segment statement has five named evaluations, one for the uncovered
lane and four for the CCS matrices. -/
structure Registered where
  frame : Frame
  profile : DirectProfile (lanes frame)
  header : ∀ c, DirectProfile.DirectHeader (lanes frame c)
  layout : Small512Layout frame profile
  support : Supports frame profile small512
  hasUncovered : ∀ c, ∃ col, profile.isLane c col = true
  arity : ∀ c t, t ∈ (lanes frame c).dk.cs.terms → t.2.length ≤ 7
  aligned : ∀ c, (header c).z0 = (frame.checked c).start ∧ (header c).zn = (frame.checked c).final

namespace Registered

variable (r : Registered)

noncomputable abbrev batches := small512Batches r.frame r.profile r.header

theorem degrees (g : Fin 2) : (r.batches g).Degree :=
  small512_degree r.frame r.profile r.header r.arity g

noncomputable abbrev game :=
  openingGame r.frame r.profile r.batches small512.group (weights r.frame r.profile small512)

theorem avoids : r.game.Avoids (fun out => ¬ OpeningFailed r.frame r.profile r.header (some out)) :=
  opening_avoids _ _ _ _ _ _ r.degrees small512.routes
    (rowBinding _ _ _ _ (small512_packed _ _ r.layout) r.support) r.aligned

theorem density : r.game.DensityLe (32 / (Fintype.card E : ℝ)) := by
  have denom : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  apply opening_densityLe _ _ _ _ _ r.degrees
  · intro; change 1 ≤ 8; decide
  · intro g
    apply div_le_div_of_nonneg_right _ denom.le
    fin_cases g <;> norm_num [batches, small512Batches, batch, small512]
  · exact div_le_div_of_nonneg_right (by norm_num) denom.le

end Registered

abbrev Result := RegisteredResult Registered

noncomputable def registeredGame : Game Result := gameFor Registered.game

def RegisteredFailure : Option Result → Prop :=
  failureFor fun r => OpeningFailed r.frame r.profile r.header

theorem registered_ideal_sound (s : Strategy (Option Result)) (queries : ℕ) :
    prob s (restore registeredGame queries []) RegisteredFailure ≤
      queries * (32 / (Fintype.card E : ℝ)) :=
  registered_ideal_of_checks _ _ Registered.avoids Registered.density s queries

theorem registered_checkpoint_bound {Real Certificate Break : Type} (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening registeredGame queries Certificate Break)
    (law : ∀ real, wins real = @chance _ (couple real).finite
      (fun ω => RegisteredFailure ((couple real).actual ω)))
    {miss collision : ℝ}
    (hm : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss)
    (hc : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision)
    (real : Real) : wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision) :=
  (OpeningKnowledge.of_checkpoint couple (by exact id : ¬ RegisteredFailure none) law hm hc).transfer
    (fun s => registered_ideal_sound s queries) real
end ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
