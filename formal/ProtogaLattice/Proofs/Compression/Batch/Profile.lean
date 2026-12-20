import ProtogaLattice.Proofs.Compression.Batch.Lane
import ProtogaLattice.Proofs.Compression.Batch.Words
import ProtogaLattice.Implementation.Compression.Files.ScheduledFile

/-! # Registered v1 applications with adversarial endpoints and lengths -/

namespace ProtogaLattice.RoK.Batch

open Math Protocols Protocols.IVC Exec Exec.IVC Exec.Circuit Exec.IVC.Lane
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64
set_option maxRecDepth 4096

abbrev Row (k : ℕ) := Fin k × Fin 64
abbrev Tables (k : ℕ) := Row k → Fin (2^19) → Ring64

structure Profile (e k : ℕ) where
  h8 : 4 + 4 < 2^e
  lanes : 1 ≤ k ∧ k ≤ 32
  app : Fin k → Exec.Circuit.Block Params.v1Modulus 4
  spans : Fin k → List Span
  fits : ∀ c, V1LaneFits h8 (app c) (spans c)

namespace Profile

noncomputable section

variable {e k : ℕ} (P : Profile e k)
local notation "seed" => ScheduledFile.pinnedSeed

def base (c : Fin k) := v1LaneBase P.h8 seed (P.app c) (P.spans c)
def lane (c : Fin k) := v1LaneIVC P.h8 seed (P.app c) (P.spans c)
def rel (c : Fin k) := v1LaneRelations P.h8 seed (P.app c) (P.spans c)

abbrev Paths := (c : Fin k) → Trace (P.lane c).types
abbrev Index := (c : Fin k) × LaneIndex (P.base c) P.h8

variable (H : P.Paths) (W : Tables k)

def statement (c : Fin k) : CompressedPrefix.Statement :=
  ⟨(H c).count,(H c).start,(H c).finish⟩

def pre : Prop := ∀ c, (H c).Checked (P.lane c).scheme

def equations (i : P.Index) : Base :=
  laneEq (P.base i.1) P.h8 (H i.1) (fun j => W (i.1,j)) i.2

def Opened : Prop :=
  ∀ c, AllOpen (P.base c) P.h8 (H c) (fun j => W (c,j))

def History : Prop :=
  ∀ c, let s := P.statement H c
       let S := (v1Runs P.h8 seed P.app P.spans c).scheme
       ∃ ws, ws.length = s.steps ∧ S.ValidRun s.z0 ws ∧ ws.foldl S.step s.z0 = s.zn

theorem structural (c : Fin k) :
    (P.lane c).b = 2 ∧ (P.lane c).dk.cs.toSpec.degree ≤ 7 ∧
    (P.lane c).scheme.CircuitSound (P.rel c) := by
  refine ⟨rfl, ?_, ?_⟩
  · rw [FqCCS.degree_toSpec]
    exact le_rfl
  · exact (P.lane c).circuitSound (v1LaneLayout P.h8 seed (P.app c) (P.spans c)) v1LaneGamma 1
      Params.v1.chainMSIS (laneFprime_v1_sound P.h8 seed (P.app c) (P.spans c) (P.fits c))

theorem degree : Along (P.equations H) := by
  intro u v i
  exact lane_degree (P.base i.1) P.h8 (H i.1) (P.structural i.1).2.1
    (fun j => u (i.1,j)) (fun j => v (i.1,j)) i.2

theorem opens (checked : P.pre H) (zero : ∀ i, P.equations H W i = 0) :
    P.Opened H W := by
  intro c
  obtain ⟨b,_,sound⟩ := P.structural c
  exact all_open (P.base c) P.h8 (H c) (fun j => W (c,j)) b sound (checked c) (fun i => zero ⟨c,i⟩)

def recoverAdvice (c : Fin k) :=
  (H c).witnesses (P.rel c) (packed (fun j => W (c,j)))

theorem valid (openings : P.Opened H W) (c : Fin k) :
    let s := P.statement H c
    let S := (v1Runs P.h8 seed P.app P.spans c).scheme
    let ws := P.recoverAdvice H W c
    ws.length = s.steps ∧ S.ValidRun s.z0 ws ∧ ws.foldl S.step s.z0 = s.zn :=
  (H c).history (P.lane c).scheme (P.rel c) (packed (fun j => W (c,j))) (openings c).1

theorem history (openings : P.Opened H W) : P.History H :=
  fun c => ⟨_,P.valid H W openings c⟩

end

end Profile
end ProtogaLattice.RoK.Batch
