import ProtogaLattice.Spec.Compression.Akita.Successor.Relation

/-!
# Root quotient-lift geometry and pooled challenge sizes

Akita d50f700 `layout/params.rs::{relation_address_geometry,relation_row_index_num_vars}`
computes these live digit-witness lengths and row counts (including the scalar opening row)
from the six standard key30 schedules. They are pinned inputs to the replay.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRingSwitch

structure Shape where
  liveCoefficients : ℕ
  relationRows : ℕ
  deriving DecidableEq

def shapes : List ((ℕ × ℕ) × Shape) :=
  [((26,27),⟨152578048,34⟩), ((27,28),⟨174909440,34⟩), ((28,29),⟨235169792,30⟩),
   ((29,29),⟨254044160,30⟩), ((29,30),⟨247916544,34⟩), ((30,30),⟨285665280,30⟩)]

def shape (row : ℕ × ℕ) : Option Shape := shapes.lookup row

def Shape.tau0Vars (g : Shape) := Nat.clog 2 g.liveCoefficients
def Shape.tau1Vars (g : Shape) := Nat.clog 2 g.relationRows

/-- Jolt 25d87ba `challenge.rs::pool_bytes` requires the first reserve meeting
the 161-bit threshold. Three extra words suffice for every registered root point. -/
def poolWords (count : ℕ) : Option ℕ := do
  if count = 0 then return 0
  let base := 2 * count
  let k ← (List.range 4).find? fun k => (k+1) * (58 - Nat.clog 2 (base+k)) ≥ 161
  return base+k

def dimensions (g : Shape) := (g.tau0Vars,g.tau1Vars,poolWords g.tau0Vars,poolWords g.tau1Vars)

theorem registered_rows : shapes.map Prod.fst = CompressedProfile.catalog.map Prod.fst := by decide

theorem registered_dimensions (row : ℕ × ℕ) (g : Shape) (selected : shape row = some g) :
    dimensions g =
      (if row = (30,30) then 29 else 28,
       if g.relationRows = 34 then 6 else 5,
       some (if row = (30,30) then 61 else 59),
       some (if g.relationRows = 34 then 14 else 12)) := by
  have all : shapes.all (fun e => dimensions e.2 ==
    (if e.1 = (30,30) then 29 else 28, if e.2.relationRows = 34 then 6 else 5,
      some (if e.1 = (30,30) then 61 else 59), some (if e.2.relationRows = 34 then 14 else 12))) = true := by decide
  obtain ⟨pre,post,eq,_⟩ := List.lookup_eq_some_iff.mp selected
  have mem : (row,g) ∈ shapes := by rw [eq]; exact List.mem_append_right _ (List.mem_cons_self ..)
  exact beq_iff_eq.mp (List.all_eq_true.mp all (row,g) mem)

end ProtogaLattice.Exec.IVC.Lane.AkitaRingSwitch
