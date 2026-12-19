import W24CircuitEvidenceSizingChains

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template

open Exec.Memory Exec.Memory.MemoryApp Protocols.Memory

def RowCounts (rows : List Expr) (count cols : ℕ) : Prop :=
  rows.length = count ∧ (rows.map zeroCols).sum = cols

theorem RowCounts.append {a b : List Expr} {x y c d : ℕ} (ha : RowCounts a x c) (hb : RowCounts b y d) :
    RowCounts (a ++ b) (x + y) (c + d) := by
  simp only [RowCounts, List.length_append, List.map_append, List.sum_append,
    ha.1, ha.2, hb.1, hb.2, and_self]

theorem RowCounts.flat {α : Type} (l : List α) {f : α → List Expr} {x y : ℕ}
    (each : ∀ i, RowCounts (f i) x y) :
    RowCounts (l.flatMap f) (l.length * x) (l.length * y) := by
  induction l with
  | nil => simp [RowCounts]
  | cons i l ih =>
    rw [List.flatMap_cons, List.length_cons, Nat.succ_mul, Nat.succ_mul, Nat.add_comm _ x, Nat.add_comm _ y]
    exact (each i).append ih

theorem RowCounts.fin {n : ℕ} {f : Fin n → List Expr} {x y : ℕ} (each : ∀ i, RowCounts (f i) x y) :
    RowCounts ((List.finRange n).flatMap f) (n * x) (n * y) := by
  simpa only [List.length_finRange] using RowCounts.flat (List.finRange n) each

private theorem map_zero {α : Type} {xs : List α} {f : α → Expr} {n : ℕ}
    (len : xs.length = n) (zero : ∀ x ∈ xs, zeroCols (f x) = 0) : RowCounts (xs.map f) n 0 := by
  refine ⟨(List.length_map ..).trans len, ?_⟩
  rw [List.map_map, Function.comp_def, List.map_congr_left (g := fun _ => 0) zero]
  simp

private theorem opBits (t : Template) (j : ℕ) :
    RowCounts ((Sym.opLane t.geometry j).map bitRow) t.geometry.opWidth 0 := by
  apply map_zero
  · simp [Sym.opLane, Geometry.opWidth]
    omega
  · intro e he
    obtain ⟨_, rfl⟩ := opWord _ _ he
    rfl

private theorem scanBits (t : Template) (j : ℕ) :
    RowCounts ((Sym.scanLane t.geometry j).map bitRow) t.geometry.scanWidth 0 := by
  apply map_zero
  · simp only [Sym.scanLane, Geometry.scanWidth, List.length_append, List.length_ofFn]
  · intro e he
    obtain ⟨_, rfl⟩ := scanWord _ _ he
    rfl

private theorem diffBits (t : Template) (j : ℕ) :
    RowCounts ((List.finRange t.geometry.wTs).map fun k =>
      bitRow (Sym.diffBit t.geometry j k.val)) t.geometry.wTs 0 :=
  map_zero List.length_finRange (fun _ _ => rfl)

theorem bitCounts (t : Template) :
    RowCounts (Rows.bitRows t.geometry) (bitWords t.geometry + 2) 0 := by
  let p := t.geometry
  have ops := RowCounts.fin (n := p.bOps) (fun j => opBits t j.val)
  have diff := RowCounts.fin (n := p.bOps) (fun j => diffBits t j.val)
  have ini := RowCounts.fin (n := p.bScan) (fun j => scanBits t (Words.initial p j.val 0))
  have fin := RowCounts.fin (n := p.bScan) (fun j => scanBits t (Words.final p j.val 0))
  have ts : RowCounts ((List.finRange p.wTs).map (fun k : Fin p.wTs =>
      bitRow (Sym.word (Words.tsBits p k.val)))) p.wTs 0 :=
    map_zero List.length_finRange (fun _ _ => rfl)
  have seg : RowCounts ((List.finRange p.segWidth).map (fun k : Fin p.segWidth =>
      bitRow (Sym.word (Words.segBits p k.val)))) p.segWidth 0 :=
    map_zero List.length_finRange (fun _ _ => rfl)
  have flag : RowCounts [bitRow Sym.isOpen, bitRow Sym.isClose] 2 0 := ⟨rfl, rfl⟩
  have all := ops.append (diff.append (ini.append (fin.append (ts.append (seg.append flag)))))
  simp only [Nat.mul_zero, Nat.add_zero] at all
  simp only [Rows.bitRows, Rows.bitChecks, joinChecks, List.foldl_cons, List.foldl_nil,
    List.nil_append, List.append_assoc]
  convert all using 1
  unfold bitWords Words.opWords
  dsimp [p]
  ring

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.RowCounts.append
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.RowCounts.flat
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.RowCounts.fin
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.bitCounts
