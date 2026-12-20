import ProtogaLattice.Proofs.Compression.Batch.Protocol
import ProtogaLattice.Proofs.Compression.Batch.ReadCost

/-! # Reading a row and testing for both kinds of disagreement -/

namespace ProtogaLattice.RoK.Batch

open Gates
open scoped Classical
set_option maxRecDepth 4096
attribute [local irreducible] Secant.choose Secant.value Secant.take Secant.cross
  kernel first second third scan

variable {J : Type} (A : Producer J) {m : ℕ} (T : Fin m → Coins)
  {Γ : Wires (Serialized J)}
  (addr : Build id Γ (fun ω => (A ω).1) 0)
  (ys : Build id Γ (fun ω => responses A ω T) 0)

include addr in
theorem tags_cost (i : Fin 9) (j : J) :
    Build id Γ (fun ω => (maskTag (A ω).1 i j,witnessTag (A ω).1 j)) (2^25) :=
  ((addr.snd.fst.get i).get j).read_tag.pair (addr.snd.snd.get j).read_tag

include addr ys

theorem openings_cost (j : J) : Build id Γ (fun ω => openings A ω T j) (9*(2^25+m*2^43)) := by
  refine Build.pad (a := Fintype.card (Fin 9)*(2^25+m*2^43)) ?_ (by simp)
  apply Build.tab
  intro i
  refine (tags_cost A addr i j).save fun _ le tags => ?_
  exact Build.take_cost (T := fun ω => series T (responses A ω T) i j)
    tags.fst tags.snd
    (fun l => (Build.fixed (T l i)).pair0 ((((ys.keep le).get l).get i).get j))

theorem picked_cost (j : J) : Build id Γ (fun ω => picked A ω T j) ((m+1)*2^47) := by
  refine Build.pad (a := 9*(2^25+m*2^43)+(2^24+2^46)) ?_ (by omega)
  refine (openings_cost A T addr ys j).save fun Δ le h => ?_
  refine ((addr.keep le).snd.snd.get j).read_tag.save fun _ sub d => ?_
  exact Build.choose_cost d (h.keep sub)

theorem read_cost (j : J) : Build id Γ (fun ω => readTables A ω T j) ((m+1)*2^48) := by
  refine Build.pad (a := (m+1)*2^47+2^29) ?_ (by omega)
  exact (picked_cost A T addr ys j).save fun _ _ h => h.value_cost

theorem within_cost (ij : Fin 9 × J) :
    Build id Γ (fun ω => within A ω T ij) (2^25+(m+1)*2^44) := by
  refine (tags_cost A addr ij.1 ij.2).save fun _ le tags => ?_
  exact Build.kernel_cost (T := fun ω => series T (responses A ω T) ij.1 ij.2)
    tags.fst tags.snd
    (fun l => (Build.fixed (T l ij.1)).pair0 ((((ys.keep le).get l).get ij.1).get ij.2))

theorem between_cost (ij : Fin 9 × J) :
    Build id Γ (fun ω => between A ω T ij) ((m+1)*2^48) := by
  refine Build.pad (a := (m+1)*2^47+(9*(2^25+m*2^43)+2^30)) ?_ (by omega)
  refine (picked_cost A T addr ys ij.2).save fun Δ le x => ?_
  refine (openings_cost A T (addr.keep le) (ys.keep le) ij.2).save fun Φ sub all => ?_
  exact Build.cross_cost (x.keep sub) (all.get ij.1)

theorem candidate_cost (ij : Fin 9 × J) :
    Build id Γ (fun ω => candidates A ω T ij) ((m+1)*2^49) := by
  refine Build.pad (a := 2^25+(m+1)*2^44+(2^40+(0+(m+1)*2^48)+2^31)) ?_ (by omega)
  refine (within_cost A T addr ys ij).save fun Δ le x => ?_
  exact x.wins.branch x (between_cost A T (addr.keep le) (ys.keep le) ij) (vector_width _)

end ProtogaLattice.RoK.Batch
