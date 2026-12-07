import ProtogaLattice.Implementation.Folding.Lane.Verifier.Prefix
import ProtogaLattice.Implementation.Machines.Cost.BytePipelineCost
import Mathlib.Data.Fintype.Vector

/-!
# Cost of evaluating a verifier determined by a bounded wire prefix
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.VerifierPrefixTable

open Turing Protocols.IVC BytePipeline ByteSubroutine

abbrev Prefix (bound : ℕ) := { xs : List UInt8 // xs.length ≤ bound }

def takePrefix (bound : ℕ) (xs : List UInt8) : Prefix bound :=
  ⟨xs.take bound, by simp⟩

noncomputable instance (bound : ℕ) : Fintype (Prefix bound) :=
  Fintype.ofInjective (fun p : Prefix bound =>
    (⟨⟨p.val.length, by omega⟩, ⟨p.val, rfl⟩⟩ : (i : Fin (bound+1)) × List.Vector UInt8 i.val))
    (by intro x y h; exact Subtype.ext (congrArg (fun w => w.2.val) h))

abbrev Instr (bound : ℕ) := Code Unit (Prefix bound) (Option UInt8)

def write {bound : ℕ} (xs : List UInt8) (k : Instr bound) : Instr bound :=
  xs.foldl (fun q b => .push () (fun _ => b) q) k

def program {bound : ℕ} (table : Prefix bound → List UInt8) : Program Unit (Prefix bound) (Option UInt8) where
  io := ()
  main := takePrefix bound []
  init := none
  code p := .pop () (fun _ b => b) <| .branch Option.isSome
    (.goto (fun b => takePrefix bound (p.val ++ [b.getD 0])))
    (write (table p) (.load (fun _ => none) .halt))

/-- The table has a distinct control label for every possible full-length byte prefix. -/
theorem labels_lower {bound : ℕ} (table : Prefix bound → List UInt8) :
    256^bound ≤ controlSize (program table).tm := by
  let full (xs : Fin bound → UInt8) : Prefix bound := ⟨List.ofFn xs, by simp⟩
  have count := Fintype.card_le_of_injective full (by
    intro x y h; exact List.ofFn_injective (congrArg Subtype.val h))
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
      ⟨fun _ _ => UInt8.toFin_inj.mp,fun i => ⟨UInt8.ofFin i,rfl⟩⟩)
  rw [Fintype.card_fun,Fintype.card_fin,bytes] at count
  rw [program_control]
  omega

def cfg {bound : ℕ} (table : Prefix bound → List UInt8) (p : Prefix bound)
    (v : Option UInt8) (xs : List UInt8) : (program table).tm.Cfg :=
  ⟨some p,v,fun _ => xs⟩

theorem stack_update (xs ys : List UInt8) : Function.update (fun _ : Unit => xs) () ys = fun _ => ys := by
  funext u; cases u; rfl

theorem write_run {bound : ℕ} (xs : List UInt8) (k : Instr bound) (v : Option UInt8) (ys : List UInt8) :
    TM2.stepAux (write xs k) v (fun _ => ys) = TM2.stepAux k v (fun _ => xs ++ ys) := by
  induction xs generalizing k ys with
  | nil => rfl
  | cons b bs ih =>
    rw [write,List.foldl_cons,←write,ih]
    change TM2.stepAux k v (Function.update _ () (b::(bs++ys))) = _
    rw [stack_update]; rfl

theorem read {bound : ℕ} (table : Prefix bound → List UInt8) (p : Prefix bound)
    (v : Option UInt8) (b : UInt8) (xs : List UInt8) :
    (program table).tm.step (cfg table p v (b::xs)) =
      some (cfg table (takePrefix bound (p.val++[b])) (some b) xs) := by
  simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg]
  congr 2

theorem finish {bound : ℕ} (table : Prefix bound → List UInt8) (p : Prefix bound) (v : Option UInt8) :
    (program table).tm.step (cfg table p v []) = some (haltList (program table).tm (table p)) := by
  change some (TM2.stepAux (write (table p) (.load (fun _ => none) .halt)) none
    (Function.update (fun _ : Unit => []) () [])) = _
  rw [stack_update,write_run,List.append_nil]
  congr 2

theorem extend_prefix (bound : ℕ) (xs ys : List UInt8) :
    takePrefix bound ((takePrefix bound xs).val ++ ys) = takePrefix bound (xs ++ ys) := by
  apply Subtype.ext
  by_cases h : xs.length ≤ bound
  · simp [takePrefix,List.take_of_length_le h]
  · have hn : bound ≤ xs.length := by omega
    simp only [takePrefix,List.take_append_of_le_length hn]
    rw [List.take_append_of_le_length (by simp [List.length_take,Nat.min_eq_left hn])]
    simp

theorem run {bound : ℕ} (table : Prefix bound → List UInt8) (xs ys : List UInt8) (v : Option UInt8) :
    (flip bind (program table).tm.step)^[ys.length+1] (some (cfg table (takePrefix bound xs) v ys)) =
      some (haltList (program table).tm (table (takePrefix bound (xs++ys)))) := by
  induction ys generalizing xs v with
  | nil =>
    rw [List.append_nil]; exact finish table (takePrefix bound xs) v
  | cons b bs ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    change (flip bind (program table).tm.step)^[bs.length+1] ((program table).tm.step (cfg table (takePrefix bound xs) v (b::bs))) = _
    rw [read,extend_prefix]
    simpa only [List.append_assoc,List.singleton_append] using ih (xs++[b]) (some b)

/-- The whole prefix table counts toward finite control. With this fixed table, reading and
discarding the input costs one transition per byte and the final transition writes the output. -/
theorem time {bound : ℕ} (table : Prefix bound → List UInt8) :
    computesWithin (controlSize (program table).tm) id (fun xs => table (takePrefix bound xs))
      (fun xs => xs.length+1) := by
  refine ⟨⟨(program table).tm,Equiv.refl _,Equiv.refl _⟩,fun _ => (inferInstance : Finite UInt8),le_rfl,fun xs => ?_⟩
  change Nonempty (TM2OutputsInTime (program table).tm (xs.map id) (some ((table (takePrefix bound xs)).map id)) _)
  erw [List.map_id,List.map_id]
  refine ⟨{ steps := xs.length+1, steps_le_m := le_rfl, evals_in_steps := ?_ }⟩
  have start : initList (program table).tm xs = cfg table (takePrefix bound []) none xs := by
    congr 1
  rw [start]
  change _ = some (haltList (program table).tm (table (takePrefix bound xs)))
  simpa only [List.nil_append] using run table [] xs none

end ProtogaLattice.Exec.IVC.LaneCost.VerifierPrefixTable
