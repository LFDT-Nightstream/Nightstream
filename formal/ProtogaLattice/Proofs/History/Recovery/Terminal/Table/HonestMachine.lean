import ProtogaLattice.Proofs.History.Recovery.Terminal.Table.Support
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.ClassLimits

/-!
# Some profile has an honest machine: a table over the 32-byte seeds

`HonestWithin p good` asks one machine within `p` whose output is good at every 32-byte seed.
Where every seed has a good output, the machine that looks its seed up in a table of one good
output a seed is within the table profile of `TerminalTable.admits`. The profile is existential
and its control holds the whole table, so this says that the honest class of an open
proposition is not empty at some profile and nothing about a profile that a deployment names.

* `exists_honestWithin`: every seed has a good output, so some profile has an honest machine.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Protocols.IVC

private theorem length_le_sup (g : List Bool → ℕ) (n : ℕ) (x : List Bool) (len : x.length = n) :
    g x ≤ Finset.univ.sup fun v : Fin n → Bool => g (List.ofFn v) := by
  subst len
  have same : List.ofFn (fun i : Fin x.length => x[i]) = x := List.ofFn_getElem
  calc g x = g (List.ofFn fun i : Fin x.length => x[i]) := by rw [same]
    _ ≤ _ := Finset.le_sup (f := fun v : Fin x.length → Bool => g (List.ofFn v))
        (Finset.mem_univ _)

/-- **Some profile has an honest machine** when every 32-byte seed has a good output: the
machine is a table over the 256-bit inputs. -/
theorem exists_honestWithin (good : List UInt8 → List Bool → Prop)
    (printable : ∀ z : Fin 32 → UInt8, ∃ out, good (List.ofFn z) out) :
    ∃ p : MachineProfile, HonestWithin p good := by
  classical
  let table : List Bool → List Bool := fun x =>
    if h : x.length = 256 ∧ ∃ z : Fin 32 → UInt8, x = seedBits (List.ofFn z) then
      (printable h.2.choose).choose else []
  let width := Finset.univ.sup fun v : Fin 256 → Bool => (table (List.ofFn v)).length
  have cap (x : List Bool) : (table x).length ≤ width := by
    by_cases len : x.length = 256
    · exact length_le_sup (fun y => (table y).length) 256 x len
    · simp [table, len]
  have off (x : List Bool) (r : Coins 0) (long : 257 < (machineInput x (List.ofFn r)).length) :
      table x = [] := by
    have len : x.length ≠ 256 := by
      simp [machineInput] at long
      omega
    simp [table, len]
  refine ⟨TerminalTable.profile 257 width 0, fun _ => 0, fun x _ => table x,
    TerminalTable.admits (a := fun _ => 0) (fun x _ => table x) 257 width 0
      (fun _ => Nat.zero_le _) (fun x _ => cap x) off, fun z _ => ?_⟩
  have len : (seedBits (List.ofFn z)).length = 256 := by
    rw [seedBits_length, List.length_ofFn]
  have hit : (seedBits (List.ofFn z)).length = 256 ∧
      ∃ z' : Fin 32 → UInt8, seedBits (List.ofFn z) = seedBits (List.ofFn z') := ⟨len, z, rfl⟩
  show good (List.ofFn z) (table (seedBits (List.ofFn z)))
  simp only [table]
  rw [dite_eq_left hit]
  have carried (z' : Fin 32 → UInt8) (same : seedBits (List.ofFn z) = seedBits (List.ofFn z'))
      (out : List Bool) (holds : good (List.ofFn z') out) : good (List.ofFn z) out := by
    have seeds : List.ofFn z = List.ofFn z' := Option.some.inj <| by
      rw [← readOctets_seedBits, ← readOctets_seedBits (List.ofFn z'), same]
    rwa [seeds]
  exact carried _ hit.2.choose_spec _ (printable hit.2.choose).choose_spec

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
