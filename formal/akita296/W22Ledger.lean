import W22Dispatch
import ProtogaLattice.Implementation.Compression.Files.LiveSchedule

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Ledger

open Exec Exec.IVC.Lane Exec.IVC.Lane.Live
open Fresh24.Transaction (Create ExecutesCreate Endpoints)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
attribute [local instance] Circuit.fact_nonSquare_v1

def dictionary (tx : Create) : List Method :=
  createDictionary tx.script tx.methods

def image (R : Registry) : List ℕ :=
  List.ofFn fun j => ((R.run 2).rom j).val

def Batches (R : Registry) (i : Tag) : Prop :=
  ∀ c, let g := (R.run c).geometry
       completeBatches g.n g.sMax (steps i c)

def Registered (R : Registry) (r : LiveSchedule) (i : Tag) : Prop :=
  r.counts = List.ofFn (steps i) ∧ Batches R i ∧ r.methods = dictionary R.tx ∧
    (image R).take (8 * r.methods.length) = (methodROM r.methods).map UInt32.toNat

structure Metadata where
  schedule : LiveSchedule
  header : Fin 5 → UInt8

def Admits (R : Registry) (r : LiveSchedule) (i : Tag) (m : Metadata) : Prop :=
  Registered R r i ∧ admits r m.schedule (List.ofFn m.header) = true

def header : Tag → Fin 5 → UInt8
  | none => ![80, 71, 76, 17, 1]
  | some _ => ![80, 71, 76, 15, 1]

theorem header_eq (i : Tag) (r : LiveSchedule) (lengths : r.counts = List.ofFn (steps i)) :
    r.header = List.ofFn (header i) := by
  have same : (∀ j, r.counts.get j = 1) ↔ i = none := by
    rw [lengths]
    have eq : (∀ j, (List.ofFn (steps i)).get j = 1) ↔ ∀ j, steps i j = 1 := by
      constructor
      · intro h j
        simpa only [List.get_ofFn, Fin.cast_cast, Fin.cast_refl, id_eq] using
          h (Fin.cast List.length_ofFn.symm j)
      · intro h j
        rw [List.get_ofFn, h]
    exact eq.trans (all_one i)
  unfold LiveSchedule.header kind
  simp only [same]
  cases i <;> simp only [ite_true, reduceCtorEq, ite_false] <;> rfl

variable (R : Registry) (r : LiveSchedule) (i : Tag) (m : Metadata)

instance : Decidable (Admits R r i m) := by
  unfold Admits Registered Batches
  infer_instance

theorem admits_iff : Admits R r i m ↔
    Registered R r i ∧ m.schedule = r ∧ m.header = header i := by
  rw [Admits, Live.admits_iff]
  constructor
  · rintro ⟨reg, e, h⟩
    rw [header_eq i r reg.1, List.take_of_length_le (by simp)] at h
    exact ⟨reg, e, List.ofFn_injective h⟩
  · rintro ⟨reg, e, h⟩
    exact ⟨reg, e, by rw [h, header_eq i r reg.1, List.take_of_length_le (by simp)]⟩

theorem can_present : (∃ m, Admits R r i m) ↔ Registered R r i :=
  ⟨fun ⟨_, h⟩ => h.1, fun h => ⟨⟨r, header i⟩, (admits_iff _ _ _ _).mpr ⟨h, rfl, rfl⟩⟩⟩

theorem count_binding {j : Tag} {m' : Metadata} (a : Admits R r i m)
    (b : Admits R r j m') : i = j :=
  unique_tag fun c => congrFun (List.ofFn_injective (a.1.1.symm.trans b.1.1)) c

theorem method_word (a : Admits R r i m) (p : Fin m.schedule.methods.length) (j : Fin 8) :
    (image R)[8 * p.val + j.val]? = some (m.schedule.methods.get p j).toNat := by
  obtain ⟨reg, same, _⟩ := (admits_iff R r i m).mp a
  subst r
  have eq := congrArg (fun words : List ℕ => words[8 * p.val + j.val]?) reg.2.2.2
  simpa only [List.getElem?_take, ite_eq_left (show 8 * p.val + j.val < 8 * m.schedule.methods.length by omega),
    List.getElem?_map, methodWord m.schedule.methods p j, Option.map_some] using eq

def directProfile (r : W22.Early.Registered) : DirectFile.Profile :=
  ⟨List.ofFn r.split.n, r.profile.wVars, DirectFile.live.commitmentBytes⟩

theorem live_profile (s : Seed) :
    directProfile (R.direct s) = DirectFile.live ∧ (R.direct s).k = 3 ∧
    (directProfile (R.direct s)).counts (R.direct s).k =
      [3, 471, 2, 22, 21, 9, 20, 9, 10, 10, 10] := by
  have h := R.shape s
  have eq : directProfile (R.direct s) = DirectFile.live := by
    unfold directProfile
    rw [show List.ofFn (R.direct s).split.n = _ from h.widths,
      show (R.direct s).profile.wVars = 22 from h.witness]
    rfl
  have arity : (R.direct s).k = 3 := h.arity
  exact ⟨eq, arity, by rw [eq, arity]; decide⟩

end ProtogaLattice.Akita.Automatic.Ledger

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.header_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.admits_iff
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.can_present
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.count_binding
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.method_word
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.live_profile
