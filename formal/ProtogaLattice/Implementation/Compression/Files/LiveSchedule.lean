import ProtogaLattice.Implementation.Compression.Files.DirectReplay

/-! # Live Starstream registration, proof kinds and method words -/

namespace ProtogaLattice.Exec.IVC.Lane.Live

def kind {k : ℕ} (counts : Fin k → ℕ) : UInt8 :=
  if ∀ i, counts i = 1 then 17 else 15

theorem kind_iff {k : ℕ} (counts : Fin k → ℕ) (tag : UInt8) :
    kind counts = tag ↔
      (tag = 17 ∧ ∀ i, counts i = 1) ∨ (tag = 15 ∧ ∃ i, counts i ≠ 1) := by
  unfold kind
  split <;> simp_all [eq_comm, not_forall]

abbrev Method := Fin 8 → UInt32

/-- The live adapter's `create_methods` sorts hashes by their eight u32 limbs. -/
def createDictionary (script : Method) (methods : List Method) : List Method :=
  (script :: methods).mergeSort fun a b => decide (List.ofFn a ≤ List.ofFn b)

structure LiveSchedule where
  profiles : List (UInt32 × UInt8)
  automatic : Option ((Fin 11 → UInt8) × UInt16 × UInt8)
  counts : List ℕ
  methods : List Method

def LiveSchedule.header (s : LiveSchedule) : List UInt8 :=
  [80, 71, 76, kind s.counts.get, 1]

def admits (registered supplied : LiveSchedule) (file : List UInt8) : Bool :=
  decide (supplied.automatic = registered.automatic) &&
  decide (supplied.profiles = registered.profiles) &&
  decide (supplied.counts = registered.counts) &&
  decide (supplied.methods = registered.methods) &&
  file.take 5 == registered.header

theorem admits_iff (r s : LiveSchedule) (file : List UInt8) :
    admits r s file = true ↔ s = r ∧ file.take 5 = r.header := by
  cases r
  cases s
  simp only [admits, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, LiveSchedule.mk.injEq]
  tauto

/-- The step-count checks in `pgl-starstream/src/live/mod.rs`, `check_batch_count`
and `VerifierCircuit::check_count`, for a v1 lane with capacity 64. -/
def completeBatches (n segments count : ℕ) : Prop :=
  1 ≤ count ∧ count ≤ 64 ∧ count ≤ n * segments ∧ n ∣ count

instance (n segments count : ℕ) : Decidable (completeBatches n segments count) := by
  unfold completeBatches
  infer_instance

theorem count_saturation {limit : ℕ} (h : 64 ≤ limit) (n segments count : ℕ) :
    completeBatches n segments count ↔
      1 ≤ count ∧ count ≤ 64 ∧ count ≤ min (n * segments) limit ∧ n ∣ count := by
  simp only [completeBatches, le_min_iff]
  exact ⟨fun ⟨a, b, c, d⟩ => ⟨a, b, ⟨c, b.trans h⟩, d⟩,
    fun ⟨a, b, c, d⟩ => ⟨a, b, c.1, d⟩⟩

/-- Starstream's interleaving preload, in address order (memory.rs, preload_tables). -/
def methodROM (ms : List Method) : List UInt32 :=
  ms.flatMap List.ofFn

theorem methodWord (ms : List Method) (i : Fin ms.length) (j : Fin 8) :
    (methodROM ms)[8 * i.val + j.val]? = some (ms.get i j) := by
  induction ms with
  | nil => exact Fin.elim0 i
  | cons m ms ih =>
    rcases i with ⟨_ | i, hi⟩
    · change (List.ofFn m ++ methodROM ms)[8 * 0 + j.val]? = some (m j)
      rw [Nat.mul_zero, Nat.zero_add, List.getElem?_append_left (by simp),
        List.getElem?_eq_getElem (by simp), List.getElem_ofFn]
    · have h : i < ms.length := by simpa using hi
      change (List.ofFn m ++ methodROM ms)[8 * (i + 1) + j.val]? = some (ms.get ⟨i,h⟩ j)
      rw [List.getElem?_append_right (by simp; omega), List.length_ofFn,
        show 8 * (i + 1) + j.val - 8 = 8 * i + j.val by omega]
      exact ih ⟨i,h⟩

theorem methodROM_length (ms : List Method) : (methodROM ms).length = 8 * ms.length := by
  induction ms with
  | nil => rfl
  | cons m ms ih =>
    change (List.ofFn m ++ methodROM ms).length = _
    rw [List.length_append, List.length_ofFn, ih, List.length_cons]
    omega

end ProtogaLattice.Exec.IVC.Lane.Live
