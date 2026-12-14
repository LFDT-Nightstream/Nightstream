import K30Terminal

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Terminal.Shape

open Exec Exec.IVC Exec.IVC.Lane CompressedSchedule
open NightstreamFPrime.Spec.Compression.Akita
open K30Schedule (Registered)
open Memory (F fieldModulus)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic rqFinite runningFinite
local notation "E" => Fq2 fieldModulus 2

noncomputable section

variable (d : Deployment) {Msg : Type}

theorem terminal_row (c : Fin 3) :
    (d.program.admitted c).row none = if d.prior c = 0 then .v27 else .v28 := by
  unfold Admitted.row
  apply Option.get_of_eq_some
  change Admitted.chooseRow (fun _ : Fin 1 => d.prior c + 1) = _
  unfold Admitted.chooseRow
  rw [List.ofFn_const, List.replicate_one]
  split
  · rename_i h
    rw [h]
    rfl
  · rename_i h
    have long : longRuns [d.prior c + 1] = [d.prior c + 1] := by
      simp [longRuns, show 2 ≤ d.prior c + 1 by omega]
    have bounds := end_bound [d.prior c + 1] (by simpa using d.depth c) (2 * 2^25)
    simp only [List.length_singleton] at bounds
    have lo : 2^26 < tableEnd (2 * 2^25) [d.prior c + 1] := by omega
    have hi : tableEnd (2 * 2^25) [d.prior c + 1] ≤ 2^27 := by omega
    norm_num [pick, dimensions, long, rows, List.find?_cons] at lo hi ⊢
    simp [not_le.mpr lo, hi]
    rfl

abbrev RingWord := RqC fieldModulus 64
abbrev HeaderFields :=
  (Fin 4 → F) × (Fin 4 → F) × LaneAccC RingWord E 17 6 19 4 3 1 64 ×
    (Fin 17 → RingWord) × (Fin 8 → F)

def fields (c : Fin 3) (x : Header ((d.program.lane c).lane 0)) : HeaderFields :=
  (x.initial, x.final, x.running, x.fresh)

theorem fields_injective (c : Fin 3) : Function.Injective (fields d c) := by
  rintro ⟨_, _, _, _⟩ ⟨_, _, _, _⟩ h
  simp only [fields] at h
  obtain ⟨rfl, rfl, rfl, rfl⟩ := h
  rfl

def rowFor (single : Bool) : Registered := if single then .v27 else .v28

abbrev Opening := Σ single : Bool, Readers.Message (rowFor single) E

def tag {r : Registered} {single : Bool} (h : r = rowFor single) :
    Readers.Message r E ↪ Opening where
  toFun m := ⟨single, h ▸ m⟩
  inj' := by
    subst r
    exact fun _ _ eq => eq_of_heq (Sigma.mk.inj eq).2

abbrev PackedWord (width : Fin 3 → ℕ) (Body : Type) :=
  Option (∀ c, ClaimWords (width c)) × (Fin 3 → HeaderFields × Opening × Body)

abbrev Envelope (width : Fin 3 → ℕ) (Body : Type) := Fin 3 → Fin 2049 → PackedWord width Body

def widths (c : Fin 3) := (d.run c).app.width

def packValue (c : Fin 3) (x : Value d Msg c) : HeaderFields × Opening × Msg :=
  (fields d c x.header,
    tag (single := decide (d.prior c = 0)) (by simpa [rowFor] using terminal_row d c) x.opening,
    x.body)

theorem packValue_injective (c : Fin 3) : Function.Injective (packValue d (Msg := Msg) c) := by
  rintro ⟨a, b, m⟩ ⟨a', b', m'⟩ h
  simp only [packValue, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq,
    (fields_injective d c).eq_iff] at h
  obtain ⟨rfl, rfl, rfl⟩ := h
  rfl

def packWord (x : Word d Msg) : PackedWord (widths d) Msg :=
  (x.claims, fun c => packValue d c (x.packet c))

theorem packWord_injective : Function.Injective (packWord d (Msg := Msg)) := by
  rintro ⟨a, p⟩ ⟨b, q⟩ h
  obtain ⟨rfl, eq⟩ := Prod.mk.inj h
  have same : p = q := funext fun c => packValue_injective d c (congrFun eq c)
  rw [same]

def pack (proof : Submission d Msg) : Envelope (widths d) Msg :=
  fun c k => packWord d (proof c k)

theorem pack_injective : Function.Injective (pack d (Msg := Msg)) := by
  intro x y h
  funext c k
  exact packWord_injective d (congrFun (congrFun h c) k)

theorem envelope_finite (width : Fin 3 → ℕ) [Finite Msg] : Finite (Envelope width Msg) :=
  inferInstance

theorem card_le [Finite Msg] : Nat.card (Submission d Msg) ≤ Nat.card (Envelope (widths d) Msg) :=
  Nat.card_le_card_of_injective (pack d) (pack_injective d)

theorem word_count (proof : Submission d Msg) :
    ((List.ofFn fun c => List.ofFn (pack d proof c)).flatten).length = 3 * 2049 := by
  rw [List.length_flatten, List.map_ofFn]
  simp only [Function.comp_def, List.length_ofFn, List.ofFn_const, List.sum_replicate_nat]

end
end ProtogaLattice.Akita.K30.Terminal.Shape

#audit_axioms ProtogaLattice.Akita.K30.Terminal.Shape.terminal_row
#audit_axioms ProtogaLattice.Akita.K30.Terminal.Shape.fields_injective
#audit_axioms ProtogaLattice.Akita.K30.Terminal.Shape.packValue_injective
#audit_axioms ProtogaLattice.Akita.K30.Terminal.Shape.packWord_injective
#audit_axioms ProtogaLattice.Akita.K30.Terminal.Shape.pack_injective
#audit_axioms ProtogaLattice.Akita.K30.Terminal.Shape.envelope_finite
#audit_axioms ProtogaLattice.Akita.K30.Terminal.Shape.card_le
#audit_axioms ProtogaLattice.Akita.K30.Terminal.Shape.word_count
