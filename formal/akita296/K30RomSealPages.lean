import K30RomSealWork

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (V : Targets) (c : Certificate)
open Wire.Opening

variable (i : Fin 569) (s : Slot)

def put (n : Fin 4096) : Certificate :=
  { c with pages := Function.update c.pages i (pack s n) }

theorem prior (n : Fin 4096) (k : ℕ) (early : k < 58+i.val) :
    stream (present V (put c i s n)) k = stream (present V c) k := by
  rw [staged _ _ _ (by omega), staged _ _ _ (by omega)]
  have eq : (put c i s n).body k = c.body k := by
    unfold Certificate.body
    split
    · rfl
    split
    · rfl
    split
    · rfl
    split
    · rfl
    split
    · rename_i h
      have ne : (⟨k-58,by omega⟩ : Fin 569) ≠ i := by intro e; have := congrArg Fin.val e; simp at this; omega
      simp only [put, Function.update_of_ne ne]
    · rfl
  rw [eq]
  rfl

theorem reads (n : Fin 4096) :
    let w := (stream (present V (put c i s n)) (58+i.val)).body
    reader.nonce w = n.val ∧ ∀ j : Fin 3, ∀ v : Send, s j = some v →
      reader.message v.Ty w j = v.value := by
  dsimp only
  rw [staged _ _ _ (by omega)]
  simp only [tower_body, put, Function.update_self]
  exact ⟨nonce_pack s n, fun _ _ h => message_pack h n⟩

def key (n : Fin 4096) : Key Body :=
  let w := stream (present V (put c i s n))
  ⟨w 0, (List.range (58+i.val)).map (fun j => w (j+1)), by simp; change 58+i.val ≤ 2048; omega⟩

theorem injective : Function.Injective (key V c i s) := by
  intro m n eq
  have same := congrArg (fun x : Key Body => x.rest[57+i.val]?) eq
  have lt : 57+i.val < 58+i.val := by omega
  simp only [key, List.getElem?_map, List.getElem?_range, lt,
    Option.map_some, Option.some.injEq, show 57+i.val+1 = 58+i.val by omega] at same
  apply Fin.ext
  rw [← (reads V c i s m).1, ← (reads V c i s n).1, same]

variable (ok : Reply → Prop) [DecidablePred ok]

def find (h : Oracle Body) : Option (Fin 4096) :=
  (List.finRange 4096).find? fun n => decide (ok (h (key V c i s n)))

theorem accepted (h : Oracle Body) {n : Fin 4096} (found : find V c i s ok h = some n)
    (test : Path E (Word Body) maxStages → Prop) :
    ok (h ((transcript maxStages test).path (stream (present V (put c i s n))) h (58+i.val)).address) := by
  rw [path_key _ _ _ _ (by change 58+i.val ≤ 2048; omega)]
  exact of_decide_eq_true (List.find?_some (p := fun t => decide (ok (h (key V c i s t)))) found)

theorem failure :
    (𝔼 h : Oracle Body, if find V c i s ok h = none then (1 : ℝ) else 0) =
      (𝔼 a : Reply, if ok a then (0 : ℝ) else 1)^4096 := by
  have draw (v : ℝ) :
      (𝔼 a : Reply, if ok a then (0 : ℝ) else v) =
        (𝔼 a : Reply, if ok a then (0 : ℝ) else 1) * v := by
    rw [Finset.expect_mul]
    simp only [ite_mul, zero_mul, one_mul]
  simpa only [find, List.find?_eq_none, List.mem_finRange, forall_const, decide_eq_true_eq,
    Finset.mem_univ, Finset.card_univ, Fintype.card_fin] using
    missed ok _ draw (key V c i s) (injective V c i s) Finset.univ

structure Plan where
  targets : Targets
  cert : Certificate
  slot : Slot
  keep : Reply → Bool

theorem adaptive (gen : Oracle Body → Plan)
    (early : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 58+i.val → h k = g k) → gen h = gen g) :
    (𝔼 h : Oracle Body, if find (gen h).targets (gen h).cert i (gen h).slot
        (fun a => (gen h).keep a = true) h = none then (1 : ℝ) else 0) =
      𝔼 h : Oracle Body, (𝔼 a : Reply, if (gen h).keep a then (0 : ℝ) else 1)^4096 := by
  rw [exchange (fun k : Key Body => k.rest.length = 58+i.val)]
  refine Finset.expect_congr rfl ?_
  intro h _
  have stable (g : Oracle Body) :
      gen (fun k => if k.rest.length = 58+i.val then g k else h k) = gen h :=
    early _ _ fun k hk => ite_eq_right hk.ne
  simp only [stable, find, show ∀ x y z n, (key x y i z n).rest.length = 58+i.val from
    fun x y z n => by simp [key], ↓reduceIte]
  exact failure _ _ _ _ (fun a => (gen h).keep a = true)

open K30V29W29

def firstBits := foldWorkBits (Fintype.card root.Block) root.familyBits

theorem first_bits : firstBits = 10 := by
  have count : Fintype.card root.Block = 1280 := by
    unfold Batch.Block
    rw [Fintype.card_sigma, Fin.sum_univ_three]
    simp only [Fintype.card_fin]
    rfl
  rw [firstBits, count]
  decide

private theorem factor (a b : ℕ) : 2^10 ∣ a * (2^131 * b) := by
  exact dvd_mul_of_dvd_right (dvd_mul_of_dvd_left (show 2^10 ∣ (2^131 : ℕ) by decide) b) a

theorem first_failure (gen : Oracle Body → Targets × Certificate × Slot)
    (early : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 58 → h k = g k) → gen h = gen g) :
    (𝔼 h : Oracle Body, if find (gen h).1 (gen h).2.1 0 (gen h).2.2
      (fun a => a none ∈ workZeros (Replay.CodeSlot E) firstBits) h = none then (1 : ℝ) else 0) =
      (1023/1024 : ℝ)^4096 := by
  have fits : 2^10 ∣ Fintype.card (Replay.CodeSlot E) := by
    rw [Fintype.card_prod, Fintype.card_prod, Fintype.card_fin]
    exact factor _ _
  rw [first_bits, exchange (fun k : Key Body => k.rest.length = 58)]
  refine Eq.trans (b := 𝔼 _ : Oracle Body, (1023/1024 : ℝ)^4096)
    (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty _)
  intro h _
  have stable (g : Oracle Body) :
      gen (fun k => if k.rest.length = 58 then g k else h k) = gen h :=
    early _ _ fun k hk => ite_eq_right hk.ne
  simp only [stable, find, show ∀ x y z n, (key x y 0 z n).rest.length = 58 from
    fun x y z n => by simp [key], ↓reduceIte]
  simpa only [find, List.find?_eq_none, List.mem_finRange, forall_const, decide_eq_true_eq,
    Finset.mem_univ, Finset.card_univ, Fintype.card_fin] using
    missed (fun a : Reply => a none ∈ workZeros (Replay.CodeSlot E) 10) (1023/1024)
      (by rw [show (1023/1024 : ℝ) = 1 - 1/2^10 by norm_num]; exact one_draw 10 fits (none : Option Coord))
      (key (gen h).1 (gen h).2.1 0 (gen h).2.2) (injective _ _ _ _) Finset.univ

theorem first_floor : (1 : ℝ)/64 < (1023/1024 : ℝ)^4096 := by
  have a : (15/16 : ℝ) < (1023/1024 : ℝ)^64 := by norm_num
  calc
    _ < (15/16 : ℝ)^64 := by norm_num
    _ < ((1023/1024 : ℝ)^64)^64 := by gcongr
    _ = _ := by rw [← pow_mul]

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.put
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.prior
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.reads
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.key
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.injective
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.find
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.accepted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.Plan
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.adaptive
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.firstBits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.first_bits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.first_failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Pages.first_floor
