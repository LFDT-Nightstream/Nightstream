import K30RomSealPacket

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (expect_update)
open Extract
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (V : Targets) (c : Certificate)

def retry (n : Fin 4096) : Certificate := {c with rootNonce := n}

theorem earlier (n : Fin 4096) (k : ℕ) (hk : k < 57) :
    stream (present V (retry c n)) k = stream (present V c) k :=
  prefix_stable V _ hk rfl (fun _ _ => rfl) (fun _ _ => rfl) (fun _ => rfl) (fun _ _ => rfl)

theorem retry_nonce (n : Fin 4096) :
    reader.nonce (stream (present V (retry c n)) 57).body = n.val := rfl

theorem retry_value (n : Fin 4096) :
    reader.message E (stream (present V (retry c n)) 57).body 0 = c.keyValue :=
  (prefix_reads (retry c n)).2.2.2

def rootKey (n : Fin 4096) : Key Body :=
  let w := stream (present V (retry c n))
  ⟨w 0, (List.range 57).map (fun j => w (j+1)), by simp; decide⟩

theorem distinct : Function.Injective (rootKey V c) := by
  intro m n eq
  have same := congrArg (fun x : Key Body => x.rest[56]?) eq
  simp only [rootKey, List.getElem?_map, List.getElem?_range, Nat.reduceLT,
    Option.map_some, Option.some.injEq] at same
  apply Fin.ext
  rw [← retry_nonce V c m, ← retry_nonce V c n, same]

theorem path_key {W R : Type} [Nonempty R] {total : ℕ}
    (test : Prefix W R total → Prop) (w : ℕ → W) (h : Address W total → R)
    (k : ℕ) (room : k ≤ total) :
    ((transcript total test).path w h k).address =
      ⟨w 0, (List.range k).map (fun j => w (j+1)), by simpa using room⟩ := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have len : ((transcript total test).path w h k).rest.length = k :=
      (transcript total test).stage_path w h (Nat.le_of_succ_le room)
    have prev := ih (Nat.le_of_succ_le room)
    rw [NightstreamFPrime.Spec.Checkpoint.Protocol.path, transcript_step _ _ _ (by rw [len]; exact room)]
    apply Address.ext
    · have first := congrArg Address.first prev; exact first
    · have same := congrArg Address.rest prev
      simp only [Prefix.address] at same
      simp only [Prefix.address, Prefix.snoc, List.map_append, List.map_singleton,
        same, len, List.range_succ]

theorem queried (n : Fin 4096) (test : Path E (Word Body) maxStages → Prop) (h : Oracle Body) :
    ((transcript maxStages test).path (stream (present V (retry c n))) h 57).address =
      rootKey V c n := path_key _ _ _ _ (by decide)

theorem work_bits : Root.rootBits 3 = 2 := by decide

theorem one_draw {S J : Type} [DecidableEq S] [Fintype S] [Nonempty S] [Fintype J] [DecidableEq J]
    (bits : ℕ) (fits : 2 ^ bits ∣ Fintype.card S) (j : J) (v : ℝ) :
    (𝔼 a : J → S, if a j ∈ workZeros S bits then 0 else v) = (1 - 1 / 2^bits)*v := by
  rw [expect_update j]
  simp only [Function.update_self, Finset.expect_const Finset.univ_nonempty]
  have eq (a : S) : (if a ∈ workZeros S bits then 0 else v) =
      v - (if a ∈ workZeros S bits then v else 0) := by split <;> simp
  simp only [eq]
  rw [Finset.expect_sub_distrib, Finset.expect_const Finset.univ_nonempty,
    Finset.expect_eq_sum_div_card, ← Finset.sum_filter]
  simp only [Finset.filter_mem_eq_inter, Finset.univ_inter, Finset.sum_const,
    nsmul_eq_mul, Finset.card_univ, workZeros_card]
  have pos : (Fintype.card S : ℝ) ≠ 0 := by positivity
  have div : ((Fintype.card S / 2^bits : ℕ) : ℝ) * 2^bits = Fintype.card S := by
    exact_mod_cast Nat.div_mul_cancel fits
  field_simp
  nlinarith [congrArg (fun x => x * v) div]

theorem missed {I S X : Type} [DecidableEq I] [Fintype S] [Nonempty S] [Fintype X] [DecidableEq X]
    (good : S → Prop) [DecidablePred good] (p : ℝ)
    (draw : ∀ v : ℝ, (𝔼 a : S, if good a then 0 else v) = p*v)
    (key : I → X) (inj : Function.Injective key) (indices : Finset I) :
    (𝔼 h : X → S, if ∀ i ∈ indices, ¬good (h (key i)) then (1 : ℝ) else 0) =
      p^indices.card := by
  induction indices using Finset.induction_on with
  | empty => simp
  | @insert i t outside ih =>
    rw [expect_update (key i)]
    have step (h : X → S) (a : S) :
        (if ∀ k ∈ insert i t, ¬good (Function.update h (key i) a (key k))
          then (1 : ℝ) else 0) =
          if good a then 0 else
            (if ∀ k ∈ t, ¬good (h (key k)) then (1 : ℝ) else 0) := by
      have same (k) (hk : k ∈ t) : Function.update h (key i) a (key k) = h (key k) :=
        Function.update_of_ne (fun e : key k = key i => outside (inj e ▸ hk)) _ _
      simp only [Finset.forall_mem_insert, Function.update_self]
      by_cases hhit : good a
      · simp [hhit]
      simp only [hhit, not_false_eq_true, true_and, ite_false]
      congr 1
      exact propext (forall_congr' fun k => forall_congr' fun hk => by rw [same k hk])
    simp only [step, draw]
    rw [← Finset.mul_expect, ih, Finset.card_insert_of_notMem outside, pow_succ, mul_comm]

private theorem four_multiple (a b : ℕ) : 4 ∣ a * (2^131 * b) := by
  exact dvd_mul_of_dvd_right (dvd_mul_of_dvd_left (show 4 ∣ (2^131 : ℕ) by decide) b) a

theorem root_failure :
    (𝔼 h : Oracle Body, if ∀ n : Fin 4096,
      h (rootKey V c n) none ∉ workZeros (Replay.CodeSlot E) (Root.rootBits 3)
      then (1 : ℝ) else 0) = (3/4 : ℝ)^4096 := by
  classical
  have four : 4 ∣ Fintype.card (Replay.CodeSlot E) := by
    rw [Fintype.card_prod, Fintype.card_prod, Fintype.card_fin]
    exact four_multiple _ _
  simpa only [Finset.mem_univ, forall_const, work_bits, Finset.card_univ, Fintype.card_fin]
    using missed (fun a : Reply => a none ∈ workZeros (Replay.CodeSlot E) 2) (3/4)
      (by rw [show (3/4 : ℝ) = 1 - 1/2^2 by norm_num]; exact one_draw 2 four (none : Option Coord)) (rootKey V c) (distinct V c) Finset.univ

def search (h : Oracle Body) : Option (Fin 4096) :=
  (List.finRange 4096).find? fun n =>
    decide (h (rootKey V c n) none ∈ workZeros (Replay.CodeSlot E) (Root.rootBits 3))

theorem search_none (h : Oracle Body) :
    search V c h = none ↔ ∀ n, h (rootKey V c n) none ∉
      workZeros (Replay.CodeSlot E) (Root.rootBits 3) := by
  unfold search
  rw [List.find?_eq_none]
  simp only [List.mem_finRange, forall_const, decide_eq_true_eq]

theorem worked (h : Oracle Body) {n : Fin 4096} (found : search V c h = some n)
    (test : Path E (Word Body) maxStages → Prop) :
    let proof := stream (present V (retry c n))
    let proto := transcript maxStages test
    h (proto.path proof h 57).address none ∈ workZeros (Replay.CodeSlot E) (Root.rootBits 3) := by
  dsimp only
  rw [queried]
  exact of_decide_eq_true (List.find?_some (p := fun m => decide
    (h (rootKey V c m) none ∈ workZeros (Replay.CodeSlot E) (Root.rootBits 3))) found)

theorem exchange {I R : Type} [Fintype I] [DecidableEq I] [Fintype R] [Nonempty R]
    (atStage : I → Prop) [DecidablePred atStage] (score : (I → R) → ℝ) :
    (𝔼 h, score h) = 𝔼 h : I → R, 𝔼 g : I → R, score (fun k => if atStage k then g k else h k) := by
  let swap : (I → R) × (I → R) → (I → R) × (I → R) :=
    fun (h,g) => (fun k => if atStage k then g k else h k, fun k => if atStage k then h k else g k)
  have twice : Function.Involutive swap := by
    rintro ⟨h,g⟩
    apply Prod.ext <;> funext i <;> by_cases e : atStage i <;> simp [swap,e]
  have law := Fintype.expect_equiv twice.toPerm (fun t => score (swap t).1) (fun t => score t.1)
    (fun _ => rfl)
  rw [← Finset.univ_product_univ, Finset.expect_product, Finset.expect_product] at law
  simpa only [Finset.expect_const Finset.univ_nonempty, swap] using law.symm

theorem adaptive_failure (gen : Oracle Body → Targets × Certificate)
    (prior : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 57 → h k = g k) → gen h = gen g) :
    (𝔼 h : Oracle Body, if search (gen h).1 (gen h).2 h = none then (1 : ℝ) else 0) =
      (3/4 : ℝ)^4096 := by
  classical
  rw [exchange (fun k : Key Body => k.rest.length = 57)]
  refine Eq.trans (b := 𝔼 _ : Oracle Body, (3/4 : ℝ)^4096) (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty _)
  intro h _
  have stable (g : Oracle Body) :
      gen (fun k => if k.rest.length = 57 then g k else h k) = gen h :=
    prior _ _ fun k hk => ite_eq_right hk.ne
  simp only [stable, search_none, show ∀ x y n, (rootKey x y n).rest.length = 57 from
    fun x y n => by simp [rootKey], ↓reduceIte]
  exact root_failure _ _

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.retry
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.earlier
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.retry_nonce
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.retry_value
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.rootKey
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.distinct
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.queried
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.work_bits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.root_failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.search
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.search_none
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.worked
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.adaptive_failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.path_key
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.missed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.exchange
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.one_draw
