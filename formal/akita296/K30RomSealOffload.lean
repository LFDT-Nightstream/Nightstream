import K30RomSealSetup

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open scoped BigOperators
open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
open K30V29W29 (level₁ level₁_sized vars₁ quotientDigits batch₁ decode₁ mass₁)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

structure PrefixInput where
  targets : Targets
  cert : Certificate
  table : Table
  evaluation : E

def PrefixInput.slots (x : PrefixInput) : Wire.Opening.Slot :=
  Wire.Opening.single (.scalar x.evaluation)

def choose (x : PrefixInput) (h : Oracle Body) :=
  Pages.find x.targets x.cert 85 x.slots (fun a => a none ∈ workZeros (Replay.CodeSlot E) 2) h

def weightKey (x : PrefixInput) (n : Fin 4096) :=
  Pages.key x.targets x.cert 85 x.slots n

def assign (x : PrefixInput) (h : Oracle Body) (n : Fin 4096) : Input :=
  let c := Pages.put x.cert 85 x.slots n
  let r := h (weightKey x n)
  let w := sample (Coord → Replay.CodeSlot E) (Fin 2 → E) (Extract.view r)
  ⟨x.targets,{c with opening := {c.opening with weight₁ := w}},Wire.Opening.blank,x.table⟩

def prepare (x : PrefixInput) (h : Oracle Body) := assign x h ((choose x h).getD 0)

theorem earlier (x : PrefixInput) (h : Oracle Body) (n : Fin 4096) (k : ℕ) (le : k ≤ 143) :
    stream (present x.targets (assign x h n).cert) k =
      stream (present x.targets (Pages.put x.cert 85 x.slots n)) k := by
  rw [staged _ _ _ (by omega),staged _ _ _ (by omega)]
  have lt : ¬252 ≤ 108+k := by omega
  simp only [Wire.visible, lt, ite_false]
  rfl

variable (gen : Oracle Body → PrefixInput)
    (prior : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 143 → h k = g k) → gen h = gen g)

include prior in
theorem causal (h g : Oracle Body) (agree : ∀ k : Key Body, k.rest.length < 144 → h k = g k) :
    prepare (gen h) h = prepare (gen g) g := by
  have eq := prior h g fun k hk => agree k (by omega)
  have same (x : PrefixInput) (n : Fin 4096) :
      h (Pages.key x.targets x.cert 85 x.slots n) = g (Pages.key x.targets x.cert 85 x.slots n) :=
    agree (Pages.key x.targets x.cert 85 x.slots n) (by simp only [Pages.key,List.length_map,List.length_range];decide)
  have picked (x : PrefixInput) : choose x h = choose x g := by
    unfold choose Pages.find
    apply congrArg (fun f => (List.finRange 4096).find? f)
    funext n
    rw [same]
  rw [eq,prepare,prepare,picked]
  unfold assign weightKey
  rw [same]

private theorem factor (a b : ℕ) : 2^2 ∣ a * (2^131 * b) :=
  dvd_mul_of_dvd_right (dvd_mul_of_dvd_left (show 2^2 ∣ (2^131 : ℕ) by decide) b) a

theorem batch_bits : Root.rootBits 2 = 2 := by decide


variable (s : Supply) (A : Fresh.Key)

def tier :=
  let o := Registered.tower s A
  Tier.pinned (liftBatch o.β₁ o.key₁ o.openKey₁ o.claim₁ vars₁ (And.left level₁_sized)
    8 quotientDigits (And.left (And.right level₁_sized)) batch₁
    (And.left (And.right (And.right level₁_sized))) o.block₁ (decode₁ E) (track A reader).read mass₁
    144) (Batch.Pinned 0 o.registry o.flat)
    (fun ω _ => Batch.pinBreak o.key₁ o.openKey₁ _ 0 o.reference ω)

def finish (x : Input) (n : Fin 4096) := Pages.put x.cert 86 x.slots n

def point (x : Input) (h : Oracle Body) (n : Fin 4096) (test : Path E (Word Body) maxStages → Prop) :=
  (transcript maxStages test).final (.done (stream (present x.targets (finish x n)))) h

theorem weight_reply (x : PrefixInput) (h : Oracle Body) (n m : Fin 4096)
    (test : Path E (Word Body) maxStages → Prop) :
    (point (assign x h n) h m test).reply 143 = some (h (weightKey x n)) := by
  unfold point
  rw [Registered.recorded _ _ _ _ (by decide), path_key _ _ _ _ (by decide)]
  have same (k : ℕ) (small : k ≤ 143) :
      stream (present (assign x h n).targets (finish (assign x h n) m)) k =
      stream (present x.targets (Pages.put x.cert 85 x.slots n)) k := by
    exact (Pages.prior x.targets (assign x h n).cert 86 (assign x h n).slots m k (by change k < 144; omega)).trans (earlier x h n k small)
  apply congrArg some
  apply congrArg h
  apply Address.ext
  · exact same 0 (by decide)
  · dsimp only [weightKey,Pages.key]
    apply List.map_congr_left
    intro j hj
    exact same _ (List.mem_range.mp hj)

include prior in
theorem prefix_failure :
    (𝔼 h : Oracle Body, if choose (gen h) h = none then (1 : ℝ) else 0) = (3/4 : ℝ)^4096 := by
  have fits : 2^2 ∣ Fintype.card (Replay.CodeSlot E) := by
    rw [Fintype.card_prod, Fintype.card_prod, Fintype.card_fin]
    exact factor _ _
  rw [exchange (fun k : Key Body => k.rest.length = 143)]
  refine Eq.trans (b := 𝔼 _ : Oracle Body, (3/4 : ℝ)^4096)
    (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty _)
  intro h _
  have stable (g : Oracle Body) :
      gen (fun k => if k.rest.length = 143 then g k else h k) = gen h :=
    prior _ _ fun k hk => ite_eq_right hk.ne
  have len (v c z n) : (Pages.key v c 85 z n).rest.length = 143 := by
    simp only [Pages.key,List.length_map,List.length_range]; decide
  simp only [stable,choose,Pages.find,len,↓reduceIte]
  simpa only [List.find?_eq_none, List.mem_finRange, forall_const, decide_eq_true_eq,
    Finset.mem_univ, Finset.card_univ, Fintype.card_fin] using
    missed (fun a : Reply => a none ∈ workZeros (Replay.CodeSlot E) 2) (3/4)
      (by rw [show (3/4 : ℝ) = 1 - 1/2^2 by norm_num]; exact one_draw 2 fits (none : Option Coord))
      _ (Pages.injective (gen h).targets (gen h).cert 85 (gen h).slots) Finset.univ

def Linked (x : Path E (Word Body) maxStages) : Prop :=
  let o := Registered.tower s A
  RootLinked (tier s A) 143 o.commits o.values o.places
    ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages) 143
      (track A reader).read o.values o.places).weights x) x

private theorem link_of_reply (x : Path E (Word Body) maxStages) (m : Data) (r : Reply)
    (recd : x.reply 143 = some r)
    (work : r none ∈ workZeros (Replay.CodeSlot E) 2)
    (matched : m.weight₁ = sample (Coord → Replay.CodeSlot E) (Fin 2 → E) (Extract.view r))
    (rel : ∀ k : ℕ, k ≤ 627 → (x.wire k).opening = Wire.visible m (108+k)) :
    Linked s A x := by
  let o := Registered.tower s A
  have weight : (claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages) 143
      (track A reader).read o.values o.places).weights x = m.weight₁ := by
    unfold Root.weights
    simp only [claimsRoot,recd,Option.map_some,Option.getD_some]
    exact matched.symm
  unfold Linked
  dsimp only
  rw [weight]
  refine ⟨?_,?_,?_,?_,_,recd,?_⟩
  · change ((x.wire 144).opening.offloadClaim (r := .v29w29) o.registry).payload = (x.wire 143).opening.commits (r := .v29w29) o.registry
    rw [rel _ (by decide), rel _ (by decide)]
    rfl
  · change ((x.wire 144).opening.offloadClaim (r := .v29w29) o.registry).weight = m.weight₁
    rw [rel _ (by decide)]
    rfl
  · change ((x.wire 144).opening.offloadClaim (r := .v29w29) o.registry).value =
      ∑ g, m.weight₁ g * ((x.wire 143).opening.row₁ g).value
    rw [rel _ (by decide), rel _ (by decide)]
    rfl
  · intro g
    let r := m.row₁ g
    refine ⟨List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,List.ofFn r.tail,?_,?_,?_,?_,?_,?_⟩
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · change ((x.wire 144).opening.offloadClaim (r := .v29w29) o.registry).point g = _
      rw [rel _ (by decide)]
      rfl
    · change ((x.wire 143).opening.row₁ g).coords = _
      rw [rel _ (by decide)]
      rfl
  · rw [batch_bits]
    exact work

variable (test : Path E (Word Body) maxStages → Prop)

theorem linked (x : PrefixInput) (h : Oracle Body) (n m : Fin 4096)
    (found : choose x h = some n) :
    Linked s A (point (assign x h n) h m test) := by
  unfold choose Pages.find at found
  have hit := List.find?_some found
  simp only [decide_eq_true_eq] at hit
  refine link_of_reply s A _ (finish (assign x h n) m).opening _ (weight_reply x h n m test)
    hit rfl ?_
  intro k small
  unfold point
  rw [Fresh24.Starstream.finalWire _ _ _ _ (by change k ≤ 2048; omega), staged _ _ _ small]

def Ready (x : Path E (Word Body) maxStages) (table : Table) : Prop :=
  let t := tier s A
  let o := Registered.tower s A
  Linked s A x ∧ DecodesAt t.decode t.block t.start t.foldBits x ∧
    t.read.nonce (x.wire t.start) < responseTries ∧
    ∃ r, x.reply 144 = some r ∧ fits 0 o.reference.source (Extract.view r) ∧
      fits 1 (commit (o.key₁ 1) table).2.source (Extract.view r)

private theorem ready_of_reply (x : Path E (Word Body) maxStages) (y : Input) (r : Reply)
    (link : Linked s A x) (recd : x.reply 144 = some r) (hit : keep s y.src r) :
    Ready s A x y.table := by
  refine ⟨link,?_,nonce_bound (x.wire 144).body,r,recd,hit.2.1,hit.2.2⟩
  have same : (tier s A).foldBits = bits := by
    simp only [tier,Tier.pinned,liftBatch,bits]
  rw [same]
  refine ⟨r,recd,hit.1,?_⟩
  intro b
  exact Replay.open_isSome K30Decoder.open256_fits rfl (by decide) _

theorem ready (x : PrefixInput) (h : Oracle Body) (n m : Fin 4096)
    (found : choose x h = some n) (hit : search s (prepare x h) h = some m) :
    Ready s A (point (prepare x h) h m test) x.table := by
  obtain ⟨r,recd,both⟩ := kept s _ _ hit test
  have eq : prepare x h = assign x h n := by simp only [prepare,found,Option.getD_some]
  have link := linked s A test x h n m found
  rw [← eq] at link
  exact ready_of_reply s A _ (prepare x h) r link recd both

def Done (h : Oracle Body) : Prop :=
  ∃ n m, choose (gen h) h = some n ∧ search s (prepare (gen h) h) h = some m ∧
    Ready s A (point (prepare (gen h) h) h m test) (gen h).table

theorem failures (h : Oracle Body) (fail : ¬ Done gen s A test h) :
    choose (gen h) h = none ∨ search s (prepare (gen h) h) h = none := by
  cases e : choose (gen h) h with
  | none => exact .inl rfl
  | some n =>
    cases f : search s (prepare (gen h) h) h with
    | none => exact .inr rfl
    | some m => exact (fail ⟨n,m,e,f,ready s A test _ _ n m e f⟩).elim

def Risk {X Y : Type} [Fintype X] [Fintype Y] (ok : X → Prop) (bad : Y → Prop) : Prop :=
  mass {pair : (Fin 128 → X) × Y | screen ok pair.1 ∧ bad pair.2} < 1/2^21

private theorem extend {X Y : Type} [Fintype X] [Nonempty X] [Fintype Y]
    (ok : X → Prop) (bad first second : Y → Prop) (cover : ∀ h, bad h → first h ∨ second h)
    (a : Rare first) (b : Joint ok second) : Risk ok bad := by
  unfold Risk
  unfold Joint at b
  unfold Rare at a
  have lower : mass {pair : (Fin 128 → X) × Y | first pair.2} < 1/2^22 := by
    unfold mass
    rw [← Finset.univ_product_univ, Finset.expect_product]
    refine lt_of_eq_of_lt (Eq.trans (Finset.expect_congr rfl ?_)
      (Finset.expect_const Finset.univ_nonempty _)) a
    intro t _
    unfold mass
    refine Finset.expect_congr rfl fun y _ => ?_
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  refine lt_of_le_of_lt (mass_mono ?_) (lt_of_le_of_lt (mass_or_le
    {pair : (Fin 128 → X) × Y | first pair.2} {pair | screen ok pair.1 ∧ second pair.2})
    ((add_lt_add lower b).trans_le (by norm_num)))
  intro pair failed
  exact (cover pair.2 failed.2).imp_right fun hit => ⟨failed.1,hit⟩

attribute [local irreducible] Joint Rare Risk

include prior in
theorem bound : Risk (setup s) (fun h => ¬ Done gen s A test h) := by
  have a : Rare (fun h => choose (gen h) h = none) := by
    unfold Rare mass
    have eq := prefix_failure gen prior
    refine lt_of_eq_of_lt (Eq.trans (Finset.expect_congr rfl ?_) eq) ?_
    · intro h _
      simp only [Set.mem_ofPred_eq]
      exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
    · rw [show 4096 = 64*64 by decide, pow_mul]
      have sm : (3/4 : ℝ)^64 < 1/2^22 := by norm_num
      exact lt_of_le_of_lt (pow_le_of_le_one (by positivity) (by norm_num) (by decide)) sm
  exact extend (setup s) _ _ _ (failures gen s A test) a
    (joint s (fun h => prepare (gen h) h) (causal gen prior))

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.PrefixInput
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.PrefixInput.slots
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.choose
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.weightKey
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.assign
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.prepare
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.earlier
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.causal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.batch_bits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.tier
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.finish
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.point
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.weight_reply
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.prefix_failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.Linked
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.linked
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.Ready
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.ready
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.Done
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.failures
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.Risk
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.SetupFold.bound
