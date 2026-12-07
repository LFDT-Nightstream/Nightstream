import ProtogaLattice.Proofs.History.Checkpoint.Block.Family

/-! # Retry loss and work over uniform permutations consistent with one observed prefix -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockVisit
open CheckpointBlockFamily CheckpointFinalBlock CheckpointPermutation Finset Fintype AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
open scoped BigOperators
local notation "Q" => Params.v1Modulus

theorem expect_partition {A K : Type} [Fintype A] [Fintype K] [Nonempty A] [DecidableEq K]
    (key : A → K) (value : A → ℝ) (bound : ℝ)
    (each : ∀ k, Nonempty {a // key a = k} → (𝔼 a : {a // key a = k}, value a.val) ≤ bound) :
    (𝔼 a, value a) ≤ bound := by
  classical
  let e := Equiv.sigmaFiberEquiv key
  have inner (k : K) : (∑ a : {a // key a = k}, value a.val) ≤ (Fintype.card {a // key a = k}) * bound := by
    cases isEmpty_or_nonempty {a // key a = k} with
    | inl empty => simp
    | inr nonempty =>
      let := nonempty
      have ok := each k nonempty
      rw [Fintype.expect_eq_sum_div_card, div_le_iff₀ (by exact_mod_cast Fintype.card_pos)] at ok
      exact ok.trans_eq (mul_comm ..)
  rw [Fintype.expect_eq_sum_div_card, div_le_iff₀ (by exact_mod_cast Fintype.card_pos)]
  rw [← e.sum_comp value,Fintype.sum_sigma,← Fintype.card_congr e,Fintype.card_sigma,Nat.cast_sum,mul_comm,Finset.sum_mul]
  exact Finset.sum_le_sum fun k _ => inner k

abbrev Completion (h : List (Block × Block)) := {p : Equiv.Perm Block // RoK.Agrees p h}

def hub (b : Block) (h : List (Block × Block)) : Block :=
  (referenceBlock b h).getD (withFinal b 0)

theorem hub_same (b : Block) (y : Words) (h : List (Block × Block)) :
    hub (withFinal b y) h = hub b h := by rw [hub,hub,reference_invariant,overwrite]

theorem hub_free (b : Block) (h : List (Block × Block)) (room : h.length < Q^5) :
    hub b h ∉ h.map Prod.snd := by
  obtain ⟨i,found,free⟩ := reference_valid b h room
  simpa only [hub,found,Option.getD_some] using free

theorem hub_words (b : Block) (y : Words) (h : List (Block × Block)) (room : h.length < Q^5) :
    withFinal (hub b h) y = withFinal b y := by
  obtain ⟨i,found,_⟩ := reference_valid b h room
  rw [hub,found,Option.getD_some,overwrite]

theorem hub_fixed (b : Block) (h : List (Block × Block)) (room : h.length < Q^5) :
    hub (hub b h) h = hub b h := by
  obtain ⟨i,found,_⟩ := reference_valid b h room
  conv_lhs => arg 1; rw [hub,found,Option.getD_some]
  exact hub_same ..

def key (x : Block) (h : List (Block × Block)) (p : Completion h) := hub (p.val x) h

def own (x : Block) (h : List (Block × Block)) (p : Completion h) (room : h.length < Q^5) :
    Kept x (key x h p) h :=
  ⟨p.val,p.property,(reset _).symm.trans (hub_words (p.val x) _ h room).symm⟩

def fiber (x b : Block) (h : List (Block × Block)) (fixed : hub b h = b) (room : h.length < Q^5) :
    {p : Completion h // key x h p = b} ≃ Kept x b h where
  toFun p := ⟨p.val.val,p.val.property,by
    exact (own x h p.val room).property.2.trans (congrArg (fun b => withFinal b (finalWords (p.val.val x))) p.property)⟩
  invFun q := ⟨⟨q.val,q.property.1⟩,by
    change hub (q.val x) h = b
    rw [q.property.2,hub_same,fixed]⟩
  left_inv _ := rfl
  right_inv _ := rfl

noncomputable def localMiss {x b : Block} {h : List (Block × Block)}
    (fresh : x ∉ h.map Prod.fst) (free : b ∉ h.map Prod.snd) (accept : Equiv.Perm Block → Bool)
    (n : ℕ) (q : Kept x b h) : ℝ :=
  let e := bins x b h fresh free
  let test := fun y => accept (e ((e.symm q).1,y)).val
  if accept q.val then 𝔼 ys : Retry.Tape (UnusedWords b h) n,
    Retry.miss (fun y => decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode (e.symm q).2.val))
      (Retry.search test n ys).1 else 0

noncomputable def localRuns {x b : Block} {h : List (Block × Block)}
    (fresh : x ∉ h.map Prod.fst) (free : b ∉ h.map Prod.snd) (accept : Equiv.Perm Block → Bool)
    (n : ℕ) (q : Kept x b h) : ℝ :=
  let e := bins x b h fresh free
  let test := fun y => accept (e ((e.symm q).1,y)).val
  if accept q.val then 𝔼 ys : Retry.Tape (UnusedWords b h) n, ((Retry.search test n ys).2 : ℝ) else 0

noncomputable def loss (d n : ℕ) : ℝ :=
  1/((n:ℝ)+1) + ((1+1/2^171)/5^64) * ((Q:ℝ)^5 / (Q^5 - d : ℕ))

attribute [local irreducible] available in
theorem localRetry {x b : Block} {h : List (Block × Block)}
    (fresh : x ∉ h.map Prod.fst) (free : b ∉ h.map Prod.snd) (reference : Reference x b h)
    (room : h.length < Q^5) (accept : Equiv.Perm Block → Bool) (n : ℕ) :
    (𝔼 q, localMiss fresh free accept n q) ≤ loss h.length n ∧
    (𝔼 q, localRuns fresh free accept n q) ≤ 1 := by
  have retry := physicalRetry fresh free reference (fun q => accept q.val) n
  have pos : (0:ℝ) < (Q^5 - h.length : ℕ) := by exact_mod_cast Nat.sub_pos_of_lt room
  have sz : ((Q^5 - h.length : ℕ) : ℝ) ≤ (available b h).card := by
    exact_mod_cast available_size b h
  have frac := div_le_div_of_nonneg_left (a := (Q:ℝ)^5) (by positivity) pos sz
  let atom : ℝ := (1+1/2^171)/5^64
  have bound : 1/((n:ℝ)+1) + atom * ((Q:ℝ)^5 / (available b h).card) ≤ loss h.length n :=
    by
      unfold loss
      exact add_le_add (le_refl (1/((n:ℝ)+1))) (mul_le_mul_of_nonneg_left frac (by dsimp [atom]; positivity))
  exact ⟨retry.1.trans bound, retry.2⟩

noncomputable def fixedMiss {x : Block} {h : List (Block × Block)} (fresh : x ∉ h.map Prod.fst)
    (room : h.length < Q^5) (accept : Equiv.Perm Block → Bool) (n : ℕ) (p : Completion h) : ℝ :=
  localMiss fresh (hub_free (p.val x) h room) accept n (own x h p room)

noncomputable def fixedRuns {x : Block} {h : List (Block × Block)} (fresh : x ∉ h.map Prod.fst)
    (room : h.length < Q^5) (accept : Equiv.Perm Block → Bool) (n : ℕ) (p : Completion h) : ℝ :=
  localRuns fresh (hub_free (p.val x) h room) accept n (own x h p room)

theorem stats_at_key {x b : Block} {h : List (Block × Block)} (fresh : x ∉ h.map Prod.fst)
    (room : h.length < Q^5) (accept : Equiv.Perm Block → Bool) (n : ℕ) (u : Completion h)
    (hu : key x h u = b) (free : b ∉ h.map Prod.snd) (u' : Kept x b h) (same : u'.val = u.val) :
    fixedMiss fresh room accept n u = localMiss fresh free accept n u' ∧
    fixedRuns fresh room accept n u = localRuns fresh free accept n u' := by
  subst b
  have eq : u' = own x h u room := Subtype.ext same
  rw [eq]
  exact ⟨rfl,rfl⟩

theorem fixedRetry {x : Block} {h : List (Block × Block)} (p₀ : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^5)
    (accept : Equiv.Perm Block → Bool) (n : ℕ) :
    (𝔼 p, fixedMiss fresh room accept n p) ≤ loss h.length n ∧
    (𝔼 p, fixedRuns fresh room accept n p) ≤ 1 := by
  let : Nonempty (Completion h) := ⟨p₀⟩
  have each (b : Block) (found : Nonempty {p : Completion h // key x h p = b}) :
      (𝔼 p : {p : Completion h // key x h p = b}, fixedMiss fresh room accept n p.val) ≤ loss h.length n ∧
      (𝔼 p : {p : Completion h // key x h p = b}, fixedRuns fresh room accept n p.val) ≤ 1 := by
    obtain ⟨⟨p,hp⟩⟩ := found
    subst b
    let b := key x h p
    have free : b ∉ h.map Prod.snd := hub_free _ h room
    let e := fiber x b h (hub_fixed _ h room) room
    let r := ((bins x b h fresh free).symm (own x h p room)).1
    have per := localRetry fresh free r room accept n
    refine ⟨(Fintype.expect_equiv e _ _ ?_).le.trans per.1,(Fintype.expect_equiv e _ _ ?_).le.trans per.2⟩
    · exact fun v => (stats_at_key fresh room accept n v.val v.property free (e v) rfl).1
    · exact fun v => (stats_at_key fresh room accept n v.val v.property free (e v) rfl).2
  exact ⟨expect_partition (key x h) _ _ (fun b v => (each b v).1),
    expect_partition (key x h) _ _ (fun b v => (each b v).2)⟩

end ProtogaLattice.Exec.IVC.CheckpointBlockVisit
