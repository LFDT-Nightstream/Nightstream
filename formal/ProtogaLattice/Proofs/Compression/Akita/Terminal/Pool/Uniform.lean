import ProtogaLattice.Implementation.Compression.Akita.Terminal.Pool.Fields

/-!
# Terminal group distribution after the work test in the ideal permutation model
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolUniform

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolFields RoK Finset

abbrev Side := (Fin 38 → Capacity) × Vector UInt8 8 × Vector UInt8 48

def side (q : Equiv.Perm State) (x : State) : Side :=
  (profile q x,work (tape q x),unused (tape q x))

abbrev Slice (h : History) (x : State) (allow : Vector UInt8 8 → Prop) :=
  {s : Side // Clean h x s.1 ∧ allow s.2.1}

def Accepts (h : History) (x : State) (allow : Vector UInt8 8 → Prop) (event : Raw → Prop)
    (q : Equiv.Perm State) :=
  Agrees q h ∧ Clean h x (profile q x) ∧ allow (work (tape q x)) ∧ event (message (tape q x))

theorem observed_event (h : History) (x : State) (s : Side) (event : Raw → Prop) (q : Equiv.Perm State) :
    Permits h x s.1 s.2.1 s.2.2 event q ↔ Agrees q h ∧ side q x = s ∧ event (message (tape q x)) := by
  constructor
  · rintro ⟨m,ok,ran⟩
    obtain ⟨old,caps,w,msg,u⟩ := (realized_iff ..).mp ran
    exact ⟨old,Prod.ext caps (Prod.ext w u),msg ▸ ok⟩
  · rintro ⟨old,rfl,ok⟩
    exact ⟨_,ok,old,observed q x⟩

theorem work_count (p : Equiv.Perm State) (h : History) (old : Agrees p h) (x : State)
    (allow : Vector UInt8 8 → Prop) (event : Raw → Prop) :
    Nat.card {q // Accepts h x allow event q} =
      Nat.card (Slice h x allow) * (Nat.card {m // event m} * multiplicity h) := by
  classical
  let S := Slice h x allow
  let World := fun s : S => {q // Permits h x s.val.1 s.val.2.1 s.val.2.2 event q}
  let project (a : Σ s : S, World s) : {q // Accepts h x allow event q} :=
    ⟨a.2.val,by
      obtain ⟨ag,eqn,ok⟩ := (observed_event ..).mp a.2.property
      have valid : Clean h x (side a.2.val x).1 ∧ allow (side a.2.val x).2.1 := by rw [eqn]; exact a.1.property
      exact ⟨ag,valid.1,valid.2,ok⟩⟩
  have inj : Function.Injective project := by
    rintro ⟨a,q⟩ ⟨b,r⟩ eqn
    have eqr : q.val = r.val := congrArg Subtype.val eqn
    have s1 := ((observed_event ..).mp q.property).2.1
    have s2 := ((observed_event ..).mp r.property).2.1
    have eqs : a=b := Subtype.ext (s1.symm.trans (eqr ▸ s2))
    subst b
    exact congrArg (Sigma.mk a) (Subtype.ext eqr)
  have onto : Function.Surjective project := by
    rintro ⟨q,ag,clean,pass,ok⟩
    exact ⟨⟨⟨side q x,clean,pass⟩,⟨q,(observed_event ..).mpr ⟨ag,rfl,ok⟩⟩⟩,rfl⟩
  let _ : Finite (Vector UInt8 8) := Finite.of_injective _ (AkitaPooledBytes.wordEquiv _).injective
  let _ : Finite (Vector UInt8 48) := Finite.of_injective _ (AkitaPooledBytes.wordEquiv _).injective
  let _ : Fintype S := Fintype.ofFinite _
  rw [← Nat.card_congr (Equiv.ofBijective project ⟨inj,onto⟩),Nat.card_sigma]
  have size (s : S) : Nat.card (World s) = Nat.card {m // event m} * multiplicity h :=
    event_count p h old x s.val.1 s.property.1 s.val.2.1 s.val.2.2 event
  simp only [size,Finset.sum_const,Finset.card_univ,
    smul_eq_mul,← Nat.card_eq_fintype_card,S]

def workPasses (w : Vector UInt8 8) : Prop := w[0].toNat % 8 = 0

theorem uniform_group (p : Equiv.Perm State) (h : History) (old : Agrees p h) (x : State)
    (t : Vector Choice 5) :
    let accepts := fun (m : Raw) => (group.decodePool AkitaTerminalPool.count m.toList).isSome = true
    let target := fun (m : Raw) => decodeRing m = some (t.map ring)
    Nat.card {q // Accepts h x workPasses accepts q} =
      alphabet.card^5 * Nat.card {q // Accepts h x workPasses target q} := by
  dsimp only
  rw [work_count p h old x,work_count p h old x]
  have shape := (ring_law t (fun _ => True)).2.1
  change _ * (Nat.card Good * _) = _
  rw [shape]
  rw [Nat.mul_assoc,Nat.mul_left_comm]

theorem clean_exists (p : Equiv.Perm State) (h : History) (old : Agrees p h) (x : State)
    (unseen : x ∉ h.map Prod.fst) (room : (dom h).card+38 ≤ 2^1088)
    (small : 1444+76*(dom h).card < 2^512-1) : ∃ cs, Clean h x cs := by
  classical
  by_contra! no
  have all (q : Equiv.Perm State) : (Agrees q h ∧ ¬ Clean h x (profile q x)) ↔ Agrees q h := by simp [no]
  have same := Nat.card_congr (Equiv.subtypeEquivRight all)
  have bound := history_loss h x unseen room
  rw [same] at bound
  have positive : (0:ℚ) < Nat.card {q // Agrees q h} := by
    have pos : 0 < Nat.card {q : Equiv.Perm State // Agrees q h} := Nat.card_pos_iff.mpr ⟨⟨⟨p,old⟩⟩,inferInstance⟩
    exact_mod_cast pos
  have one : ((1444+76*(dom h).card : ℕ) : ℚ) / (2^512-1 : ℕ) < 1 := by
    have den : 0 < (2^512-1 : ℕ) := Nat.zero_lt_of_lt small
    rw [div_lt_one (by exact_mod_cast den)]
    exact_mod_cast small
  exact (not_le_of_gt (by simpa only [one_mul] using mul_lt_mul_of_pos_right one positive)) bound

theorem group_transfer (p : Equiv.Perm State) (h : History) (old : Agrees p h) (x : State)
    (unseen : x ∉ h.map Prod.fst) (room : (dom h).card+38 ≤ 2^1088)
    (small : 1444+76*(dom h).card < 2^512-1) (t : Vector Choice 5) :
    let accepts := fun (m : Raw) => (group.decodePool AkitaTerminalPool.count m.toList).isSome = true
    let target := fun (m : Raw) => decodeRing m = some (t.map ring)
    0 < Nat.card {q // Accepts h x workPasses target q} ∧
      Nat.card {q // Accepts h x workPasses accepts q} =
        alphabet.card^5 * Nat.card {q // Accepts h x workPasses target q} ∧
      (Nat.card {q : Equiv.Perm State // Agrees q h ∧ ¬ Clean h x (profile q x)} : ℚ) ≤
        ((1444+76*(dom h).card : ℕ):ℚ) / (2^512-1 : ℕ) * Nat.card {q : Equiv.Perm State // Agrees q h} := by
  dsimp only
  refine ⟨?_,uniform_group p h old x t,history_loss h x unseen room⟩
  obtain ⟨cs,clean⟩ := clean_exists p h old x unseen room small
  let w := Vector.replicate 8 (0 : UInt8)
  let u := Vector.replicate 48 (0 : UInt8)
  obtain ⟨positive,_⟩ := pool_fibers p h old x cs clean w u t
  obtain ⟨⟨⟨q,m,hit,run⟩⟩,_⟩ := Nat.card_pos_iff.mp positive
  obtain ⟨ag,caps,workEq,msg,_⟩ := (realized_iff ..).mp run
  have pass : workPasses w := by unfold workPasses; decide +kernel
  exact Nat.card_pos_iff.mpr ⟨⟨⟨q,ag,caps ▸ clean,workEq ▸ pass,msg ▸ hit⟩⟩,inferInstance⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolUniform
