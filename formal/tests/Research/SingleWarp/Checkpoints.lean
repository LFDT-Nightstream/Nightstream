import ProtogaLattice.Proofs.Folding.DigitReset.Rebase

/-! # Decoding partial observations and recovering previous openings -/

namespace ProtogaLattice.Research.SingleWarp

variable {F : Type} [Field F] {k n d : ℕ}

structure Interleaver (k n : ℕ) where
  source : Fin n → Fin k
  shuffle : Fin n ≃ Fin n

def prior {m : ℕ} (v : Fin m → Option F) (i : Fin m) : Option F :=
  if h : i.val = 0 then some 0 else v ⟨i.val - 1, by omega⟩

def difference {m : ℕ} (v : Fin m → Option F) (i : Fin m) : Option F := do
  let a ← v i
  let b ← prior v i
  return a - b

def present {m : ℕ} (x : Fin m → F) (v : Fin m → Option F) :=
  ∀ i z, v i = some z → z = x i

def full {m : ℕ} (x : Fin m → F) := fun i => some (x i)

theorem difference_sound {m : ℕ} {x : Fin m → F} {v : Fin m → Option F}
    (hv : present x v) (i : Fin m) (z : F) (hz : difference v i = some z) :
    difference (full x) i = some z := by
  have hp : ∀ a, prior v i = some a → prior (full x) i = some a := by
    intro a ha
    unfold prior at *
    split at ha <;> rename_i h
    · simpa only [h, ↓reduceDIte] using ha
    · simpa only [h, ↓reduceDIte, full] using congrArg some (hv _ _ ha).symm
  cases e : v i with
  | none => simp [difference,e] at hz
  | some a =>
    cases ep : prior v i with
    | none => simp [difference,e,ep] at hz
    | some b =>
      have e' : full x i = some a := congrArg some (hv i a e).symm
      simpa only [difference,e',hp b ep] using (show (do
        let a ← some a
        let b ← some b
        pure (a-b)) = some z from by simpa only [difference,e,ep] using hz)

variable (c : Interleaver k n)

def Encodes (w : Fin k → F) (v : Fin n → F) : Prop :=
  ∃ a : Fin n → F, (∀ i, difference (full v) i = some (a (c.shuffle i))) ∧
    (∀ i, difference (full a) i = some (w (c.source i)))

def firstPass (obs : Fin n → Option F) (j : Fin n) :=
  difference obs (c.shuffle.symm j)

def candidate (obs : Fin n → Option F) (i : Fin n) :=
  difference (firstPass c obs) i

theorem candidate_sound (w : Fin k → F) (v : Fin n → F) (obs : Fin n → Option F)
    (code : Encodes c w v) (observed : present v obs) (i : Fin n) (z : F)
    (hz : candidate c obs i = some z) : z = w (c.source i) := by
  obtain ⟨a,outer,inner⟩ := code
  have step : present a (firstPass c obs) := by
    intro j value got
    have h := difference_sound observed _ _ got
    rw [outer, Equiv.apply_symm_apply] at h
    exact (Option.some.inj h).symm
  have h := difference_sound step _ _ hz
  rw [inner] at h
  exact (Option.some.inj h).symm

structure Selection (c : Interleaver k n) where
  position : Fin k → Fin n
  fits : ∀ j, c.source (position j) = j

def readAt (p : Selection c) (obs : Fin n → Option F) (j : Fin k) : F :=
  (candidate c obs (p.position j)).getD 0

theorem decode (p : Selection c) (w : Fin k → F) (v : Fin n → F)
    (obs : Fin n → Option F)
    (code : Encodes c w v) (observed : present v obs)
    (coverage : ∀ j, (candidate c obs (p.position j)).isSome = true) :
    readAt c p obs = w := by
  funext j
  obtain ⟨value,h⟩ := Option.isSome_iff_exists.mp (coverage j)
  have eq := candidate_sound c w v obs code observed _ _ h
  rw [p.fits] at eq
  simp [readAt,h,eq]

structure Record (F : Type) (c : Interleaver k n) (d : ℕ) where
  gamma : F
  seen : Fin n → Option F
  pick : Selection c
  target : Fin d → F

variable (A : (Fin k → F) →ₗ[F] (Fin d → F))

def StepEvidence (r : Record F c d) :=
  r.gamma ≠ 0 ∧
  (∀ j, (candidate c r.seen (r.pick.position j)).isSome = true) ∧
  ∃ w v, Encodes c w v ∧ present v r.seen ∧ A w = r.target

def aggregate : List (Record F c d) → (Fin d → F)
  | [] => 0
  | r :: rs => (1 - r.gamma) • r.target + r.gamma • aggregate rs

def parentOpening (r : Record F c d) (out : Fin k → F) :=
  r.gamma⁻¹ • (out - (1 - r.gamma) • readAt c r.pick r.seen)

theorem peel (r : Record F c d) (out : Fin k → F) (target : Fin d → F)
    (evidence : StepEvidence c A r)
    (finalEq : A out = (1-r.gamma) • r.target + r.gamma • target) :
    A (readAt c r.pick r.seen) = r.target ∧
      A (parentOpening c r out) = target ∧
      out = (1-r.gamma) • readAt c r.pick r.seen + r.gamma • parentOpening c r out := by
  obtain ⟨nz,cover,w,v,code,view,valid⟩ := evidence
  have fresh : A (readAt c r.pick r.seen) = r.target := by
    rw [decode c r.pick w v _ code view cover,valid]
  refine ⟨fresh, ?_, ?_⟩
  · rw [parentOpening,map_smul,map_sub,map_smul,fresh,finalEq,add_sub_cancel_left,
        smul_smul,inv_mul_cancel₀ nz,one_smul]
  · rw [parentOpening,smul_smul,mul_inv_cancel₀ nz,one_smul,add_sub_cancel]

def backwards : List (Record F c d) → (Fin k → F) →
    List (Fin k → F) × (Fin k → F) × ℕ
  | [], out => ([],out,0)
  | r::rs,out =>
    let z := backwards rs (parentOpening c r out)
    (readAt c r.pick r.seen :: z.1,z.2.1,z.2.2+1)

theorem repeated (rs : List (Record F c d)) (out : Fin k → F)
    (evidence : ∀ r ∈ rs, StepEvidence c A r) (finalEq : A out = aggregate c rs) :
    let got := backwards c rs out
    got.1.map A = rs.map Record.target ∧ A got.2.1 = 0 ∧ got.2.2 = rs.length := by
  induction rs generalizing out with
  | nil => exact ⟨rfl,finalEq,rfl⟩
  | cons r rs ih =>
    have h := peel c A r out (aggregate c rs) (evidence r (by simp)) finalEq
    have tail := ih _ (fun j hj => evidence j (List.mem_cons_of_mem _ hj)) h.2.1
    simp only [backwards,List.map_cons,List.length_cons,h.1,tail.1,tail.2.1,tail.2.2,and_self]

theorem full_decode (p : Selection c) (w : Fin k → F) (v : Fin n → F)
    (code : Encodes c w v) : readAt c p (full v) = w := by
  apply decode c p w v (full v) code (fun i _ h => (Option.some.inj h).symm)
  obtain ⟨a,outer,inner⟩ := code
  have pass : firstPass c (full v) = full a := by
    funext j
    rw [firstPass,outer,Equiv.apply_symm_apply,full]
  intro j
  rw [candidate,pass,inner]
  rfl

def interpolate {m : ℕ} (g : F) (a b : Fin m → F) :=
  (1-g) • a + g • b

theorem forward_difference {m : ℕ} (x y : Fin m → F) (g : F)
    (i : Fin m) (u v : F)
    (hx : difference (full x) i = some u) (hy : difference (full y) i = some v) :
    difference (full (interpolate g x y)) i = some ((1-g)*u + g*v) := by
  by_cases h : i.val = 0
  · simp [difference,prior,full,h,interpolate] at *
    rw [hx,hy]
  · simp [difference,prior,full,h,interpolate] at *
    rw [← hx,← hy]
    ring

theorem forward_code (x y : Fin k → F) (f h : Fin n → F) (g : F)
    (hx : Encodes c x f) (hy : Encodes c y h) :
    Encodes c (interpolate g x y) (interpolate g f h) := by
  obtain ⟨a,a₁,a₂⟩ := hx
  obtain ⟨b,b₁,b₂⟩ := hy
  exact ⟨interpolate g a b,
    fun i => forward_difference f h g i _ _ (a₁ i) (b₁ i),
    fun i => forward_difference a b g i _ _ (a₂ i) (b₂ i)⟩

theorem forward_relation (x y : Fin k → F) (f h : Fin n → F)
    (u v : Fin d → F) (g : F) (hx : Encodes c x f) (hy : Encodes c y h)
    (ax : A x = u) (ay : A y = v) :
    Encodes c (interpolate g x y) (interpolate g f h) ∧
      A (interpolate g x y) = interpolate g u v := by
  refine ⟨forward_code c x y f h g hx hy, ?_⟩
  simp only [interpolate,map_add,map_smul,ax,ay]

end ProtogaLattice.Research.SingleWarp
