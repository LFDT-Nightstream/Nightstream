import tests.Whiteout.ForkTranscript

/-! # Building registered extraction evidence from local packet checks -/

namespace Whiteout.FiatShamir

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.RoK
open ProtogaLattice.Compression.Game ProtogaLattice.Compression.Lib ProtogaLattice.Protocols.IVC
open Forking OracleLabel Finset Function
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
noncomputable section

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {native : Oracle → Execution.Native} {t : Prover}
  {V T : Type} [AddCommGroup V] [Module E V] [AddCommGroup T] [Module E T]

structure Context (V T : Type) [AddCommGroup V] [Module E V] [AddCommGroup T] [Module E T] where
  view : LinearOpening.View E V T
  weights : ℕ → E
  bounds : Sigma.Bounds E V
  first : Sigma.First E (T × E)

structure Local (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
    (native : Oracle → Execution.Native) (t : Prover) (ω : Oracle) (k : Key) (ctx : Context V T) where
  packet : Checked r shape native t ω k
  response : Execution.Response packet.claim packet.record ctx.view ctx.weights ctx.bounds ctx.first
  binding : Sigma.Binding (LinearOpening.system ctx.view packet.claim.query ctx.weights) ctx.bounds

structure ScalarModel (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
    (native : Oracle → Execution.Native) (t : Prover)
    (V T : Type) [AddCommGroup V] [Module E V] [AddCommGroup T] [Module E T] where
  context : Key → Context V T
  read : ∀ ω k, Option (Local r shape native t ω k (context k))

variable {ω ν ξ : Oracle} {k : Key} {ctx : Context V T}

def Local.replay (a : Local r shape native t ω k ctx) (b : Local r shape native t ν k ctx) :
    Execution.Replay r shape a.packet.claim ctx.view ctx.weights ctx.bounds ctx.first :=
  ⟨native ν,t.run ν,b.packet.claim,b.packet.record,b.packet.verified,
   a.packet.prefix b.packet,b.response⟩

def Local.evidence (a : Local r shape native t ω k ctx) (b : Local r shape native t ν k ctx)
    (c : Local r shape native t ξ k ctx)
    (ab : a.response.challenge ≠ b.response.challenge)
    (ac : a.response.challenge ≠ c.response.challenge)
    (bc : b.response.challenge ≠ c.response.challenge) :
    Execution.Evidence r shape a.packet.claim a.packet.record ctx.view ctx.weights ctx.bounds :=
  ⟨ctx.first,a.response,a.replay b,a.replay c,ab,ac,bc,a.binding⟩

theorem chance_covered {A B : Type} [Fintype A] (p : A → Prop) (s : Finset B)
    (test : B → A → Prop) (cover : ∀ a, p a → ∃ b ∈ s, test b a) :
    chance p ≤ ∑ b ∈ s, chance (test b) := by
  change (𝔼 a, flag (p a)) ≤ ∑ b ∈ s, 𝔼 a, flag (test b a)
  rw [← mean_sum]
  apply expect_le_expect
  intro a _
  by_cases h : p a
  · obtain ⟨b,hb,hq⟩ := cover a h
    apply le_trans _ (single_le_sum (f := fun b => flag (test b a)) (fun _ _ => flag_nonneg _) hb)
    exact flag_mono fun _ => hq
  · rw [flag,ite_eq_right h]
    exact sum_nonneg (fun _ _ => flag_nonneg _)

namespace ScalarModel

variable (m : ScalarModel r shape native t V T)

def value (ω : Oracle) (k : Key) : Option E := (m.read ω k).map (·.response.challenge)

theorem read_value (h : m.value ω k ≠ none) :
    ∃ a, m.read ω k = some a ∧ m.value ω k = some a.response.challenge := by
  unfold value at h ⊢
  cases ha : m.read ω k with
  | none => rw [ha] at h; contradiction
  | some a => exact ⟨a,rfl,rfl⟩

theorem visited_key (ω : Oracle) (k : Key) (h : m.value ω k ≠ none) :
    k ∈ visited (finish t (key r shape)) ω := by
  obtain ⟨a,_,_⟩ := m.read_value h
  rw [visited_finish,key,a.packet.verified.prepared,Option.map_some,a.packet.site]
  exact mem_insert_self ..

def bucket (ω : Oracle) (k : Key) (c : E) :=
  (univ.filter (fun a => sectionAt m.value ω k a = some c)).image (fun a => (raw a).2.2)

def Width (w : ℕ) := ∀ ω k c, (m.bucket ω k c).card ≤ w

theorem mass {w : ℕ} (bound : m.Width w) (ω : Oracle) (k : Key) :
    Light (sectionAt m.value ω k) (w * (1 / 2^129)) := by
  intro c
  let s := m.bucket ω k c
  let test := fun l a => passing (raw a) l
  calc
    _ ≤ ∑ l ∈ s, chance (test l) := by
      apply chance_covered
      intro a hit
      have good : sectionAt m.value ω k a ≠ none := ne_of_eq_of_ne hit (Option.some_ne_none _)
      obtain ⟨b,_,_⟩ := m.read_value (ω := update ω k a) (k := k) good
      have gate := b.packet.work
      rw [update_self] at gate
      refine ⟨(raw a).2.2,?_,gate,rfl⟩
      simp only [s,bucket,mem_image,mem_filter,mem_univ,true_and]
      exact ⟨a,hit,rfl⟩
    _ = ∑ _ ∈ s, (1 : ℝ) / 2^129 := by
      apply sum_congr rfl
      intro l _
      change chance (fun a : Reply => passing (fromBytes (ofOctets a)) l) = _
      rw [chance_density,octets_density]
    _ ≤ _ := by
      rw [sum_const,nsmul_eq_mul]
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast bound ω k c) (by norm_num)

variable {n : ℕ}

def LocalMiss (ω : Oracle) :=
  Execution.verify r shape (native ω) (t.run ω) = true ∧
  m.value ω (selected r shape t ω) = none

def pick (p : Coins n) := search m.value (selected r shape t p.1) p.1 p.2

structure Selected (p : Coins n) (k : Key) (i j : Fin n) where
  chosen : m.pick p = some (i,j)
  atKey : selected r shape t p.1 = k
  a : Local r shape native t p.1 k (m.context k)
  b : Local r shape native t (rerun p.1 k (p.2 i)) k (m.context k)
  c : Local r shape native t (rerun p.1 k (p.2 j)) k (m.context k)
  original : m.read p.1 k = some a
  second : m.read (rerun p.1 k (p.2 i)) k = some b
  third : m.read (rerun p.1 k (p.2 j)) k = some c
  ab : a.response.challenge ≠ b.response.challenge
  ac : a.response.challenge ≠ c.response.challenge
  bc : b.response.challenge ≠ c.response.challenge

variable {m} {p : Coins n} {i j : Fin n}

def Selected.evidence (s : m.Selected p k i j) :=
  s.a.evidence s.b s.c s.ab s.ac s.bc

theorem Selected.opened (s : m.Selected p k i j)
    (safe : ¬Residual.cancelled s.a.packet.claim.rows
      ((m.context k).view.pads (Execution.recover s.a.packet.verified s.evidence))
        (m.context k).weights) :
    LinearOpening.Opened (m.context k).view s.a.packet.claim.query
      (Execution.recover s.a.packet.verified s.evidence) :=
  Execution.same_opening s.a.packet.verified s.evidence safe

theorem select (ok : m.value p.1 (selected r shape t p.1) ≠ none) (pair : m.pick p = some (i,j)) :
    Nonempty (m.Selected p (selected r shape t p.1) i j) := by
  obtain ⟨left,right,ab,ac,bc⟩ := scan_some pair
  obtain ⟨a,ha,va⟩ := m.read_value ok
  obtain ⟨b,hb,vb⟩ := m.read_value left
  obtain ⟨c,hc,vc⟩ := m.read_value right
  rw [va,vb] at ab
  rw [va,vc] at ac
  rw [vb,vc] at bc
  exact ⟨⟨pair,rfl,a,b,c,ha,hb,hc,fun h => ab (congrArg some h),
    fun h => ac (congrArg some h),fun h => bc (congrArg some h)⟩⟩

variable (m)

def Produced (p : Coins n) := ∃ i j, Nonempty (m.Selected p (selected r shape t p.1) i j)

def error (q n w : ℕ) : ℝ := (q+1 : ℕ) * (2 / ((n : ℝ)+1) + w / 2^128)

theorem evidence_bound {q w : ℕ} (n : ℕ) (limit : t.QueryBound q) (width : m.Width w) :
    chance (fun p : Coins n => Execution.verify r shape (native p.1) (t.run p.1) = true ∧
      ¬m.Produced p) ≤ chance m.LocalMiss + error q n w := by
  have searchCost := search_bound m.value (finish t (key r shape)) n
    (by positivity : (0 : ℝ) ≤ w * (1 / 2^129))
    (fun ω => visited_le _ ω (bounded_finish t (key r shape) limit)) m.visited_key (m.mass width)
  rw [show error q n w = ((q+1 : ℕ) : ℝ) * loss n (w * (1 / 2^129)) by
    unfold error loss; ring]
  apply le_trans (Chain.chance_union _ (fun p => m.LocalMiss p.1)
    (fun p => ∃ k, m.value p.1 k ≠ none ∧ search m.value k p.1 p.2 = none) ?_)
  · exact add_le_add (chance_fst (B := Fin n → Reply) m.LocalMiss).le searchCost
  rintro p ⟨ok,h⟩
  by_cases lost : m.value p.1 (selected r shape t p.1) = none
  · exact Or.inl ⟨ok,lost⟩
  cases result : m.pick p with
  | none => exact Or.inr ⟨_,lost,result⟩
  | some pair => exact False.elim (h ⟨_,_,select lost result⟩)

end ScalarModel
end
end Whiteout.FiatShamir
