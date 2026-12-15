import K30RomSealRepackDraws

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open Fresh24.W24Link (Row)
open K30V29W29 hiding mass
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable
noncomputable section

open Layers

variable (s : Supply) (A : Fresh.Key) (V : Targets) (z : Branch)

open Draws (stage address update)
open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
open scoped BigOperators

def page : Fin 5 → Fin 569 := ![142,214,299,380,474]
def bits : Fin 5 → ℕ := ![7,5,4,3,3]

theorem schedule :
    (Packet.second s A).foldBits = bits 0 ∧ (Packet.tier₃ s A).foldBits = bits 1 ∧
    (Packet.tier₄ s A).foldBits = bits 2 ∧ (Packet.tier₅ s A).foldBits = bits 3 ∧
    (Packet.tier₆ s A).foldBits = bits 4 := by
  simp only [Packet.second,Packet.tier₃,Packet.tier₄,Packet.tier₅,Packet.tier₆,
    Tier.tensored,committedTraceSq,liftFold]
  decide

theorem time (i : Fin 5) : stage i = 58 + (page i).val := by revert i; decide

def Fits {S : Shape} (fold : Descriptor) (cap : ℕ) (v : Fin S.blocks → S.Source)
    (c : Fin S.blocks → Rq S.innerDegree) : Prop :=
  let r := traceResponse c v
  Encodable fold.responseBase fold.responseDigits r ∧ vecNormSq r ≤ cap

def fits (i : Fin 5) (v : SetupFold.View) : Prop :=
  match i with
  | 0 => Lift.fits z.table v
  | 1 =>
    let c := fun b => (Replay.CodeSlot.kept128 (v ((Registered.tower s A).block₃ b))).getD 0
    Fits level₃.fold norm₃.limit (source₃ s A z) c
  | 2 =>
    let c := fun b => (Replay.CodeSlot.kept64 (v ((Registered.tower s A).block₄ b))).getD 0
    Fits level₄.fold norm₄.limit (source₄ s A z) c
  | 3 =>
    let c := fun b => (Replay.CodeSlot.kept64 (v ((Registered.tower s A).block₅ b))).getD 0
    Fits level₅.fold norm₅.limit (source₅ s A z) c
  | 4 =>
    let c := fun b => (Replay.CodeSlot.kept64 (v ((Registered.tower s A).block₆ b))).getD 0
    Fits level₆.fold norm₆.limit (source₆ s A z) c

variable (i : Fin 5) (slot : Wire.Opening.Slot)

def keep (r : Reply) : Prop :=
  r none ∈ workZeros (Replay.CodeSlot E) (bits i) ∧ fits s A z i (Extract.view r)

def plan : Pages.Plan :=
  ⟨V,certificate s A z,slot,fun r => decide (keep s A z i r)⟩

def find (h : Oracle Body) :=
  Pages.find V (certificate s A z) (page i) slot (fun a => (plan s A V z i slot).keep a = true) h

def put (n : Fin 4096) : Branch :=
  {z with cert := Pages.put z.cert (page i) slot n}

theorem put_cert (n : Fin 4096) :
    certificate s A (put z i slot n) = Pages.put (certificate s A z) (page i) slot n := by
  have same : write s A (put z i slot n) = write s A z := by
    funext j
    fin_cases j <;> rfl
  unfold certificate
  rw [same]
  rfl

theorem key (n : Fin 4096) :
    address s A V (put z i slot n) i = Pages.key V (certificate s A z) (page i) slot n := by
  apply Address.ext
  · simp only [address,Pages.key,put_cert]
  · simp only [address,Pages.key,put_cert,time]

theorem previous (n : Fin 4096) (j : Fin 5) (lt : j < i) :
    address s A V (put z i slot n) j = address s A V z j := by
  have earlier : stage j < 58 + (page i).val := by revert i j; decide
  have eq (k : ℕ) (hk : k ≤ stage j) :
      stream (present V (certificate s A (put z i slot n))) k =
        stream (present V (certificate s A z)) k := by
    rw [put_cert,Pages.prior _ _ _ _ _ _ (by omega)]
  apply Address.ext
  · exact eq 0 (Nat.zero_le _)
  · apply List.map_congr_left
    intro k hk
    exact eq _ (List.mem_range.mp hk)

variable (h : Oracle Body)

def nonce := (find s A V z i slot h).getD 0

def advance : Branch :=
  let u := put z i slot (nonce s A V z i slot h)
  update u i (h (address s A V u i))

theorem chosen (found : find s A V z i slot h ≠ none) :
    keep s A z i ((advance s A V z i slot h).answers i) := by
  have hit : find s A V z i slot h = some (nonce s A V z i slot h) := by
    unfold nonce
    cases eq : find s A V z i slot h <;> simp_all
  have ok := Pages.accepted V (certificate s A z) (page i) slot
    (fun a => (plan s A V z i slot).keep a = true) h hit (Packet.accept s A)
  rw [path_key _ _ _ _ (by change 58+(page i).val ≤ 2048; omega)] at ok
  simp only [advance,update,Function.update_self,key]
  exact of_decide_eq_true ok

variable (slots : Fin 5 → Wire.Opening.Slot)

def run : ℕ → Branch
  | 0 => z
  | k+1 =>
    let old := run k
    if room : k < 5 then
      let j : Fin 5 := ⟨k,room⟩
      advance s A V old j (slots j) h
    else old

theorem consistent (k : ℕ) (hi : i.val < k) :
    (run s A V z h slots k).answers i =
      h (address s A V (run s A V z h slots k) i) := by
  induction k with
  | zero => omega
  | succ k ih =>
    rw [run]
    dsimp only
    split
    · rename_i room
      let j : Fin 5 := ⟨k,room⟩
      have le : i ≤ j := Nat.le_of_lt_succ hi
      unfold advance
      dsimp only
      rw [Draws.unchanged _ _ _ _ i j le]
      by_cases same : i = j
      · subst i
        exact Function.update_self _ _ _
      · have lt : i < j := lt_of_le_of_ne le same
        rw [previous _ _ _ _ j _ _ i lt]
        exact (Function.update_of_ne same _ _).trans (ih lt)
    · exact ih (by omega)

private theorem swapped (terminal : Wire.Opening.Slot) (n : Fin 4096) :
    let x := Last.handoff s A (send s A {z with slot := terminal} V)
    (Last.recordedPath s A x n h).reply (stage i) = some (h (address s A V z i)) :=
  Draws.recorded s A V {z with slot := terminal} h i n

theorem replay (terminal : Wire.Opening.Slot) (n : Fin 4096) :
    let y := run s A V z h slots 5
    let x := Last.handoff s A (send s A {y with slot := terminal} V)
    (Last.recordedPath s A x n h).reply (stage i) = some (y.answers i) := by
  dsimp only
  rw [consistent s A V z i h slots 5 i.isLt]
  exact swapped s A V _ i h terminal n

theorem preserved (j : Fin 5) (le : i ≤ j) (r : Reply) :
    keep s A (advance s A V z j (slots j) h) i r = keep s A z i r := by
  unfold advance keep
  dsimp only
  fin_cases i
  · rfl
  · change 1 ≤ j.val at le
    simp only [fits,source₃,Draws.fixed₂ s A _ j le]
    rfl
  · change 2 ≤ j.val at le
    simp only [fits,source₄,Draws.fixed₃ s A _ j le]
    rfl
  · change 3 ≤ j.val at le
    simp only [fits,source₅,Draws.fixed₄ s A _ j le]
    rfl
  · change 4 ≤ j.val at le
    simp only [fits,source₆,Draws.fixed₅ s A _ j le]
    rfl

def success (j : Fin 5) : Prop :=
  find s A V (run s A V z h slots j.val) j (slots j) h ≠ none

theorem selected (ok : success s A V z h slots i) (k : ℕ) (hi : i.val < k) :
    let y := run s A V z h slots k
    keep s A y i (y.answers i) := by
  dsimp only
  induction k with
  | zero => omega
  | succ k ih =>
    rw [run]
    dsimp only
    split
    · rename_i room
      let j : Fin 5 := ⟨k,room⟩
      have le : i ≤ j := Nat.le_of_lt_succ hi
      rw [preserved s A V _ i h slots j le]
      by_cases same : i = j
      · subst i
        exact chosen s A V _ j (slots j) h ok
      · have eq : (advance s A V (run s A V z h slots k) j (slots j) h).answers i =
            (run s A V z h slots k).answers i := Function.update_of_ne same _ _
        rw [eq]
        exact ih (show i < j from lt_of_le_of_ne le same)
    · exact ih (by omega)

theorem advance_fixed (g : Oracle Body)
    (agree : ∀ k : Key Body, k.rest.length = stage i → h k = g k) :
    advance s A V z i slot h = advance s A V z i slot g := by
  have same : nonce s A V z i slot h = nonce s A V z i slot g := by
    unfold nonce find Pages.find
    have fixed (n : Fin 4096) : h (Pages.key V (certificate s A z) (page i) slot n) =
        g (Pages.key V (certificate s A z) (page i) slot n) :=
      agree _ (by simp [Pages.key,time])
    simp only [fixed]
  unfold advance
  rw [same]
  dsimp only
  rw [agree _ (by simp [address])]

theorem prior (g : Oracle Body) (other : Fin 5 → Wire.Opening.Slot) (k limit : ℕ)
    (same : ∀ j : Fin 5, j.val < k → slots j = other j)
    (lt : ∀ j : Fin 5, j.val < k → stage j < limit)
    (agree : ∀ a : Key Body, a.rest.length < limit → h a = g a) :
    run s A V z h slots k = run s A V z g other k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [run,run,ih (fun j hj => same j (by omega)) (fun j hj => lt j (by omega))]
    dsimp only
    split
    · rename_i room
      rw [same ⟨k,room⟩ (by simp)]
      exact advance_fixed _ _ _ _ _ _ _ _ fun a ha => agree a
        (ha.trans_lt (lt ⟨k,room⟩ (by simp)))
    · rfl

def fitRate := mass {v | fits s A z i v}

theorem chance : mass {r | keep s A z i r} = 1 / 2^(bits i) * fitRate s A z i := by
  have eq := mass_view (workZeros (Replay.CodeSlot E) (bits i)) {v | fits s A z i v}
  have small : bits i ≤ 131 := by fin_cases i <;> decide
  rw [SetupFold.work_mass _ small] at eq
  exact eq

theorem misses :
    (𝔼 a : Reply, if (plan s A V z i slot).keep a then (0 : ℝ) else 1) =
      1 - 1 / 2^(bits i) * fitRate s A z i := by
  rw [← chance,eq_sub_iff_add_eq]
  unfold mass
  rw [← Finset.expect_add_distrib]
  refine Eq.trans (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty (1 : ℝ))
  intro a _
  by_cases ok : keep s A z i a <;> simp [plan,ok]

structure Seed where
  branch : Branch
  messages : Fin 5 → Wire.Opening.Slot
  terminal : Wire.Opening.Slot

structure Causal (seed : Oracle Body → Seed) : Prop where
  branch : ∀ u v : Oracle Body, (∀ k : Key Body, k.rest.length < 200 → u k = v k) →
    (seed u).branch = (seed v).branch
  message : ∀ (j : Fin 5) (u v : Oracle Body),
    (∀ k : Key Body, k.rest.length < stage j → u k = v k) →
    (seed u).messages j = (seed v).messages j
  terminal : ∀ u v : Oracle Body, (∀ k : Key Body, k.rest.length < 626 → u k = v k) →
    (seed u).terminal = (seed v).terminal

variable (seed : Oracle Body → Seed) (early : Causal seed)

def before := run s A V (seed h).branch h (seed h).messages i.val

def tested := plan s A V (before s A V i h seed) i ((seed h).messages i)

include early in
theorem causal (g : Oracle Body)
    (agree : ∀ k : Key Body, k.rest.length < 58 + (page i).val → h k = g k) :
    tested s A V i h seed = tested s A V i g seed := by
  have le : 200 ≤ 58 + (page i).val := by fin_cases i <;> decide
  have start := early.branch h g fun k lt => agree k (lt.trans_le le)
  unfold tested before
  have lt := (show ∀ a b : Fin 5, b.val < a.val → stage b < 58 + (page a).val by decide) i
  rw [start,early.message i h g (by rwa [time])]
  exact congrArg (fun y => plan s A V y i ((seed g).messages i))
    (prior s A V _ h _ g _ i.val (58+(page i).val)
      (fun j hj => early.message j h g fun k hk => agree k (hk.trans (lt j hj))) lt agree)

include early in
theorem exact_failure :
    mass {u | ¬success s A V (seed u).branch u (seed u).messages i} =
      𝔼 u : Oracle Body, (1 - 1 / 2^(bits i) * fitRate s A (before s A V i u seed) i)^4096 := by
  have law := Pages.adaptive (page i) (fun u => tested s A V i u seed)
    (fun u v => causal s A V i u seed early v)
  unfold mass
  refine Eq.trans (Eq.trans (Finset.expect_congr rfl ?_) law) (Finset.expect_congr rfl ?_)
  · intro u _
    simp only [Set.mem_ofPred_eq,success,not_not,find,ne_eq,tested,before,plan]
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  · intro u _
    unfold tested
    rw [misses]

def result := run s A V (seed h).branch h (seed h).messages 5

def allFound : Prop := ∀ j, success s A V (seed h).branch h (seed h).messages j

def assemble := send s A {result s A V h seed with slot := (seed h).terminal} V

theorem recorded_fit (ok : allFound s A V h seed) (n : Fin 4096) :
    let y := result s A V h seed
    let x := Last.handoff s A (assemble s A V h seed)
    ∃ r, (Last.recordedPath s A x n h).reply (stage i) = some r ∧ keep s A y i r :=
  ⟨_,replay s A V (seed h).branch i h (seed h).messages (seed h).terminal n,
    selected s A V _ i h _ (ok i) 5 i.isLt⟩

theorem all_kept (ok : allFound s A V h seed) (j : Fin 5) :
    keep s A (result s A V h seed) j ((result s A V h seed).answers j) :=
  selected s A V (seed h).branch j h (seed h).messages (ok j) 5 j.isLt

theorem coefficient_ok (ok : allFound s A V h seed) :
    let y := result s A V h seed
    Lift.Satisfies (supply .v29w29 s) (Registered.tower s A).β₂
      (Row.segment (y.cert.opening.fold 0).row coefficient.opening) y.table (y.answers 0) :=
  by
    let y := result s A V h seed
    exact Lift.satisfies (supply .v29w29 s) (Registered.tower s A).β₂
      (Row.segment (y.cert.opening.fold 0).row coefficient.opening) y.table (y.answers 0)
      (by unfold Lift.keep; rw [Lift.work_bits]; exact ⟨(all_kept s A V h seed ok 0).1,(all_kept s A V h seed ok 0).2⟩)

theorem trace₃_ok (ok : allFound s A V h seed) :
    let z := result s A V h seed
    let row := (z.cert.opening.fold 1).row
    Layers.Accepted quarter₃ (Registered.tower s A).key₃ (Registered.tower s A).openKey₃ level₃.fold
      (packed (E := E) (output₂ s A z)) (List.ofFn row.1.block) (List.ofFn row.1.position)
      (List.ofFn row.1.pack) row.2 (challenge₃ s A z) norm₃.limit := by
  have fit := (all_kept s A V h seed ok 1).2
  exact accepted₃ s A (result s A V h seed) fit.1 fit.2

theorem trace₄_ok (ok : allFound s A V h seed) :
    let z := result s A V h seed
    let row := (z.cert.opening.fold 2).row
    Layers.Accepted quarter₄ (Registered.tower s A).key₄ (Registered.tower s A).openKey₄ level₄.fold
      (packed (E := E) (output₃ s A z)) (List.ofFn row.1.block) (List.ofFn row.1.position)
      (List.ofFn row.1.pack) row.2 (challenge₄ s A z) norm₄.limit := by
  have fit := (all_kept s A V h seed ok 2).2
  exact accepted₄ s A (result s A V h seed) fit.1 fit.2

theorem trace₅_ok (ok : allFound s A V h seed) :
    let z := result s A V h seed
    let row := (z.cert.opening.fold 3).row
    Layers.Accepted quarter₅ (Registered.tower s A).key₅ (Registered.tower s A).openKey₅ level₅.fold
      (packed (E := E) (output₄ s A z)) (List.ofFn row.1.block) (List.ofFn row.1.position)
      (List.ofFn row.1.pack) row.2 (challenge₅ s A z) norm₅.limit := by
  have fit := (all_kept s A V h seed ok 3).2
  exact accepted₅ s A (result s A V h seed) fit.1 fit.2

theorem trace₆_ok (ok : allFound s A V h seed) :
    let z := result s A V h seed
    let row := (z.cert.opening.fold 4).row
    Layers.Accepted quarter₆ (Registered.tower s A).key₆ (Registered.tower s A).openKey₆ level₆.fold
      (packed (E := E) (output₅ s A z)) (List.ofFn row.1.block) (List.ofFn row.1.position)
      (List.ofFn row.1.pack) row.2 (challenge₆ s A z) norm₆.limit := by
  have fit := (all_kept s A V h seed ok 4).2
  exact accepted₆ s A (result s A V h seed) fit.1 fit.2

def rate := 1 / 2^(bits i) * fitRate s A z i

private theorem decay {p : ℝ} (hp : 0 ≤ p) (le : p ≤ 1) :
    (1-p)^4096 ≤ (if p < 1/137 then (1:ℝ) else 0) + 1/2^43 := by
  split
  · exact (pow_le_one₀ (by linarith) (by linarith)).trans (by norm_num)
  · rw [zero_add,show 4096 = 64*64 by decide,pow_mul]
    have a : (136/137 : ℝ)^64 < 627/1000 := by norm_num
    calc
      _ ≤ ((136/137 : ℝ)^64)^64 := by gcongr; linarith
      _ ≤ (627/1000 : ℝ)^64 := by gcongr
      _ ≤ _ := by norm_num

theorem one_page :
    (1-rate s A z i)^4096 ≤
      (if rate s A z i < 1/137 then (1:ℝ) else 0) + 1/2^43 := by
  unfold rate
  rw [← chance]
  apply decay
  · unfold mass
    exact Finset.expect_nonneg fun _ _ => by split <;> norm_num
  · unfold mass
    exact le_trans (Finset.expect_le_expect fun _ _ => by split <;> norm_num)
      (Finset.expect_const Finset.univ_nonempty _).le

def low (u : Oracle Body) := rate s A (before s A V i u seed) i < 1/137

include early in
theorem exhausted :
    mass {u | ¬success s A V (seed u).branch u (seed u).messages i} ≤
      mass {u | low s A V i seed u} + 1/2^43 := by
  rw [exact_failure s A V i seed early]
  refine le_trans (Finset.expect_le_expect fun u _ => one_page s A (before s A V i u seed) i) ?_
  rw [Finset.expect_add_distrib,Finset.expect_const Finset.univ_nonempty]
  refine add_le_add (le_of_eq ?_) le_rfl
  unfold mass
  apply Finset.expect_congr rfl
  intro u _
  simp [low]

theorem coefficient_rate (ok : Suitable z.table) : 1/137 ≤ rate s A z 0 := by
  unfold rate
  rw [← chance]
  refine (Lift.chance z.table ok).trans (mass_mono ?_)
  intro a ha
  change Lift.keep z.table a at ha
  unfold Lift.keep at ha
  rw [Lift.work_bits] at ha
  exact ⟨ha.1,ha.2⟩

private theorem union {Ω : Type} [Fintype Ω] (p : Fin 5 → Ω → Prop) :
    mass {u | ¬∀ j, p j u} ≤ ∑ j, mass {u | ¬p j u} := by
  unfold mass
  rw [← Finset.expect_sum_comm]
  refine Finset.expect_le_expect fun u _ => ?_
  split
  · rename_i e
    obtain ⟨j,hj⟩ := not_forall.mp e
    refine le_trans ?_ (Finset.single_le_sum (fun k _ => ?_) (Finset.mem_univ j))
    · simp [hj]
    · split <;> norm_num
  · exact Finset.sum_nonneg fun j _ => by split <;> norm_num

include early in
theorem joint :
    mass {u | ¬allFound s A V u seed} ≤
      (∑ j, mass {u | low s A V j seed u}) + 5/2^43 := by
  refine (union (fun j u => success s A V (seed u).branch u (seed u).messages j)).trans ?_
  refine (Finset.sum_le_sum (fun j _ => exhausted s A V j seed early)).trans ?_
  rw [Finset.sum_add_distrib]
  simp [div_eq_mul_inv]

def bounded : Fin 5 → Prop
  | 0 => Suitable z.table
  | 1 => (∀ j, Norm.column (source₃ s A z) j ≤ 396) ∧ Norm.energy (source₃ s A z) ≤ 178666
  | 2 => (∀ j, Norm.column (source₄ s A z) j ≤ 239440) ∧ Norm.energy (source₄ s A z) ≤ 663689
  | 3 => (∀ j, Norm.column (source₅ s A z) j ≤ 7741) ∧ Norm.energy (source₅ s A z) ≤ 704649
  | 4 => (∀ j, Norm.column (source₆ s A z) j ≤ 7741) ∧ Norm.energy (source₆ s A z) ≤ 1345050

theorem filtered (kept : Key20.Kept) (nz : i ≠ 0) (ok : bounded s A z i) :
    fitRate s A z i = 1 := by
  have all : ∀ v, fits s A z i v := by
    intro v
    fin_cases i
    · contradiction
    · let slots := fun b => v ((Registered.tower s A).block₃ b)
      exact ⟨Norm.byColumn₃ kept (source₃ s A z) slots ok.1,
        Norm.trace₃ kept (source₃ s A z) slots ok.2⟩
    · let slots := fun b => v ((Registered.tower s A).block₄ b)
      exact ⟨Norm.byColumn₄ kept (source₄ s A z) slots ok.1,
        Norm.trace₄ kept (source₄ s A z) slots ok.2⟩
    · let slots := fun b => v ((Registered.tower s A).block₅ b)
      exact ⟨Norm.byColumn₅ kept (source₅ s A z) slots ok.1,
        Norm.trace₅ kept (source₅ s A z) slots ok.2⟩
    · let slots := fun b => v ((Registered.tower s A).block₆ b)
      exact ⟨Norm.byColumn₆ kept (source₆ s A z) slots ok.1,
        Norm.trace₆ kept (source₆ s A z) slots ok.2⟩
  unfold fitRate mass
  simp [all]

theorem bounded_rate (kept : Key20.Kept) (ok : bounded s A z i) :
    1/137 ≤ rate s A z i := by
  by_cases zero : i = 0
  · subst i
    exact coefficient_rate s A z ok
  unfold rate
  rw [filtered s A z i kept zero ok,mul_one]
  fin_cases i <;> norm_num [bits]

include early in
theorem joint_bounded (kept : Key20.Kept) :
    mass {u | ¬allFound s A V u seed} ≤
      (∑ j, mass {u | ¬bounded s A (before s A V j u seed) j}) + 5/2^43 := by
  refine (joint s A V seed early).trans (add_le_add (Finset.sum_le_sum ?_) le_rfl)
  intro j _
  apply mass_mono
  intro u
  simp only [Set.mem_ofPred_eq,low]
  exact mt (bounded_rate s A (before s A V j u seed) j kept) ∘ not_le_of_gt

include early in
theorem final_prior (g : Oracle Body)
    (agree : ∀ k : Key Body, k.rest.length < 626 → h k = g k) :
    assemble s A V h seed = assemble s A V g seed := by
  unfold assemble result
  have lt : ∀ j : Fin 5, j.val < 5 → stage j < 626 := by decide
  rw [early.terminal h g agree,early.branch h g (fun k hk => agree k (by omega)),prior s A V _ h _ g (seed g).messages 5 626
    (fun j hj => early.message j h g fun k hk => agree k (hk.trans (lt j hj))) lt agree]

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.page
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.bits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.schedule
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.time
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.Fits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.fits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.keep
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.plan
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.find
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.put
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.put_cert
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.key
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.previous
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.nonce
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.advance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.chosen
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.run
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.consistent
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.replay
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.preserved
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.success
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.selected
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.advance_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.prior
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.fitRate
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.chance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.misses
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.Seed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.Causal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.before
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.tested
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.causal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.exact_failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.result
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.allFound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.recorded_fit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.all_kept
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.coefficient_ok
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.trace₃_ok
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.trace₄_ok
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.trace₅_ok
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.trace₆_ok
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.rate
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.one_page
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.low
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.exhausted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.coefficient_rate
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.joint
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.bounded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.filtered
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.bounded_rate
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.joint_bounded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.assemble
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Retry.final_prior
namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

variable (b : Setup) (i : Seed)
variable (s : Supply) (h : Oracle) (test : Serialized.Test) (fs : Serialized.Oracle b i)
  (hash : Compact.Hash)

noncomputable section

open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
variable (w : Inputs b i) (seed : Oracle → Ajtai.Repack.Retry.Seed)

open Ajtai.Repack

attribute [local irreducible] registered

private theorem separate {Ω : Type} [Fintype Ω] (p q : Ω → Prop) :
    mass {u | p u} ≤ mass {u | ¬q u} + mass {u | q u ∧ p u} := by
  refine (mass_mono ?_).trans (mass_or_le _ _)
  intro u hu
  exact (Classical.em (q u)).symm.imp_right fun hq => ⟨hq,hu⟩

theorem registered_retry_failure (raw : Serialized.Submission) (v : Compact.Reading Serialized.Parsed)
    (read : (Compact.verify (Serialized.config b i s) raw).eval fs hash = some v)
    (run : matchesRun b i w v.packet)
    (base : ∀ u, registered b i s u test fs hash .kind15 (.inl raw))
    (early : Retry.Causal seed) (kept : Key20.Kept) :
    let A := Origin.key (matrix b i)
    let V := targets b i (headers b i w)
    let select := fun u => Retry.assemble s A V u seed
    let input := fun u => finalInput b i s w (select u)
    mass {u | ¬issued b i s u test fs hash w select raw} ≤
      ((∑ j, mass {u | Retry.low s A V j seed u}) + 5/2^43 +
        mass {u | Retry.allFound s A V u seed ∧ ∃ n,
          Ajtai.Repack.Last.search s (input u) u = some n ∧ ¬played b i s u w (select u) n}) +
      (mass {u | Ajtai.Repack.Last.rate (input u) < 1/16} + 1/2^46) := by
  let A := Origin.key (matrix b i)
  let V := targets b i (headers b i w)
  refine (registered_failure b i s test fs hash w (fun u => Retry.assemble s A V u seed)
    raw v read run base (fun u => Retry.final_prior s A V u seed early) kept).trans ?_
  exact add_le_add ((separate _ (fun u => Retry.allFound s A V u seed)).trans
    (add_le_add (Retry.joint s A V seed early) le_rfl)) le_rfl

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.registered_retry_failure
