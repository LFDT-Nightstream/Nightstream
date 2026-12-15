import K30RomSealRepackNorm
import NightstreamFPrime.Spec.Compression.Akita.Key20Complete

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 450000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Lib (eqAt mle)
open Extract

open Fresh24.Starstream (finalWire)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {F : Type} [Field F] [Algebra Zq F] [Degree2 F]
  (s : Supply) (g : ℕ → F) (m : Readers.Message row F)

def source := traceSource (S := Key30.terminal) (m := 16) rfl g

def matrix := (Key.ofSetup (supply .v29w29 s) Key30.terminal).inner

def partials (i : Fin Key30.terminal.blocks) :=
  traceContract (subfield (E := F) (d := Key30.terminal.innerDegree) (m := 16) rfl).toRingHom
    (fun x : Fin Key30.terminal.blockLength => eqAt (List.ofFn m.last.position) x)
    (gadget Key30.terminal.sourceBase (source g i))

def issue (v : F) : Readers.Message row F :=
  {m with state := fun i => (matrix s).mulVec (source g i)
          partials := partials g m
          last := {m.last with value := m.scale * v}}

def prepare := issue s g m (mle (List.ofFn m.last.pack ++
  (List.ofFn m.last.position ++ List.ofFn m.last.block)) g)

def index : Fin Key30.terminal.blocks ↪ Coord := Fin.castLEEmb (by decide)

def challenge (a : Reply) (i : Fin Key30.terminal.blocks) :=
  (Replay.CodeSlot.kept64 (a (some (index i)))).getD 0

def response (a : Reply) := traceResponse (S := Key30.terminal)
  (fun i => (Replay.CodeSlot.kept64 (a (some (index i)))).getD 0) (source g)

def Live : Prop := ∀ cell, 40960 ≤ cell → g cell = 0

theorem equations (live : Live g) (a : Reply) :
    ((prepare s g m).terminalStatement (supply .v29w29 s)).Accepts
      (prepare s g m).partials (challenge a) (response g a) := by
  have blocks : Key30.terminal.blocks ≤ 2 ^ (List.ofFn m.last.block).length := by
    rw [List.length_ofFn]; decide
  have length : Key30.terminal.blockLength = 2 ^ (List.ofFn m.last.position).length := by
    rw [List.length_ofFn]; decide
  have width : 2 * 16 = 2 ^ (List.ofFn m.last.pack).length := by
    rw [List.length_ofFn]; decide
  have val := traceScalar_source (S := Key30.terminal) (g := g) (m := 16) rfl Key20.bounded.2.2.2.2 Key20.units.2
        (List.ofFn m.last.block) (List.ofFn m.last.position) (List.ofFn m.last.pack)
        blocks length width live
  exact terminal_accepts (st := (prepare s g m).terminalStatement (supply .v29w29 s))
    (source g) (challenge a) (fun _ => rfl) (congrArg (m.scale * ·) val)

section Wire

variable (A : Fresh.Key) (V : Targets) (c : Certificate) (t : ℕ → E)
    (slot : Wire.Opening.Slot) (n : Fin 4096)

def pending : Certificate := {c with opening := prepare s t c.opening}

def address := Pages.key V (pending s c t) 568 slot n

def finish (a : Reply) : Certificate :=
  let u := Pages.put (pending s c t) 568 slot n
  {u with opening := {u.opening with response := response t a}}

theorem before (a : Reply) (k : ℕ) (early : k ≤ 626) :
    stream (present V (finish s c t slot n a)) k =
    stream (present V (Pages.put (pending s c t) 568 slot n)) k := by
  rw [staged _ _ _ (by omega), staged _ _ _ (by omega)]
  have unseen : ¬735 ≤ 108 + k := by omega
  have body : (finish s c t slot n a).body k =
      (Pages.put (pending s c t) 568 slot n).body k := rfl
  rw [body]
  simp only [Wire.visible,finish,unseen,ite_false]

variable (h : Oracle Body)

def result := finish s c t slot n (h (address s V c t slot n))
def path := (transcript maxStages (Packet.accept s A)).final
  (.done (stream (present V (result s V c t slot n h)))) h

theorem sampled : (path s A V c t slot n h).reply 626 =
    some (h (address s V c t slot n)) := by
  unfold path
  rw [Registered.recorded _ _ _ _ (by decide), path_key _ _ _ _ (by decide)]
  apply congrArg some
  apply congrArg h
  apply Address.ext
  · exact before s V c t slot n _ 0 (by decide)
  · dsimp only [address,Pages.key]
    apply List.map_congr_left
    intro i hi
    exact before s V c t slot n _ _ (by have := List.mem_range.mp hi; omega)

theorem visible (k : ℕ) (le : k ≤ 627) :
    ((path s A V c t slot n h).wire k).opening =
      Wire.visible (result s V c t slot n h).opening (108+k) := by
  unfold path
  rw [finalWire _ _ _ _ (by change k ≤ 2048; omega), staged _ _ _ le]

def keep (a : Reply) : Prop :=
  a none ∈ workZeros (Replay.CodeSlot E) 3 ∧
    vecNormSq (response t a) ≤ Key30.normTerminal.limit

private theorem pass_of_wire (live : Live t) (kept : Key20.Kept)
    (a : Reply) (hit : keep t a) (p : Path E (Word Body) maxStages)
    (answered : p.reply 626 = some a)
    (last : (p.wire 626).opening = Wire.visible (finish s c t slot n a).opening 734)
    (sent : (p.wire 627).opening = Wire.visible (finish s c t slot n a).opening 735) :
    (Registered.tower s A).terminal.Passed p := by
  have eq : (Registered.tower s A).terminal.challenge p = challenge a := by
    funext i
    change ((p.reply 626).bind fun r => Replay.CodeSlot.kept64 (r (some (index i)))).getD 0 = _
    rw [answered]
    rfl
  refine ⟨⟨a,answered,?_,?_⟩,?_,?_,?_⟩
  · have bits : (Registered.tower s A).terminal.foldBits = 3 := by
      change foldWorkBits 5 (setBits true 64) = 3
      decide
    rw [bits]
    exact hit.1
  · intro i
    exact Replay.kept64_isSome kept (a (some (index i)))
  · erw [eq]
    change (((p.take 626).wire 626).opening.terminalStatement (supply .v29w29 s)).Accepts
      ((p.take 626).wire 626).opening.partials (challenge a) (p.wire 627).opening.response
    rw [Prefix.wire_take (level := 626) le_rfl p]
    rw [last,sent]
    exact equations s t c.opening live a
  · change vecNormSq (p.wire 627).opening.response ≤ Key30.normTerminal.limit
    rw [sent]
    exact hit.2
  · exact nonce_bound (p.wire 626).body

theorem passed (live : Live t) (kept : Key20.Kept)
    (hit : keep t (h (address s V c t slot n))) :
    (Registered.tower s A).terminal.Passed (path s A V c t slot n h) :=
  pass_of_wire s A c t slot n live kept _ hit _ (sampled s A V c t slot n h)
    (visible s A V c t slot n h 626 (by decide)) (visible s A V c t slot n h 627 (by decide))

end Wire

open NightstreamFPrime.Spec.RandomOracle (mass)
open scoped BigOperators

structure Input where
  targets : Targets
  cert : Certificate
  table : ℕ → E
  slot : Wire.Opening.Slot

variable (x : Input)

def plan : Pages.Plan :=
  ⟨x.targets, pending s x.cert x.table, x.slot, fun a => decide (keep x.table a)⟩

def search (h : Oracle Body) :=
  Pages.find x.targets (pending s x.cert x.table) 568 x.slot (fun a => (plan s x).keep a = true) h

theorem deliver (A : Fresh.Key) (h : Oracle Body) (live : Live x.table) (kept : Key20.Kept)
    {n : Fin 4096} (found : search s x h = some n) :
    (Registered.tower s A).terminal.Passed (path s A x.targets x.cert x.table x.slot n h) := by
  apply passed _ _ _ _ _ _ _ _ live kept
  have hit := Pages.accepted x.targets (pending s x.cert x.table) 568 x.slot
    (fun a => (plan s x).keep a = true) h found (Packet.accept s A)
  rw [path_key _ _ _ _ (by decide)] at hit
  exact of_decide_eq_true hit

def small : Prop := Norm.energy (source x.table) ≤ 1492033

private theorem fit_all (kept : Key20.Kept) (low : small x) (a : Reply) :
    vecNormSq (response x.table a) ≤ Key30.normTerminal.limit := by
  unfold response
  exact Norm.terminal kept (source x.table) (fun i => a (some (index i))) low

private theorem work :
    (𝔼 a : Reply, if a none ∈ workZeros (Replay.CodeSlot E) 3 then (0 : ℝ) else 1) = 7/8 := by
  have eq := mass_view (Coord := Coord) (workZeros (Replay.CodeSlot E) 3) (Set.univ : Set SetupFold.View)
  have one : mass (Set.univ : Set SetupFold.View) = 1 := by unfold mass; simp
  rw [one,mul_one] at eq
  rw [SetupFold.work_mass 3 (by decide)] at eq
  have sum : mass {a : Reply | a none ∈ workZeros (Replay.CodeSlot E) 3 ∧
      Extract.view a ∈ (Set.univ : Set SetupFold.View)} +
      (𝔼 a : Reply, if a none ∈ workZeros (Replay.CodeSlot E) 3 then (0 : ℝ) else 1) = 1 := by
    unfold mass
    rw [← Finset.expect_add_distrib]
    refine Eq.trans (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty (1 : ℝ))
    intro a _
    by_cases good : a none ∈ workZeros (Replay.CodeSlot E) 3 <;> simp [good]
  linarith

theorem miss (kept : Key20.Kept) (low : small x) :
    (𝔼 a : Reply, if (plan s x).keep a then (0 : ℝ) else 1) = 7/8 := by
  refine Eq.trans (Finset.expect_congr rfl ?_) work
  intro a _
  have fit := fit_all x kept low a
  simp only [plan,decide_eq_true_eq,keep,fit,and_true]

variable (gen : Oracle Body → Input)
    (prior : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 626 → h k = g k) → gen h = gen g)

theorem tail_bound : ((7/8 : ℝ)^4096) < 1/2^768 := by
    rw [show 4096 = 64 * 64 by decide, pow_mul]
    have tiny : (7/8 : ℝ)^64 < 1/4096 := by norm_num
    calc
      _ < (1/4096 : ℝ)^64 := by gcongr
      _ = _ := by rw [div_pow,one_pow,show (4096 : ℝ) = 2^12 by norm_num,← pow_mul]


include prior in
theorem exhausted (kept : Key20.Kept) :
    mass {h | search s (gen h) h = none} ≤ mass {h | ¬small (gen h)} + (7/8 : ℝ)^4096 := by
  have law := Pages.adaptive 568 (fun h => plan s (gen h)) (fun h g eq =>
    congrArg (plan s) (prior h g eq))
  unfold mass
  refine le_trans (le_of_eq (Eq.trans (Finset.expect_congr rfl ?_) law)) ?_
  · intro h _
    unfold search
    simp only [Set.mem_ofPred_eq,plan]
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  rw [← Finset.expect_const (Finset.univ_nonempty (α := Oracle Body)) ((7/8 : ℝ)^4096),
    ← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro h _
  by_cases low : small (gen h)
  · rw [miss s (gen h) kept low]
    simp [low]
  have le : (𝔼 a : Reply, if (plan s (gen h)).keep a then (0 : ℝ) else 1) ≤ 1 :=
    le_trans (Finset.expect_le_expect fun _ _ => by split <;> norm_num)
      (Finset.expect_const Finset.univ_nonempty _).le
  have pos : 0 ≤ (𝔼 a : Reply, if (plan s (gen h)).keep a then (0 : ℝ) else 1) :=
    Finset.expect_nonneg fun _ _ => by split <;> norm_num
  simp only [Set.mem_ofPred_eq,low,not_false_eq_true,ite_true]
  exact (pow_le_one₀ pos le).trans (le_add_of_nonneg_right (by positivity))

open K30V29W29 (quarter₃ quarter₄ quarter₅ quarter₆ quarter₇)

def upstream (A : Fresh.Key) (p : Path E (Word Body) maxStages) : Prop :=
  let o := Registered.tower s A
  let r := Registered.first s A
  let t := track A reader
  (57 < p.rest.length ∧ RootLinked r 57 o.commit o.value o.place
    ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages)
      57 t.read o.value o.place).weights p) p) ∧
  r.Offloaded (Packet.commits s) o.values o.places (registry (supply .v29w29 s)).1 o.commit₁ p ∧
  (r.finish < p.rest.length ∧ RootLinked (Packet.first s A) r.finish (Packet.commits s) o.values
    o.places ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages)
      r.finish t.read o.values o.places).weights p) p) ∧
  (Packet.first s A).Linked (Packet.second s A) (fun w => (w.opening.fold 0).payload) p ∧
  (Packet.second s A).TraceLinked (Packet.tier₃ s A) quarter₃ o.commit₃ p ∧
  (Packet.tier₃ s A).TraceLinked (Packet.tier₄ s A) quarter₄ o.commit₄ p ∧
  (Packet.tier₄ s A).TraceLinked (Packet.tier₅ s A) quarter₅ o.commit₅ p ∧
  (Packet.tier₅ s A).TraceLinked (Packet.tier₆ s A) quarter₆ o.commit₆ p ∧
  Terminal.Linked (Packet.tier₆ s A) o.terminal quarter₇ o.stateOf p ∧
  t.Ran o.commit o.value o.place p ∧
  t.bound (p.take 0) 0 = schedule.registeredKey (supply .v29w29 s) t.layer.key

theorem accept_of_passed (A : Fresh.Key) (p : Path E (Word Body) maxStages)
    (links : upstream s A p) (last : (Registered.tower s A).terminal.Passed p) :
    Packet.accept s A p := by
  refine ⟨?_,links.2.2.2.2.2.2.2.2.2⟩
  exact ⟨links.1,links.2.1,links.2.2.1,links.2.2.2.1,links.2.2.2.2.1,
    links.2.2.2.2.2.1,links.2.2.2.2.2.2.1,links.2.2.2.2.2.2.2.1,
    links.2.2.2.2.2.2.2.2.1,last⟩

theorem packet (A : Fresh.Key) (h : Oracle Body) (live : Live x.table) (kept : Key20.Kept)
    {n : Fin 4096} (found : search s x h = some n)
    (links : upstream s A (path s A x.targets x.cert x.table x.slot n h)) :
    Packet.checked s A h (present x.targets (result s x.targets x.cert x.table x.slot n h)) := by
  change Packet.accept s A (path s A x.targets x.cert x.table x.slot n h)
  exact accept_of_passed s A _ links (deliver s x A h live kept found)

def generated (A : Fresh.Key) (h : Oracle Body) : Prop :=
  ∃ n, search s x h = some n ∧
    Packet.checked s A h (present x.targets (result s x.targets x.cert x.table x.slot n h))

def priorFailure (A : Fresh.Key) (h : Oracle Body) : Prop :=
  ¬ Live x.table ∨ ∃ n, search s x h = some n ∧
    ¬ upstream s A (path s A x.targets x.cert x.table x.slot n h)

include prior in
theorem packet_failure (A : Fresh.Key) (kept : Key20.Kept) :
    mass {h | ¬ generated s (gen h) A h} ≤
      mass {h | priorFailure s (gen h) A h} +
      (mass {h | ¬small (gen h)} + (7/8 : ℝ)^4096) := by
  refine le_trans (NightstreamFPrime.Spec.RandomOracle.mass_mono ?_)
    ((mass_or_le {h | priorFailure s (gen h) A h} {h | search s (gen h) h = none}).trans
      (add_le_add le_rfl (exhausted s gen prior kept)))
  intro h failed
  cases found : search s (gen h) h with
  | none => exact .inr found
  | some n =>
    by_cases live : Live (gen h).table
    · exact .inl (.inr ⟨n,found,fun links =>
        failed ⟨n,found,packet s (gen h) A h live kept found links⟩⟩)
    · exact .inl (.inl live)

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.source
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.matrix
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.partials
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.issue
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.prepare
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.index
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.challenge
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.response
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.Live
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.equations
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.pending
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.address
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.finish
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.before
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.result
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.path
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.sampled
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.visible
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.keep
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.passed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.Input
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.plan
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.search
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.deliver
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.small
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.miss
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.tail_bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.exhausted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.upstream
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.accept_of_passed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.packet
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.generated
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.priorFailure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.packet_failure
