import ProtogaLattice.Proofs.Compression.History.Change
import ProtogaLattice.Implementation.Nebula.Circuit.JointDigest
import ProtogaLattice.Implementation.Nebula.Circuit.Framing
import tests.Meta.AxiomAudit

/-! # DR-039. Three registered change spends and their four public histories -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000

namespace ProtogaLattice.Akita.K30.Change.Ledger

open Exec Exec.IVC.Lane.Change

structure Registration where
  start : Coin
  a : Spend
  b : Spend
  c : Spend
  init : Fin 4 → Coin → Endpoint
  g : Fin 4 → Layout
  check : Spend → (Fin 4 → Invocation) → Prop

def lanes (r : Registration) (last : Ends) : Lanes :=
  publicLanes r.start r.a r.b r.c r.init last

def finish (r : Registration) (last : Ends) (i : Fin 4) : Root :=
  laneEnd (r.g i) (lanes r last i)

structure Check (r : Registration) (last : Ends) : Prop where
  replayed : replay r.start r.a r.b r.c = some r.c.change
  distinct : [r.start.tx, r.a.change.tx, r.b.change.tx, r.c.change.tx].Nodup
  indices : r.start.index = 0 ∧ r.a.change.index = 0 ∧ r.b.change.index = 0 ∧ r.c.change.index = 0
  issued : r.start.amount = 100
  payments : r.a.paid = 10 ∧ r.b.paid = 10 ∧ r.c.paid = 10
  transactions : ∀ j : Fin 3, r.check (![r.a, r.b, r.c] j) (fun i => lanes r last i j)

structure Effects (r : Registration) (last : Ends) : Prop extends Check r last where
  handoffs : r.a.input = r.start ∧ r.b.input = r.a.change ∧ r.c.input = r.b.change
  debits : r.a.change.amount = 90 ∧ r.b.change.amount = 80 ∧ r.c.change.amount = 70
  outpoints : [(r.a.input.tx, r.a.input.index), (r.b.input.tx, r.b.input.index),
    (r.c.input.tx, r.c.input.index)].Nodup
  conserved : r.start.amount = r.a.paid + r.b.paid + r.c.paid + r.c.change.amount
  openings : ∀ i j, (lanes r last i j).tx = (![r.a, r.b, r.c] j).change.tx ∧
    (lanes r last i j).initial = r.init i (![r.a, r.b, r.c] j).input ∧
    (lanes r last i j).terminal = last i j

theorem effects {r : Registration} {last : Ends} (ok : Check r last) : Effects r last := by
  obtain ⟨a, b, c⟩ := (replay_iff ..).mp ok.replayed
  obtain ⟨pa, pb, pc⟩ := ok.payments
  obtain ⟨x, y, z, outpoints⟩ := coin_payments _ _ _ _ ok.replayed ok.distinct ok.issued pa pb pc
  refine ⟨ok, ⟨a.1, b.1, c.1⟩, ⟨x, y, z⟩, outpoints, ?_, ?_⟩
  · rw [ok.issued, pa, pb, pc, z]
  · intro i j
    fin_cases j <;> simp [lanes, publicLanes, a.1, b.1, c.1]

inductive Kind where
  | history
  | initial
  | terminal
  deriving DecidableEq

def Kind.domain : Kind → ℕ
  | .history => 0x50474c52414d04
  | .initial | .terminal => 0x50474c52414d03

structure Pair where
  lane : Fin 4
  step : Fin 3
  kind : Kind
  left : List Memory.F
  right : List Memory.F

def Pair.Valid (p : Pair) : Prop :=
  p.left ≠ p.right ∧
  Memory.Joint.digest p.kind.domain p.left = Memory.Joint.digest p.kind.domain p.right ∧
  (p.kind = .history → p.left.length = 20 ∧ p.right.length = 20)

instance (p : Pair) : Decidable p.Valid := by unfold Pair.Valid; infer_instance

def endpointWords (g : Layout) (s : Endpoint) : List Memory.F :=
  [g.rom.length, s.ram.length, g.slots, s.app.length, g.aux].map Memory.natWord ++
    Memory.Joint.digest 0x50474c52414d02 (g.rom.map Memory.natWord) ++
    (s.ram.map UInt32.toNat).map Memory.natWord ++ s.app

def historyWords (prior : Root) (f : Frame) : List Memory.F :=
  List.ofFn prior ++ List.ofFn f.tx ++ List.ofFn f.initial ++ List.ofFn f.terminal

private theorem history_inj {x y : Root} {a b : Frame}
    (same : historyWords x a = historyWords y b) : x = y ∧ a = b := by
  unfold historyWords at same
  obtain ⟨h, terminal⟩ := List.append_inj same (by simp)
  obtain ⟨h, initial⟩ := List.append_inj h (by simp)
  obtain ⟨prior, tx⟩ := List.append_inj h (by simp)
  refine ⟨List.ofFn_injective prior, ?_⟩
  cases a
  cases b
  exact Frame.mk.injEq .. |>.mpr
    ⟨List.ofFn_injective tx, List.ofFn_injective initial, List.ofFn_injective terminal⟩

private theorem endpoint_inj (g : Layout) : Function.Injective (endpointWords g) := by
  intro a b same
  have length : a.ram.length = b.ram.length := by
    apply Memory.natWord_injective a.ramFits b.ramFits
    have h := congrArg (fun l : List Memory.F => l[1]?) same
    simpa [endpointWords] using h
  unfold endpointWords at same
  obtain ⟨h, app⟩ := List.append_inj same (by simp [length])
  obtain ⟨_, ram⟩ := List.append_inj h (by simp)
  have words : Function.Injective (Memory.natWord ∘ UInt32.toNat) := by
    intro x y eq
    have bound : 2^32 < Memory.fieldModulus := by decide
    exact UInt32.toNat_inj.mp (Memory.natWord_injective (x.toNat_lt.trans bound) (y.toNat_lt.trans bound) eq)
  rw [List.map_map, List.map_map] at ram
  have cells := List.map_injective_iff.mpr words ram
  cases a
  cases b
  congr

def prior (g : Layout) (xs : Fin 3 → Invocation) (n : ℕ) :=
  ((laneFrames g xs).take n).foldl advance 0

def message (g : Layout) (xs : Fin 3 → Invocation) (j : Fin 3) : Kind → List Memory.F
  | .history => historyWords (prior g xs j.val) ((xs j).frame g)
  | .initial => endpointWords g (xs j).initial
  | .terminal => endpointWords g (xs j).terminal

def width (x : Invocation) : Kind → ℕ
  | .history => 20
  | .initial => 9 + x.initial.ram.length + x.initial.app.length
  | .terminal => 9 + x.terminal.ram.length + x.terminal.app.length

theorem message_width (g : Layout) (xs : Fin 3 → Invocation) (j : Fin 3) (kind : Kind) :
    (message g xs j kind).length = width (xs j) kind := by
  cases kind <;> simp [message, historyWords, endpointWords, width, Memory.Joint.digest_length]
  all_goals omega

variable (r : Registration) (last : Ends) (actual : Lanes)

def pairAt (i : Fin 4) (j : Fin 3) (kind : Kind) : Pair :=
  ⟨i, j, kind, message (r.g i) (actual i) j kind, message (r.g i) (lanes r last i) j kind⟩

private def candidates : List Pair :=
  (List.finRange 4).flatMap fun i => (List.finRange 3).flatMap fun j =>
    [.history, .initial, .terminal].map (pairAt r last actual i j)

def report : Option Pair :=
  (candidates r last actual).find? fun p => decide p.Valid

theorem report_sound {p : Pair} (found : report r last actual = some p) :
    p.Valid ∧ p = pairAt r last actual p.lane p.step p.kind := by
  unfold report at found
  have valid := List.find?_some found
  refine ⟨of_decide_eq_true valid, ?_⟩
  have mem := List.mem_of_find?_eq_some found
  obtain ⟨i, _, rest⟩ := List.mem_flatMap.mp mem
  obtain ⟨j, _, atStep⟩ := List.mem_flatMap.mp rest
  obtain ⟨kind, _, rfl⟩ := List.mem_map.mp atStep
  rfl

theorem report_width {p : Pair} (found : report r last actual = some p) :
    p.left.length = width (actual p.lane p.step) p.kind ∧
    p.right.length = width (lanes r last p.lane p.step) p.kind := by
  have eq := (report_sound r last actual found).2
  rw [eq]
  exact ⟨message_width .., message_width ..⟩

theorem report_fixed {p : Pair} (found : report r last actual = some p)
    (sizes : ∀ i j kind, width (actual i j) kind = width (lanes r last i j) kind) :
    p.Valid ∧ p.left.length = p.right.length := by
  obtain ⟨left, right⟩ := report_width r last actual found
  exact ⟨(report_sound r last actual found).1, left.trans ((sizes ..).trans right.symm)⟩

private theorem digest_eq {domain : ℕ} {a b : List Memory.F}
    (eq : (fun i : Fin 4 => (Memory.Joint.digest domain a).getD i.val 0) =
      (fun i : Fin 4 => (Memory.Joint.digest domain b).getD i.val 0)) :
    Memory.Joint.digest domain a = Memory.Joint.digest domain b := by
  apply List.ext_getElem
  · rw [Memory.Joint.digest_length, Memory.Joint.digest_length]
  intro i ha hb
  have bound : i < 4 := by rwa [Memory.Joint.digest_length] at ha
  exact (List.getD_eq_getElem _ _ ha).symm.trans
    ((congrFun eq ⟨i, bound⟩).trans (List.getD_eq_getElem _ _ hb))

private theorem no_pair (noneFound : report r last actual = none)
    (i : Fin 4) (j : Fin 3) (kind : Kind)
    (same : (fun k : Fin 4 => (Memory.Joint.digest kind.domain
      (message (r.g i) (actual i) j kind)).getD k.val 0) =
      (fun k : Fin 4 => (Memory.Joint.digest kind.domain
        (message (r.g i) (lanes r last i) j kind)).getD k.val 0)) :
    message (r.g i) (actual i) j kind = message (r.g i) (lanes r last i) j kind := by
  have mem : pairAt r last actual i j kind ∈ candidates r last actual := by
    refine List.mem_flatMap.mpr ⟨i, List.mem_finRange _, List.mem_flatMap.mpr
      ⟨j, List.mem_finRange _, List.mem_map.mpr ⟨kind, ?_, rfl⟩⟩⟩
    cases kind <;> simp
  by_contra ne
  refine List.find?_eq_none.mp noneFound _ mem (decide_eq_true ⟨ne, digest_eq same, ?_⟩)
  intro isHistory
  change kind = .history at isHistory
  subst kind
  exact ⟨message_width (r.g i) (actual i) j .history, message_width (r.g i) (lanes r last i) j .history⟩

private theorem prior_step (g : Layout) (xs : Fin 3 → Invocation) (j : Fin 3) :
    prior g xs (j.val + 1) = advance (prior g xs j.val) ((xs j).frame g) := by
  have inRange : j.val < (laneFrames g xs).length := by simp [laneFrames]
  unfold prior
  rw [List.take_succ_eq_append_getElem inRange, List.foldl_append]
  simp only [laneFrames, List.getElem_ofFn, List.foldl_cons, List.foldl_nil]

private theorem endpoint_eq (g : Layout) (s : Endpoint) :
    endpointRoot g s = fun k =>
      (Memory.Joint.digest 0x50474c52414d03 (endpointWords g s)).getD k.val 0 := by
  simp only [endpointRoot, Memory.Joint.root, List.length_map, endpointWords]

private theorem ends_step (noneFound : report r last actual = none) (i : Fin 4) (j : Fin 3)
    (same : prior (r.g i) (actual i) (j.val + 1) = prior (r.g i) (lanes r last i) (j.val + 1)) :
    prior (r.g i) (actual i) j.val = prior (r.g i) (lanes r last i) j.val ∧
      actual i j = lanes r last i j := by
  rw [prior_step, prior_step] at same
  obtain ⟨prev, eq⟩ := history_inj (no_pair r last actual noneFound i j .history same)
  obtain ⟨tx, initial, terminal⟩ := Frame.mk.inj eq
  rw [endpoint_eq, endpoint_eq] at initial terminal
  have start := endpoint_inj (r.g i) (no_pair r last actual noneFound i j .initial initial)
  have stop := endpoint_inj (r.g i) (no_pair r last actual noneFound i j .terminal terminal)
  have eq := congr (congrArg₂ Invocation.mk tx start) stop
  exact ⟨prev, eq⟩

theorem binding (same : ∀ i, laneEnd (r.g i) (actual i) = finish r last i) :
    actual = lanes r last ∨ ∃ p, report r last actual = some p ∧ p.Valid := by
  cases found : report r last actual with
  | some p => exact .inr ⟨p, rfl, (report_sound r last actual found).1⟩
  | none =>
    left
    funext i j
    have endEq : prior (r.g i) (actual i) 3 = prior (r.g i) (lanes r last i) 3 := by
      unfold prior
      rw [List.take_of_length_le (by simp [laneFrames]), List.take_of_length_le (by simp [laneFrames])]
      exact same i
    obtain ⟨second, c⟩ := ends_step r last actual found i 2 endEq
    obtain ⟨first, b⟩ := ends_step r last actual found i 1 second
    obtain ⟨_, a⟩ := ends_step r last actual found i 0 first
    fin_cases j
    · exact a
    · exact b
    · exact c

end ProtogaLattice.Akita.K30.Change.Ledger

#audit_axioms ProtogaLattice.Akita.K30.Change.Ledger.effects
#audit_axioms ProtogaLattice.Akita.K30.Change.Ledger.message_width
#audit_axioms ProtogaLattice.Akita.K30.Change.Ledger.report_width
#audit_axioms ProtogaLattice.Akita.K30.Change.Ledger.report_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Ledger.report_sound
#audit_axioms ProtogaLattice.Akita.K30.Change.Ledger.binding
