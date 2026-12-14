import W22DirectReplay
import W22Body
import W24CellPrefixWords
import NightstreamFPrime.Spec.Compression.Akita.Extract.PresentGiven

/-! # Direct W22 replay on the public wire -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.DirectReplay

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita hiding scalar
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24.W24Link.PrefixLaw (K R scalar vector ReadMove)
open Fresh24.Early (game)
open Fresh24.Early.SixLane (prefixMoves)
open W22.BodyCodec (StageCell pack reader)
open Exec

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Fresh24.Factored.scan

noncomputable section

abbrev Replies := Fin 71 → R

def answer (i : Fin 71) (r : R) (j : ℕ) : K :=
  if i = 0 then vector 21 r (Fin.ofNat 21 j)
  else if i = 24 then vector 20 r (Fin.ofNat 20 j)
  else scalar r

def ofReplies (r : Replies) := ofAnswers (fun i => answer i (r i))

variable (f : File) (h : f.main.1.val = 22) (r : Replies)

def cells (h : f.main.1.val = 22) (r : Replies) (i : Fin 71) : Fin 4 → StageCell :=
  cellsFrom (stage f (ofReplies r) h i) 0

private theorem stages (i : Fin 71) :
    (i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 24 ∨ i = 25 ∨ i = 26 ∨ i = 48) ∨ i = 47 ∨
    (∃ g j, i = freshStage g j) ∨ (∃ j, i = mainStage j) := by
  by_cases first : 3 ≤ i.val ∧ i.val < 24
  · exact Or.inr <| Or.inr <| Or.inl ⟨0, ⟨i.val - 3, by change _ < 21; omega⟩,
      Fin.ext (by change _ = 3 + (i.val - 3); omega)⟩
  by_cases second : 27 ≤ i.val ∧ i.val < 47
  · exact Or.inr <| Or.inr <| Or.inl ⟨1, ⟨i.val - 27, by change _ < 20; omega⟩,
      Fin.ext (by change _ = 27 + (i.val - 27); omega)⟩
  by_cases last : 49 ≤ i.val
  · exact Or.inr <| Or.inr <| Or.inr ⟨⟨i.val - 49, by omega⟩,
      Fin.ext (by change _ = 49 + (i.val - 49); omega)⟩
  omega

private theorem noMessage (x : Draws) (i : Fin 71)
    (index : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 24 ∨ i = 25 ∨ i = 26 ∨ i = 48) :
    leading (stage f x h i) = [] := by
  rcases index with rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> rfl

private theorem stage_causal {y z : Fin 71 → ℕ → K} (i : Fin 71)
    (prev : ∀ j, j < i → y j = z j) :
    (cellsFrom (stage f (ofAnswers y) h i) 0 : Fin 4 → StageCell) =
      cellsFrom (stage f (ofAnswers z) h i) 0 := by
  rw [← cellsFrom_leading, ← cellsFrom_leading (stage f (ofAnswers z) h i)]
  apply congrArg (fun p => cellsFrom p 0)
  rcases stages i with empty | rfl | ⟨g, j, rfl⟩ | ⟨j, rfl⟩
  · rw [noMessage _ _ _ _ empty, noMessage _ _ _ _ empty]
  · rw [stage_named, stage_named]
    rfl
  · rw [stage_fresh, stage_fresh, fresh_causal f g j prev]
    rfl
  · rw [stage_main, stage_main, scalar_causal f h j prev]
    rfl

theorem cells_causal {r s : Replies} (i : Fin 71) (same : ∀ j, j < i → r j = s j) :
    cells f h r i = cells f h s i := by
  have prev : ∀ j, j < i → answer j (r j) = answer j (s j) :=
    fun j hj => congrArg (answer j) (same j hj)
  exact stage_causal f h i prev

def priorCells (h : f.main.1.val = 22) (i : Fin 71) (past : Fin i.val → R) :
    Fin 4 → StageCell :=
  let y := fun j : Fin 71 => if lt : j.val < i.val then answer j (past ⟨j.val, lt⟩) else 0
  cellsFrom (stage f (ofAnswers y) h i) 0

theorem priorCells_eq (i : Fin 71) :
    priorCells f h i (fun j => r (j.castLT (j.isLt.trans i.isLt))) = cells f h r i := by
  apply stage_causal
  intro j hj
  exact dite_eq_left hj

theorem cells_fresh (g : Fin 2) (i : Fin (width g)) :
    cells f h r (freshStage g i) 0 = cellFor ((batch f (ofReplies r) g).1 i) := by
  rw [cells, stage_fresh]
  rfl

theorem cells_named : cells f h r 47 0 = cellFor f.named := rfl

theorem cells_main (i : Fin 22) :
    cells f h r (mainStage i) 0 = cellFor ((scalarBatch f (ofReplies r) h).1 i) := by
  rw [cells, stage_main]
  rfl

private inductive Step (r : R) : List Move → Prop
  | draw {C : Type} (x : C) (read : ReadMove r (.draw x)) : Step r [.draw x]
  | send {M C : Type} (m : M) (x : C) (fits : Cell.Sendable K 33 3029804899 M m)
      (read : ReadMove r (.draw x)) : Step r [.recv m, .draw x]

private theorem scalar_read (a : R) : ReadMove a (.draw (scalar a)) := by
  let std : Fintype K := inferInstance
  intro finite _
  obtain rfl : finite = std := Subsingleton.elim _ _
  rfl

private theorem vector_read (n : ℕ) (a : R) : ReadMove a (.draw (vector n a)) := by
  let std : Fintype (Fin n → K) := inferInstance
  intro finite _
  obtain rfl : finite = std := Subsingleton.elim _ _
  rfl

attribute [local irreducible] scalar vector

theorem alpha_zero : (ofReplies r).alpha 0 = vector 21 (r 0) := by
  funext j
  change Fin 21 at j
  change vector 21 (r 0) (Fin.ofNat 21 j.val) = _
  rw [Fin.ofNat_eq_cast, Fin.cast_val_eq_self]

theorem alpha_one : (ofReplies r).alpha 1 = vector 20 (r 24) := by
  funext j
  change Fin 20 at j
  change vector 20 (r 24) (Fin.ofNat 20 j.val) = _
  rw [Fin.ofNat_eq_cast, Fin.cast_val_eq_self]

private theorem step (i : Fin 71) : Step (r i) (stage f (ofReplies r) h i) := by
  rcases stages i with (rfl|rfl|rfl|rfl|rfl|rfl|rfl) | rfl | ⟨g, j, rfl⟩ | ⟨j, rfl⟩
  · change Step _ [.draw ((ofReplies r).alpha 0)]
    rw [alpha_zero]
    exact .draw _ (vector_read _ _)
  · exact .draw (scalar (r 1)) (scalar_read _)
  · exact .draw (scalar (r 2)) (scalar_read _)
  · change Step _ [.draw ((ofReplies r).alpha 1)]
    rw [alpha_one]
    exact .draw _ (vector_read _ _)
  · exact .draw (scalar (r 25)) (scalar_read _)
  · exact .draw (scalar (r 26)) (scalar_read _)
  · exact .draw (scalar (r 48)) (scalar_read _)
  · rw [stage_named]
    exact .send _ _ (Fresh24.Factored.named_fits _) (scalar_read _)
  · rw [stage_fresh]
    refine .send _ _ ((Page.sends (E := K) (width := 33) (cap := 3029804899)
      (by decide)).vector _ _ (by decide)) ?_
    have bound : (freshStage g j).val ≠ 0 ∧ (freshStage g j).val ≠ 24 := by
      fin_cases g
      · have hj : j.val < 21 := j.isLt
        change 3 + j.val ≠ 0 ∧ 3 + j.val ≠ 24
        omega
      · change 27 + j.val ≠ 0 ∧ 27 + j.val ≠ 24
        omega
    change ReadMove _ (.draw (answer (freshStage g j) _ 0))
    rw [answer, ite_eq_right (fun e => bound.1 (congrArg Fin.val e)),
      ite_eq_right (fun e => bound.2 (congrArg Fin.val e))]
    exact scalar_read _
  · rw [stage_main]
    refine .send _ _ ((Page.sends (E := K) (width := 33) (cap := 3029804899)
      (by decide)).vector _ _ (by decide)) ?_
    change ReadMove _ (.draw (answer (mainStage j) _ 0))
    have val : (mainStage j).val = 49 + j.val := rfl
    have zero : mainStage j ≠ 0 := by omega
    have other : mainStage j ≠ 24 := by omega
    rw [answer, ite_eq_right zero, ite_eq_right other]
    exact @scalar_read (r (mainStage j))

private theorem packs_steps {n : ℕ} {rs : Fin n → R} {s : Fin n → List Move}
    (steps : ∀ i, Step (rs i) (s i)) :
    Packs K 33 3029804899 4 (List.ofFn s).flatten 0 := by
  induction n with
  | zero => rw [List.ofFn_zero, List.flatten_nil]; trivial
  | succ n ih =>
    rw [List.ofFn_succ, List.flatten_cons]
    have tail := ih (rs := fun i => rs i.succ) (s := fun i => s i.succ) (fun i => steps i.succ)
    generalize hx : s 0 = x
    have first := steps 0
    rw [hx] at first
    cases first with
    | draw => exact tail
    | send _ _ fit => exact ⟨by decide, fit, tail⟩

abbrev View := W22.Coord → Replay.CodeSlot K

section Read

variable {Wire : Type} (read : Reader Wire)

private def Realized (g : Game Bool) (w : Wire) (i : ℕ) (xs : List (View × Wire))
    (path : List Move) :=
  Samples View g path (xs.map Prod.fst) ∧ pathOf read g w i xs = path

private theorem realize_draw {C : Type} {x : C} {a : R} {g : Game Bool}
    {path : List Move} {w v : Wire} {i : ℕ} {xs : List (View × Wire)}
    (run : g.Runs (.draw x :: path) true) (sampled : ReadMove a (.draw x))
    (rest : ∀ next : Game Bool, next.Runs path true → Realized read next v 0 xs path) :
    Realized read g w i ((view a, v) :: xs) (.draw x :: path) := by
  cases g with
  | pure | recv => exact run.elim
  | draw D bad next =>
    obtain ⟨same, run⟩ := run
    obtain rfl := same.symm
    have eq : sample View D (view a) = x := sampled
    obtain ⟨samples, presents⟩ := rest (next x) run
    refine ⟨⟨rfl, eq, samples⟩, ?_⟩
    rw [pathOf, eq, presents]

private theorem realize {n : ℕ} {rs : Fin n → R} {s : Fin n → List Move} (w : ℕ → Wire)
    (steps : ∀ i, Step (rs i) (s i))
    (body : ∀ (i : Fin n) (M : Type) [Nonempty M], read.message M (w i) 0 =
      (cellsFrom (s i) 0 (0 : Fin 4) : StageCell).message M)
    (g : Game Bool) (run : g.Runs (List.ofFn s).flatten true) :
    Realized read g (w 0) 0 (List.ofFn fun i => (view (rs i), w (i.val + 1)))
      (List.ofFn s).flatten := by
  induction n generalizing w g with
  | zero =>
    simp only [List.ofFn_zero, List.flatten_nil] at run ⊢
    cases g with
    | pure => exact ⟨trivial, rfl⟩
    | recv | draw => exact run.elim
  | succ n ih =>
    have tail := ih (rs := fun i => rs i.succ) (s := fun i => s i.succ) (fun j => w (j+1))
      (fun i => steps i.succ) (fun i => body i.succ)
    have first := steps 0
    have msg := body 0
    rw [List.ofFn_succ, List.flatten_cons] at run
    rw [List.ofFn_succ, List.ofFn_succ (f := s), List.flatten_cons]
    generalize s 0 = x at first msg run ⊢
    cases first with
    | draw _ ok => exact realize_draw read run ok tail
    | send m x fits ok =>
      cases g with
      | pure | draw => exact run.elim
      | recv M next =>
        obtain ⟨same, run⟩ := run
        obtain rfl := same.symm
        have eq : read.message M (w 0) 0 = m := (msg M).trans (cellFor_message fits)
        obtain ⟨samples, presents⟩ := realize_draw read (w := w 0) (i := 1) run ok tail
        refine ⟨⟨rfl, samples⟩, ?_⟩
        simp only [List.cons_append, List.nil_append, pathOf, eq]
        exact congrArg _ presents

end Read

private theorem moves {Wire : Type} {n : ℕ} (p : Prefix Wire R n)
    (replies : ∀ i : Fin 71, p.reply i = some (r i)) :
    prefixMoves 71 p = List.ofFn fun i => (view (r i), p.wire (i.val + 1)) := by
  refine List.ext_getElem? fun i => ?_
  rw [prefixMoves, List.getElem?_map, List.getElem?_take, List.getElem?_ofFn]
  by_cases hi : i < 71
  · have found := replies ⟨i, hi⟩
    unfold Prefix.reply at found
    obtain ⟨m, at_i, eq⟩ := Option.map_eq_some_iff.mp found
    rw [ite_eq_left hi, dite_eq_left hi, Prefix.wire, at_i, ← eq]
    rfl
  · rw [ite_eq_right hi, dite_eq_right hi]
    rfl

variable (d : Setup) (a : Seed) (o : Outputs)

abbrev DirectWire (d : Setup) (a : Seed) :=
  W22.Public.Wire ((registry d).direct a) W22.BodyCodec.width

def directFormat (d : Setup) (a : Seed) :=
  W22.Public.format ((registry d).direct a) ((registry d).shape a) reader

theorem packs : Packs K 33 3029804899 4 (transcript d a o f (ofReplies r) h).path 0 := by
  rw [path_stages]
  exact packs_steps (step f h r)

theorem presents (d : Setup) (a : Seed) (o : Outputs) (f : File) (h : f.main.1.val = 22)
    (r : Replies) (p : W22.Path K (DirectWire d a))
    (ok : verify d a o f (ofReplies r) h = true)
    (replies : ∀ i : Fin 71, p.reply i = some (r i))
    (bodies : ∀ i : Fin 71, ∃ nonce, (p.wire i).2.body = pack ⟨cells f h r i, nonce⟩) :
    let t := transcript d a o f (ofReplies r) h
    let g := game (W22.Early.publicGame (descriptor d a o f) t.point f.witnessValue)
    Samples View g t.path ((prefixMoves 71 p).map Prod.fst) ∧
      Presents (directFormat d a).read (p.wire 0) (prefixMoves 71 p) t.path g := by
  have run := W22.Early.Data.runs _ (checked d a o f (ofReplies r) h ok)
  dsimp only
  rw [moves r p replies, path_stages]
  rw [path_stages] at run
  refine realize (directFormat d a).read p.wire (step f h r) ?_ _ run
  intro i M _
  obtain ⟨nonce, eq⟩ := bodies i
  change reader.message M (p.wire i).2.body 0 = _
  rw [eq]
  exact W22.BodyCodec.message_pack _ M 0

theorem presentedPrefix (d : Setup) (a : Seed) (o : Outputs) (f : File) (h : f.main.1.val = 22)
    (r : Replies) (p : W22.Path K (DirectWire d a))
    (ok : verify d a o f (ofReplies r) h = true)
    (replies : ∀ i : Fin 71, p.reply i = some (r i))
    (signals : (p.wire 0).1 = W22.Public.words ((registry d).direct a) (output d a o) (input d a f))
    (value : (p.wire 71).2.value = f.witnessValue)
    (place : (p.wire 71).2.point = (ofReplies r).main)
    (bodies : ∀ i : Fin 71, ∃ nonce, (p.wire i).2.body = pack ⟨cells f h r i, nonce⟩) :
    W22.Early.PresentedPrefix (directFormat d a).read (directFormat d a).registered
      (directFormat d a).value (directFormat d a).point p := by
  have reg : (directFormat d a).registered (p.wire 0) = descriptor d a o f := by
    change W22.Early.ofSignals _ (p.wire 0).1 = _
    rw [signals]
    exact W22.Public.describe _ _ _
  unfold W22.Early.PresentedPrefix
  rw [reg, show (directFormat d a).value (p.wire 71) 0 = f.witnessValue from value]
  exact ⟨transcript d a o f (ofReplies r) h, checked d a o f (ofReplies r) h ok,
    (congrArg List.ofFn place).trans (point d a o f (ofReplies r) h).symm,
    (presents d a o f h r p ok replies bodies).2⟩

end
end ProtogaLattice.Akita.Automatic.Authorized.DirectReplay
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.cells_causal
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.priorCells_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.cells_fresh
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.cells_named
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.cells_main
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.alpha_zero
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.alpha_one
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.packs
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.presents
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.DirectReplay.presentedPrefix
