import tests.Research.CycloRefresh.Suffix
import ProtogaLattice.Spec.IVC.Scheme.Construction2

/-! # Reverse induction through a single sequence of refreshes -/

namespace ProtogaLattice.Research.CycloRefresh
open ProtogaLattice.Protocols.IVC

set_option maxRecDepth 8000
noncomputable section
variable {T : Types} {m κ : ℕ} (S : Scheme T) (rel : Relations T)
  (A : Matrix (Fin κ) (Fin m) R)

abbrev Row (T : Types) := T.Fresh × T.FreshWitness

def rowsOK : T.State → List (Row T) → T.State → Prop
  | z, [], target => z = target
  | z, (u, w) :: rest, target =>
    rel.fresh u w ∧ (rel.read w).1.zi = z ∧ rowsOK (rel.read w).2.zNext rest target

def witnesses (rows : List (Row T)) := rows.map fun row => (rel.read row.2).1.witness

theorem rows_append {x y z : T.State} {left right : List (Row T)}
    (hl : rowsOK rel x left y) (hr : rowsOK rel y right z) :
    rowsOK rel x (left ++ right) z := by
  induction left generalizing x with
  | nil => cases (show x = y from hl); exact hr
  | cons row rest ih =>
    obtain ⟨u, w⟩ := row
    exact ⟨hl.1, hl.2.1, ih hl.2.2⟩

theorem rows_sound (sound : S.CircuitSound rel) {x y : T.State} {rows : List (Row T)}
    (ok : rowsOK rel x rows y) :
    S.ValidRun x (witnesses rel rows) ∧ (witnesses rel rows).foldl S.step x = y := by
  induction rows generalizing x with
  | nil => exact ⟨trivial, ok⟩
  | cons row rest ih =>
    obtain ⟨u, w⟩ := row
    obtain ⟨fresh, start, tail⟩ := ok
    subst x
    have step := (sound u w fresh).1
    rw [step.2.1] at tail
    exact ⟨⟨step.1, (ih tail).1⟩, (ih tail).2⟩

structure Header (T : Types) (κ : ℕ) where
  root : T.State
  tip : T.State
  epoch : ℕ
  acc : Vec κ
  hard : Vec κ
  receipt : T.Digest

structure Cursor (T : Types) (m κ : ℕ) where
  head : Header T κ
  opening : Vec m

def Cursor.read (c : Cursor T m κ) := readHard ((3 : R) • c.opening)

structure Packet (T : Types) (m κ : ℕ) where
  parent : Header T κ
  digits : Digits m κ
  rows : List (Row T)

def Packet.previous (p : Packet T m κ) : Cursor T m κ := ⟨p.parent, p.digits.opening⟩

structure Reset (T : Types) (m κ : ℕ) where
  parent : Header T κ
  batch : Batch m κ
  lights : List (Row T)
  pending : Vec m → Row T

structure Reader (T : Types) (m κ : ℕ) where
  first : Header T κ → Vec m → List (Row T)
  step : Header T κ → Vec m → Reset T m κ
  original : ℕ → Coins
  alternate : ℕ → Coins

variable (registered : Header T κ → Vec m → Prop) (z₀ : T.State)
  (reader : Reader T m κ)

def Ready (j : ℕ) (c : Cursor T m κ) : Prop :=
  c.head.root = z₀ ∧ c.head.epoch = j ∧ Opens A c.head.acc c.head.hard c.opening ∧
  registered c.head c.read

def Reader.packet (c : Cursor T m κ) : Packet T m κ :=
  let s := reader.step c.head c.read
  let x := reader.original (c.head.epoch - 1)
  let y := reader.alternate (c.head.epoch - 1)
  ⟨s.parent, (s.batch.fork c.opening).digits x y c.opening,
    s.lights ++ [s.pending ((s.batch.fork c.opening).column x y c.opening 0)]⟩

def Reader.Distinct (r : ℕ) : Prop :=
  ∀ j, j < r → ∀ i, reader.original j i ∈ C ∧ reader.alternate j i ∈ C ∧
    reader.alternate j i ≠ reader.original j i

def Reset.Checks (s : Reset T m κ) (x y : Coins) (c : Cursor T m κ) :=
  s.batch.Checks A x y c.opening c.head.acc c.head.hard ∧
  (∀ i, N.vecNorm ((s.batch.fork c.opening).column x y c.opening i) ≤ 1) ∧
  (s.batch.fork c.opening).ResidualLink s.parent.acc s.parent.hard

def LocalOK : ℕ → Cursor T m κ → Prop
  | 0, c =>
    let rows := reader.first c.head c.read
    rows.length = 65 ∧ rowsOK rel c.head.root rows c.head.tip
  | _ + 1, c =>
    let p := reader.packet c
    p.parent.root = c.head.root ∧ p.parent.epoch + 1 = c.head.epoch ∧
    (reader.step c.head c.read).Checks A (reader.original (c.head.epoch - 1))
      (reader.alternate (c.head.epoch - 1)) c ∧
    registered p.parent p.digits.low ∧
    p.rows.length = 64 ∧ rowsOK rel p.parent.tip p.rows c.head.tip

theorem previous_ready {r j : ℕ} {c : Cursor T m κ}
    (distinct : reader.Distinct r) (le : j + 1 ≤ r)
    (ready : Ready A registered z₀ (j + 1) c)
    (ok : LocalOK rel A registered reader (j + 1) c) :
    Ready A registered z₀ j (reader.packet c).previous := by
  let p := reader.packet c
  have al := ok.2.2.1
  have lt : c.head.epoch - 1 < r := by rw [ready.2.1]; omega
  let b := (reader.step c.head c.read).batch
  have aligned := b.align A _ _ c.opening ready.2.2.1 al.1
  have checked := ((b.fork c.opening).decode A _ _ _
    ready.2.2.1.1 aligned (distinct _ lt) al.2.1 al.2.2).2
  obtain ⟨op, low⟩ := p.digits.recompose A _ _ checked
  refine ⟨ok.1.trans ready.1, Nat.succ.inj (ok.2.1.trans ready.2.1), op, ?_⟩
  change registered p.parent (readHard ((3 : R) • p.digits.opening))
  rw [low]
  exact ok.2.2.2.1

inductive Reached (r : ℕ) (start : Cursor T m κ) : ℕ → Cursor T m κ → Prop
  | root : Reached r start r start
  | prev {i c} : Reached r start (i + 1) c → Reached r start i (reader.packet c).previous

theorem Reached.le {r i : ℕ} {start c : Cursor T m κ}
    (h : Reached reader r start i c) : i ≤ r := by
  induction h with
  | root => exact le_rfl
  | prev _ ih => exact le_trans (Nat.le_succ _) ih

def gather : ℕ → Cursor T m κ → List (Row T) → List (Row T)
  | 0, c, suffix => reader.first c.head c.read ++ suffix
  | j + 1, c, suffix =>
    let p := reader.packet c
    gather j p.previous (p.rows ++ suffix)

theorem gather_sound {r : ℕ} {start : Cursor T m κ}
    (distinct : reader.Distinct r)
    (checks : ∀ i c, Reached reader r start i c → Ready A registered z₀ i c →
      LocalOK rel A registered reader i c)
    {i : ℕ} {c : Cursor T m κ} (reached : Reached reader r start i c)
    (ready : Ready A registered z₀ i c)
    {suffix : List (Row T)} {target : T.State} (tail : rowsOK rel c.head.tip suffix target) :
    let rows := gather reader i c suffix
    rows.length = 65 + 64 * i + suffix.length ∧ rowsOK rel z₀ rows target := by
  induction i generalizing c suffix with
  | zero =>
    have ok := checks _ _ reached ready
    refine ⟨by rw [gather, List.length_append, ok.1], ?_⟩
    have h := ok.2
    rw [ready.1] at h
    exact rows_append rel h tail
  | succ j ih =>
    have ok := checks _ _ reached ready
    have parent := previous_ready rel A registered z₀ reader distinct (Reached.le reader reached) ready ok
    have result := ih (.prev reached) parent (rows_append rel ok.2.2.2.2.2 tail)
    refine ⟨?_, result.2⟩
    rw [gather, result.1, List.length_append, ok.2.2.2.2.1]
    omega

end
end ProtogaLattice.Research.CycloRefresh
