import ProtogaLattice.Implementation.Compression.Akita.Terminal.Pool.Simulation
import Mathlib.Data.Fin.Tuple.Basic
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.Replay
import ProtogaLattice.Proofs.Security.Oracle.RetryBins

/-!
# Terminal continuations indexed by one reference permutation and the five challenge symbols
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalForkFamily

attribute [local irreducible] AkitaTerminalPoolFields.tape AkitaTerminalPool.decodeRing AkitaSharedPool.symbols AkitaTerminalWorldMap.retarget

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolFields AkitaTerminalPoolUniform
  AkitaTerminalPoolGrinding AkitaTerminalWorldMap AkitaSharedPool Finset

abbrev GoodWorld (h : History) (x : State) :=
  {q : World // Accepts h x workPasses (fun m => (group.decodePool AkitaTerminalPool.count m.toList).isSome = true) q}

def raw {h : History} {x : State} (w : GoodWorld h x) : Good :=
  ⟨message (tape w.val x),w.property.2.2.2⟩

def tuple {h : History} {x : State} (w : GoodWorld h x) : Tuple := symbols group AkitaTerminalPool.count (raw w)

theorem tuple_iff {h : History} {x : State} (w : GoodWorld h x) (t : Tuple) :
    tuple w=t ↔ Target t (raw w).val :=
  (symbols_eq _ _ _ _).trans (reads _ _).symm

def submitted {h : History} {x : State} (w : GoodWorld h x) : AkitaTerminalWorldMap.Fiber h x (tuple w) :=
  ⟨w.val,w.property.1,w.property.2.1,w.property.2.2.1,(tuple_iff w _).mp rfl⟩

def forget {h : History} {x : State} {t : Tuple} (w : AkitaTerminalWorldMap.Fiber h x t) : GoodWorld h x :=
  ⟨w.val,w.property.1,w.property.2.1,w.property.2.2.1,
    Option.isSome_of_eq_some ((reads _ t).mp w.property.2.2.2)⟩

set_option maxRecDepth 8192 in
theorem forget_tuple {h : History} {x : State} (t : Tuple) (w : AkitaTerminalWorldMap.Fiber h x t) :
    tuple (forget w) = t := by
  apply (tuple_iff (forget w) t).mpr
  change Target t (message (tape w.val x))
  exact w.property.2.2.2

abbrev Reference (h : History) (x : State) (base : Tuple) := AkitaTerminalWorldMap.Fiber h x base

theorem forget_submitted {h : History} {x : State} (w : GoodWorld h x) : forget (submitted w)=w := by
  cases w; rfl

def expand (h : History) (x : State) (base : Tuple) (pair : Tuple × Reference h x base) : GoodWorld h x :=
  forget (retarget h x base pair.1 pair.2)

def collapse (h : History) (x : State) (base : Tuple) (w : GoodWorld h x) : Tuple × Reference h x base :=
  ⟨tuple w,(retarget h x base (tuple w)).symm (submitted w)⟩

set_option maxRecDepth 8192 in
theorem restored (h : History) (x : State) (base : Tuple) (w : GoodWorld h x) :
    expand h x base (collapse h x base w) = w := by
  change forget ((retarget h x base (tuple w)) ((retarget h x base (tuple w)).symm (submitted w)))=w
  rw [Equiv.apply_symm_apply]
  exact forget_submitted w

theorem expand_injective (h : History) (x : State) (base : Tuple) : Function.Injective (expand h x base) := by
  rintro ⟨a,v⟩ ⟨b,w⟩ same
  have ta := forget_tuple a (retarget h x base a v)
  have tb := forget_tuple b (retarget h x base b w)
  have eqn : a=b := ta.symm.trans ((congrArg tuple same).trans tb)
  subst b
  have eqs : retarget h x base a v = retarget h x base a w :=
    Subtype.ext (congrArg (fun q : GoodWorld h x => q.val) same)
  exact congrArg (fun r => (a,r)) ((retarget h x base a).injective eqs)

def family (h : History) (x : State) (base : Tuple) : (Tuple × Reference h x base) ≃ GoodWorld h x where
  toFun := expand h x base
  invFun := collapse h x base
  left_inv _ := expand_injective h x base (restored _ _ _ _)
  right_inv := restored h x base

abbrev Bin (h : History) (x : State) (base : Tuple) := Reference h x base × (Fin 4 → Choice)

def coordinates (h : History) (x : State) (base : Tuple) (i : Fin 5) :
    (Bin h x base × Choice) ≃ GoodWorld h x :=
  (Equiv.prodAssoc _ _ _).trans ((Equiv.prodComm _ _).trans ((Equiv.prodCongr
    ((Equiv.prodComm _ _).trans ((Fin.insertNthEquiv (fun _ : Fin 5 => Choice) i).trans asVector))
    (Equiv.refl _)).trans (family h x base)))

def proposal (i : Fin 5) (rest : Fin 4 → Choice) (c : Choice) : Tuple :=
  Vector.ofFn (i.insertNth (α := fun _ => Choice) c rest)

set_option maxRecDepth 8192 in
theorem coordinate_tuple (h : History) (x : State) (base : Tuple) (i : Fin 5) (b : Bin h x base) (c : Choice) :
    tuple (coordinates h x base i (b,c)) = proposal i b.2 c :=
  forget_tuple _ _

theorem coordinate_values (h : History) (x : State) (base : Tuple) (i : Fin 5) (b : Bin h x base) (c : Choice) :
    (tuple (coordinates h x base i (b,c))).get i = c ∧
      ∀ j, (tuple (coordinates h x base i (b,c))).get (i.succAbove j) = b.2 j := by
  rw [coordinate_tuple]
  have read (j : Fin 5) : (proposal i b.2 c).get j = i.insertNth (α := fun _ => Choice) c b.2 j := by
    change (Vector.ofFn (i.insertNth (α := fun _ => Choice) c b.2))[j.val] = _
    exact Vector.getElem_ofFn ..
  simp only [read,Fin.insertNth_apply_same,Fin.insertNth_apply_succAbove,implies_true,and_self]

theorem coordinate_reader (h : History) (x : State) (base : Tuple) (i : Fin 5) (b : Bin h x base) (c : Choice) :
    let w := coordinates h x base i (b,c)
    AkitaTerminalPoolReplay.reader w.val (fun s => List.ofFn s.1) x = some ((proposal i b.2 c).map ring) := by
  let w := coordinates h x base i (b,c)
  have pass : (work (tape w.val x))[0].toNat%8 = 0 := w.property.2.2.1
  change AkitaTerminalPoolReplay.reader w.val _ x = _
  rw [AkitaTerminalPoolReplay.ideal,ite_eq_left pass]
  exact (tuple_iff w _).mp (coordinate_tuple ..)

theorem thin (h : History) (x : State) (base : Tuple) (i : Fin 5) (accept : GoodWorld h x → Prop) (k : ℕ) :
    alphabet.card * Nat.card {w // RoK.RetryBins.Sparse (coordinates h x base i) accept k w} ≤
      k * Nat.card (GoodWorld h x) := by
  classical
  have K : alphabet.card = Fintype.card Choice := alphabet_card.trans Nat.card_eq_fintype_card
  rw [K]
  exact RoK.RetryBins.sparse_count (coordinates h x base i) accept k

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalForkFamily
