#!/usr/bin/env bash
# Static gates for the ProtogaLattice Lean package. Every check is a hard failure.
# Adapted from SuperNeo's formal/nightstream-fprime/scripts/check-boundaries.sh.
# Portable: runs under bash 3.2 (macOS /bin/bash) with BSD or GNU tools; no associative arrays.
set -eu
set -o pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
status=0
fail() { echo "[check] $1" >&2; status=1; }

python3 scripts/key30_bytes.py --check || fail "registered verifier key differs from key30.vk"
python3 scripts/opening_rows.py --check || fail "a pinned opening row differs from vectors/opening_rows"

build_inputs="$(find scripts -type f \( -name '*.py' -o -name '*.sh' \) ! -path scripts/check.sh)"
if grep -nHE 'SUPERNEO_FORMAL|SuperNeo-deprecated|akita-fresh-superneo|akita-schedule-checks[.]patch|pgl-memory-run|akita296|AkitaModel|check_fresh_akita' \
    $build_inputs lakefile.toml lake-manifest.json ../.github/workflows/lean.yml; then
  fail "retired build input"
fi

LIB=ProtogaLattice
STAGE=PGLToMathlib
FILES="$( { find "$LIB" "$STAGE" tests -name '*.lean'; echo "$LIB.lean"; echo "$STAGE.lean"; } | sort )"
LIB_FILES="$( { find "$LIB" "$STAGE" -name '*.lean'; echo "$LIB.lean"; echo "$STAGE.lean"; } | sort )"
LEAN_SOURCES="$( { printf '%s\n' "$FILES" PieceCheck.lean; find scripts comparator/Trusted comparator/Solution -name '*.lean' -type f; } | sort -u )"

# Module names imported by a Lean file (comments stripped; several imports per line allowed).
imports_of() {
  sed -e 's/--.*//' "$1" \
    | grep -E '^[[:space:]]*((public|meta|private)[[:space:]]+)*import[[:space:]]' \
    | tr -s ' \t' '\n\n' \
    | grep -E '^[A-Za-z_][A-Za-z0-9_.]*$' \
    | grep -vxE 'import|public|meta|private|all' || true
}

# 1. Proof escape hatches, anywhere in the package (comments included: fail closed). The one
#    exception is tests/Meta/AuditNegative.lean, whose fixtures exercise the rejections of
#    #audit_axioms: its lines ending in the marker below are exempt, and no module may import it.
FIXTURE=tests/Meta/AuditNegative.lean
MARK='-- audit-negative fixture'
banned() {
  printf '%s\n' "$LEAN_SOURCES" | xargs grep -HnE "$@" | grep -vE "^$FIXTURE:[0-9]+:.*$MARK\$" || true
}
hits="$(banned -w 'sorry[A-Za-z_]*|admit|native_decide|ofReduceBool|unsafe[A-Za-z_]*|implemented_by|extern|skipKernelTC')"
if [ -n "$hits" ]; then
  printf '%s\n' "$hits"
  fail "sorry / admit / native_decide / ofReduceBool / unsafe / implemented_by / extern / skipKernelTC"
fi
hits="$(banned '^[[:space:]]*(@\[[^]]*\][[:space:]]*)?((private|protected|noncomputable|partial|nonrec|scoped|local)[[:space:]]+)*axiom([[:space:]]|$)')"
if [ -n "$hits" ]; then
  printf '%s\n' "$hits"
  fail "axiom declaration"
fi
for f in $LEAN_SOURCES; do
  if imports_of "$f" | grep -Eq '^(tests\.Meta\.AuditNegative$|Challenge(\.|$))'; then
    fail "$f imports a negative-test or comparator challenge fixture"
  fi
done

# 2. Files below 1500 lines.
if ! printf '%s\n' "$FILES" | xargs wc -l \
    | awk '$2 != "total" && $1 >= 1500 { print; bad = 1 } END { exit bad ? 1 : 0 }'; then
  fail "file at or above 1500 lines"
fi

# 3. Explicit roots only, and every library sets autoImplicit = relaxedAutoImplicit = false.
if grep -n 'globs' lakefile.toml; then
  fail "lakefile must use explicit roots, not globs"
fi
libs="$(grep -c '^\[\[lean_lib\]\]' lakefile.toml || true)"
strict="$(grep -c 'autoImplicit = false, relaxedAutoImplicit = false' lakefile.toml || true)"
if [ "$libs" != "$strict" ]; then
  fail "every lean_lib must set autoImplicit = false, relaxedAutoImplicit = false"
fi

for f in $(find "$LIB" -name '*.lean' | sort); do
  component="${f#"$LIB/"}"
  component="${component%%[./]*}"
  for imp in $(imports_of "$f"); do
    case "$imp" in
      "$LIB") fail "$f imports the root aggregator $LIB" ;;
      tests|tests.*) fail "$f imports the test library $imp" ;;
      "$LIB".*)
        if [ ! -f "${imp//./\/}.lean" ]; then
          fail "$f imports missing module $imp"
        fi
        case "$imp" in
          "$LIB".Claims|"$LIB".Claims.*)
            [ "$component" = Claims ] || fail "$f imports the public claims through $imp" ;;
          "$LIB".Implementation|"$LIB".Implementation.Export|"$LIB".Implementation.Export.*)
            case "$f" in
              "$LIB"/Claims/*|"$LIB"/Claims.lean|"$LIB"/Implementation.lean) ;;
              "$LIB"/Implementation/Export/*) ;;
              *) fail "$f imports a vector emitter through $imp" ;;
            esac ;;
        esac ;;
    esac
  done
done
for f in $( { find "$STAGE" -name '*.lean'; echo "$STAGE.lean"; } | sort ); do
  for imp in $(imports_of "$f"); do
    case "$imp" in
      Mathlib|Mathlib.*|"$STAGE"|"$STAGE".*) ;;
      *) fail "$f imports $imp; $STAGE imports Mathlib and $STAGE only" ;;
    esac
  done
done

# 5. Every module is reachable from a lakefile root; an unimported file is never checked.
roots="$(awk '/^[[:space:]]*roots?[[:space:]]*=/ { print; if ($0 ~ /\[/ && $0 !~ /\]/) inr = 1; next }
  inr { print; if ($0 ~ /\]/) inr = 0 }' lakefile.toml | grep -oE '"[A-Za-z0-9_.]+"' | tr -d '"')"
# Here-strings, not `printf | head` or `printf | grep -q`: with pipefail, the reader's early exit
# kills printf with SIGPIPE once the queue outgrows the pipe buffer (as in check 6 below).
seen=""
queue="$roots"
while [ -n "$queue" ]; do
  mod="$(head -n 1 <<< "$queue")"
  queue="$(tail -n +2 <<< "$queue" | sed '/^$/d')"
  [ -n "$mod" ] || continue
  if grep -qxF "$mod" <<< "$seen"; then continue; fi
  seen="$seen
$mod"
  file="$(printf '%s' "$mod" | tr . /).lean"
  [ -f "$file" ] || continue
  queue="$queue
$(imports_of "$file")"
done
for f in $FILES; do
  mod="$(printf '%s' "${f%.lean}" | tr / .)"
  if ! grep -qxF "$mod" <<< "$seen"; then
    fail "unreachable Lean module: $f"
  fi
done

# 6. Every theorem of the library has an #audit_axioms line in tests/ that spells its full name,
#    which #audit_axioms checks against the declaration the line resolves to. The full name is the
#    declared name under the enclosing namespaces; scopes are tracked outside block comments, and
#    theorems are found on every line, so a tracking slip yields a wrong name and fails closed.
library_theorems() {
  printf '%s\n' "$FILES" | grep -vxF "$FIXTURE" | xargs awk '
    FNR == 1 { n = 0; depth = 0 }
    {
      t = $0; opens = gsub(/\/-/, "", t)
      t = $0; closes = gsub(/-\//, "", t)
      outside = depth == 0
      depth += opens - closes
      if (!outside) next
      if (match($0, /^[[:space:]]*(@\[[^]]*\][[:space:]]*)?((private|protected|noncomputable)[[:space:]]+)*(theorem|lemma)[[:space:]]+/)) {
        modifiers = substr($0, RSTART, RLENGTH)
        name = substr($0, RSTART + RLENGTH); sub(/[[:space:]].*/, "", name)
        if (sub(/^_root_\./, "", name) == 0)
          for (i = n; i >= 1; i--) if (scope[i] != "") name = scope[i] "." name
        if (modifiers ~ /(^|[[:space:]])private[[:space:]]/) {
          mod = FILENAME; sub(/\.lean$/, "", mod); gsub(/\//, ".", mod)
          name = name " private_in " mod
        }
        print name
      }
      line = $0; sub(/--.*/, "", line); $0 = line
      if ($1 == "namespace") scope[++n] = $2
      else if ($1 == "section" || $1 == "mutual" || ($2 == "section" && ($1 == "noncomputable" || $1 == "public"))) scope[++n] = ""
      else if ($1 == "end" && n > 0) n--
    }'
}
# A set difference, not `printf | grep -q`: with pipefail, grep -q's early exit makes printf die
# of SIGPIPE once the list outgrows the pipe buffer, and a present name then reads as missing.
audited="$(find tests -name '*.lean' -exec awk '/^#audit_axioms / { if ($3 == "private_in") print $2, $3, $4; else print $2 }' {} + | sort -u)"
while IFS= read -r name; do
  fail "theorem $name has no #audit_axioms line in tests/"
done < <(comm -23 <(library_theorems | sort -u) <(printf '%s\n' "$audited"))

# 7. Every module has a `# Title` docstring, and MODULES.md lists them all, current.
if ! python3 scripts/module_index.py --check >/dev/null; then
  python3 scripts/module_index.py --check || true
  fail "MODULES.md is stale or a module lacks a # Title docstring"
fi

# 8. SPEC.md's pins carry STATUS.md's fingerprints, and its parameters table is v1.json's, current.
if ! python3 scripts/spec.py >/dev/null; then
  python3 scripts/spec.py || true
  fail "SPEC.md cites a target without its current fingerprint, or its parameters table is stale"
fi

if [ "$status" -eq 0 ]; then echo "[check] all checks passed"; fi
exit "$status"
