suite() {
  printf '| %s | Result |\n|---|---|\n' "$1" >> "${GITHUB_STEP_SUMMARY:-/dev/null}" || true
}

check() {
  local name=$1 status=0 result=Passed
  shift
  "$@" || status=$?
  if (( status )); then
    result=Failed
    printf '::error title=%s::Exit code %d\n' "$name" "$status"
  fi
  printf '| %s | %s |\n' "$name" "$result" >> "${GITHUB_STEP_SUMMARY:-/dev/null}" || true
  return "$status"
}
