## Release X.Y.Z

Merging this PR (with "Create a merge commit") releases X.Y.Z (ADR-0009). Tick each item or write why it is waived.

### Pre-release checks
- [ ] Fast suite and heavy tests (`gpu`, `models`, `media`, `slow`) pass on the dev machine; CI green on Ubuntu and Windows
- [ ] `tools/eval`: no metric below the accepted baseline
- [ ] `invariant-reviewer` over `<last tag>..dev` and a full `docs-sync` audit
- [ ] Model pack compatibility checked (`SUPPORTED_PACK`; a changed embedding model makes the release breaking)
- [ ] DB schema changes have tested migrations (`db-migration` skill)
- [ ] No `WIP`, `fixup!` or `squash!` commits since the last tag
- [ ] „Co nowego” (`src/ard/ui/whats_new/X.Y.Z.md`) approved

### Test installers (`release-preview` artifacts)
- [ ] Linux: AppImage starts on the dev machine and on the oldest supported distribution; `ard selftest` passes
- [ ] Windows VM: install without a UAC prompt, start from the Start menu, `ard-cli.exe selftest`, uninstall keeps user data
- [ ] Client laptop GPU checklist (from M8)
- [ ] Upgrade and rollback test (from the second release on)
