# Cross-platform integrity policy

Git checks out ordinary text with LF on every operating system. Frozen research
assets listed in `.gitattributes` retain their committed byte representation.
Their `-text` rule takes precedence over `core.autocrlf` and `core.eol`. Files
frozen with CRLF also declare those line endings valid for `git diff --check`.
Preserve the bytes in editors and packaging tools, including the final newline.

Freeze new assets by recording the digest of the actual bytes, adding an exact
path rule before staging, and verifying that the staged blob and a fresh
checkout match that digest. For an existing freeze, use the published digest to
identify the original representation. Verify with raw reads such as
`Path.read_bytes()` and SHA-256. Treat a digest mismatch as an integrity failure.
Existing pins remain authoritative. `tests/frozen-assets.sha256` repeats the
recovered pins to exercise every identified repository asset in the offline suite.

To verify the recovery patch itself, start with `git clone --no-checkout`.
Populate that clone's index with `git read-tree HEAD`, apply the patch with
`git apply --cached --whitespace=error`, then materialize the indexed files
with `git checkout-index --all`. Git can reuse files from an earlier checkout
when the index still caches their file metadata. Starting with an empty worktree
makes Git write each file using the new attributes.

The default pytest run exercises engineering behavior and the tracked pins.
`pytest -m historical -ra` explicitly selects checks that require original local
research evidence. Keep those files at the recorded `.aolab/` paths and out of
Git. The historical checks report missing files as unavailable and reject
integrity or content mismatches independently. Synthetic fixture bytes belong
under pytest's temporary directories. They exercise behavior such as reading
and protecting immutable paths and rejecting corrupt snapshots.
