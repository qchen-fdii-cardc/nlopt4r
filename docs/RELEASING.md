# Manual versioning and release procedure

Version bumps, Git tags, crates.io uploads and GitHub Pages deployments in this
repository are manual. No workflow runs on a push, tag or GitHub release.

## 1. Versioning rules

nlopt4r uses semantic versioning for the published crate:

| Change | Version step | Example |
| --- | --- | --- |
| Backward-compatible feature | minor | 1.0.0 -> 1.1.0 |
| Backward-compatible fix or documentation-only release | patch | 1.1.0 -> 1.1.1 |
| Breaking public API change | major | 1.1.0 -> 2.0.0 |

A pre-release uses a suffix such as `1.1.0-rc.1`. Cargo and crates.io accept
it as a distinct version, and `1.1.0` can still be published later.

A published crates.io version is immutable. It cannot be overwritten or reused;
fix a bad release by yanking it and publishing a new patch version.

## 2. What crates.io and GitHub each use

- `Cargo.toml`, `[package] version`, is the only version that `cargo publish`
  sends to crates.io.
- The Git tag is repository provenance only. crates.io never reads tags or
  GitHub releases. Use an annotated tag named `v<version>`, for example
  `v1.1.0`, on the exact commit that was packaged.
- docs.rs builds documentation for the uploaded crate version at
  `https://docs.rs/nlopt4r/<version>/nlopt4r/`. This build is performed by
  docs.rs after a successful crates.io publication; it is not a repository
  workflow.
- GitHub Pages is independent of crates.io and is deployed only by manually
  dispatching the Pages workflow.
- The three packages under `tools/` have `publish = false`. Their versions do
  not affect crates.io and do not need to follow the solver version.

## 3. Files that carry the version

Update these locations by hand for every release:

| Location | Content |
| --- | --- |
| `Cargo.toml` | `[package] version` |
| `Cargo.lock` | `nlopt4r` package entry; refreshed by `cargo check --workspace` |
| `README.md` | release sentence, dependency snippet, docs.rs link, current test counts |
| `books/en/src/README.md`, `books/zh/src/README.md` | crate version, dependency snippet, docs.rs links |
| `books/en/src/help-getting-started.md`, `books/zh/src/help-getting-started.md` | dependency snippet and stated package version |
| `books/en/src/help-validation.md`, `books/zh/src/help-validation.md` | crate and docs.rs links in the chapter introduction |
| all book and documentation `docs.rs/nlopt4r/<version>/` links | pinned API pages |
| `docs/ROADMAP.md` | publication record for the new version and date |

Do not rewrite historical measurements. `docs/BENCHMARK_RESULTS.md` keeps its
first-release baseline, and past entries in the roadmap publication record stay
as written.

Find the current occurrences:

```sh
grep -rn --include='*.md' '1\.0\.0' README.md docs books
grep -rln --include='*.md' 'docs\.rs/nlopt4r/1\.0\.0' README.md docs books
```

The first command also finds historical records; update only current version
statements. The second lists every file with pinned API links.

## 4. Step-by-step minor release (1.0.0 -> 1.1.0)

Run every command from the repository root. Replace `1.1.0` with the chosen
version.

1. Edit `Cargo.toml` by hand and set `version = "1.1.0"`. Refresh the lockfile:

   ```sh
   cargo check --workspace
   ```

2. Update the current-version statements and dependency snippets listed in
   section 3. Leave the pinned docs.rs links at the previous version until step
   9; the new docs.rs pages do not exist before publication.

3. Run the full validation:

   ```sh
   cargo test --locked
   cargo test --release --locked
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   RUSTDOCFLAGS="-D warnings -D missing_docs" cargo doc -p nlopt4r --no-deps
   mdbook build books/zh && mdbook build books/en
   ```

4. Commit the release. `cargo package` and `cargo publish` reject uncommitted
   changes unless `--allow-dirty` is passed, which this repository does not use:

   ```sh
   git status
   git add Cargo.toml Cargo.lock README.md docs books
   git commit -m "Release 1.1.0"
   ```

5. From the clean tree, inspect the package and run the upload dry-run:

   ```sh
   cargo package --list --locked
   cargo publish --dry-run --locked --registry crates-io
   ```

   The dry-run aborts before upload. A license warning means the release is not
   ready even if Cargo exits zero. If it fails, fix the source and create a new
   commit, then repeat this step.

6. Tag that exact commit and inspect it:

   ```sh
   git tag -a v1.1.0 -m "nlopt4r 1.1.0"
   git show --stat v1.1.0
   ```

7. Push the commit and the tag:

   ```sh
   git push origin master
   git push origin v1.1.0
   ```

   Neither workflow is triggered: `.github/workflows/ci.yml` and
   `.github/workflows/pages.yml` both use only `workflow_dispatch`.

8. Publish manually with the maintainer's authenticated token. Authenticate
   once with `cargo login`; the token stays in Cargo's user credentials file,
   never in this repository:

   ```sh
   cargo publish --locked --registry crates-io
   ```

   `cargo publish` from the repository root uploads `nlopt4r` only. Check the
   result at <https://crates.io/crates/nlopt4r> and the recorded version at
   `cargo search nlopt4r --limit 1`.

9. Wait for docs.rs to build the new version, then verify it:

   ```sh
   curl -sI https://docs.rs/nlopt4r/1.1.0/nlopt4r/
   ```

   After a 200 response, update the pinned docs.rs links in `README.md` and
   both books to `1.1.0` by hand, rebuild both books, commit the link update,
   and push it. This keeps the book on a version whose item pages exist.

10. Deploy the book manually after the link update is pushed: in GitHub open
    **Actions -> Deploy nlopt4r book to GitHub Pages -> Run workflow**, or run:

    ```sh
    gh workflow run pages.yml --ref master
    gh run list --workflow=pages.yml --limit 1
    ```

11. Optionally create a GitHub release from the tag. This is a manual
    repository action and does not affect crates.io or docs.rs:

    ```sh
    gh release create v1.1.0 --title "nlopt4r 1.1.0" --notes "Release notes"
    ```

## 5. Baseline tag for 1.0.0

The annotated tag `v1.0.0` marks the 1.0.0 release commit `aa41d92`, which set
`version = "1.0.0"`; the later commit `5be4e95` only recorded the publication
date. Each release adds one tag `v<version>` on its own release commit. Fetch
and inspect the baseline in a fresh clone with:

```sh
git fetch --tags
git show --stat v1.0.0
```

## 6. Recovery

- Bad or incomplete release: yank it, then publish a new patch version.

  ```sh
  cargo yank --version 1.1.0 --registry crates-io
  ```

  Yanking blocks new dependency resolution but leaves existing lockfiles and
  downloads working. The version number remains used.
- Wrong tag position: recreate the tag only before anyone depends on it. Do not
  reuse a tag for different source after publication; publish a new version
  instead.
- Docs.rs build failure: check the build log linked from the docs.rs page; fix
  the source in a new patch release. The crates.io upload itself is unaffected.

## 7. Automation boundary

- Push and tag events start no repository workflow.
- The validation workflow runs only by manual dispatch.
- The Pages workflow runs only by manual dispatch.
- No workflow holds a crates.io token or publishes the crate.
- docs.rs reacting to a crates.io upload is the only automatic step, and it
  happens outside this repository.
