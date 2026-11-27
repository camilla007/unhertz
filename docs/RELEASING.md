# Publishing the eviction notice

Version [0.1.0](https://pypi.org/project/unhertz/0.1.0/), an initial alpha, was published on
2026-11-27. The first-release steps below document that procedure; do not recreate its tag or
republish its files. For subsequent releases, increment the version and substitute the new
version in all commands. A push runs CI only. Publishing requires a matching version tag and a
manual run of the Release workflow.

## One-time setup

1. In [GitHub environments](https://github.com/camilla007/unhertz/settings/environments), create an
   environment named **pypi**. Enable required reviewers to gate publication, where available.
   Allow release tags matching `v*` under its deployment branch/tag rules.
2. Sign in to [PyPI](https://pypi.org/) with the account that should own the project and enable 2FA.
3. Open [Publishing](https://pypi.org/manage/account/publishing/) and add a **pending publisher**
   for a new project using GitHub Actions. Enter these exact values:

   | Field | Value |
   | --- | --- |
   | PyPI project name | `unhertz` |
   | GitHub owner | `camilla007` |
   | Repository name | `unhertz` |
   | Workflow filename | `release.yml` |
   | Environment name | `pypi` |

   If you already own an existing `unhertz` project, add the publisher through that project's
   Publishing settings instead. A pending publisher does not reserve an available package name.
   If another owner holds the name, resolve that before attempting publication.
4. No PyPI API token or GitHub repository secret is needed. The workflow exchanges GitHub's
   short-lived OIDC identity for permission to publish through the configured publisher.

## First release

1. Require all jobs in [CI](https://github.com/camilla007/unhertz/actions/workflows/ci.yml) to pass
   for the exact commit being released. Review the [validation record](QUALITY.md) and
   [checkpoint licensing limits](LICENSING.md). These remain an alpha-release limitation.
2. Change the `0.1.0 — Unreleased` changelog heading to the actual release date. Check that
   `pyproject.toml` and `src/unhertz/__init__.py` agree on `0.1.0`. Commit and push the release
   preparation, then wait for that commit's CI checks to pass.
3. From the reviewed, clean commit on `main`, create and push the version tag:

   ```bash
   git tag -a v0.1.0 -m 'Unhertz 0.1.0'
   git push origin v0.1.0
   ```

4. Start the workflow explicitly against that tag. With the GitHub CLI installed and signed in:

   ```bash
   gh workflow run release.yml --repo camilla007/unhertz --ref v0.1.0
   ```

   Starting it against `main` skips the release build. The tag must match the package version.
   Review and approve the `pypi` environment deployment if required reviewers are configured.
5. Watch the [Release workflow](https://github.com/camilla007/unhertz/actions/workflows/release.yml).
   It runs checks, builds the wheel and source archive, validates their metadata, then publishes
   those artifacts. It does not create a GitHub release.
6. Verify [the PyPI project](https://pypi.org/project/unhertz/) and test the published package in a
   fresh environment outside the checkout:

   ```bash
   python3.11 -m venv /tmp/unhertz-pypi-check
   /tmp/unhertz-pypi-check/bin/python -m pip install 'unhertz==0.1.0'
   /tmp/unhertz-pypi-check/bin/python -m pip check
   /tmp/unhertz-pypi-check/bin/unhertz --help
   /tmp/unhertz-pypi-check/bin/unhertz models
   ```

   The base package deliberately excludes ML dependencies. Actual separation also needs FFmpeg,
   `unhertz[inference]`, and explicitly acquired model weights; cymbals additionally need the
   pinned optional MDX installation documented in the README.
7. After publication, update the README installation instructions to include the PyPI command
   and remove the unpublished status. Keep source-checkout instructions for contributors.

PyPI does not allow overwriting a published distribution. If publication partly succeeds, inspect
the files already present before retrying; do not delete a version expecting to reuse its filenames.
For a code correction, increment the version and publish a new release.
