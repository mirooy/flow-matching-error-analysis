# Private GitHub publication

Repository name: `flow-matching-error-analysis`

Description: A theoretical and empirical study of numerical integration and distributional errors in Flow Matching.

The local release contains an initial commit. Authentication was unavailable in the preparation environment, so no remote repository was created or modified.

Install the official GitHub CLI from https://cli.github.com/ if necessary. From the release root:

```bash
gh auth login --hostname github.com
gh auth status --hostname github.com
bash scripts/publish_private.sh
```

The script checks the authenticated account through `gh api user`, requires a clean working tree, and creates the repository **private** with the local commit. It stops without changes if that repository already exists, so its contents can be inspected before any connection or push. It never force-pushes or requests plaintext tokens. Syntax and the missing-CLI behavior were checked; authenticated publication was not executed.

The initial packaging commit uses `Research Release <release@localhost>` as a non-personal local automation identity. It is not an attribution of scientific authorship. No license has been assigned on behalf of the owner.
