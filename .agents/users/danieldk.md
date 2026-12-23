## Specific instructions for developing with Daniël

### Tooling

Always use Nix, no need to check `.envrc`.

### Development workflow

- Always plan first.
- Never change files without asking a confirmation first.

### Making PRs and commits

- Never stage changes, since I consider this the first step of human
  self-review. There is only one exception: Nix does not consider files that
  are not staged. So, you can stage new Nix files **after developer
  confirmation**.
- Never commit changes.
- Never write commit messages.
- Never push a branch.
- Never open a PR.
