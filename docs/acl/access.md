# Access from a new machine

What a session needs to reach GitHub, W&B and Snellius, and how to check
each. No secrets here: this repository is public.

| Service | What it needs | Check |
|---|---|---|
| GitHub | `gh auth login`, or a token for git's credential helper | `git fetch origin` |
| W&B | `wandb login` (stored in `~/.netrc`). A `WANDB_API_KEY` in the shell is rejected: run with `env -u WANDB_API_KEY` | `.venv/bin/python -c "import wandb; print(wandb.Api().default_entity)"` |
| Snellius | the `~/.ssh` folder copied from the desktop: the key SURF knows and the host aliases `snellius` and `snellius-doornode` | `ssh -o BatchMode=yes snellius hostname` |

## Snellius

- SURF admits a login only from a registered internet address. From any
  other address `ssh snellius` fails with *No route to host*; that is not a
  key problem.
- `ssh snellius-doornode` works from anywhere and shows the username in a
  welcome box when the key is accepted. It then needs a terminal: a session
  cannot use it with `BatchMode`, so Giuseppe runs it himself (`! ssh
  snellius-doornode`).
- To get in from a new address: register it with SURF's address tool, or
  connect through the TU/e VPN (not yet tried: whether SURF admits TU/e's
  addresses was unknown on 2026-12-12).
- The copied key had no passphrase on the desktop. On a laptop, add one:
  `ssh-keygen -p -f ~/.ssh/id_ed25519`.
- `training/experiments/snellius.py` submits jobs over the alias `snellius`
  (`--host`), so it works exactly when the check above does. Submitting is a
  GPU run: ask first.

## Not in git

`.venv/`, `models/`, `runs/` and `../crax-data` stay on the desktop. Rebuild
`.venv` on a new machine; results are read from W&B.
