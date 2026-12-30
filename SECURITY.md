# Security

- The weight files are plain PyTorch state dicts. Load them with `torch.load(..., weights_only=True)`, as the
  scripts here do.
- `chip/serve_tt.py` is a demo server. It listens on 127.0.0.1 only, has no authentication, and is not meant to be
  exposed to a network.
- To report a problem privately, use GitHub's "Report a vulnerability" on this repository's Security tab.
