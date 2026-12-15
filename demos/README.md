# Runnable portfolio demonstrations

These are newly implemented, simplified demonstrations of engineering concepts from the private MarineScope and StoryTrail prototypes, not the original applications. All inputs are synthetic. No API keys, account, external dependencies or network service are required.

## Run

From this repository's root:

```sh
node --test demos/demo.test.mjs
python3 -m http.server 8000 --bind 127.0.0.1
```

Open http://127.0.0.1:8000/demos/ in your browser. Node.js 22+ and Python 3 are sufficient. The local server only serves static assets.

- **MarineScope:** review state, candidate preservation, metadata bounds and escaped CSV export. No actual media analysis.
- **StoryTrail:** Haversine calculation and conservative proximity assessment accounting for uncertainty. No physical presence verification.

The tests exercise representative edge cases. This is not a production or scientific validation.

## Actual browser captures

![Desktop capture of the two interactive examples](screenshots/desktop.png)

[Mobile screenshot](screenshots/mobile.png) · [Verified browser test run](https://github.com/maahithium/maahithium/actions/runs/49569383874).
