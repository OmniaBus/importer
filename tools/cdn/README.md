# CDN tools and setup (ADR 0016)

Templates and the maintainer runbook for content delivery through Cloudflare R2 on
`cdn.omniabus.org`. Design and reasons: `docs/decisions/0016-content-delivery.md`.

**Using the templates in another repository** (importer, later `world`): copy
`tools/cdn/` as a whole into that repository at the same path (the workflows call
`tools/cdn/*` from their own checkout) and the workflow into `.github/workflows/`; update the
copy together with this directory.

**Phases (ADR 0016 §0):** phase 1 (now) = §1, §2.1, §3 (one token), §4 and
`publish-world.yml` — no signing, no cache or WAF rules. Everything marked *phase 2*
(signing keys, the signed workflow, mods bucket, mirrors, cache/rate limit) starts before
community mirrors or the public mod index.

| File | Purpose |
|---|---|
| `omnia_cdn.py` | Keys (root, signing, certificates, revocations), heads, sign/verify, cert expiry check, GC planner |
| `test_omnia_cdn.py` | Unit tests (`python3 -m unittest discover -s tools/cdn`; run by `tools/run_tests.sh`) |
| `upload.sh` | rclone upload: content (immutable, idempotent), completeness check, pointer — **dry run unless `--apply`** |
| `switch_head.sh` | Upload a head, then switch the pointer (`json` phase 1, `sig` phase 2) |
| `publish-world.yml` | Phase 1 GitHub Actions template: build, upload, unsigned pointer (not wired into any workflow) |
| `publish-world-signed.yml` | Phase 2 template: signed heads + daily re-sign |
| `live_head.sh`, `last_head.sh` | Phase 2 helpers: newest validly signed head (own artifact or bucket pointer), last signed head (artifact) |
| `mirrors.json` | Mirror list that goes into every head (phase 2) |
| `requirements.txt` | `cryptography`, pinned with hashes, for phase-2 CI |

Nothing in this directory holds credentials. The setup below needs the Cloudflare and GitHub
accounts of the maintainer; nothing here creates buckets, DNS records or tokens.

## 1. Cloudflare: R2 and buckets

1. dash.cloudflare.com → account → **R2 Object Storage**; enable R2 once (needs a payment
   method on file even within the free tier).
2. **Create bucket** `omniabus-cdn`: location *Automatic* (or hint *Western Europe (WEUR)*),
   default storage class **Standard**, no jurisdiction.
3. The same for `omniabus-mods` (ADR 0015) and, optionally, `omniabus-staging`.
4. Each bucket → **Settings**: keep the **Public Development URL (r2.dev) disabled**; keep only
   the default lifecycle rule (abort incomplete multipart uploads after 7 days), **no**
   expiry/deletion rules.
5. Note the **Account ID** → S3 endpoint `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`.

## 2. Cloudflare: domains, cache, security

Phase 1 needs only step 1 (and Bot Fight Mode off, step 3); the rest is for later.

1. `omniabus-cdn` → Settings → **Custom Domains → Add** → `cdn.omniabus.org` (DNS record is
   created, proxied) → wait for *Active*. `omniabus-mods` → `cdn-mods.omniabus.org`; staging →
   `cdn-staging.omniabus.org`. One-level names: Universal SSL covers `*.omniabus.org` only.
2. Zone `omniabus.org` → **Caching → Cache Rules**: hostname in the CDN hosts → *Eligible for
   cache*, Edge TTL *Use cache-control header if present, bypass cache if not*, Browser TTL
   *Respect origin*.
3. **Bot Fight Mode off** (zone-wide; it blocks non-browser clients). **Rules → Configuration
   Rules**: hostname in the CDN hosts → Browser Integrity Check *Off*, Security Level / I'm
   Under Attack *Off* or *Essentially off*.
4. **Security → WAF → Rate limiting rules** (free plan: one rule): hostname in the CDN hosts,
   per IP, 1000 requests / 10 s → Block 10 s.
5. Only when a web tool needs it: **Rules → Transform Rules → Modify Response Header** for the
   CDN hosts: set `Access-Control-Allow-Origin: *`, `Access-Control-Expose-Headers: ETag,
   Content-Length, Content-Range`.
6. **Manage Account → Billing → Billable Usage → Create budget alert** (e.g. 5 USD). R2 has
   no hard spending cap.

## 3. R2 API tokens — one per publisher

R2 → **Manage R2 API Tokens → Create API token**: permission **Object Read & Write**, *Apply
to specific buckets only*, TTL one year, no IP filter. The secret access key is shown once:
put it straight into GitHub (§4), nowhere else.

| Token | Bucket | GitHub repo (environment `publish`) |
|---|---|---|
| `gh-world-publish` | `omniabus-cdn` | `OmniaBus/importer` (later `OmniaBus/world`) |
| `gh-world-assets-publish` (later) | `omniabus-cdn` | `OmniaBus/world-assets` |
| `gh-mod-index-publish` | `omniabus-mods` | `OmniaBus/mod-index` |
| `gh-staging` (optional) | `omniabus-staging` | environment `staging` |
| `mirror-<name>` (on request) | `omniabus-cdn` (+ mods), **Object Read only** | given to a mirror operator |

## 4. GitHub: environment `publish`

Environment secrets, not organisation or repository secrets: those reach every workflow of a
repository, including `pull_request` runs from same-repository branches.

```sh
R=OmniaBus/importer
gh api -X PUT "repos/$R/environments/publish" \
  -F 'deployment_branch_policy[protected_branches]=false' \
  -F 'deployment_branch_policy[custom_branch_policies]=true'
gh api -X POST "repos/$R/environments/publish/deployment-branch-policies" -f name=main -f type=branch
gh secret set CDN_ACCESS_KEY_ID     --env publish --repo "$R"   # prompts for the value
gh secret set CDN_SECRET_ACCESS_KEY --env publish --repo "$R"
gh variable set CDN_PROVIDER --env publish --repo "$R" --body Cloudflare
gh variable set CDN_ENDPOINT --env publish --repo "$R" --body "https://<ACCOUNT_ID>.r2.cloudflarestorage.com"
gh variable set CDN_BUCKET   --env publish --repo "$R" --body omniabus-cdn   # mod-index: omniabus-mods
```

No **required reviewer** on `publish`: in phase 2 the daily re-sign job uses the same
environment unattended and would otherwise wait for a click every day (heads expire after 7
days).

| Name | Kind | Repos |
|---|---|---|
| `CDN_ACCESS_KEY_ID`, `CDN_SECRET_ACCESS_KEY` | secret | every publisher, its own token |
| `CDN_PROVIDER`, `CDN_ENDPOINT`, `CDN_BUCKET` | variable | every publisher |
| `OMNIA_WORLD_SIGNING_KEY` (phase 2) | secret | importer (later world) — role `world` |
| `OMNIA_INDEX_SIGNING_KEY` (phase 2) | secret | mod-index — role `mod-index` |

The workflows pass the signing secret to `omnia_cdn.py` as `OMNIA_SIGNING_KEY` only in the
signing step; the tool removes it from its environment after reading.

## 5. Signing keys (Ed25519) — phase 2, not needed now

Root key offline; signing keys per role, valid 90 days; only signing keys live in GitHub.
Needs `pip install cryptography`.

**a) Root key, once, on an offline machine** (e.g. a live USB without network):

```sh
python3 tools/cdn/omnia_cdn.py root-init --out /media/usb1/omniabus-root.pem
# prompts for a passphrase (>= 12 chars, keep it in the password manager);
# prints the root PUBLIC key (base64)
cp /media/usb1/omniabus-root.pem /media/usb2/     # second copy, stored separately
```

The public key goes into the game (trusted roots) and into each publishing repo as
`keys/root.pub` (for `omnia_cdn.py verify` in tools and checks).

**b) Signing key, on the online machine** (the seed goes straight to GitHub):

```sh
python3 tools/cdn/omnia_cdn.py keygen --seed-out /tmp/world-2026-12.seed   # prints the public key
gh secret set OMNIA_WORLD_SIGNING_KEY --env publish --repo OmniaBus/importer < /tmp/world-2026-12.seed
shred -u /tmp/world-2026-12.seed
```

**c) Certify it, offline** (only the public key travels):

```sh
python3 tools/cdn/omnia_cdn.py certify --root /media/usb1/omniabus-root.pem \
  --pub <public key from b> --role world --key-id world-2026-12 --days 90 --out world-cert.json
```

Commit `world-cert.json` as `keys/world-cert.json`. Mod index: `--role mod-index
--key-id mod-index-2026-12`, secret `OMNIA_INDEX_SIGNING_KEY`, `keys/mod-index-cert.json`.

**d) Rotation every ~90 days:** b) + c) with a new key id, in one go — until the new
certificate is committed the secret does not match it and a publish fails safely (`sign`
refuses a key that does not match the certificate). The daily job warns 21 days before expiry.

**e) Leaked signing key:** copy the current `keys/revocations.json` to the offline machine
first (the tool refuses a missing list; only the very first one is created with `--new`), then

```sh
python3 tools/cdn/omnia_cdn.py revoke --root /media/usb1/omniabus-root.pem \
  --list keys/revocations.json --key-id world-2026-12 --reason "leaked"   # prints serial <old+1>
```

Commit it to the release repository as `keys/revocations.json` — the daily `resign` job
publishes it to `cdn.omniabus.org/keys/revocations.json` with its next run (no R2
credentials on your machine) — and to the game repository (built into
the next release), then do b)–c) for a new key.
A leaked signing key usually means a leaked CI environment: **rotate the R2 token** of that
repository too (Cloudflare → R2 → API tokens: create a new one, update the secrets, delete the
old one) and check that `latest/world-1.sig` names the head of the last publish run. The same
steps apply when the daily job reports a pointer it did not write.
A lost or compromised **root** key needs a game release with a new root — hence two copies.

If the revoked key signed the live head, no valid head is left: the daily job publishes the
revocation list and then fails on purpose. Publish the next release with the new key by
dispatching `publish-world` with `recover: true`, `seen_release` = the highest release
players saw, and a release number up to 100 above it.

## 6. Publishing (what the templates do)

Phase 1 (`publish-world.yml`):

```
build (no secrets) → artifact out/: cdn/ tree, release.json, release.objects
publish (environment publish, main only): refuse release <= live (latest/world-1.json)
  → upload.sh --apply content → upload.sh check release.objects → omnia_cdn.py head
  → switch_head.sh head … json (head, then pointer latest/world-1.json)
```

The very first release is dispatched with `first_release: true`. If the live pointer cannot be
trusted (leaked token), dispatch with `recover: true` and `seen_release` = the highest release
players saw; the new number may be at most 100 above it.

Phase 2 (`publish-world-signed.yml`):

```
build (no secrets) → artifact out/: cdn/ tree, release.json, release.objects
publish (environment publish, main only, concurrency cdn-publish-omniabus-cdn):
  live_head.sh → refuse release <= live → upload.sh --apply content → upload.sh check release.objects
  → omnia_cdn.py head + sign → switch_head.sh (head, then pointer) → world-head artifact
resign (daily): live_head.sh → head --from-head <newest valid head> → sign
  → report/restore a pointer that names anything else → switch_head.sh → cert-status (last)
```

`live_head.sh` = newest head that verifies against `keys/root.pub` among the `world-head`
artifact of the last schedule/dispatch run on `main` (`last_head.sh`) and the head the
bucket's pointer names; API errors abort. The first *signed* release is dispatched with
`first_release: true` and a release number above the last unsigned one. GitHub disables scheduled workflows after 60 days without commits in a
public repository: keep the repository active or re-enable the workflow.

A failure before the pointer step leaves the old release live; re-running skips everything
already uploaded.

## 7. Garbage collection (weekly job, sketch)

```sh
# same concurrency group as publish-world (never overlap a publish); upload times, not file times
rclone lsjson -R --fast-list --files-only --use-server-modtime --s3-no-check-bucket cdn:omniabus-cdn > ls.json
rclone copy --s3-no-check-bucket cdn:omniabus-cdn/heads heads
rclone copy --s3-no-check-bucket --include '*.objects' cdn:omniabus-cdn/releases releases
# pin the head the live pointer names (phase 1: the pointer IS the head; phase 2: .sig names it)
pin="heads/1/$(rclone cat --s3-no-check-bucket cdn:omniabus-cdn/latest/world-1.json | sha256sum | cut -d' ' -f1).json"
#   phase 2: pin="heads/1/$(rclone cat … latest/world-1.sig | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha256"])').json"
python3 tools/cdn/omnia_cdn.py gc-plan --listing ls.json --heads heads --objects releases --pin "$pin" > delete.txt
# review delete.txt in the job summary, then:
rclone delete --s3-no-check-bucket --files-from delete.txt cdn:omniabus-cdn
```

The planner keeps the pinned head, every head of the newest release of each format major and
every release superseded less than 90 days ago, with everything their `.objects` lists name;
it never touches `latest/` or `keys/`, skips objects younger than 7 days, and refuses to plan
without heads, with a missing `.objects` list or pinned head, or for more than half of the
objects.

## 8. Mirrors (phase 2)

Content first, pointers last, with a personal read-only token:

```sh
rclone sync  omnia:omniabus-cdn mirror:omniabus --exclude 'latest/**'
rclone copy  omnia:omniabus-cdn/latest mirror:omniabus/latest
```

A mirror is listed by a pull request to `mirrors.json` (`{"url": "https://…/", "operator": …,
"contact": …}`); it takes effect with the next daily head. Mirrors are untrusted: the game
verifies hashes and signatures of everything.

## 9. Costs

R2 list prices (2026-12): storage 0.015 USD/GB-month, Class A 4.50 USD/million, Class B
0.36 USD/million, egress free; free tier 10 GB, 1 M Class A, 10 M Class B per month.
MVP: 0. Austria compact with 90-day retention, packs, sources and mods (~70–100 GB):
~1–1.50 USD/month. Cache hits cost nothing.
