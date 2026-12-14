# Jetson — Observability Integration Contract

**Purpose:** everything needed to wire the Jetson Orin Nano into a Prometheus /
Grafana / Alertmanager stack. Written for the `observability-*` stack on
homeserver (rebuilt 2026-07-01: `open-brain-*` → `observability-*`, internal
components bound to `127.0.0.1`, Alertmanager + node-exporter + cadvisor added).

**Status (2026-12-14):** the exporter part of the pull path is live. A native
node_exporter v1.8.2 runs on `:9100` (systemd, no Docker). Prometheus job
`jetson-node` scrapes it with `up` = 1, and `jetson_temp_celsius` (6 zones) is
back. The blackbox probe and the Jetson-specific rules (items 4-5) are still
pending (homeserver alerting plan S3 step 4). The interim push monitor is
log-only (see below). LAB_NOTEBOOK Entry 051.

---

## Endpoints & network contract

| What | Address | Auth | Notes |
|------|---------|------|-------|
| Tailnet | `100.106.252.90` / `jetson.k4jda.net` | — | scrapers must be on the tailnet |
| LAN | `192.168.10.58` (`enP8p1s0`, wired) | — | |
| LLM chat | `:8080/v1/*` | **Bearer key** | Bitwarden `dev/jetson/llm-api-key`; on box `~/llm-server/.apikey` |
| LLM health | `:8080/health` | **public** | `{"status":"ok"}` — safe for a blackbox probe |
| Embedding | `:8081/v1/*` | Bearer key | only when `mode.txt=embedding` |

**Firewall (ufw) contract — read before adding a scrape target:**
- Default-deny inbound. `8080`/`8081` (and any new exporter port) are reachable
  **only over `tailscale0` + loopback, not the raw LAN.** `22` is open from LAN + tailnet.
- `ufw allow in on tailscale0` is blanket, so **any exporter is scrapeable over the
  tailnet with no extra ufw rule.** Bind exporters to `0.0.0.0` (ufw still blocks
  the LAN) or the tailnet IP; Prometheus scrapes via `jetson.k4jda.net:<port>`.

## Signals to watch (and what each failure means)

| Signal | How | Meaning of failure |
|--------|-----|--------------------|
| **tailnet up** | `tailscale ping 100.106.252.90` / ICMP | **off-tailnet but LAN-up ⇒ the tailscaled fTPM panic (LAB_NOTEBOOK Entry 033) — the #1 failure mode.** |
| **LAN up** | ICMP `192.168.10.58` | with tailnet: distinguishes box-down vs tailscale-down |
| **LLM health** | `GET :8080/health` | `!= ok` ⇒ llama.cpp unhealthy (`systemctl status myscript`) |
| **RAM headroom** | node_exporter `MemAvailable` | 8 GB box; < ~200 MB ⇒ OOM risk (NvMap-blind) |
| **thermal** | tegrastats / thermal zones | `tj-thermal` sustained high ⇒ throttle |
| **myscript restarts** | node_exporter / systemd | crash-loop (5.4 reboots after 8 in 5 min) |

## Recommended integration (pull-based — matches the new stack)

1. **node_exporter on the Jetson (DONE 2026-12-14, Entry 051).** Use the native
   release binary with the collector whitelist in
   [`systemd/node-exporter.service`](systemd/node-exporter.service).
   **Do NOT `apt-get install prometheus-node-exporter`.** The Ubuntu package (1.3.1)
   enables the default collectors, and on Tegra kernels those hang `/metrics`
   (thermal_zone EAGAIN plus a Go netpoller bug). Do not run Docker for it either:
   dockerd plus containers on this board's memory is what got dockerd OOM-killed
   208 times. Install:
   ```bash
   V=1.8.2; mkdir -p ~/ne-install && cd ~/ne-install
   curl -fsSLO https://github.com/prometheus/node_exporter/releases/download/v$V/node_exporter-$V.linux-arm64.tar.gz
   curl -fsSLO https://github.com/prometheus/node_exporter/releases/download/v$V/sha256sums.txt
   grep linux-arm64.tar.gz sha256sums.txt | sha256sum -c -     # must print OK
   tar xzf node_exporter-$V.linux-arm64.tar.gz
   sudo cp node_exporter-$V.linux-arm64/node_exporter /usr/local/bin/ && sudo chmod 755 /usr/local/bin/node_exporter
   sudo mkdir -p /var/lib/node-exporter-textfiles
   sudo cp <repo>/systemd/node-exporter.service /etc/systemd/system/
   sudo systemctl daemon-reload && sudo systemctl enable --now node-exporter
   timeout 10 curl -s localhost:9100/metrics | wc -l          # must return at once (a hang = collector bug)
   ```
   `MemoryMax=64M` and `GOMAXPROCS=1`. Measured resident use is about 10 MB.
2. **GPU/thermal (live):** `tegrastats-exporter` writes
   `/var/lib/node-exporter-textfiles/tegrastats.prom` (`jetson_temp_celsius`).
   `ufw-watchdog` writes `ufw.prom` (`jetson_ufw_*`) to the same dir through the
   drop-in [`systemd/ufw-watchdog-textfile-dir.conf`](systemd/ufw-watchdog-textfile-dir.conf)
   (install at `/etc/systemd/system/ufw-watchdog.service.d/textfile-dir.conf`).
3. **Prometheus scrape job (live, homeserver repo):** `jetson-node`, target
   `100.106.252.90:9100` (tailnet IP, per the stack convention), label `host: jetson`.
4. **Blackbox/health probe** for `:8080/health` + tailnet reachability (liveness).
5. **Alertmanager rules** (priority order):
   - `up{job="jetson-node"} == 0` for 5m → **Jetson down**
   - tailnet-probe down **but** LAN/health reachable → **fTPM/tailscaled panic (Entry 033)** — reboot clears it
   - `:8080/health` probe failing while host up → **LLM server unhealthy**
   - `node_memory_MemAvailable_bytes < 200Mi` → **OOM risk**

## Interim monitor (stopgap — retire once pull-based is live)

- **Script:** `scripts/jetson-watch.sh` (repo) → deployed at `~/.local/bin/jetson-watch.sh`
  on **ubuntu-vm** (always-on, tailnet+LAN, holds the SSH key), **user cron `*/15`**.
- **Emits:** gauges `jetson_up`, `jetson_tailnet_up`, `jetson_lan_up`, `jetson_llm_health`
  (labels `job="jetson_watch"`, `instance="ubuntu-vm"`).
- **Pushes to:** `$JETSON_WATCH_PUSHGW` (default `http://homeserver.k4jda.net:9091/...`).
  The rebuilt pushgateway is bound to `127.0.0.1`, so the push could never work
  (`push=000` from 2026-07-01 to 2026-12-14). **Since 2026-12-14 the cron line sets
  `JETSON_WATCH_PUSHGW=` (empty), so the script is log-only (`push=skipped` in
  `~/.local/jetson-watch.log`).** An empty value only skips the push since the script
  switched from `${VAR:-default}` to `${VAR-default}`. With the old form, empty fell
  back to the default.
- **To retire:** delete the cron entry once the blackbox probe (item 4) is live.

## Quick facts for wiring

- Jetson tailnet `100.106.252.90` / `jetson.k4jda.net`; LAN `192.168.10.58`.
- API key: Bitwarden `dev/jetson/llm-api-key` → `export JETSON_LLM_API_KEY=…` for authed scrapes.
- Full config: `CLAUDE.md` (Security posture), `JETSON_CONFIG.md`, `LAB_NOTEBOOK.md` Entries 033–034.
