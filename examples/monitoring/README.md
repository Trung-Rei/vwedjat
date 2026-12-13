# Monitoring vwedjat with Prometheus and Grafana

Prometheus scrapes `vwedjat serve --enable-metrics`; Grafana shows the `vwedjat`
dashboard: requests, latencies (first output, end of input to final, whole request),
throughput in x real time, per-stage batch latency / size / busy fraction / slots, and
the model's own steps (spans).

## Run

```sh
vwedjat serve --model model.gguf --enable-metrics --port 8080
docker compose up -d
```

- Grafana: http://localhost:3000 (anonymous viewer; `admin` / `admin` to edit)
- Prometheus: http://localhost:9090

Prometheus scrapes the server on this machine at `host.docker.internal:8080` (Docker
Desktop on macOS and Windows, and Docker on Linux through `host-gateway`). For another
address or port, edit `prometheus.yaml`.

## Files

| File | |
|---|---|
| `docker-compose.yaml` | Prometheus and Grafana |
| `prometheus.yaml` | scrape target and interval (5 s) |
| `grafana/datasources/datasource.yaml` | the Prometheus data source (uid `prometheus`) |
| `grafana/dashboards/config/dashboard.yaml` | loads every dashboard in `grafana/dashboards/json/` |
| `grafana/dashboards/json/vwedjat-dashboard.json` | the dashboard |

## Stop

```sh
docker compose down
```
