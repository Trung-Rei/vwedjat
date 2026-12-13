# Monitoring vwedjat with Prometheus and Grafana

Prometheus scrapes `vwedjat serve --enable-metrics`; Grafana shows the `vwedjat`
dashboard: requests, latencies (first output, end of input to final, whole request),
throughput in x real time, per-stage batch latency / size / busy fraction / slots, and
the model's own steps (spans).

## Run

```sh
vwedjat serve -m model.gguf --enable-metrics --port 8080
docker compose up -d
```

- Grafana: http://localhost:3000 (anonymous viewer; `admin` / `admin` to edit)
- Prometheus: http://localhost:9090

Both containers use the host network, so Prometheus reaches the server at
`127.0.0.1:8080`. For another address or port, edit `prometheus.yaml`. Docker Desktop
(macOS, Windows) needs host networking enabled in its settings, or replace
`127.0.0.1` with `host.docker.internal` and publish the ports instead.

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
