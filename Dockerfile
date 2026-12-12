FROM rust:1-slim-bookworm AS builder

WORKDIR /build

COPY Cargo.toml Cargo.lock* ./
COPY src/ ./src/

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/build/target \
    cargo build --release \
    && cp /build/target/release/gemini-on-discord /build/gemini-on-discord

FROM debian:bookworm-slim

ENV RUST_LOG=info,serenity=warn \
    DASHBOARD_HOST=0.0.0.0 \
    DASHBOARD_PORT=5000

# Only CA certs + curl for TLS and healthcheck (Opus is pure Rust, zero C audio libs!)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /build/gemini-on-discord /app/gemini-on-discord
COPY web/ ./web/

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:5000/api/status > /dev/null || exit 1

CMD ["/app/gemini-on-discord"]
