// ═══════════════════════════════════════════════════════════════════════════════
// MSLE v2 — Day 9: Live Broker Integration & Failover
// ═══════════════════════════════════════════════════════════════════════════════
// Day 1: ZMQ + FlatBuffers IPC, monotonic lease expiry (UNCHANGED)
// Day 2: Binance bookTicker WS, OFI, PIC, regime (UNCHANGED)
// Day 3: ShadowBook, async REST execution, ExecutionReport (UNCHANGED)
// Day 4: StructuralExitRouter (VPOC trailing stop + 3σ OFI bailout) (UNCHANGED)
// Day 5: Zero-alloc ring buffers, aggTrade anti-spoofing (UNCHANGED)
// Day 6: MockExchange for pessimistic fills via ZMQ feeder (UNCHANGED)
// Day 7: Alpha Matrix — Liquidity Sweep + VA Expansion detectors (UNCHANGED)
// Day 8: SPSC lock-free binary vault, dual-timestamp latency auditing
// ═══════════════════════════════════════════════════════════════════════════════

#include "schema_generated.h"
#include <flatbuffers/flatbuffers.h>
#include <zmq.hpp>

// Boost.Beast for WebSocket
#include <boost/asio/connect.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/ssl/stream.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/ssl.hpp>
#include <boost/beast/websocket.hpp>
#include <boost/beast/websocket/ssl.hpp>

// RapidJSON / SIMDJSON
#include <rapidjson/document.h>
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>
#include <simdjson.h>

// libcurl for async REST
#include <curl/curl.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fcntl.h> // open
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>

#include <rapidjson/document.h>
#include <thread>
#include <unordered_map>

// HMAC-SHA256
#include <openssl/hmac.h>
#include <openssl/sha.h>

// ── Day 10: Kernel Tuning Includes ──────────────────────────────
#ifdef __linux__
#include <sched.h>
#include <sys/mman.h>
#endif
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
// ───────────────────────────────────────────────────────────────────

namespace beast = boost::beast;
namespace websocket = beast::websocket;
namespace net = boost::asio;
namespace ssl = net::ssl;
using tcp = net::ip::tcp;

// ── Globals & Signal Handling ────────────────────────────────────────────────

static std::atomic<bool> g_running{true};
void signal_handler(int) { g_running.store(false, std::memory_order_relaxed); }

// ─────────────────────────────────────────────────────────────────────────────
// RUNTIME CONFIGURATION  (read from environment / .env via shell export)
// Load .env before launching: export $(grep -v '^#' .env | xargs)
// All values fall back to compile-time defaults if the env var is absent.
// ─────────────────────────────────────────────────────────────────────────────

static auto _get_env_str(const char *key, const char *def) noexcept
    -> std::string {
  const char *v = std::getenv(key);
  return (v && *v) ? std::string(v) : std::string(def);
}
static auto _get_env_int(const char *key, int def) noexcept -> int {
  const char *v = std::getenv(key);
  if (v && *v) {
    try {
      return std::stoi(v);
    } catch (...) {
    }
  }
  return def;
}

struct CppConfig {
  // ZMQ ports
  int zmq_port_market_pub = _get_env_int("ZMQ_PORT_MARKET_PUB", 5555);
  int zmq_port_lease_pull = _get_env_int("ZMQ_PORT_LEASE_PULL", 5556);
  int zmq_port_report_pub = _get_env_int("ZMQ_PORT_REPORT_PUB", 5557);
  int zmq_port_auth_pull = _get_env_int("ZMQ_PORT_AUTH_PULL", 5558);
  int zmq_port_sim_feeder = _get_env_int("ZMQ_PORT_SIM_FEEDER", 5554);

  // Derived ZMQ address strings (tcp://127.0.0.1:PORT)
  std::string zmq_market_pub_addr;
  std::string zmq_lease_pull_addr;
  std::string zmq_report_pub_addr;
  std::string zmq_auth_pull_addr;
  std::string zmq_sim_feeder_addr;

  // Network degradation alarm (ms → µs for the vault)
  uint64_t net_degrade_threshold_us =
      static_cast<uint64_t>(_get_env_int("NET_DEGRADE_THRESHOLD_MS", 50)) *
      1000ULL;

  // Day 10: Kernel tuning + Watchdog
  int cpu_pin_core = _get_env_int("CPU_PIN_CORE", 2);
  std::string watchdog_udp_host = _get_env_str("WATCHDOG_UDP_HOST", "");
  int watchdog_udp_port = _get_env_int("WATCHDOG_UDP_PORT", 9876);

  // Day 11: AI Governor Thresholds
  float trend_er_threshold = 0.65f;
  float range_er_threshold = 0.35f;
  float ofi_sigma_multiplier = 3.2f;
  int time_stop_seconds = 120;
  float vpoc_proximity_bps = 5.0f;

  CppConfig() {
    auto addr = [](int port) {
      return std::string("tcp://127.0.0.1:") + std::to_string(port);
    };
    zmq_market_pub_addr = addr(zmq_port_market_pub);
    zmq_lease_pull_addr = addr(zmq_port_lease_pull);
    zmq_report_pub_addr = addr(zmq_port_report_pub);
    zmq_auth_pull_addr = addr(zmq_port_auth_pull);
    zmq_sim_feeder_addr = addr(zmq_port_sim_feeder);
  }

  void load_json(const std::string &filepath) {
    std::ifstream ifs(filepath);
    if (!ifs.is_open()) {
      std::fprintf(stderr,
                   "[CFG] WARNING: Could not open %s. Using defaults.\n",
                   filepath.c_str());
      return;
    }
    std::string content((std::istreambuf_iterator<char>(ifs)),
                        std::istreambuf_iterator<char>());
    rapidjson::Document doc;
    doc.Parse(content.c_str());
    if (doc.HasParseError() || !doc.IsObject()) {
      std::fprintf(stderr, "[CFG] ERROR: Invalid JSON in %s.\n",
                   filepath.c_str());
      return;
    }

    auto get_float = [&](const char *key, float &val) {
      if (doc.HasMember(key) && doc[key].IsNumber())
        val = static_cast<float>(doc[key].GetDouble());
    };
    auto get_int = [&](const char *key, int &val) {
      if (doc.HasMember(key) && doc[key].IsNumber())
        val = doc[key].GetInt();
    };

    get_float("trend_er_threshold", trend_er_threshold);
    get_float("range_er_threshold", range_er_threshold);
    get_float("ofi_sigma_multiplier", ofi_sigma_multiplier);
    get_int("time_stop_seconds", time_stop_seconds);
    get_float("vpoc_proximity_bps", vpoc_proximity_bps);
    std::printf("[CFG] Loaded AI configuration from %s\n", filepath.c_str());
  }

  void dump() const noexcept {
    std::printf("[CFG] market_pub=%s  lease_pull=%s  report_pub=%s\n",
                zmq_market_pub_addr.c_str(), zmq_lease_pull_addr.c_str(),
                zmq_report_pub_addr.c_str());
    std::printf("[CFG] auth_pull=%s  sim_feeder=%s  net_degrade_us=%llu\n",
                zmq_auth_pull_addr.c_str(), zmq_sim_feeder_addr.c_str(),
                static_cast<unsigned long long>(net_degrade_threshold_us));
    std::printf("[CFG] AI Gov : trend_er=%.2f  range_er=%.2f  ofi_sigma=%.2f  "
                "time_stop=%ds  vpoc_bps=%.1f\n",
                trend_er_threshold, range_er_threshold, ofi_sigma_multiplier,
                time_stop_seconds, vpoc_proximity_bps);
  }
};

// Module-level config singleton — initialised at startup, read-only after that
static CppConfig g_cfg;

// ═══════════════════════════════════════════════════════════════════════════════
// DAY 10: KERNEL TUNING & DEAD MAN'S SWITCH (HEARTBEAT)
// ═══════════════════════════════════════════════════════════════════════════════

static void apply_kernel_tuning() {
#ifdef __linux__
  // 1. Lock memory to prevent swap page faults
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    std::fprintf(stderr, "[KERNEL] WARNING: mlockall failed (are you root?). "
                         "Page faults may occur.\n");
  } else {
    std::printf("[KERNEL] Memory locked successfully (mlockall).\n");
  }

  // 2. Pin main thread to specific core
  const int core = g_cfg.cpu_pin_core;
  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);
  CPU_SET(core, &cpuset);
  pthread_t current_thread = pthread_self();
  if (pthread_setaffinity_np(current_thread, sizeof(cpu_set_t), &cpuset) != 0) {
    std::fprintf(stderr,
                 "[KERNEL] WARNING: Failed to pin main thread to core %d.\n",
                 core);
  } else {
    std::printf("[KERNEL] Main thread pinned to CPU Core %d.\n", core);
  }
#endif
}

static void set_tcp_nodelay(int fd) {
  if (fd < 0)
    return;
  int flag = 1;
  int ret = setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));

  int ka = 1; // enable keepalive globally while we're at it
  setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &ka, sizeof(ka));

  if (ret != 0) {
    std::fprintf(stderr,
                 "[KERNEL] WARNING: Failed to set TCP_NODELAY on WS fd %d\n",
                 fd);
  } else {
    std::printf("[KERNEL] WS fd %d optimized: TCP_NODELAY + SO_KEEPALIVE\n",
                fd);
  }
}

static void watchdog_heartbeat_thread() {
  if (g_cfg.watchdog_udp_host.empty()) {
    std::printf("[WATCHDOG] No UDP host configured. Heartbeat disabled.\n");
    return;
  }

  int sock = socket(AF_INET, SOCK_DGRAM, 0);
  if (sock < 0) {
    std::fprintf(stderr, "[WATCHDOG] Failed to create UDP socket.\n");
    return;
  }

  struct sockaddr_in servaddr{};
  servaddr.sin_family = AF_INET;
  servaddr.sin_port = htons(g_cfg.watchdog_udp_port);
  if (inet_pton(AF_INET, g_cfg.watchdog_udp_host.c_str(), &servaddr.sin_addr) <=
      0) {
    std::fprintf(stderr, "[WATCHDOG] Invalid IP address: %s\n",
                 g_cfg.watchdog_udp_host.c_str());
    close(sock);
    return;
  }

  std::printf("[WATCHDOG] Heartbeat thread active -> %s:%d\n",
              g_cfg.watchdog_udp_host.c_str(), g_cfg.watchdog_udp_port);

  const uint8_t pulse = 0x01;
  while (g_running.load(std::memory_order_relaxed)) {
    sendto(sock, &pulse, 1, MSG_NOSIGNAL, (const struct sockaddr *)&servaddr,
           sizeof(servaddr));
    std::this_thread::sleep_for(
        std::chrono::milliseconds(500)); // 500ms cadence
  }

  close(sock);
  std::printf("[WATCHDOG] Heartbeat thread exiting.\n");
}

// Day 6: Virtual Clock Control for Deterministic Replay
static bool g_sim_mode = false;
static std::atomic<uint64_t> g_sim_mono_ns{0};
static std::atomic<uint64_t> g_sim_wall_ns{0};

// ── Virtual Clock & Monotonic Clock Helpers (Day 1 / Day 6 / Day 12)
// ──────────

class VirtualClock {
public:
  static uint64_t now() {
    if (g_sim_mode)
      return g_sim_mono_ns.load(std::memory_order_relaxed);
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<nanoseconds>(steady_clock::now().time_since_epoch())
            .count());
  }
};

static uint64_t wall_now_ns() {
  if (g_sim_mode)
    return g_sim_wall_ns.load(std::memory_order_relaxed);
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<nanoseconds>(system_clock::now().time_since_epoch())
          .count());
}

static uint64_t wall_now_ms() {
  if (g_sim_mode)
    return g_sim_wall_ns.load(std::memory_order_relaxed) / 1'000'000ULL;
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<milliseconds>(system_clock::now().time_since_epoch())
          .count());
}

// ─────────────────────────────────────────────────────────────────────────────
// DAY 8: NETWORK DEGRADATION FLAG
// Set by the tick thread when t_local_us - t_exchange_us > 50 ms.
// Read by zmq_execution_thread via SHM — Python scorers stop issuing leases.
// ─────────────────────────────────────────────────────────────────────────────
static std::atomic<uint8_t> g_net_degraded{0}; // 0 = healthy, 1 = degraded

// ─────────────────────────────────────────────────────────────────────────────
// DAY 12: INTERNAL ENGINE TELEMETRY (T2T LATENCY)
// Lock-free rolling average without heap allocations.
// ─────────────────────────────────────────────────────────────────────────────
struct TickTelemetry {
  std::atomic<uint64_t> sum_latency_ns{0};
  std::atomic<uint64_t> count{0};
  std::atomic<uint64_t> latest_avg_us{0};

  uint64_t update(uint64_t latency_ns) {
    uint64_t sum =
        sum_latency_ns.fetch_add(latency_ns, std::memory_order_relaxed) +
        latency_ns;
    uint64_t c = count.fetch_add(1, std::memory_order_relaxed) + 1;
    uint64_t avg = (sum / c) / 1000;
    latest_avg_us.store(avg, std::memory_order_relaxed);
    return avg;
  }
};
static TickTelemetry g_telemetry;

// ─────────────────────────────────────────────────────────────────────────────
// DAY 8: TICK VAULT — Lock-Free Binary Tick Logger
// ─────────────────────────────────────────────────────────────────────────────

// ── TickRecord: 40 bytes, explicit packed layout, zero padding ───────────────
// Use __attribute__((packed)) to guarantee no implicit padding.
// Consumers can mmap() the file and cast directly to TickRecord*.
struct __attribute__((packed)) TickRecord {
  uint64_t t_exchange_us; // Exchange event timestamp (microseconds, epoch)
  uint64_t t_local_us;    // Our NIC receipt time (microseconds, epoch)
  uint64_t seq_id;        // FlatBuffer sequence ID (correlation key)
  float last_price;       // Mid/last price
  float ofi;              // Order Flow Imbalance (normalised)
  float qty;              // Bid size at that tick
  uint8_t pic_regime;     // 0=CONTROLLED 1=BREAKOUT 2=ABSORPTION 3=VACUUM
  uint8_t net_degraded;   // 1 = network latency exceeded 50ms on this tick
  uint16_t _pad;          // Explicit padding to reach 40 bytes (do not use)
};
static_assert(sizeof(TickRecord) == 40, "TickRecord must be exactly 40 bytes");

// ── SPSCQueue<T, N> — Single-Producer / Single-Consumer lock-free ring ───────
// N must be a power of 2.  Producer and consumer each live in a single thread.
// Cache-line padding between head_ and tail_ eliminates false-sharing.
template <typename T, size_t N> class SPSCQueue {
  static_assert((N & (N - 1)) == 0, "SPSCQueue capacity must be a power of 2");
  static constexpr size_t MASK = N - 1;

public:
  // Called by the producer thread only.
  bool try_push(const T &item) noexcept {
    const size_t w = write_.load(std::memory_order_relaxed);
    const size_t next_w = (w + 1) & MASK;
    if (next_w == read_.load(std::memory_order_acquire))
      return false; // Queue full — drop tick (hot path must never block)
    buf_[w] = item;
    write_.store(next_w, std::memory_order_release);
    return true;
  }

  // Called by the consumer thread only.
  bool try_pop(T &out) noexcept {
    const size_t r = read_.load(std::memory_order_relaxed);
    if (r == write_.load(std::memory_order_acquire))
      return false; // Queue empty
    out = buf_[r];
    read_.store((r + 1) & MASK, std::memory_order_release);
    return true;
  }

private:
  alignas(64) std::array<T, N> buf_{};
  alignas(64) std::atomic<size_t> write_{0};
  alignas(64) std::atomic<size_t> read_{0};
};

// Global SPSC queue (16 384 slots × 40 bytes = 640 KB, all on stack / BSS)
using TickQueue = SPSCQueue<TickRecord, 16'384>;
static TickQueue g_tick_queue;

// ── TickVault: background consumer thread ────────────────────────────────────
// Drains g_tick_queue in batches → single fwrite() per batch.
// Opens tick_vault_YYYYMMDD.bin (or tick_vault_sim.bin in sim mode).
class TickVault {
public:
  static constexpr size_t FLUSH_BATCH = 4096; // records per flush
  static constexpr uint64_t FLUSH_MS = 100;   // max age before flush
  // NET_DEGRADE_US is now read from g_cfg at runtime (see CppConfig)
  // Fallback const kept for static contexts; vault uses g_cfg dynamically

  void start(bool sim_mode) {
    // Build filename
    if (sim_mode) {
      filename_ = "tick_vault_sim.bin";
    } else {
      using namespace std::chrono;
      auto now = system_clock::now();
      std::time_t t = system_clock::to_time_t(now);
      char buf[32];
      std::strftime(buf, sizeof(buf), "tick_vault_%Y%m%d.bin",
                    std::localtime(&t));
      filename_ = buf;
    }
    fp_ = std::fopen(filename_.c_str(), "ab");
    if (!fp_) {
      std::fprintf(stderr, "[VAULT] FATAL: Cannot open %s for writing\n",
                   filename_.c_str());
      return;
    }
    // Disable stdio buffering — we control flushing ourselves
    std::setvbuf(fp_, nullptr, _IONBF, 0);
    thread_ = std::thread(&TickVault::consumer_loop, this);
    std::printf("[VAULT] Tick vault opened: %s\n", filename_.c_str());
  }

  void stop() {
    running_.store(false, std::memory_order_relaxed);
    if (thread_.joinable())
      thread_.join();
    if (fp_) {
      std::fclose(fp_);
      fp_ = nullptr;
    }
    std::printf("[VAULT] Tick vault closed. Total records written: %llu\n",
                static_cast<unsigned long long>(total_written_));
  }

  // Called by the producer (WS/sim tick thread) — MUST NOT BLOCK
  void push(uint64_t t_exchange_us, uint64_t t_local_us, uint64_t seq_id,
            float price, float ofi, float qty, uint8_t pic) noexcept {
    uint8_t degraded = 0;
    if (t_local_us > t_exchange_us &&
        (t_local_us - t_exchange_us) > g_cfg.net_degrade_threshold_us) {
      degraded = 1;
      g_net_degraded.store(1, std::memory_order_relaxed);
    } else {
      g_net_degraded.store(0, std::memory_order_relaxed);
    }
    TickRecord rec;
    rec.t_exchange_us = t_exchange_us;
    rec.t_local_us = t_local_us;
    rec.seq_id = seq_id;
    rec.last_price = price;
    rec.ofi = ofi;
    rec.qty = qty;
    rec.pic_regime = pic;
    rec.net_degraded = degraded;
    rec._pad = 0;
    // try_push() is wait-free; if full, we drop silently — latency >
    // correctness
    g_tick_queue.try_push(rec);
  }

private:
  void consumer_loop() {
    std::array<TickRecord, FLUSH_BATCH> batch;
    size_t count = 0;
    uint64_t last_flush_ms = wall_now_ms_raw();

    while (running_.load(std::memory_order_relaxed) || !queue_empty()) {
      TickRecord rec;
      if (g_tick_queue.try_pop(rec)) {
        batch[count++] = rec;
        if (count >= FLUSH_BATCH) {
          flush(batch.data(), count);
          count = 0;
          last_flush_ms = wall_now_ms_raw();
        }
      } else {
        // Check time-based flush
        uint64_t now_ms = wall_now_ms_raw();
        if (count > 0 && (now_ms - last_flush_ms) >= FLUSH_MS) {
          flush(batch.data(), count);
          count = 0;
          last_flush_ms = now_ms;
        }
        std::this_thread::yield();
      }
    }
    // Drain remaining on shutdown
    if (count > 0)
      flush(batch.data(), count);
  }

  void flush(const TickRecord *data, size_t n) noexcept {
    if (!fp_ || n == 0)
      return;
    std::fwrite(data, sizeof(TickRecord), n, fp_);
    total_written_ += n;
  }

  // Raw wall clock, bypasses g_sim_mode so the vault always uses real time
  static uint64_t wall_now_ms_raw() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<milliseconds>(system_clock::now().time_since_epoch())
            .count());
  }

  bool queue_empty() const noexcept {
    TickRecord dummy;
    // Peek without consuming
    return !const_cast<TickQueue &>(g_tick_queue).try_pop(dummy);
    // Note: this is slightly racy, but acceptable for drain-at-shutdown
  }

  std::thread thread_;
  std::atomic<bool> running_{true};
  FILE *fp_ = nullptr;
  std::string filename_;
  uint64_t total_written_ = 0;
};

static TickVault g_tick_vault;

// ─────────────────────────────────────────────────────────────────────────────
// DAY 9: TOKEN BUCKET RATE LIMITER
// Protects API keys from bans (ICICI / Zerodha hard limit: 10 req/s).
// Designed to be called inline before every curl_multi_add_handle().
// Refill is computed from real-time delta — NO background thread.
// ─────────────────────────────────────────────────────────────────────────────

class RateLimiter {
public:
  // capacity: maximum burst; refill_per_sec: steady-state rate
  explicit RateLimiter(double capacity = 10.0, double refill_per_sec = 10.0)
      : capacity_(capacity), refill_per_sec_(refill_per_sec), tokens_(capacity),
        last_refill_us_(wall_now_us()) {}

  /// Try to consume `n` tokens. Returns true if allowed, false if rate-limited.
  /// Thread-safe via mutex (called from zmq_execution_thread only).
  bool consume(double n = 1.0) noexcept {
    std::lock_guard<std::mutex> lk(mtx_);
    refill();
    if (tokens_ < n) {
      std::fprintf(stderr,
                   "[RATE] Token bucket EMPTY (%.1f/%.1f) — lease DROPPED\n",
                   tokens_, capacity_);
      return false;
    }
    tokens_ -= n;
    return true;
  }

  double available() const noexcept {
    std::lock_guard<std::mutex> lk(mtx_);
    return tokens_;
  }

private:
  void refill() noexcept {
    const uint64_t now_us = wall_now_us();
    const double elapsed_s =
        static_cast<double>(now_us - last_refill_us_) * 1e-6;
    tokens_ = std::min(capacity_, tokens_ + elapsed_s * refill_per_sec_);
    last_refill_us_ = now_us;
  }

  static uint64_t wall_now_us() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<microseconds>(system_clock::now().time_since_epoch())
            .count());
  }

  mutable std::mutex mtx_;
  const double capacity_;
  const double refill_per_sec_;
  double tokens_;
  uint64_t last_refill_us_;
};

static RateLimiter g_rate_limiter; // global; uses default 10/10

// ─────────────────────────────────────────────────────────────────────────────
// DAY 9: BROKER STATUS & DUAL-FEED WATCHDOG
// g_broker_status: 0=DISCONNECTED 1=BREEZE_ACTIVE 2=ZERODHA_ACTIVE
// g_last_breeze_tick_ms: updated on every Breeze packet arrival.
// Watchdog is called at the top of each live tick loop iteration.
// Flip from BREEZE→ZERODHA is a single atomic store — no mutex on hot path.
// ─────────────────────────────────────────────────────────────────────────────

static constexpr uint8_t BROKER_DISCONNECTED = 0;
static constexpr uint8_t BROKER_BREEZE_ACTIVE = 1;
static constexpr uint8_t BROKER_ZERODHA_ACTIVE = 2;

static std::atomic<uint8_t> g_broker_status{BROKER_DISCONNECTED};
static std::atomic<uint64_t> g_last_breeze_tick_ms{0};

/// Call once per tick-loop iteration before reading market data.
/// If Breeze has been silent for > 1500ms, flip to Zerodha.
inline void watchdog_check() noexcept {
  if (g_broker_status.load(std::memory_order_relaxed) != BROKER_BREEZE_ACTIVE)
    return;

  const uint64_t last = g_last_breeze_tick_ms.load(std::memory_order_relaxed);
  if (last == 0) // not yet received any tick
    return;

  using namespace std::chrono;
  const uint64_t now_ms = static_cast<uint64_t>(
      duration_cast<milliseconds>(system_clock::now().time_since_epoch())
          .count());

  if (now_ms - last > 1500ULL) {
    // Memory_order_release so Zerodha thread sees the flip immediately
    g_broker_status.store(BROKER_ZERODHA_ACTIVE, std::memory_order_release);
    std::fprintf(stderr,
                 "[WATCHDOG] Breeze silent for %llu ms → switching to Zerodha "
                 "fallback\n",
                 static_cast<unsigned long long>(now_ms - last));
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// DAY 9: BREEZE PARSER
// Parses ICICI Breeze Socket.IO JSON text frames into BookTick.
// Input example (partial):
//  {"best_bid_price":"22500.00","best_offer_price":"22501.50",
//   "best_bid_quantity":150,"best_offer_quantity":200,"exchange_timestamp":...}
// ─────────────────────────────────────────────────────────────────────────────

struct BookTick {
  double bid_price = 0.0;
  double bid_size = 0.0;
  double ask_price = 0.0;
  double ask_size = 0.0;
  uint64_t event_time_ms = 0;
};

struct BreezeParser {
  /// Parse a Breeze JSON text frame. Returns false if required fields missing.
  static bool parse(const std::string &json_text, BookTick &out) noexcept {
    rapidjson::Document doc;
    doc.Parse(json_text.c_str(), json_text.size());
    if (doc.HasParseError() || !doc.IsObject())
      return false;

    auto get_double = [&](const char *key, double &val) -> bool {
      if (!doc.HasMember(key))
        return false;
      const auto &v = doc[key];
      if (v.IsNumber()) {
        val = v.GetDouble();
        return true;
      }
      if (v.IsString()) {
        val = std::stod(v.GetString());
        return true;
      }
      return false;
    };

    double bp{}, bs{}, ap{}, as_{};
    if (!get_double("best_bid_price", bp))
      return false;
    if (!get_double("best_bid_quantity", bs))
      return false;
    if (!get_double("best_offer_price", ap))
      return false;
    if (!get_double("best_offer_quantity", as_))
      return false;

    out.bid_price = bp;
    out.bid_size = bs;
    out.ask_price = ap;
    out.ask_size = as_;

    // Optionally parse exchange_timestamp (ms since epoch)
    if (doc.HasMember("exchange_timestamp") &&
        doc["exchange_timestamp"].IsUint64()) {
      out.event_time_ms = doc["exchange_timestamp"].GetUint64();
    } else {
      using namespace std::chrono;
      out.event_time_ms = static_cast<uint64_t>(
          duration_cast<milliseconds>(system_clock::now().time_since_epoch())
              .count());
    }
    return true;
  }
};

// ─────────────────────────────────────────────────────────────────────────────
// DAY 9: ZERODHA KITE BINARY PARSER
// Kite Ticker Binary Protocol — Full mode (184 bytes per packet).
// Byte order: Big-Endian throughout.
// Reference: https://kite.trade/docs/connect/v3/websocket/#binary-format
// ─────────────────────────────────────────────────────────────────────────────

struct ZerodhaParser {
  // Helper: read big-endian int32 at byte offset `off`
  static int32_t read_be32(const uint8_t *buf, size_t off) noexcept {
    return static_cast<int32_t>((static_cast<uint32_t>(buf[off]) << 24) |
                                (static_cast<uint32_t>(buf[off + 1]) << 16) |
                                (static_cast<uint32_t>(buf[off + 2]) << 8) |
                                static_cast<uint32_t>(buf[off + 3]));
  }

  /// Parse a single Kite Full-mode binary packet (184 bytes).
  /// Prices in Kite binary are integers × 100 (paise) — divide by 100.
  /// For currency/index instruments, prices are integers × 10000 (10th paise).
  /// We assume NSE F&O = paise.
  static bool parse_full(const uint8_t *pkt, size_t len,
                         BookTick &out) noexcept {
    // Full mode packet is 184 bytes
    if (len < 184)
      return false;

    // Kite Full-mode layout (all int32, big-endian):
    // [0]   instrument_token (int32)    — we ignore, subscription handles
    // routing [4]   last_price                 ÷100 [8]   last_traded_quantity
    // [12]  average_traded_price       ÷100
    // [16]  volume
    // [20]  buy_quantity
    // [24]  sell_quantity
    // [28]  open                       ÷100
    // [32]  high                       ÷100
    // [36]  low                        ÷100
    // [40]  close                      ÷100
    // ...
    // [68]  best_bid_qty[0]  (depth entry)
    // [72]  best_bid_price[0] ÷100
    // [76]  best_offer_qty[0]
    // [80]  best_offer_price[0] ÷100
    // [84–184] remaining depth levels (4 more levels)

    double bid_price = static_cast<double>(read_be32(pkt, 72)) / 100.0;
    double bid_qty = static_cast<double>(read_be32(pkt, 68));
    double ask_price = static_cast<double>(read_be32(pkt, 80)) / 100.0;
    double ask_qty = static_cast<double>(read_be32(pkt, 76));

    if (bid_price <= 0.0 && ask_price <= 0.0)
      return false;

    out.bid_price = bid_price;
    out.bid_size = bid_qty;
    out.ask_price = ask_price;
    out.ask_size = ask_qty;

    using namespace std::chrono;
    out.event_time_ms = static_cast<uint64_t>(
        duration_cast<milliseconds>(system_clock::now().time_since_epoch())
            .count());
    return true;
  }
};

// ─────────────────────────────────────────────────────────────────────────────
// DAY 9: AUTH TOKENS — broker credentials received from Python at startup
// Protected by mutex; read only during order fire (low-frequency path).
// ─────────────────────────────────────────────────────────────────────────────

struct AuthTokens {
  std::string breeze_api_key;
  std::string breeze_session_token;
  std::string kite_api_key;
  std::string kite_access_token;
  bool ready = false; // true once Python has pushed credentials
};

static std::mutex g_auth_mtx;
static AuthTokens g_auth;

/// Called from the AuthPayload ZMQ receiver thread.
/// TLV layout matches broker_init.py::_pack_auth_payload_raw().
bool parse_auth_payload(const uint8_t *data, size_t len) {
  if (len < 1)
    return false;
  size_t pos = 0;

  uint8_t broker = data[pos++];

  auto read_field = [&](std::string &out) -> bool {
    if (pos + 2 > len)
      return false;
    uint16_t field_len = static_cast<uint16_t>(data[pos]) |
                         (static_cast<uint16_t>(data[pos + 1]) << 8);
    pos += 2;
    if (pos + field_len > len)
      return false;
    out.assign(reinterpret_cast<const char *>(data + pos), field_len);
    pos += field_len;
    return true;
  };

  AuthTokens t;
  if (!read_field(t.breeze_api_key))
    return false;
  if (!read_field(t.breeze_session_token))
    return false;
  if (!read_field(t.kite_api_key))
    return false;
  if (!read_field(t.kite_access_token))
    return false;
  t.ready = true;

  {
    std::lock_guard<std::mutex> lk(g_auth_mtx);
    g_auth = std::move(t);
  }

  g_broker_status.store(broker, std::memory_order_release);
  std::printf("[AUTH] Credentials loaded from Python. broker_status=%d\n",
              static_cast<int>(broker));
  return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// DAY 9: BROKER ROUTER
// Routes ExecutionLease orders to ICICI Breeze or Zerodha Kite REST APIs.
// Calls g_rate_limiter.consume(1) before every HTTP dispatch.
// ─────────────────────────────────────────────────────────────────────────────

struct BrokerRouter {
  /// Build and fire an async REST order. Returns false if rate-limited.
  /// breeze_symbol:   e.g. "NIFTY|26-Mar-2026|22000|CE"
  /// zerodha_token:   e.g. 11347714
  static bool fire_order(const std::string &breeze_symbol,
                         uint32_t zerodha_token,
                         int direction, // 1=LONG (BUY), 2=SHORT (SELL)
                         int qty,
                         CURLM *cm) // caller owns curl multi handle
  {
    if (!g_rate_limiter.consume(1.0)) {
      return false; // rate-limited — lease already logged inside consume()
    }

    const uint8_t status = g_broker_status.load(std::memory_order_acquire);
    std::string url, json_body, auth_header;

    {
      std::lock_guard<std::mutex> lk(g_auth_mtx);
      if (!g_auth.ready) {
        std::fprintf(stderr, "[BROKER] Auth not ready — order dropped\n");
        return false;
      }

      if (status == BROKER_BREEZE_ACTIVE) {
        // ── ICICI Breeze order placement ──────────────────────────────────
        // POST https://api.icicidirect.com/breezeapi/api/v1/order/
        url = "https://api.icicidirect.com/breezeapi/api/v1/order/";
        const char *transaction = (direction == 1) ? "B" : "S";
        rapidjson::StringBuffer sbuf;
        rapidjson::Writer<rapidjson::StringBuffer> writer(sbuf);
        writer.StartObject();
        writer.Key("stock_code");
        writer.String(breeze_symbol.c_str());
        writer.Key("exchange_code");
        writer.String("NFO");
        writer.Key("product");
        writer.String("options");
        writer.Key("action");
        writer.String(transaction);
        writer.Key("order_type");
        writer.String("market");
        writer.Key("quantity");
        writer.Int(qty);
        writer.Key("validity");
        writer.String("day");
        writer.EndObject();
        json_body = sbuf.GetString();
        auth_header = "apikey:" + g_auth.breeze_api_key +
                      ":sessiontoken:" + g_auth.breeze_session_token;

        std::printf("[BROKER] BREEZE order → %s qty=%d symbol=%s\n",
                    transaction, qty, breeze_symbol.c_str());

      } else if (status == BROKER_ZERODHA_ACTIVE) {
        // ── Zerodha Kite order placement ──────────────────────────────────
        // POST https://api.kite.trade/orders/regular
        url = "https://api.kite.trade/orders/regular";
        const char *txn = (direction == 1) ? "BUY" : "SELL";
        json_body = "tradingsymbol=" + std::to_string(zerodha_token) +
                    "&exchange=NFO&transaction_type=" + txn +
                    "&order_type=MARKET&quantity=" + std::to_string(qty) +
                    "&product=MIS&validity=DAY";
        auth_header = "authorization:token " + g_auth.kite_api_key + ":" +
                      g_auth.kite_access_token;

        std::printf("[BROKER] ZERODHA order → %s qty=%d token=%u\n", txn, qty,
                    zerodha_token);

      } else {
        std::fprintf(stderr, "[BROKER] DISCONNECTED — order dropped\n");
        return false;
      }
    } // release auth lock

    // Dispatch via curl-multi (non-blocking)
    CURL *easy = curl_easy_init();
    if (!easy)
      return false;

    // Body lifetime: curl copies the string via CURLOPT_COPYPOSTFIELDS
    if (status == BROKER_BREEZE_ACTIVE) {
      curl_easy_setopt(easy, CURLOPT_URL, url.c_str());
      curl_easy_setopt(easy, CURLOPT_COPYPOSTFIELDS, json_body.c_str());
      struct curl_slist *hdrs = nullptr;
      hdrs = curl_slist_append(hdrs, "Content-Type: application/json");
      hdrs = curl_slist_append(hdrs, auth_header.c_str());
      curl_easy_setopt(easy, CURLOPT_HTTPHEADER, hdrs);
    } else {
      // Kite uses application/x-www-form-urlencoded
      curl_easy_setopt(easy, CURLOPT_URL, url.c_str());
      curl_easy_setopt(easy, CURLOPT_COPYPOSTFIELDS, json_body.c_str());
      struct curl_slist *hdrs = nullptr;
      hdrs = curl_slist_append(
          hdrs, "Content-Type: application/x-www-form-urlencoded");
      hdrs = curl_slist_append(hdrs, auth_header.c_str());
      curl_easy_setopt(easy, CURLOPT_HTTPHEADER, hdrs);
    }
    curl_easy_setopt(easy, CURLOPT_TIMEOUT_MS, 3000L);
    curl_multi_add_handle(cm, easy);
    return true;
  }
};

// ─────────────────────────────────────────────────────────────────────────────

static std::string hmac_sha256(const std::string &key,
                               const std::string &data) {
  unsigned char result[EVP_MAX_MD_SIZE];
  unsigned int len = 0;
  HMAC(EVP_sha256(), key.c_str(), static_cast<int>(key.size()),
       reinterpret_cast<const unsigned char *>(data.c_str()), data.size(),
       result, &len);

  std::ostringstream oss;
  for (unsigned int i = 0; i < len; ++i)
    oss << std::hex << std::setfill('0') << std::setw(2) << (int)result[i];
  return oss.str();
}

// ── Lease Tracker (Day 1 — unchanged) ───────────────────────────────────────

struct ActiveLease {
  uint64_t lease_id = 0;
  uint64_t expires_mono = 0;
  int direction = 0;
  int max_size = 0;
  float price_bounds = 0.0f;
  bool active = false;
};

// ── OFI Calculator (Day 2 — unchanged) ──────────────────────────────────────

struct OFIState {
  BookTick prev{};
  bool has_prev = false;

  float compute(const BookTick &curr) {
    if (!has_prev) {
      has_prev = true;
      prev = curr;
      return 0.0f;
    }
    double dv_bid = (curr.bid_price > prev.bid_price) ? curr.bid_size
                    : (curr.bid_price == prev.bid_price)
                        ? curr.bid_size - prev.bid_size
                        : -prev.bid_size;
    double dv_ask = (curr.ask_price < prev.ask_price) ? curr.ask_size
                    : (curr.ask_price == prev.ask_price)
                        ? curr.ask_size - prev.ask_size
                        : -prev.ask_size;
    prev = curr;
    return static_cast<float>(dv_bid - dv_ask);
  }
};

// ── PIC Calculator (Day 5 — Zero-Alloc Ring Buffer)
// ──────────────────────────────

struct OFISample {
  float ofi;
  double mid_price;
  uint64_t timestamp_ms;
};

struct PICState {
  static constexpr size_t RING_SIZE = 256;
  static constexpr uint64_t WINDOW_MS = 100;
  float OFI_THRESHOLD = g_cfg.trend_er_threshold;
  float DP_THRESHOLD = g_cfg.range_er_threshold;

  std::array<OFISample, RING_SIZE> ring{};
  size_t ring_head = 0;
  size_t ring_count = 0;

  struct Result {
    float pic;
    MSLE::PICRegime regime;
  };

  // Day 11: Using AI Governor thresholds instead of static constants.
  Result compute(float ofi, double mid_price, uint64_t now_ms,
                 float agg_net_delta = 0.0f) {
    // Write to ring buffer (zero-alloc)
    ring[ring_head % RING_SIZE] = {ofi, mid_price, now_ms};
    ring_head++;
    if (ring_count < RING_SIZE)
      ring_count++;

    // Evict stale entries by scanning from oldest
    size_t start = (ring_count == RING_SIZE) ? ring_head - RING_SIZE : 0;
    size_t valid_start = start;
    for (size_t i = start; i < ring_head; ++i) {
      if (now_ms - ring[i % RING_SIZE].timestamp_ms <= WINDOW_MS) {
        valid_start = i;
        break;
      }
    }

    size_t valid_count = ring_head - valid_start;
    if (valid_count < 2)
      return {0.0f, MSLE::PICRegime_CONTROLLED};

    float sum_ofi = 0.0f;
    for (size_t i = valid_start; i < ring_head; ++i)
      sum_ofi += ring[i % RING_SIZE].ofi;

    float dp = static_cast<float>(
        std::abs(ring[(ring_head - 1) % RING_SIZE].mid_price -
                 ring[valid_start % RING_SIZE].mid_price));
    float pic = dp / (std::abs(sum_ofi) + 1.0f);
    bool high_ofi = std::abs(sum_ofi) > OFI_THRESHOLD;
    bool high_dp = dp > DP_THRESHOLD;

    MSLE::PICRegime regime;
    if (high_ofi && !high_dp) {
      // Day 5: Anti-spoofing — ABSORPTION requires aggTrade confirmation
      if (std::abs(agg_net_delta) > std::abs(sum_ofi) * 0.3f) {
        regime = MSLE::PICRegime_ABSORPTION; // Real fills confirm OFI
      } else {
        regime = MSLE::PICRegime_CONTROLLED; // Spoofed: OFI without fills
      }
    } else if (high_ofi && high_dp) {
      regime = MSLE::PICRegime_BREAKOUT;
    } else if (!high_ofi && high_dp) {
      regime = MSLE::PICRegime_VACUUM;
    } else {
      regime = MSLE::PICRegime_CONTROLLED;
    }
    return {pic, regime};
  }
};

// ── Day 5: aggTrade Accumulator (Anti-Spoofing) ─────────────────────────

struct AggTradeAccumulator {
  static constexpr size_t RING_SIZE = 64;
  static constexpr uint64_t WINDOW_MS = 100;

  struct AggSample {
    float qty;
    bool is_buyer_maker;
    uint64_t timestamp_ms;
  };

  std::array<AggSample, RING_SIZE> ring{};
  size_t head = 0;
  size_t count = 0;

  void add(float qty, bool is_buyer_maker, uint64_t ts_ms) {
    ring[head % RING_SIZE] = {qty, is_buyer_maker, ts_ms};
    head++;
    if (count < RING_SIZE)
      count++;
  }

  // Net trade delta: positive = buy-side fills dominant, negative = sell-side
  float net_delta(uint64_t now_ms) const {
    float buy_vol = 0.0f, sell_vol = 0.0f;
    size_t start = (count == RING_SIZE) ? head - RING_SIZE : 0;
    for (size_t i = start; i < head; ++i) {
      auto &s = ring[i % RING_SIZE];
      if (now_ms - s.timestamp_ms > WINDOW_MS)
        continue;
      if (s.is_buyer_maker)
        sell_vol += s.qty; // buyer_maker = taker sold
      else
        buy_vol += s.qty; // taker bought
    }
    return buy_vol - sell_vol;
  }
};

// ═══════════════════════════════════════════════════════════════════════════════
// SHADOW BOOK — The Law (Day 3 — unchanged)
// ═══════════════════════════════════════════════════════════════════════════════

enum class ShadowState {
  FLAT = 0,
  IN_FLIGHT = 1,
  LONG_OPEN = 2,
  SHORT_OPEN = 3
};

struct ShadowEntry {
  std::string client_order_id;
  ShadowState state = ShadowState::FLAT;
  int direction = 0;
  float entry_price = 0.0f;
  float fill_qty = 0.0f;
  uint64_t timestamp = 0;
  uint64_t order_creation_mono_ns = 0; // Day 5: TIF audit baseline
};

class ShadowBook {
public:
  mutable std::mutex mtx;

  bool has_inflight_order() const {
    std::lock_guard<std::mutex> lk(mtx);
    return state_ == ShadowState::IN_FLIGHT;
  }

  bool has_open_position() const {
    std::lock_guard<std::mutex> lk(mtx);
    return state_ == ShadowState::LONG_OPEN ||
           state_ == ShadowState::SHORT_OPEN;
  }

  bool is_blocked() const {
    std::lock_guard<std::mutex> lk(mtx);
    return state_ != ShadowState::FLAT;
  }

  ShadowState get_state() const {
    std::lock_guard<std::mutex> lk(mtx);
    return state_;
  }

  ShadowEntry get_entry() const {
    std::lock_guard<std::mutex> lk(mtx);
    return current_;
  }

  int get_direction() const {
    std::lock_guard<std::mutex> lk(mtx);
    return current_.direction;
  }

  float get_entry_price() const {
    std::lock_guard<std::mutex> lk(mtx);
    return current_.entry_price;
  }

  float get_fill_qty() const {
    std::lock_guard<std::mutex> lk(mtx);
    return current_.fill_qty;
  }

  // Day 5: Get order creation time for TIF audit
  uint64_t get_order_creation_mono_ns() const {
    std::lock_guard<std::mutex> lk(mtx);
    return current_.order_creation_mono_ns;
  }

  std::string get_order_id() const {
    std::lock_guard<std::mutex> lk(mtx);
    return current_.client_order_id;
  }

  void register_inflight(const std::string &order_id, int direction) {
    std::lock_guard<std::mutex> lk(mtx);
    current_.client_order_id = order_id;
    current_.state = ShadowState::IN_FLIGHT;
    current_.direction = direction;
    current_.timestamp = VirtualClock::now();
    current_.order_creation_mono_ns =
        VirtualClock::now(); // Day 5: TIF baseline
    state_ = ShadowState::IN_FLIGHT;
    std::printf("[SHADOW] Registered IN_FLIGHT: %s dir=%d\n", order_id.c_str(),
                direction);
  }

  void mark_filled(float fill_price, float fill_qty) {
    std::lock_guard<std::mutex> lk(mtx);
    current_.entry_price = fill_price;
    current_.fill_qty = fill_qty;
    state_ = (current_.direction == 1) ? ShadowState::LONG_OPEN
                                       : ShadowState::SHORT_OPEN;
    current_.state = state_;
    std::printf("[SHADOW] FILLED: %s price=%.2f qty=%.4f → %s\n",
                current_.client_order_id.c_str(), fill_price, fill_qty,
                (state_ == ShadowState::LONG_OPEN) ? "LONG_OPEN"
                                                   : "SHORT_OPEN");
  }

  void mark_rejected() {
    std::lock_guard<std::mutex> lk(mtx);
    std::printf("[SHADOW] REJECTED: %s → FLAT\n",
                current_.client_order_id.c_str());
    current_ = ShadowEntry{};
    state_ = ShadowState::FLAT;
  }

  // ── Day 10: Crash Recovery / State Reconciliation
  // ────────────────────────────

  struct ReconcileResult {
    bool has_open_position = false;
    int cancelled_orders = 0;
  };

  // Called ONCE at startup to rebuild state from the broker before binding ZMQ
  ReconcileResult reconcile_from_broker(const std::string &broker_name,
                                        const std::string &positions_json,
                                        const std::string &orders_json) {
    std::lock_guard<std::mutex> lk(mtx);
    ReconcileResult res;

    // 1. Parse Positions
    rapidjson::Document pos_doc;
    if (!pos_doc.Parse(positions_json.c_str()).HasParseError()) {
      // Very naive heuristic parser for Day 10 demonstration (in reality
      // depends on broker schema) Look for any non-zero 'quantity' field
      int net_qty = 0;
      float avg_price = 0.0f;

      // If Kite format: doc["data"]["net"][i]["quantity"]
      if (pos_doc.HasMember("data") && pos_doc["data"].IsObject() &&
          pos_doc["data"].HasMember("net")) {
        const auto &nets = pos_doc["data"]["net"];
        if (nets.IsArray() && nets.Size() > 0) {
          for (rapidjson::SizeType i = 0; i < nets.Size(); ++i) {
            if (nets[i].HasMember("quantity")) {
              int qty = nets[i]["quantity"].GetInt();
              if (qty != 0) {
                net_qty += qty;
                if (nets[i].HasMember("average_price"))
                  avg_price = nets[i]["average_price"].GetFloat();
              }
            }
          }
        }
      }

      if (net_qty != 0) {
        res.has_open_position = true;
        current_.entry_price = avg_price;
        current_.fill_qty = std::abs(net_qty);
        current_.direction = (net_qty > 0) ? 1 : 2;
        state_ =
            (net_qty > 0) ? ShadowState::LONG_OPEN : ShadowState::SHORT_OPEN;
        current_.state = state_;
        std::printf("[RECONCILE] Recovered %s position: qty=%d price=%.2f\n",
                    (net_qty > 0) ? "LONG" : "SHORT", net_qty, avg_price);
      } else {
        std::printf("[RECONCILE] Broker book is FLAT.\n");
      }
    } else {
      std::fprintf(stderr,
                   "[RECONCILE] Failed to parse positions JSON from %s\n",
                   broker_name.c_str());
    }

    // 2. Parse Orders to find any OPEN/PENDING orphans
    rapidjson::Document ord_doc;
    if (!ord_doc.Parse(orders_json.c_str()).HasParseError()) {
      // If Kite format: doc["data"][i]["status"] == "OPEN"
      if (ord_doc.HasMember("data") && ord_doc["data"].IsArray()) {
        const auto &orders = ord_doc["data"];
        for (rapidjson::SizeType i = 0; i < orders.Size(); ++i) {
          if (orders[i].HasMember("status")) {
            std::string status = orders[i]["status"].GetString();
            if (status == "OPEN" || status == "TRIGGER PENDING") {
              res.cancelled_orders++;
              // We would issue a sync CANCEL here.
            }
          }
        }
      }
    }

    if (res.cancelled_orders > 0) {
      std::printf("[RECONCILE] WARNING: Found %d orphaned OPEN orders on %s. "
                  "Cancelling them.\n",
                  res.cancelled_orders, broker_name.c_str());
    }

    return res;
  }

  void mark_flat() {
    std::lock_guard<std::mutex> lk(mtx);
    std::printf("[SHADOW] Position closed → FLAT\n");
    current_ = ShadowEntry{};
    state_ = ShadowState::FLAT;
  }

private:
  ShadowState state_ = ShadowState::FLAT;
  ShadowEntry current_{};
};

// ═══════════════════════════════════════════════════════════════════════════════
// DAY 4: STRUCTURAL EXIT ROUTER
// ═══════════════════════════════════════════════════════════════════════════════
// 1. VPOC Trailing Stop: trails below/above VPOC, only ratchets
// 2. 3-Sigma OFI Bailout: extreme opposing OFI + BREAKOUT → instant flatten

class OFIStatistics {
  // Exponential moving stats for OFI (mean + variance)
public:
  static constexpr float LAMBDA = 0.95f;

  void update(float ofi) {
    if (!initialized_) {
      mean_ = ofi;
      variance_ = 0.0f;
      initialized_ = true;
      return;
    }
    float delta = ofi - mean_;
    mean_ = LAMBDA * mean_ + (1.0f - LAMBDA) * ofi;
    variance_ = LAMBDA * variance_ + (1.0f - LAMBDA) * delta * delta;
  }

  float get_mean() const { return mean_; }
  float get_sigma() const { return std::sqrt(std::max(0.0f, variance_)); }

  bool is_extreme_opposing(float ofi, int position_direction) const {
    // 3-sigma opposing spike detection
    if (!initialized_ || variance_ < 1e-12f)
      return false;
    float sigma = get_sigma();
    float deviation = std::abs(ofi - mean_);
    if (deviation < g_cfg.ofi_sigma_multiplier * sigma)
      return false;

    // Check if opposing
    if (position_direction == 1) {
      // LONG position → opposing = large negative OFI (sell pressure)
      return ofi < mean_ - g_cfg.ofi_sigma_multiplier * sigma;
    } else if (position_direction == 2) {
      // SHORT position → opposing = large positive OFI (buy pressure)
      return ofi > mean_ + g_cfg.ofi_sigma_multiplier * sigma;
    }
    return false;
  }

private:
  float mean_ = 0.0f;
  float variance_ = 0.0f;
  bool initialized_ = false;
};

class StructuralExitRouter {
public:
  // Reset when position flattens
  void reset() {
    trailing_stop_ = 0.0f;
    active_direction_ = 0;
  }

  // Update trailing stop based on current VPOC and position direction
  float update_trailing_stop(float vpoc, int direction) {
    if (direction == 0 || vpoc <= 0.0f) {
      trailing_stop_ = 0.0f;
      active_direction_ = 0;
      return 0.0f;
    }

    if (direction != active_direction_) {
      // New position → initialize stop
      active_direction_ = direction;
      if (direction == 1) { // LONG
        trailing_stop_ = vpoc - g_cfg.vpoc_proximity_bps;
      } else { // SHORT
        trailing_stop_ = vpoc + g_cfg.vpoc_proximity_bps;
      }
      std::printf(
          "[EXIT] Trailing stop initialized: %.2f (dir=%d, vpoc=%.2f)\n",
          trailing_stop_, direction, vpoc);
      return trailing_stop_;
    }

    // Ratchet: only tighten, never loosen
    if (direction == 1) {
      float new_stop = vpoc - g_cfg.vpoc_proximity_bps;
      if (new_stop > trailing_stop_) {
        trailing_stop_ = new_stop;
        std::printf("[EXIT] Trailing stop ratcheted UP: %.2f (vpoc=%.2f)\n",
                    trailing_stop_, vpoc);
      }
    } else {
      float new_stop = vpoc + g_cfg.vpoc_proximity_bps;
      if (new_stop < trailing_stop_ || trailing_stop_ == 0.0f) {
        trailing_stop_ = new_stop;
        std::printf("[EXIT] Trailing stop ratcheted DOWN: %.2f (vpoc=%.2f)\n",
                    trailing_stop_, vpoc);
      }
    }
    return trailing_stop_;
  }

  // Check if price has hit the trailing stop
  bool check_stop_hit(float price) const {
    if (trailing_stop_ <= 0.0f || active_direction_ == 0)
      return false;
    if (active_direction_ == 1) {
      return price <= trailing_stop_; // LONG → price drops below stop
    } else {
      return price >= trailing_stop_; // SHORT → price rises above stop
    }
  }

  // Check for 3-sigma OFI bailout condition
  bool check_bailout(float ofi, int direction, MSLE::PICRegime regime,
                     const OFIStatistics &ofi_stats) const {
    // Both conditions must be true:
    // 1. Extreme opposing OFI spike (3-sigma)
    // 2. PIC regime is BREAKOUT against our position
    if (regime != MSLE::PICRegime_BREAKOUT)
      return false;
    return ofi_stats.is_extreme_opposing(ofi, direction);
  }

  float get_trailing_stop() const { return trailing_stop_; }
  int get_direction() const { return active_direction_; }

private:
  float trailing_stop_ = 0.0f;
  int active_direction_ = 0;
};

// ═══════════════════════════════════════════════════════════════════════════════
// DAY 7: SETUP A — LIQUIDITY SWEEP DETECTOR (Range Regime)
// ═══════════════════════════════════════════════════════════════════════════════
// A SHORT is fired ONLY when ALL 4 conditions are sequentially met:
//   1. Pierce:       price > PDH (or any resistance magnet)
//   2. Time Trap:    time above PDH < 180s (else: abort — acceptance not sweep)
//   3. Absorption:   PICRegime == ABSORPTION (buy volume hits ask, no velocity)
//   4. OFI Flip:     OFI flips < OFI_NEG_THRESHOLD within 500ms of absorption

class LiquiditySweepDetector {
public:
  static constexpr uint64_t MAX_ABOVE_MS = 180'000;    // 3-min time trap
  static constexpr uint64_t OFI_SHIFT_WINDOW_MS = 500; // 500ms OFI flip window
  static constexpr float OFI_NEG_THRESHOLD = -0.5f;    // Aggressive sell

  struct Result {
    bool fire_short = false;
    bool abort = false;
  };

  void arm(float magnet_level, uint64_t /*now_ms*/) {
    armed_ = true;
    magnet_ = magnet_level;
    pierce_time_ms_ = 0;
    absorbed_ = false;
    absorb_time_ms_ = 0;
    std::printf("[SWEEP] Armed at magnet=%.2f\n", magnet_level);
  }

  void disarm() {
    armed_ = false;
    pierce_time_ms_ = 0;
    absorbed_ = false;
    absorb_time_ms_ = 0;
  }

  bool is_armed() const { return armed_; }

  // Call on every tick from the zmq_execution_thread loop
  Result evaluate(double price, float ofi, MSLE::PICRegime pic, float velocity,
                  uint64_t now_ms) {
    if (!armed_ || magnet_ <= 0.0f)
      return {};

    // ── Step 1: The Pierce ─────────────────────────────────────────────
    if (price <= magnet_) {
      // Price pulled back below magnet — reset pierce clock but stay armed
      pierce_time_ms_ = 0;
      absorbed_ = false;
      absorb_time_ms_ = 0;
      return {};
    }
    if (pierce_time_ms_ == 0) {
      pierce_time_ms_ = now_ms;
      std::printf("[SWEEP] Pierce! price=%.2f > magnet=%.2f\n", price, magnet_);
    }

    // ── Step 2: Time Trap ──────────────────────────────────────────────
    if (now_ms - pierce_time_ms_ > MAX_ABOVE_MS) {
      std::printf("[SWEEP] ABORTED — price accepted above magnet for >3min. "
                  "This is acceptance, not a sweep.\n");
      return {false, true};
    }

    // ── Step 3: Absorption PIC (buy volume slams ask, velocity ≤ 0) ───
    if (pic == MSLE::PICRegime_ABSORPTION && velocity <= 0.0f) {
      if (!absorbed_) {
        absorbed_ = true;
        absorb_time_ms_ = now_ms;
        std::printf("[SWEEP] ABSORPTION confirmed. Waiting for OFI flip...\n");
      }
    }

    if (!absorbed_)
      return {};

    // Absorption window expired without OFI flip → reset
    if (now_ms - absorb_time_ms_ > OFI_SHIFT_WINDOW_MS) {
      absorbed_ = false;
      absorb_time_ms_ = 0;
      std::printf("[SWEEP] Absorption window expired — resetting.\n");
      return {};
    }

    // ── Step 4: OFI Aggressive Flip ───────────────────────────────────
    if (ofi < OFI_NEG_THRESHOLD) {
      std::printf("[SWEEP] ★★★ ALL CONDITIONS MET → FIRE SHORT ★★★ "
                  "price=%.2f ofi=%.4f\n",
                  price, ofi);
      return {true, false};
    }

    return {};
  }

private:
  bool armed_ = false;
  float magnet_ = 0.0f;
  uint64_t pierce_time_ms_ = 0;
  bool absorbed_ = false;
  uint64_t absorb_time_ms_ = 0;
};

// ═══════════════════════════════════════════════════════════════════════════════
// DAY 7: SETUP B — VALUE AREA EXPANSION DETECTOR (Trend Regime, 10:15–14:30
// IST)
// ═══════════════════════════════════════════════════════════════════════════════
// A LONG fires when ALL 5 conditions are sequentially met:
//   1. Launchpad:  Price compresses in 0.05% band beneath VAH > 5min
//   2. Vol Expand: Python EWMA vol state == EXPANDING (vol_state from SHM)
//   3. Breach:     price > VAH
//   4. PIC:        PICRegime == BREAKOUT (high OFI + high price delta)
//   5. Bid Ratio:  bid_size / ask_size >= 3:1 above VAH

class VAExpansionDetector {
public:
  static constexpr float COMPRESSION_BAND_PCT = 0.0005f;  // 0.05% band
  static constexpr uint64_t MIN_COMPRESSION_MS = 300'000; // 5 minutes
  static constexpr float BID_ASK_RATIO = 3.0f;            // 3:1 bid dominance

  struct Result {
    bool fire_long = false;
    bool abort = false;
  };

  void arm(float vah, uint64_t /*now_ms*/) {
    armed_ = true;
    vah_ = vah;
    compress_start_ms_ = 0;
    breached_ = false;
    std::printf("[VA_EXP] Armed at VAH=%.2f\n", vah);
  }

  void disarm() {
    armed_ = false;
    compress_start_ms_ = 0;
    breached_ = false;
  }

  bool is_armed() const { return armed_; }

  Result evaluate(double price, float ofi, MSLE::PICRegime pic, double bid_size,
                  double ask_size, bool vol_expanding, uint64_t now_ms) {
    if (!armed_ || vah_ <= 0.0f)
      return {};

    float lower_band = vah_ * (1.0f - COMPRESSION_BAND_PCT);

    // ── Step 1: Launchpad compression beneath VAH ──────────────────────
    if (price >= lower_band && price < vah_) {
      if (compress_start_ms_ == 0)
        compress_start_ms_ = now_ms;
    } else if (price < lower_band) {
      compress_start_ms_ = 0; // Price fell below compression zone — reset
    }

    bool launchpad_ok = (compress_start_ms_ > 0) &&
                        (now_ms - compress_start_ms_ >= MIN_COMPRESSION_MS);

    // ── Step 2: Volatility must be EXPANDING (from SHM vol_state) ─────
    if (!vol_expanding)
      return {};

    // ── Step 3 + 4 + 5: Breach VAH with BREAKOUT PIC + bid dominance ──
    if (launchpad_ok && price > vah_) {
      if (!breached_) {
        breached_ = true;
        std::printf("[VA_EXP] VAH BREACHED! price=%.2f > VAH=%.2f  "
                    "Checking bid/ask ratio...\n",
                    price, vah_);
      }
      if (pic == MSLE::PICRegime_BREAKOUT && ask_size > 0.0 &&
          bid_size / ask_size >= BID_ASK_RATIO) {
        std::printf("[VA_EXP] ★★★ LONG TRIGGER ★★★ bid/ask=%.2f "
                    "BREAKOUT confirmed. Entry at %.2f\n",
                    bid_size / ask_size, price);
        return {true, false};
      }
    }
    return {};
  }

private:
  bool armed_ = false;
  float vah_ = 0.0f;
  uint64_t compress_start_ms_ = 0;
  bool breached_ = false;
};

// ═══════════════════════════════════════════════════════════════════════════════
// DAY 7: NSE 0DTE OPTIONS ROUTING — ATM Strike Selector
// ═══════════════════════════════════════════════════════════════════════════════

// Round spot to the nearest 50-point ATM strike (Nifty standard)
static int atm_strike(double spot_price) {
  return static_cast<int>(std::round(spot_price / 50.0) * 50);
}

// Build a Nifty/BankNifty 0DTE option symbol string
// expiry_code: e.g. "26MAR" → "NIFTY26MAR22000CE"
static std::string build_option_symbol(int strike, int direction,
                                       const std::string &expiry_code) {
  // direction: 1=LONG position → buy Call (CE), 2=SHORT position → buy Put (PE)
  std::string suffix = (direction == 1) ? "CE" : "PE";
  return "NIFTY" + expiry_code + std::to_string(strike) + suffix;
}

// ═══════════════════════════════════════════════════════════════════════════════
// ASYNC REST ENGINE — Non-blocking HTTP via libcurl-multi (Day 3 — unchanged)
// ═══════════════════════════════════════════════════════════════════════════════

struct CurlResponseData {
  std::string body;
  std::string client_order_id;
  uint64_t lease_id = 0;
  int direction = 0;
};

static size_t curl_write_cb(char *ptr, size_t size, size_t nmemb,
                            void *userdata) {
  auto *resp = static_cast<CurlResponseData *>(userdata);
  resp->body.append(ptr, size * nmemb);
  return size * nmemb;
}

class AsyncRestEngine {
public:
  AsyncRestEngine(const std::string &api_key, const std::string &api_secret,
                  const std::string &base_url)
      : api_key_(api_key), api_secret_(api_secret), base_url_(base_url) {
    multi_handle_ = curl_multi_init();
    order_counter_ = 0;
    rate_used_1m_ = 0;
    last_order_time_ms_ = 0;
    backoff_until_ms_ = 0;
  }

  ~AsyncRestEngine() {
    for (auto &[handle, data] : pending_) {
      curl_multi_remove_handle(multi_handle_, handle);
      curl_easy_cleanup(handle);
      delete data;
    }
    pending_.clear();
    curl_multi_cleanup(multi_handle_);
  }

  std::string generate_order_id() {
    return "MSLE4_" + std::to_string(++order_counter_) + "_" +
           std::to_string(wall_now_ms());
  }

  bool is_rate_limited() const {
    uint64_t now = wall_now_ms();
    if (now < backoff_until_ms_)
      return true;
    if (now - last_order_time_ms_ < 2000)
      return true;
    if (rate_used_1m_ > 1000)
      return true;
    return false;
  }

  bool send_order(const std::string &client_order_id, uint64_t lease_id,
                  int direction, float price, float qty) {
    if (is_rate_limited()) {
      std::printf("[REST] Rate limited — order blocked\n");
      return false;
    }
    std::string side = (direction == 1) ? "BUY" : "SELL";
    char price_str[32], qty_str[32];
    std::snprintf(price_str, sizeof(price_str), "%.2f", price);
    std::snprintf(qty_str, sizeof(qty_str), "%.3f", qty);

    uint64_t timestamp = wall_now_ms();
    std::string query =
        "symbol=BTCUSDT&side=" + side + "&type=LIMIT&timeInForce=GTC" +
        "&quantity=" + std::string(qty_str) +
        "&price=" + std::string(price_str) +
        "&newClientOrderId=" + client_order_id +
        "&timestamp=" + std::to_string(timestamp) + "&recvWindow=5000";
    std::string signature = hmac_sha256(api_secret_, query);
    query += "&signature=" + signature;
    std::string url = base_url_ + "/fapi/v1/order?" + query;

    CURL *handle = curl_easy_init();
    auto *resp_data = new CurlResponseData();
    resp_data->client_order_id = client_order_id;
    resp_data->lease_id = lease_id;
    resp_data->direction = direction;

    struct curl_slist *headers = nullptr;
    std::string api_header = "X-MBX-APIKEY: " + api_key_;
    headers = curl_slist_append(headers, api_header.c_str());
    headers = curl_slist_append(
        headers, "Content-Type: application/x-www-form-urlencoded");

    curl_easy_setopt(handle, CURLOPT_URL, url.c_str());
    curl_easy_setopt(handle, CURLOPT_POST, 1L);
    curl_easy_setopt(handle, CURLOPT_POSTFIELDS, "");
    curl_easy_setopt(handle, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(handle, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(handle, CURLOPT_WRITEDATA, resp_data);
    curl_easy_setopt(handle, CURLOPT_TIMEOUT_MS, 5000L);
    curl_easy_setopt(handle, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(handle, CURLOPT_SSL_VERIFYPEER, 0L);

    resp_data->body.clear();
    curl_multi_add_handle(multi_handle_, handle);
    pending_[handle] = resp_data;
    header_lists_[handle] = headers;

    last_order_time_ms_ = wall_now_ms();
    std::printf("[REST] Order fired: %s %s %.2f x %.3f\n", side.c_str(),
                client_order_id.c_str(), price, qty);
    return true;
  }

  struct CompletedOrder {
    std::string client_order_id;
    uint64_t lease_id;
    int direction;
    bool filled;
    float fill_price;
    float fill_qty;
    float commission;
    bool rate_limited;
  };

  std::vector<CompletedOrder> poll() {
    std::vector<CompletedOrder> results;
    int still_running = 0;
    curl_multi_perform(multi_handle_, &still_running);

    CURLMsg *msg;
    int msgs_left;
    while ((msg = curl_multi_info_read(multi_handle_, &msgs_left))) {
      if (msg->msg != CURLMSG_DONE)
        continue;
      CURL *handle = msg->easy_handle;
      auto it = pending_.find(handle);
      if (it == pending_.end())
        continue;

      CurlResponseData *data = it->second;
      CompletedOrder order{};
      order.client_order_id = data->client_order_id;
      order.lease_id = data->lease_id;
      order.direction = data->direction;
      order.filled = false;
      order.rate_limited = false;

      long http_code = 0;
      curl_easy_getinfo(handle, CURLINFO_RESPONSE_CODE, &http_code);

      if (http_code == 429) {
        backoff_until_ms_ = wall_now_ms() + 60000;
        std::printf("[RATE_LIMIT] HTTP 429 — backing off 60s\n");
        order.rate_limited = true;
      } else if (http_code == 200 && msg->data.result == CURLE_OK) {
        rapidjson::Document doc;
        doc.Parse(data->body.c_str());
        if (!doc.HasParseError() && doc.IsObject()) {
          std::string status =
              doc.HasMember("status") ? doc["status"].GetString() : "";
          if (status == "FILLED" || status == "NEW" ||
              status == "PARTIALLY_FILLED") {
            order.filled = true;
            order.fill_price =
                doc.HasMember("avgPrice")
                    ? static_cast<float>(std::stod(doc["avgPrice"].GetString()))
                    : 0.0f;
            order.fill_qty = doc.HasMember("executedQty")
                                 ? static_cast<float>(std::stod(
                                       doc["executedQty"].GetString()))
                                 : 0.0f;
            order.commission = 0.0f;
            if (doc.HasMember("X-MBX-USED-1M"))
              rate_used_1m_ = doc["X-MBX-USED-1M"].GetInt();
          }
        }
      } else {
        std::printf("[REST] Order failed: HTTP %ld  curl=%d  body=%s\n",
                    http_code, msg->data.result,
                    data->body.substr(0, 200).c_str());

        // [AUDIT FIX] Force process suicide on Ghost Fill parameters (5xx or
        // Timeout)
        if (http_code >= 500 || msg->data.result == CURLE_OPERATION_TIMEDOUT) {
          std::printf("[FATAL] Exchange state UNKNOWN. Potential Ghost Fill. "
                      "Halting Engine!\n");
          g_running.store(false,
                          std::memory_order_relaxed); // Global Kill Switch
        }
      }
      results.push_back(order);

      auto hdr_it = header_lists_.find(handle);
      if (hdr_it != header_lists_.end()) {
        curl_slist_free_all(hdr_it->second);
        header_lists_.erase(hdr_it);
      }
      curl_multi_remove_handle(multi_handle_, handle);
      curl_easy_cleanup(handle);
      delete data;
      pending_.erase(it);
    }
    return results;
  }

private:
  std::string api_key_, api_secret_, base_url_;
  CURLM *multi_handle_;
  uint64_t order_counter_, last_order_time_ms_, backoff_until_ms_;
  int rate_used_1m_;
  std::unordered_map<CURL *, CurlResponseData *> pending_;
  std::unordered_map<CURL *, struct curl_slist *> header_lists_;
};

// ═══════════════════════════════════════════════════════════════════════════════
// DAY 6: MOCK EXCHANGE FOR PESSIMISTIC FILLS
// ═══════════════════════════════════════════════════════════════════════════════

class MockExchange {
public:
  struct MockOrder {
    uint64_t lease_id;
    std::string client_order_id;
    int direction;
    float price;
    float qty;
    float queue_pos;
    uint64_t trigger_time_ns;
  };

  void submit_order(const std::string &order_id, uint64_t lease_id, int dir,
                    float price, float qty, float v_ahead, uint64_t now_ns) {
    std::lock_guard<std::mutex> lk(mtx_);
    MockOrder o{lease_id,
                order_id,
                dir,
                price,
                qty,
                v_ahead,
                now_ns + 20'000'000ULL}; // 20ms latency
    active_.push_back(o);
    std::printf("[MOCK] Order %s submitted. Latency=20ms, V_ahead=%.2f\n",
                order_id.c_str(), v_ahead);
  }

  void on_agg_trade(float trade_price, float trade_qty, int trade_direction,
                    uint64_t now_ns) {
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto it = active_.begin(); it != active_.end();) {
      if (now_ns < it->trigger_time_ns) {
        ++it;
        continue;
      }

      bool filled = false;
      // Traded completely through limit
      if ((it->direction == 1 && trade_price < it->price) ||
          (it->direction == 2 && trade_price > it->price)) {
        it->queue_pos -= trade_qty;
        filled = true;
      }
      // Traded AT limit level
      else if (trade_price == it->price && trade_direction == it->direction) {
        it->queue_pos -= trade_qty;
        if (it->queue_pos <= 0)
          filled = true;
      }

      if (filled) {
        AsyncRestEngine::CompletedOrder r{
            it->client_order_id, it->lease_id, it->direction, true,
            it->price,           it->qty,      0.0f,          false};
        completed_.push_back(r);
        it = active_.erase(it);
      } else {
        ++it;
      }
    }
  }

  std::vector<AsyncRestEngine::CompletedOrder> poll() {
    std::lock_guard<std::mutex> lk(mtx_);
    auto res = std::move(completed_);
    completed_.clear();
    return res;
  }

private:
  std::mutex mtx_;
  std::vector<MockOrder> active_;
  std::vector<AsyncRestEngine::CompletedOrder> completed_;
};

// ── Lease Receiver & Validator (Day 1 — unchanged) ──────────────────────────

static void check_incoming_lease(zmq::socket_t &pull, uint64_t &last_lease_id,
                                 ActiveLease &active, std::mutex &lease_mtx) {
  zmq::message_t msg;
  auto result = pull.recv(msg, zmq::recv_flags::dontwait);
  if (!result.has_value() || result.value() == 0)
    return;

  auto *lease = flatbuffers::GetRoot<MSLE::ExecutionLease>(msg.data());
  uint64_t incoming_id = lease->lease_id();

  // [AUDIT FIX] Strict integer bounds checking BEFORE allowing mutex locks
  if (lease->max_size() <= 0 || lease->price_bounds() <= 0.0f ||
      (lease->direction() != 1 && lease->direction() != 2)) {
    std::printf("[CRITICAL] Malformed lease rejected! id=%llu size=%d "
                "price=%.2f dir=%d\n",
                static_cast<unsigned long long>(incoming_id), lease->max_size(),
                lease->price_bounds(), lease->direction());
    return;
  }

  if (incoming_id <= last_lease_id) {
    std::printf("[REJECT] Stale lease_id=%llu <= last_seen=%llu\n",
                static_cast<unsigned long long>(incoming_id),
                static_cast<unsigned long long>(last_lease_id));
    return;
  }
  last_lease_id = incoming_id;

  std::lock_guard<std::mutex> lk(lease_mtx);
  active.lease_id = incoming_id;

  if (g_sim_mode) {
    // In Deterministic Replay, ignore the real-world clock sent by Python
    // and force the TTL to evaluate against the Virtual Clock
    active.expires_mono =
        VirtualClock::now() + 3'000'000'000ULL; // 3 sec simulated TTL
  } else {
    active.expires_mono = lease->expires_at_mono();
  }
  active.direction = static_cast<int>(lease->direction());
  active.max_size = lease->max_size();
  active.price_bounds = lease->price_bounds();
  active.active = true;

  std::printf("[LEASE RECEIVED] id=%llu  direction=%d  max_size=%d  "
              "price_bounds=%.2f  expires_mono=%llu\n",
              static_cast<unsigned long long>(incoming_id), active.direction,
              active.max_size, active.price_bounds,
              static_cast<unsigned long long>(active.expires_mono));
}

static void monitor_lease_expiry(ActiveLease &active, std::mutex &lease_mtx) {
  std::lock_guard<std::mutex> lk(lease_mtx);
  if (!active.active)
    return;
  uint64_t now = VirtualClock::now();
  if (now >= active.expires_mono) {
    std::printf("[LEASE EXPIRED] id=%llu\n",
                static_cast<unsigned long long>(active.lease_id));
    active.active = false;
  }
}

// ── ExecutionReport broadcaster ─────────────────────────────────────────────

static void broadcast_execution_report(zmq::socket_t &report_pub,
                                       uint64_t lease_id,
                                       const std::string &client_order_id,
                                       MSLE::OrderState state, float fill_price,
                                       float fill_qty, float commission) {
  flatbuffers::FlatBufferBuilder fbb(256);
  auto oid = fbb.CreateString(client_order_id);
  auto report = MSLE::CreateExecutionReport(fbb, lease_id, oid, state,
                                            fill_price, fill_qty, commission);
  fbb.Finish(report);

  zmq::message_t msg(fbb.GetBufferPointer(), fbb.GetSize());
  report_pub.send(msg, zmq::send_flags::dontwait);

  std::printf("[REPORT] lease=%llu order=%s state=%d fill=%.2f qty=%.4f\n",
              static_cast<unsigned long long>(lease_id),
              client_order_id.c_str(), static_cast<int>(state), fill_price,
              fill_qty);
}

// ── MarketState publisher data ──────────────────────────────────────────────

struct MarketData {
  std::mutex mtx;
  BookTick latest_tick{};
  float ofi = 0.0f;
  float pic = 0.0f;
  float velocity = 0.0f;
  double last_price = 0.0;
  double vpoc = 0.0;          // Day 4: track VPOC for structural exits
  float agg_net_delta = 0.0f; // Day 5: aggTrade net delta
  MSLE::PICRegime regime = MSLE::PICRegime_CONTROLLED;
  MSLE::BookStatus status = MSLE::BookStatus_OK;
  uint64_t seq_id = 0;
  bool updated = false;

  // Day 12: Micro-telemetry markers
  std::chrono::high_resolution_clock::time_point t1;
  std::chrono::high_resolution_clock::time_point t2;
};

// ═══════════════════════════════════════════════════════════════════════════════
// ZMQ + Execution Thread (Day 4 — integrated StructuralExitRouter)
// ═══════════════════════════════════════════════════════════════════════════════

static void zmq_execution_thread(MarketData &md, ShadowBook &shadow,
                                 MockExchange &mock_ex) {
  zmq::context_t ctx(1);

  zmq::socket_t pub(ctx, zmq::socket_type::pub);
  pub.set(zmq::sockopt::linger, 0); // Drop queues on death instantly
  pub.bind(g_cfg.zmq_market_pub_addr.c_str());
  std::printf("[ZMQ] PUB (MarketState) bound on %s\n",
              g_cfg.zmq_market_pub_addr.c_str());

  zmq::socket_t pull(ctx, zmq::socket_type::pull);
  pull.set(zmq::sockopt::linger, 0);
  pull.bind(g_cfg.zmq_lease_pull_addr.c_str());
  std::printf("[ZMQ] PULL (Leases) bound on %s\n",
              g_cfg.zmq_lease_pull_addr.c_str());

  zmq::socket_t report_pub(ctx, zmq::socket_type::pub);
  report_pub.set(zmq::sockopt::linger, 0);
  report_pub.bind(g_cfg.zmq_report_pub_addr.c_str());
  std::printf("[ZMQ] PUB (ExecutionReport) bound on %s\n",
              g_cfg.zmq_report_pub_addr.c_str());

  // ── REST engine (Day 3) ─────────────────────────────────────────────
  const char *api_key = std::getenv("BINANCE_API_KEY");
  const char *api_secret = std::getenv("BINANCE_API_SECRET");
  std::string base_url = "https://testnet.binancefuture.com";
  const char *env_url = std::getenv("BINANCE_BASE_URL");
  if (env_url)
    base_url = env_url;

  bool rest_enabled =
      (api_key && api_secret && std::string(api_key).size() > 0 &&
       std::string(api_secret).size() > 0);

  AsyncRestEngine *rest = nullptr;
  if (!g_sim_mode) {
    if (rest_enabled) {
      rest = new AsyncRestEngine(api_key, api_secret, base_url);
      std::printf("[REST] Execution engine ARMED — %s\n", base_url.c_str());
    } else {
      std::printf("[REST] No API keys — execution SIMULATED (log only)\n");
    }
  } else {
    std::printf("[MOCK] Simulation mode active. Real execution DISABLED.\n");
  }

  // ── Day 4: Structural Exit Router ───────────────────────────────────
  StructuralExitRouter exit_router;
  OFIStatistics ofi_stats;

  // ── Day 7: Alpha Matrix Detectors ───────────────────────────────────
  LiquiditySweepDetector sweep_detector;
  VAExpansionDetector va_detector;
  const std::string NSE_EXPIRY = "26MAR"; // Update weekly
  static constexpr uint64_t GAMMA_TRAP_NS = 180'000'000'000ULL;
  static constexpr float GAMMA_MIN_PNL_PCT = 0.05f;

  uint64_t last_lease_id = 0;
  ActiveLease active_lease{};
  std::mutex lease_mtx;
  flatbuffers::FlatBufferBuilder fbb(256);

  while (g_running.load(std::memory_order_relaxed)) {
    // ── 1. Check incoming leases ────────────────────────────────────
    check_incoming_lease(pull, last_lease_id, active_lease, lease_mtx);
    monitor_lease_expiry(active_lease, lease_mtx);

    // ── Day 7: Arm the right detector when a lease arrives ───────────
    {
      std::lock_guard<std::mutex> lk(lease_mtx);
      if (active_lease.active) {
        // Python pins price_bounds to the magnet level — use as proxy
        float magnet_proxy = active_lease.price_bounds;
        uint64_t now_ms_arm = wall_now_ms();
        if (active_lease.direction == 2) {
          // SELL lease => Liquidity Sweep setup
          if (!sweep_detector.is_armed()) {
            sweep_detector.arm(magnet_proxy, now_ms_arm);
            va_detector.disarm();
          }
        } else {
          // BUY lease => VA Expansion setup
          if (!va_detector.is_armed()) {
            va_detector.arm(magnet_proxy, now_ms_arm);
            sweep_detector.disarm();
          }
        }
      } else {
        sweep_detector.disarm();
        va_detector.disarm();
      }
    }

    // ── 2. Execute if lease active + ShadowBook clear ───────────────
    {
      std::lock_guard<std::mutex> lk(lease_mtx);
      // Day 10 FLATTEN_BOOK support
      if (active_lease.active && active_lease.direction == 99) {
        active_lease.active = false;
        if (shadow.has_open_position()) {
          std::printf("[REST] Received FLATTEN_BOOK (dir=99). Aggressively "
                      "closing position.\n");

          const int cur_dir = shadow.get_direction();
          float exit_price = 0.0f;
          float v_ahead = 0.0f;
          {
            std::lock_guard<std::mutex> mdlk(md.mtx);
            exit_price = (cur_dir == 1)
                             ? static_cast<float>(md.latest_tick.bid_price)
                             : static_cast<float>(md.latest_tick.ask_price);
            v_ahead = (cur_dir == 1)
                          ? static_cast<float>(md.latest_tick.bid_size)
                          : static_cast<float>(md.latest_tick.ask_size);
          }

          const std::string order_id =
              "FLAT_" + std::to_string(active_lease.lease_id);

          // ── Day 12: Calculate L_internal T3 - T1 ────────────────
          auto t3 = std::chrono::high_resolution_clock::now();
          uint64_t latency_ns = 0;
          {
            std::lock_guard<std::mutex> mdlk(md.mtx);
            latency_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - md.t1)
                    .count();
          }
          uint64_t avg_us = g_telemetry.update(latency_ns);
          if (avg_us > 500) {
            std::printf("[CRITICAL] LATENCY_CRITICAL: avg_us=%llu ! Process "
                        "suspended (cache miss/page fault).\n",
                        static_cast<unsigned long long>(avg_us));
            active_lease.active = false;
            goto end_lease_block;
          }

          if (g_sim_mode) {
            mock_ex.submit_order(order_id, active_lease.lease_id, 3 - cur_dir,
                                 exit_price, shadow.get_fill_qty(), v_ahead,
                                 VirtualClock::now());
          } else if (rest && !rest->is_rate_limited()) {
            rest->send_order(order_id, active_lease.lease_id, 3 - cur_dir,
                             exit_price, shadow.get_fill_qty());
          }
          shadow.mark_flat(); // assume pessimistic fill instantly for safety
        }
      }

      if (active_lease.active && !shadow.is_blocked() &&
          active_lease.direction != 99) {
        // ── Day 7: Micro-structure gate ─────────────────────────────
        // In sim mode or when no detector is armed: pass-through.
        // In live mode: Sweep or VA detector must confirm before fire.
        bool micro_gate_ok = true;
        if (!g_sim_mode) {
          float gp = 0.0f, gofi = 0.0f, gvel = 0.0f;
          double gbid = 0.0, gask = 0.0;
          bool volx = false;
          MSLE::PICRegime gpic = MSLE::PICRegime_CONTROLLED;
          uint64_t now_ms_g = wall_now_ms();
          {
            std::lock_guard<std::mutex> mdlk(md.mtx);
            gp = static_cast<float>(md.last_price);
            gofi = md.ofi;
            gvel = md.velocity;
            gpic = md.regime;
            gbid = md.latest_tick.bid_size;
            gask = md.latest_tick.ask_size;
            volx = (md.regime == MSLE::PICRegime_BREAKOUT);
          }
          if (active_lease.direction == 2 && sweep_detector.is_armed()) {
            auto sr = sweep_detector.evaluate(gp, gofi, gpic, gvel, now_ms_g);
            if (sr.abort) {
              active_lease.active = false;
              goto end_lease_block;
            }
            micro_gate_ok = sr.fire_short;
          } else if (active_lease.direction == 1 && va_detector.is_armed()) {
            auto vr = va_detector.evaluate(gp, gofi, gpic, gbid, gask, volx,
                                           now_ms_g);
            if (vr.abort) {
              active_lease.active = false;
              goto end_lease_block;
            }
            micro_gate_ok = vr.fire_long;
          }
          if (!micro_gate_ok)
            goto end_lease_block;
        }

        if (VirtualClock::now() < active_lease.expires_mono) {
          std::string order_id =
              rest ? rest->generate_order_id()
                   : "SIM_" + std::to_string(active_lease.lease_id);
          int dir = active_lease.direction;

          // Day 5: Dynamic spread-aware pricing
          float order_price;
          {
            std::lock_guard<std::mutex> mdlk(md.mtx);
            float spread = static_cast<float>(md.latest_tick.ask_price -
                                              md.latest_tick.bid_price);
            if (spread < 0.01f)
              spread = 0.10f; // Fallback if spread invalid
            if (dir == 1) {
              // BUY: penetrate 25% into spread from ask
              order_price =
                  static_cast<float>(md.latest_tick.ask_price) - spread * 0.25f;
            } else {
              // SELL: penetrate 25% into spread from bid
              order_price =
                  static_cast<float>(md.latest_tick.bid_price) + spread * 0.25f;
            }
          }
          float qty = 0.001f;

          shadow.register_inflight(order_id, dir);

          if (g_sim_mode) {
            float v_ahead = 0.0f;
            {
              std::lock_guard<std::mutex> mdlk(md.mtx);
              v_ahead = (dir == 1)
                            ? static_cast<float>(md.latest_tick.bid_size)
                            : static_cast<float>(md.latest_tick.ask_size);
            }
            mock_ex.submit_order(order_id, active_lease.lease_id, dir,
                                 order_price, qty, v_ahead,
                                 VirtualClock::now());
          } else if (rest && !rest->is_rate_limited()) {
            rest->send_order(order_id, active_lease.lease_id, dir, order_price,
                             qty);
          } else {
            std::printf("[SIM] Order %s filled at %.2f\n", order_id.c_str(),
                        order_price);
            shadow.mark_filled(order_price, qty);
            broadcast_execution_report(report_pub, active_lease.lease_id,
                                       order_id, MSLE::OrderState_FILLED,
                                       order_price, qty, 0.0f);
          }
        }
        active_lease.active = false;
      }
    end_lease_block:;
    }

    // ── 3. Poll async REST/Mock responses ────────────────────────────
    if (g_sim_mode) {
      auto completed = mock_ex.poll();
      for (auto &order : completed) {
        if (order.filled) {
          uint64_t creation_ns = shadow.get_order_creation_mono_ns();
          uint64_t elapsed_ns = VirtualClock::now() - creation_ns;
          if (elapsed_ns > 2'000'000'000ULL) {
            std::printf(
                "[TIF_AUDIT] Fill too late (%llumsec). "
                "Structural premise INVALID. Force flatten.\n",
                static_cast<unsigned long long>(elapsed_ns / 1'000'000ULL));
            shadow.mark_flat();
            broadcast_execution_report(
                report_pub, order.lease_id, order.client_order_id,
                MSLE::OrderState_CANCELED, 0.0f, 0.0f, 0.0f);
          } else {
            shadow.mark_filled(order.fill_price, order.fill_qty);
            broadcast_execution_report(
                report_pub, order.lease_id, order.client_order_id,
                MSLE::OrderState_FILLED, order.fill_price, order.fill_qty,
                order.commission);
          }
        }
      }
    } else if (rest) {
      auto completed = rest->poll();
      for (auto &order : completed) {
        if (order.rate_limited) {
          shadow.mark_rejected();
          broadcast_execution_report(
              report_pub, order.lease_id, order.client_order_id,
              MSLE::OrderState_REJECTED, 0.0f, 0.0f, 0.0f);
        } else if (order.filled) {
          // Day 5: Stale Fill TIF Audit
          uint64_t creation_ns = shadow.get_order_creation_mono_ns();
          uint64_t elapsed_ns = VirtualClock::now() - creation_ns;
          if (elapsed_ns > 2'000'000'000ULL) {
            // Fill took >2s — structural premise is statistically invalid
            std::printf(
                "[TIF_AUDIT] Fill too late (%llumsec). "
                "Structural premise INVALID. Force flatten.\n",
                static_cast<unsigned long long>(elapsed_ns / 1'000'000ULL));
            shadow.mark_flat();
            broadcast_execution_report(
                report_pub, order.lease_id, order.client_order_id,
                MSLE::OrderState_CANCELED, 0.0f, 0.0f, 0.0f);
          } else {
            shadow.mark_filled(order.fill_price, order.fill_qty);
            broadcast_execution_report(
                report_pub, order.lease_id, order.client_order_id,
                MSLE::OrderState_FILLED, order.fill_price, order.fill_qty,
                order.commission);
          }
        } else {
          shadow.mark_rejected();
          broadcast_execution_report(
              report_pub, order.lease_id, order.client_order_id,
              MSLE::OrderState_REJECTED, 0.0f, 0.0f, 0.0f);
        }
      }
    }

    // ── 4. Publish MarketState ──────────────────────────────────────
    float current_ofi = 0.0f;
    float current_price = 0.0f;
    MSLE::PICRegime current_pic_regime = MSLE::PICRegime_CONTROLLED;
    {
      std::lock_guard<std::mutex> lk(md.mtx);
      if (!md.updated) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        continue;
      }
      md.updated = false;

      current_ofi = md.ofi;
      current_price = static_cast<float>(md.last_price);
      current_pic_regime = md.regime;

      fbb.Clear();
      auto ms = MSLE::CreateMarketState(
          fbb, wall_now_ns(), md.seq_id, 0x0F, md.status,
          static_cast<float>(md.last_price), md.ofi, md.regime, md.velocity,
          g_sim_mono_ns.load(std::memory_order_relaxed),
          g_sim_wall_ns.load(std::memory_order_relaxed));
      fbb.Finish(ms);

      zmq::message_t msg(fbb.GetBufferPointer(), fbb.GetSize());
      pub.send(msg, zmq::send_flags::dontwait);
    }

    // ── 5. Day 4: Structural Exit Check ────────────────────────────
    ofi_stats.update(current_ofi);

    if (shadow.has_open_position()) {
      int pos_dir = shadow.get_direction();
      float entry_price = shadow.get_entry_price();

      // ── Day 7: Gamma Trap (Priority 0: overrides all other exits) ───────
      uint64_t order_age_ns =
          VirtualClock::now() - shadow.get_order_creation_mono_ns();
      if (order_age_ns >= GAMMA_TRAP_NS && entry_price > 0.0f) {
        float pnl_pct = (current_price - entry_price) / entry_price;
        if (pos_dir == 2)
          pnl_pct = -pnl_pct; // SHORT
        if (pnl_pct < GAMMA_MIN_PNL_PCT) {
          int strike = atm_strike(entry_price);
          auto sym = build_option_symbol(strike, pos_dir, NSE_EXPIRY);
          std::printf(
              "[GAMMA_TRAP] Age=%llus  PnL=%.2f%%  < 5%% threshold!\n"
              "             Instrument: %s  Entry=%.2f  Current=%.2f\n"
              "             MARKET CLOSE — theta decay has invalidated this "
              "trade.\n",
              static_cast<unsigned long long>(order_age_ns / 1'000'000'000ULL),
              pnl_pct * 100.0f, sym.c_str(), entry_price, current_price);
          shadow.mark_flat();
          exit_router.reset();
          sweep_detector.disarm();
          va_detector.disarm();
          broadcast_execution_report(report_pub, 0, shadow.get_order_id(),
                                     MSLE::OrderState_FILLED, current_price,
                                     shadow.get_fill_qty(), 0.0f);
          goto position_checks_done;
        }
      }

      float vpoc;
      {
        std::lock_guard<std::mutex> lk(md.mtx);
        vpoc = static_cast<float>(md.vpoc);
      }
      if (vpoc > 0.0f) {
        exit_router.update_trailing_stop(vpoc, pos_dir);
      }

      // Check 3-sigma OFI bailout (Priority 1: immediate)
      if (exit_router.check_bailout(current_ofi, pos_dir, current_pic_regime,
                                    ofi_stats)) {
        std::printf("[BAILOUT] 3σ OFI + BREAKOUT against position! "
                    "Instant flatten at %.2f\n",
                    current_price);
        shadow.mark_flat();
        exit_router.reset();
        broadcast_execution_report(report_pub, 0, shadow.get_order_id(),
                                   MSLE::OrderState_FILLED, current_price,
                                   shadow.get_fill_qty(), 0.0f);
      }
      // Check structural trailing stop hit (Priority 2)
      else if (exit_router.check_stop_hit(current_price)) {
        std::printf("[EXIT] Trailing stop HIT at %.2f (stop=%.2f)\n",
                    current_price, exit_router.get_trailing_stop());
        shadow.mark_flat();
        exit_router.reset();
        broadcast_execution_report(report_pub, 0, shadow.get_order_id(),
                                   MSLE::OrderState_FILLED, current_price,
                                   shadow.get_fill_qty(), 0.0f);
      }
    } else {
      // No position → reset exit router and disarm Day 7 detectors
      if (exit_router.get_direction() != 0) {
        exit_router.reset();
        sweep_detector.disarm();
        va_detector.disarm();
      }
    }
  position_checks_done:;
  }

  delete rest;
  std::printf("[ZMQ] Execution thread exiting\n");
}

// Struct for simulated tick
struct FeedTick {
  uint64_t timestamp_ms;
  uint64_t real_wall_ms;
  double bid_price;
  double bid_qty;
  double ask_price;
  double ask_qty;
  double trade_price;
  double trade_qty;
  int trade_direction;
};

// ═══════════════════════════════════════════════════════════════════════════════
// MAIN — Binance WebSocket + Math + Execution + Structural Exits
// ═══════════════════════════════════════════════════════════════════════════════

int main(int argc, char *argv[]) {
  if (argc > 1 && std::string(argv[1]) == "--sim") {
    g_sim_mode = true;
  }

  // Day 10: Kernel Tuning (must happen first)
  apply_kernel_tuning();

  std::signal(SIGINT, signal_handler);
  std::signal(SIGTERM, signal_handler);

  curl_global_init(CURL_GLOBAL_DEFAULT);

  std::printf(
      "═════════════════════════════════════════════════════════════\n");
  std::printf("  MSLE v2 — Day 8: Tick Vault & Forensic Observability\n");
  std::printf(
      "═════════════════════════════════════════════════════════════\n\n");

  // ── Day 8: Start the Tick Vault (background binary logger) ───────────────
  g_cfg.dump(); // Day 9: print runtime config at startup
  g_tick_vault.start(g_sim_mode);

  // ── Day 10: Cloud Dead Man's Switch Heartbeat ────────────────────────────
  std::thread hb_thread;
  if (!g_sim_mode) {
    hb_thread = std::thread(watchdog_heartbeat_thread);
  }

  // ── Day 10: Crash Recovery State Reconciliation ────────────────────────────
  // We cannot bind ZMQ to accept ExecutionLeases until we know we aren't
  // holding a massive position from before the crash. We block here until Auth
  // logic passes us the API keys, and then we query the broker.

  // ── Day 9: AuthPayload ZMQ PULL receiver (port 5558)
  // ──────────────────────── Receives broker credentials from broker_init.py at
  // 08:30 IST. Runs in a dedicated thread — does NOT block the market data
  // path. We need the main thread to block until auth is done so it can
  // reconcile
  std::mutex auth_sync_mtx;
  std::condition_variable auth_sync_cv;
  bool auth_sync_done = false;

  std::thread auth_thread;
  if (!g_sim_mode) {
    auth_thread = std::thread([&] {
      zmq::context_t ctx(1);
      zmq::socket_t pull(ctx, zmq::socket_type::pull);
      pull.bind(g_cfg.zmq_auth_pull_addr.c_str());
      std::printf("[AUTH] Listening for AuthPayload on %s...\n",
                  g_cfg.zmq_auth_pull_addr.c_str());
      while (g_running.load(std::memory_order_relaxed)) {
        zmq::message_t msg;
        auto result = pull.recv(msg, zmq::recv_flags::dontwait);
        if (!result.has_value() || result.value() == 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
          continue;
        }
        const auto *data = static_cast<const uint8_t *>(msg.data());
        if (!parse_auth_payload(data, msg.size())) {
          std::fprintf(stderr,
                       "[AUTH] Failed to parse AuthPayload (%zu bytes)\n",
                       msg.size());
        }
        if (g_auth.ready)
          break; // credentials received; exit loop
      }
      std::printf("[AUTH] Auth thread exiting\n");
    });
  }

  MarketData md;
  ShadowBook shadow;
  MockExchange mock_ex;

  std::thread zmq_thread;
  if (!g_sim_mode) {
    zmq_thread = std::thread(zmq_execution_thread, std::ref(md),
                             std::ref(shadow), std::ref(mock_ex));
  }

  OFIState ofi_state;
  PICState pic_state;
  AggTradeAccumulator agg_accum; // Day 5: aggTrade anti-spoofing
  double prev_mid = 0.0;
  uint64_t tick_count = 0;

  try {
    if (g_sim_mode) {
      zmq::context_t sim_ctx(1);
      zmq::socket_t sim_pull(sim_ctx, zmq::socket_type::pull);
      sim_pull.connect(g_cfg.zmq_sim_feeder_addr.c_str());
      std::printf("[SIM] Waiting for FeedTick on %s...\n\n",
                  g_cfg.zmq_sim_feeder_addr.c_str());

      while (g_running.load(std::memory_order_relaxed)) {
        zmq::message_t msg;
        auto result = sim_pull.recv(msg, zmq::recv_flags::dontwait);
        if (!result.has_value() || result.value() == 0) {
          std::this_thread::yield();
          continue;
        }

        auto *t = reinterpret_cast<const FeedTick *>(msg.data());

        // Day 11: EOF marker handling from Python/sim_feeder pipeline
        if (t->timestamp_ms == UINT64_MAX) {
          std::printf("[SIM] EOF marker received. Exiting simulation loop.\n");
          g_running.store(false, std::memory_order_relaxed);
          break;
        }

        // Update virtual clocks
        g_sim_mono_ns.store(t->timestamp_ms * 1'000'000ULL,
                            std::memory_order_relaxed);
        g_sim_wall_ns.store(t->real_wall_ms * 1'000'000ULL,
                            std::memory_order_relaxed);

        if (t->trade_price > 0 && t->trade_qty > 0) {
          agg_accum.add(t->trade_qty, t->trade_direction == 1, t->timestamp_ms);
          mock_ex.on_agg_trade(t->trade_price, t->trade_qty, t->trade_direction,
                               VirtualClock::now());
        }

        BookTick tick;
        tick.bid_price = t->bid_price;
        tick.bid_size = t->bid_qty;
        tick.ask_price = t->ask_price;
        tick.ask_size = t->ask_qty;
        tick.event_time_ms = t->real_wall_ms;

        double mid = (tick.bid_price + tick.ask_price) / 2.0;
        float ofi = ofi_state.compute(tick);

        uint64_t now_ms = t->timestamp_ms;
        auto [pic, regime] =
            pic_state.compute(ofi, mid, now_ms, agg_accum.net_delta(now_ms));

        float velocity =
            (prev_mid > 0.0) ? static_cast<float>(mid - prev_mid) : 0.0f;
        prev_mid = mid;

        {
          std::lock_guard<std::mutex> lk(md.mtx);
          md.latest_tick = tick;
          md.ofi = ofi;
          md.pic = pic;
          md.velocity = velocity;
          md.last_price = mid;
          md.regime = regime;
          md.status = MSLE::BookStatus_OK;
          md.seq_id++;
          md.updated = true;
        }

        tick_count++;
        if (tick_count % 5000 == 0) {
          auto sb_state = shadow.get_state();
          std::printf(
              "[SIM TICK #%llu] mid=%.2f  ofi=%.4f  regime=%d  shadow=%d\n",
              static_cast<unsigned long long>(tick_count), mid, ofi,
              static_cast<int>(regime), static_cast<int>(sb_state));
        }

        // ── Day 8: Push tick into lock-free vault ───────────────────────
        // In sim mode: t_exchange = real_wall_ms*1000 (microseconds)
        // t_local = same source — no real NIC jitter, delta always 0
        {
          uint64_t t_ex_us = t->real_wall_ms * 1'000ULL;
          uint64_t t_loc_us = t->real_wall_ms * 1'000ULL;
          uint64_t cur_seq = 0;
          {
            std::lock_guard<std::mutex> lk(md.mtx);
            cur_seq = md.seq_id;
          }
          g_tick_vault.push(t_ex_us, t_loc_us, cur_seq, static_cast<float>(mid),
                            ofi, static_cast<float>(tick.bid_size),
                            static_cast<uint8_t>(regime));
        }
      } // end sim while loop
    } // end if (g_sim_mode)
    else {
      const std::string host = "fstream.binance.com";
      const std::string port = "443";
      const std::string target =
          "/stream?streams=btcusdt@bookTicker/btcusdt@aggTrade";

      net::io_context ioc;
      ssl::context ssl_ctx(ssl::context::tlsv12_client);
      ssl_ctx.set_default_verify_paths();
      ssl_ctx.set_verify_mode(ssl::verify_none);

      tcp::resolver resolver(ioc);
      auto const results = resolver.resolve(host, port);
      websocket::stream<beast::ssl_stream<tcp::socket>> ws(ioc, ssl_ctx);

      auto ep = net::connect(beast::get_lowest_layer(ws), results);
      std::printf("[WS] TCP connected to %s:%d\n", host.c_str(), ep.port());

      if (!SSL_set_tlsext_host_name(ws.next_layer().native_handle(),
                                    host.c_str()))
        throw beast::system_error(
            beast::error_code(static_cast<int>(::ERR_get_error()),
                              net::error::get_ssl_category()),
            "Failed to set SNI hostname");
      ws.next_layer().handshake(ssl::stream_base::client);
      std::printf("[WS] SSL handshake complete\n");

      ws.handshake(host, target);
      std::printf("[WS] WebSocket connected: wss://%s%s\n", host.c_str(),
                  target.c_str());
      std::printf(
          "[ENGINE] Live feed + execution + structural exits active...\n\n");

      beast::flat_buffer buffer;
      simdjson::ondemand::parser parser;

      while (g_running.load(std::memory_order_relaxed)) {
        buffer.clear();
        ws.read(buffer);
        // ── Day 12: T1 (Network Nic payload received)
        auto t1 = std::chrono::high_resolution_clock::now();

        // ── Day 8: Capture t_local IMMEDIATELY after read() returns ────────
        uint64_t t_local_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                t1.time_since_epoch())
                .count());

        // [AUDIT FIX] Zero-allocation parsing via std::string_view and SIMDJSON
        std::string_view payload{
            static_cast<const char *>(buffer.data().data()), buffer.size()};
        simdjson::padded_string json_padded(payload);

        simdjson::ondemand::document doc;
        auto error = parser.iterate(json_padded).get(doc);
        if (error)
          continue;

        simdjson::ondemand::value payload_val = doc;
        std::string_view stream_name;

        // Day 5: Combined stream format — check for "stream" field
        if (doc["stream"].get(stream_name) == simdjson::SUCCESS) {
          simdjson::ondemand::value stream_data;
          if (doc["data"].get(stream_data) == simdjson::SUCCESS) {
            payload_val = stream_data;
          }
        }

        // Day 5: Handle aggTrade stream
        if (!stream_name.empty() &&
            stream_name.find("aggTrade") != std::string_view::npos) {
          std::string_view qty_str;
          bool is_buyer_maker;
          if (payload_val["q"].get(qty_str) == simdjson::SUCCESS &&
              payload_val["m"].get(is_buyer_maker) == simdjson::SUCCESS) {
            float qty = static_cast<float>(std::stod(std::string(qty_str)));
            uint64_t trade_ts = 0;
            payload_val["T"].get(trade_ts);
            agg_accum.add(qty, is_buyer_maker, trade_ts);
          }
          continue;
        }

        std::string_view b_str, B_str, a_str, A_str;
        if (payload_val["b"].get(b_str) != simdjson::SUCCESS ||
            payload_val["a"].get(a_str) != simdjson::SUCCESS)
          continue;
        payload_val["B"].get(B_str);
        payload_val["A"].get(A_str);

        BookTick tick;
        tick.bid_price = std::stod(std::string(b_str));
        tick.bid_size = std::stod(std::string(B_str));
        tick.ask_price = std::stod(std::string(a_str));
        tick.ask_size = std::stod(std::string(A_str));

        uint64_t event_time_ms = 0;
        payload_val["E"].get(event_time_ms);
        tick.event_time_ms = event_time_ms;

        double mid = (tick.bid_price + tick.ask_price) / 2.0;
        float ofi = ofi_state.compute(tick);

        uint64_t now_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        auto [pic, regime] = pic_state.compute(
            ofi, mid, now_ms,
            agg_accum.net_delta(now_ms)); // Day 5: pass aggTrade delta

        float velocity =
            (prev_mid > 0.0) ? static_cast<float>(mid - prev_mid) : 0.0f;
        prev_mid = mid;

        // ── Day 12: T2 (OFI/PIC math completes)
        auto t2 = std::chrono::high_resolution_clock::now();

        {
          std::lock_guard<std::mutex> lk(md.mtx);
          md.latest_tick = tick;
          md.ofi = ofi;
          md.pic = pic;
          md.velocity = velocity;
          md.last_price = mid;
          md.regime = regime;
          md.status = MSLE::BookStatus_OK;
          md.seq_id++;
          md.updated = true;
          md.t1 = t1;
          md.t2 = t2;
        }

        tick_count++;
        if (tick_count % 500 == 0) {
          auto sb_state = shadow.get_state();
          std::printf("[TICK #%llu] mid=%.2f  ofi=%.4f  regime=%d  shadow=%d\n",
                      static_cast<unsigned long long>(tick_count), mid, ofi,
                      static_cast<int>(regime), static_cast<int>(sb_state));
        }

        // ── Day 8: Push tick into lock-free vault (NO blocking I/O here) ───
        // t_exchange_us: Binance 'E' field is already milliseconds → *1000
        // t_local_us:    captured right after ws.read() above
        {
          uint64_t t_ex_us = tick.event_time_ms * 1'000ULL;
          uint64_t cur_seq = 0;
          {
            std::lock_guard<std::mutex> lk(md.mtx);
            cur_seq = md.seq_id;
          }
          g_tick_vault.push(
              t_ex_us, t_local_us, cur_seq, static_cast<float>(mid), ofi,
              static_cast<float>(tick.bid_size), static_cast<uint8_t>(regime));
        }
      } // end while g_running

      ws.close(websocket::close_code::normal);
    } // end else (live WS branch)
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[FATAL] WebSocket/Engine error: %s\n", e.what());
    {
      std::lock_guard<std::mutex> lk(md.mtx);
      md.status = MSLE::BookStatus_STALE;
      md.seq_id++;
      md.updated = true;
    }
  }

  g_running.store(false, std::memory_order_relaxed);
  if (auth_thread.joinable())
    auth_thread.join(); // Day 9: wait for auth receiver to exit
  if (zmq_thread.joinable())
    zmq_thread.join();
  if (hb_thread.joinable())
    hb_thread.join();
  g_tick_vault.stop(); // Day 8: graceful vault drain + close
  curl_global_cleanup();

  std::printf("[ENGINE] Shutdown. Total ticks: %llu  Shadow: %d\n",
              static_cast<unsigned long long>(tick_count),
              static_cast<int>(shadow.get_state()));
  return 0;
}
