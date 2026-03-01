#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <zmq.hpp>

// Struct representing a unified tick (Order Book or Trade)
struct FeedTick {
  uint64_t timestamp_ms; // Monotonic/Virtual clock
  uint64_t real_wall_ms; // 2023 Wall clock

  // Order Book update (if > 0)
  double bid_price;
  double bid_qty;
  double ask_price;
  double ask_qty;

  // Trade update (if > 0)
  double trade_price;
  double trade_qty;
  int trade_direction; // 1 = buyer maker (sell), 2 = seller maker (buy)
};

void generate_mock_historical_data(std::vector<FeedTick> &ticks) {
  std::cout << "[SIM] Generating mock historical synthetic tick data...\n";
  std::mt19937 rng(42);
  std::normal_distribution<double> price_step(0.0, 0.5);
  std::uniform_real_distribution<double> vol_dist(0.01, 2.0);
  std::uniform_int_distribution<int> bool_dist(0, 1);

  double current_mid = 50000.0;
  uint64_t start_time = 1672531200000ULL; // Jan 1, 2023

  for (int i = 0; i < 100000; ++i) {
    current_mid += price_step(rng);
    double spread = 0.10 + std::abs(price_step(rng)) * 0.1;

    FeedTick t{};
    t.real_wall_ms = start_time + i * 10; // 10ms spaced
    t.timestamp_ms = i * 10;              // offset in ms from start

    t.bid_price = current_mid - spread / 2.0;
    t.ask_price = current_mid + spread / 2.0;
    t.bid_qty = vol_dist(rng) * 10.0;
    t.ask_qty = vol_dist(rng) * 10.0;

    // 10% chance of an aggTrade along with the book update
    if (bool_dist(rng) == 1 && std::abs(price_step(rng)) > 0.3) {
      t.trade_price = (bool_dist(rng) == 0) ? t.bid_price : t.ask_price;
      t.trade_qty = vol_dist(rng) * 5.0;
      t.trade_direction = (t.trade_price == t.bid_price) ? 1 : 2;
    } else {
      t.trade_price = 0;
      t.trade_qty = 0;
      t.trade_direction = 0;
    }
    ticks.push_back(t);
  }
}

int main(int argc, char *argv[]) {
  std::printf(
      "=============================================================\n");
  std::printf("  MSLE v2 — Day 6: Deterministic Replay Simulator Feeder\n");
  std::printf(
      "=============================================================\n\n");

  std::string port = std::getenv("ZMQ_PORT_SIM_FEEDER")
                         ? std::getenv("ZMQ_PORT_SIM_FEEDER")
                         : "5554";
  std::string addr = "tcp://127.0.0.1:" + port;
  zmq::context_t ctx(1);
  zmq::socket_t pub(ctx, zmq::socket_type::push);
  pub.bind(addr.c_str());
  std::printf("[SIM] TICK FEEDER pushing to %s\n", addr.c_str());

  // Load or generate data
  std::vector<FeedTick> ticks;
  generate_mock_historical_data(ticks);
  std::printf("[SIM] Loaded %zu ticks\n", ticks.size());

  // Allow time for chaos_engine and python engine to spin up and connect
  std::this_thread::sleep_for(std::chrono::seconds(2));

  std::printf("[SIM] Starting Time-Warp playback...\n\n");

  int messages_sent = 0;
  for (const auto &t : ticks) {
    if ((messages_sent % 5000) == 0) {
      // Note: t.mid_price, t.micro_ofi, t.pic_regime, t.shadow_state are not
      // members of FeedTick This printf might cause a compilation error or
      // incorrect output if FeedTick is not modified.
      std::printf("[SIM TICK #%d] mid=%.2f  ofi=%.4f  regime=%d  shadow=%d\n",
                  messages_sent, t.bid_price, 0.0, 0,
                  0); // Using bid_price as a placeholder for mid_price
    }

    zmq::message_t msg(sizeof(FeedTick));
    std::memcpy(msg.data(), &t, sizeof(FeedTick));
    pub.send(msg, zmq::send_flags::none);
    messages_sent++;

    // Pace the feed to 10,000 ticks/sec so Python multiprocess IPC doesn't drop
    // 99% of packets via conflation
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }

  // Send EOF marker (Day 11 WFO requirement)
  FeedTick eof_tick{};
  eof_tick.timestamp_ms = UINT64_MAX;
  zmq::message_t msg(sizeof(FeedTick));
  std::memcpy(msg.data(), &eof_tick, sizeof(FeedTick));
  pub.send(msg, zmq::send_flags::none);

  std::printf("[SIM] End of historical data reached.\n");
  std::this_thread::sleep_for(std::chrono::seconds(2)); // wait for flush
  return 0;
}
