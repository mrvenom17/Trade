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

#include <fstream>
#include <sstream>

void load_historical_data(const std::string &path,
                          std::vector<FeedTick> &ticks) {
  std::cout << "[SIM] Loading historical synthetic ticks from " << path
            << "...\n";
  std::ifstream file(path);
  if (!file.is_open()) {
    std::cerr << "[ERROR] Could not open " << path << std::endl;
    std::exit(1);
  }

  std::string line;
  std::getline(file, line); // Skip header

  while (std::getline(file, line)) {
    if (line.empty())
      continue;
    std::stringstream ss(line);
    std::string token;

    FeedTick t{};
    // timestamp,bid,ask,bid_v,ask_v,trade_p,trade_v
    std::getline(ss, token, ',');
    t.real_wall_ms = std::stoull(token) / 1000000ULL; // ns to ms
    std::getline(ss, token, ',');
    t.bid_price = std::stod(token);
    std::getline(ss, token, ',');
    t.ask_price = std::stod(token);
    std::getline(ss, token, ',');
    t.bid_qty = std::stod(token);
    std::getline(ss, token, ',');
    t.ask_qty = std::stod(token);
    std::getline(ss, token, ',');
    t.trade_price = std::stod(token);
    std::getline(ss, token, ',');
    t.trade_qty = std::stod(token);

    // Assign timestamp_ms for the virtual clock (same as real_wall_ms for
    // simulation)
    t.timestamp_ms = t.real_wall_ms;

    if (t.trade_qty > 0) {
      t.trade_direction =
          (t.trade_price <= t.bid_price) ? 1 : 2; // naive maker infer
    } else {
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
  load_historical_data("data/ticks.csv", ticks);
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
