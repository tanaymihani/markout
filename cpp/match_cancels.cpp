// C++17 port of markout.lob.l2.match_cancels_python: which addition does each cancel undo,
// judged from sizes and ages only? The rules are listed in the Python module; the two must
// return the same array (tests/test_cpp_equivalence.py). Order ids are not even passed in.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "queue_sim.hpp"

namespace markout {
namespace {

constexpr std::int64_t kUnseen = -1;    // came out of shares whose arrival the feed never showed
constexpr std::int64_t kNoCancel = -2;  // this message is not a cancel

struct Added {
    std::int64_t message;  // the message that added it, or kUnseen
    std::int64_t shares;
    double time;
};

struct Queue {
    std::vector<Added> orders;  // oldest first
    std::int64_t known = 0;     // their shares

    void take(std::size_t k, std::int64_t shares) {
        orders[k].shares -= shares;
        known -= shares;
        if (orders[k].shares == 0) orders.erase(orders.begin() + static_cast<std::ptrdiff_t>(k));
    }
    void take_front(std::int64_t shares) {
        while (shares > 0 && !orders.empty()) {
            const std::int64_t took = std::min(shares, orders.front().shares);
            take(0, took);
            shares -= took;
        }
    }
    bool unseen_first() const { return !orders.empty() && orders.front().message == kUnseen; }
};

// SplitMix64 of (seed, k) in [0, 1).
double uniform(std::uint64_t seed, std::uint64_t k) {
    std::uint64_t z = seed * 0xBF58476D1CE4E5B9ull + (k + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return static_cast<double>((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
}

class Matcher {
  public:
    Matcher(const Messages& msg, const Book& book, double tau, std::uint64_t seed)
        : msg_(msg), book_(book), tau_(tau), seed_(seed), out_(2 * msg.n, kNoCancel) {}

    std::vector<std::int64_t> run() {
        for (std::size_t n = 0; n < msg_.n; ++n) {
            const std::int8_t ty = msg_.type[n];
            const int side = msg_.direction[n];
            if (ty >= kSubmit && ty <= kExecute && (side == 1 || side == -1)) apply(n, ty, side);
            if (n > 0) {
                forget(n, 1, book_.bid_price);
                forget(n, -1, book_.ask_price);
            }
        }
        return std::move(out_);
    }

  private:
    static std::int64_t key(int side, std::int64_t price) { return 2 * price + (side > 0); }

    std::int64_t shown(std::size_t row, int side, std::int64_t price) const {
        const std::int64_t* px = (side > 0 ? book_.bid_price : book_.ask_price) + row * book_.levels;
        const std::int64_t* sz = (side > 0 ? book_.bid_size : book_.ask_size) + row * book_.levels;
        for (std::size_t k = 0; k < book_.levels; ++k)
            if (px[k] == price) return sz[k];
        return 0;
    }

    void apply(std::size_t n, std::int8_t ty, int side) {
        const std::int64_t price = msg_.price[n], shares = msg_.size[n];
        Queue& q = queues_[key(side, price)];
        const std::int64_t on_display = n > 0 ? shown(n - 1, side, price) : 0;
        if (q.known > on_display) q = Queue{};  // cannot happen on a consistent feed
        if (on_display > q.known) {             // shares that joined unseen stand in front
            const std::int64_t extra = on_display - q.known;
            if (q.unseen_first())
                q.orders.front().shares += extra;
            else
                q.orders.insert(q.orders.begin(),
                                Added{kUnseen, extra, -std::numeric_limits<double>::infinity()});
            q.known = on_display;
        }
        if (ty == kSubmit) {
            q.orders.push_back({static_cast<std::int64_t>(n), shares, msg_.time[n]});
            q.known += shares;
        } else if (ty == kExecute) {
            q.take_front(shares);
        } else {
            cancel(q, n, shares);
        }
        if (q.orders.empty()) queues_.erase(key(side, price));
    }

    void cancel(Queue& q, std::size_t n, std::int64_t shares) {
        out_[2 * n] = out_[2 * n + 1] = kUnseen;
        const std::ptrdiff_t k = draw(q, shares, msg_.time[n], uniform(seed_, 2 * n), -1);
        if (k < 0) {  // larger than every order: the queue was misread somewhere
            q.take_front(shares);
            return;
        }
        const std::int64_t added = q.orders[static_cast<std::size_t>(k)].message;
        if (added != kUnseen) {
            const std::ptrdiff_t other = draw(q, shares, msg_.time[n], uniform(seed_, 2 * n + 1), k);
            out_[2 * n] = added;
            if (other >= 0) out_[2 * n + 1] = q.orders[static_cast<std::size_t>(other)].message;
        }
        q.take(static_cast<std::size_t>(k), shares);
    }

    // The place in the queue of the order a cancel removed, leaving `skip` out; -1 if all are too small.
    std::ptrdiff_t draw(const Queue& q, std::int64_t shares, double t, double u, std::ptrdiff_t skip) {
        const auto size = static_cast<std::ptrdiff_t>(q.orders.size());
        const Added* o = q.orders.data();
        pool_.clear();
        for (std::ptrdiff_t k = 0; k < size; ++k)
            if (o[k].shares == shares && o[k].message != kUnseen && k != skip) pool_.push_back(k);
        if (pool_.empty()) {
            if (skip != 0 && q.unseen_first() && o[0].shares >= shares) return 0;
            for (std::ptrdiff_t k = 0; k < size; ++k)
                if (o[k].shares > shares && k != skip) pool_.push_back(k);  // part of a larger order
        }
        if (pool_.empty()) return -1;
        weights_.clear();
        double total = 0.0;
        for (std::ptrdiff_t k : pool_) {
            weights_.push_back(1.0 / (tau_ + std::max(0.0, t - o[k].time)));
            total += weights_.back();
        }
        double left = u * total;
        for (std::size_t i = 0; i < pool_.size(); ++i) {
            left -= weights_[i];
            if (left < 0) return pool_[i];
        }
        return pool_.back();
    }

    // Prices that were visible before message n and are beyond the last level after it.
    void forget(std::size_t n, int side, const std::int64_t* px) {
        const std::size_t L = book_.levels;
        const std::int64_t last = px[n * L + L - 1];
        if (side * last <= side * px[(n - 1) * L + L - 1]) return;
        for (std::size_t k = L; k-- > 0;) {
            const std::int64_t price = px[(n - 1) * L + k];
            if (side * price >= side * last) break;
            queues_.erase(key(side, price));
        }
    }

    const Messages& msg_;
    const Book& book_;
    const double tau_;
    const std::uint64_t seed_;
    std::vector<std::int64_t> out_;
    std::unordered_map<std::int64_t, Queue> queues_;
    std::vector<std::ptrdiff_t> pool_;  // scratch: the orders the cancel could be
    std::vector<double> weights_;
};

}  // namespace

std::vector<std::int64_t> match_cancels(const Messages& msg, const Book& book, double tau,
                                        std::uint64_t seed) {
    if (!(tau > 0) || tau == std::numeric_limits<double>::infinity())
        throw std::invalid_argument("tau must be a positive number of seconds");
    if (book.n != msg.n) throw std::invalid_argument("book and messages must be row-aligned");
    if (book.levels == 0) throw std::invalid_argument("book needs at least one level");
    return Matcher(msg, book, tau, seed).run();
}

}  // namespace markout
