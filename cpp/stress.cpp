// Random and broken input for the C++ core, to be run under AddressSanitizer and UndefinedBehaviorSanitizer.
//
//   make sanitize                      builds this with -DMARKOUT_SANITIZE=ON and runs it four times side by side
//   build/sanitize/stress 500 7        rounds, seed
//
// Whether the results are right is the business of the Python tests, which compare every number with a reference.
// This asks what those cannot see: reads and writes out of bounds, use after free, integer overflow. In each round
//   * a small random exchange writes a feed and keeps its own books in maps; all four sinks read it in random
//     pieces, and the handler's books have to equal the maps;
//   * the same feed is read again with other contents in some of its messages, which must not stop anything, and
//     with pieces cut out, repeated or overwritten, which may be refused, with std::invalid_argument and nothing else;
//   * the order table gets numbers that all want the same few places, which no feed that short would do to it;
//   * the batch engine and the cancel matcher get random streams and order lists, senseless ones included.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "execution.hpp"
#include "itch.hpp"
#include "maker.hpp"
#include "market.hpp"
#include "queue_sim.hpp"
#include "rows.hpp"

namespace {

using namespace markout::itch;
using Rng = std::mt19937_64;
using Bytes = std::vector<std::uint8_t>;

std::int64_t pick(Rng& rng, std::int64_t lo, std::int64_t hi) {  // both ends included
    return std::uniform_int_distribution<std::int64_t>(lo, hi)(rng);
}

void require(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "stress: %s\n", what);
    std::exit(1);
}

// ------------------------------------------------------------------ a random exchange, and the feed it sends
class Exchange {
  public:
    explicit Exchange(Rng& rng)
        : rng_(rng), stocks_(static_cast<std::uint16_t>(pick(rng, 1, 4))), books_(stocks_ + std::size_t{1}) {
        for (std::uint16_t k = 1; k <= stocks_; ++k) {
            head('R', k);
            text("S" + std::to_string(k), 8);
            text("QN", 2);
            put(100, 4);
            text("NC  PNN1N", 9);
            put(0, 4);
            text("N", 1);
            send();
        }
    }

    void step() {
        const auto pause = pick(rng_, 0, 9);  // three messages in ten come together with the one before
        now_ += pause < 3 ? 0 : pause < 5 ? pick(rng_, 0, 2'000'000'000) : pick(rng_, 0, 50'000);
        const auto kind = pick(rng_, 0, 99);
        const auto locate = static_cast<std::uint16_t>(pick(rng_, 1, stocks_));
        if (kind < 45 || live_.empty()) {
            head(pick(rng_, 0, 9) == 0 ? 'F' : 'A', locate);
            const bool named = message_[0] == 'F';
            const std::uint64_t ref = next_ref_ += static_cast<std::uint64_t>(pick(rng_, 1, 3));
            const int side = pick(rng_, 0, 1) == 0 ? 1 : -1;
            const std::uint32_t shares = some_shares(), price = some_price(side);
            put(ref, 8);
            text(side > 0 ? "B" : "S", 1);
            put(shares, 4);
            text("S", 8);
            put(price, 4);
            if (named) text("MPID", 4);
            join(ref, Resting{locate, side, price, shares});
        } else if (kind < 92) {
            const std::uint64_t ref = live_[static_cast<std::size_t>(pick(rng_, 0, std::int64_t(live_.size()) - 1))];
            const Resting o = orders_.at(ref);
            const auto some = static_cast<std::uint32_t>(pick(rng_, 1, o.shares));
            if (kind < 55) {
                head('E', o.locate);
                put(ref, 8), put(some, 4), put(0, 8);
                leave(ref, some);
            } else if (kind < 60) {  // at another price, printed or not
                head('C', o.locate);
                put(ref, 8), put(some, 4), put(0, 8);
                text(pick(rng_, 0, 1) == 0 ? "Y" : "N", 1);
                put(std::uint64_t(o.price + pick(rng_, -2, 2) * 100), 4);
                leave(ref, some);
            } else if (kind < 66) {
                head('X', o.locate);
                put(ref, 8), put(some, 4);
                leave(ref, some);
            } else if (kind < 84) {
                head('D', o.locate);
                put(ref, 8);
                leave(ref, o.shares);
            } else {
                head('U', o.locate);
                const std::uint64_t ref2 = next_ref_ += 1;
                const std::uint32_t shares = some_shares(), price = some_price(o.side);
                put(ref, 8), put(ref2, 8), put(shares, 4), put(price, 4);
                leave(ref, o.shares);
                join(ref2, Resting{o.locate, o.side, price, shares});
            }
        } else if (kind < 96) {
            head('P', locate);
            put(0, 8);
            text(pick(rng_, 0, 1) == 0 ? "B" : "S", 1);
            put(some_shares(), 4);
            text("S", 8);
            put(some_price(1), 4);
            put(0, 8);
        } else if (kind == 96) {
            head('Q', locate);
            put(some_shares(), 8);
            text("S", 8);
            put(some_price(1), 4);
            put(0, 8);
            text("O", 1);
        } else if (kind == 97) {
            head('H', locate);
            text("S", 8);
            text(std::string(1, "HPQT"[pick(rng_, 0, 3)]), 1);
            text("", 5);
        } else {  // a type the handler skips
            head(pick(rng_, 0, 1) == 0 ? 'I' : 'S', locate);
            text("", static_cast<std::size_t>(pick(rng_, 0, 40)));
        }
        send();
    }

    void agree(const std::vector<Stock>& stocks) const {
        for (std::uint16_t k = 1; k <= stocks_; ++k) {
            for (const int side : {1, -1}) {
                const BookSide& got = stocks.at(k).side(side);
                const auto& want = books_[k][side > 0];
                require(got.size() == want.size(), "a book has another number of levels than it should");
                std::size_t i = 0;
                for (const auto& [key, shares] : want) {  // best first
                    require(got.level(i).key == key && got.level(i).shares == shares, "a price level is wrong");
                    ++i;
                }
            }
        }
    }

    const Bytes& feed() const noexcept { return feed_; }
    std::size_t orders() const noexcept { return orders_.size(); }

  private:
    struct Resting {
        std::uint16_t locate;
        int side;
        std::uint32_t price, shares;
    };

    std::uint32_t some_shares() {
        return static_cast<std::uint32_t>(pick(rng_, 0, 9) == 0 ? pick(rng_, 1, 1 << 30) : 100 * pick(rng_, 1, 5));
    }
    std::uint32_t some_price(int side) {  // mostly near $50, sometimes far out, so that books get deep
        const std::int64_t off = pick(rng_, 0, 3) == 0 ? pick(rng_, -200, 2000) : pick(rng_, -2, 6);
        return static_cast<std::uint32_t>(500'000 - side * 100 * off);
    }

    void head(char type, std::uint16_t locate) {
        message_.assign(1, static_cast<std::uint8_t>(type));
        put(locate, 2);
        put(0, 2);
        put(static_cast<std::uint64_t>(now_), 6);
    }
    void put(std::uint64_t value, int bytes) {
        for (int i = bytes - 1; i >= 0; --i) message_.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    }
    void text(const std::string& s, std::size_t width) {
        for (std::size_t i = 0; i < width; ++i)
            message_.push_back(static_cast<std::uint8_t>(i < s.size() ? s[i] : ' '));
    }
    void send() {
        feed_.push_back(static_cast<std::uint8_t>(message_.size() >> 8));
        feed_.push_back(static_cast<std::uint8_t>(message_.size()));
        feed_.insert(feed_.end(), message_.begin(), message_.end());
    }

    void join(std::uint64_t ref, const Resting& o) {
        orders_[ref] = o;
        live_.push_back(ref);
        books_[o.locate][o.side > 0][o.side * std::int64_t{o.price}] += o.shares;
    }
    void leave(std::uint64_t ref, std::uint32_t shares) {
        Resting& o = orders_.at(ref);
        auto& levels = books_[o.locate][o.side > 0];
        const auto level = levels.find(o.side * std::int64_t{o.price});
        if ((level->second -= shares) == 0) levels.erase(level);
        if ((o.shares -= shares) == 0) {
            orders_.erase(ref);
            *std::find(live_.begin(), live_.end(), ref) = live_.back();
            live_.pop_back();
        }
    }

    Rng& rng_;
    std::uint16_t stocks_;
    std::int64_t now_ = 34'000'000'000'000;
    std::uint64_t next_ref_ = 0;
    Bytes message_, feed_;
    std::unordered_map<std::uint64_t, Resting> orders_;
    std::vector<std::uint64_t> live_;
    using Levels = std::map<std::int64_t, std::int64_t, std::greater<>>;
    std::vector<std::array<Levels, 2>> books_;  // by locate; asks, bids
};

// ------------------------------------------------------------------ the four sinks
template <class Sink>
void read_in_pieces(Handler<Sink>& h, const Bytes& feed, Rng& rng) {
    const std::int64_t most = std::int64_t{1} << pick(rng, 0, 14);
    for (std::size_t i = 0; i < feed.size();) {
        const auto n = std::min(static_cast<std::size_t>(pick(rng, 0, most)), feed.size() - i);
        const Bytes piece(feed.begin() + std::ptrdiff_t(i), feed.begin() + std::ptrdiff_t(i + n));  // its own memory
        h.feed(piece.data(), piece.size());
        i += n;
    }
    h.finish();
}

void rows(const Bytes& feed, const Exchange* truth, Rng& rng) {
    const auto levels = static_cast<std::size_t>(pick(rng, 1, 12));
    Rows sink({"S1", "S3", "missing"}, levels, 0, std::numeric_limits<std::int64_t>::max(), pick(rng, 0, 1) == 0);
    Handler<Rows> h(sink);
    read_in_pieces(h, feed, rng);
    for (std::size_t k = 0; k < 3; ++k) {
        const std::size_t n = sink.waiting(k);
        const Table t = sink.take(k);
        require(t.time.size() == n && t.book.size() == 4 * levels * n && sink.waiting(k) == 0, "rows got lost");
    }
    if (truth != nullptr) {
        truth->agree(h.stocks());
        require(h.orders().size() == truth->orders(), "the table holds another number of orders than it should");
    }
}

void market(const Bytes& feed, const Exchange* truth, Rng& rng) {
    Plan plan;
    plan.first = 34'000'000'000'000 + pick(rng, 0, 1'000'000'000);
    plan.last = plan.first + pick(rng, 0, 400'000'000'000);
    plan.every = pick(rng, 50'000'000, 3'000'000'000);
    plan.wait = pick(rng, 0, 20'000'000'000);
    plan.shares = pick(rng, 1, 400);
    plan.horizons = {0, pick(rng, 0, 100'000'000), 1'000'000'000, 20'000'000'000};
    plan.levels = static_cast<std::size_t>(pick(rng, 1, 12));
    Market sink(plan, {"S1"});
    Handler<Market> h(sink);
    read_in_pieces(h, feed, rng);
    sink.finish(h.stocks());
    std::int64_t traced = 0;
    for (std::size_t k = 0; k < h.stocks().size(); ++k) {
        if (h.stocks()[k].listing.symbol.empty()) continue;
        const Summary& s = sink.summary(k);
        std::int64_t orders = 0;
        for (const Tally& t : s.lean) {
            orders += t.orders;
            const auto& f = t.orders_filled;
            if (truth != nullptr)
                require(t.orders >= f[0] && f[0] >= f[1] && f[1] >= f[2], "touch, queue and trade-through do not nest");
        }
        require(orders == 2 * s.decisions, "orders got lost");
        if (h.stocks()[k].listing.symbol == "S1") traced += orders;
    }
    require(static_cast<std::int64_t>(sink.records().size()) == traced, "traced orders got lost");
    if (truth != nullptr) truth->agree(h.stocks());
}

void desk(const Bytes& feed, const Exchange* truth, Rng& rng) {
    Work work;
    work.first = 34'000'000'000'000 + pick(rng, 0, 1'000'000'000);
    work.last = work.first + pick(rng, 0, 400'000'000'000);
    work.every = pick(rng, 50'000'000, 3'000'000'000);
    work.staggered = pick(rng, 0, 1) == 0;
    work.shares = pick(rng, 1, 400);
    work.levels = static_cast<std::size_t>(pick(rng, 1, 12));
    work.latency = pick(rng, 0, 1) == 0 ? 0 : pick(rng, 0, 1'000'000'000);
    for (auto n = pick(rng, 1, 6); n > 0; --n) {
        const auto tenths = [&] { return pick(rng, 0, 1) == 0 ? 0.0 : 0.1 * static_cast<double>(pick(rng, 0, 10)); };
        const double thin = tenths(), tight = tenths();
        const std::int64_t wait = pick(rng, 0, 3) == 0 ? 0 : pick(rng, 0, 20'000'000'000);
        const std::int64_t lag = pick(rng, 0, 1) == 0 ? 0 : pick(rng, 0, 1'000'000'000);
        const bool peg = pick(rng, 0, 2) > 0, back = pick(rng, 0, 1) == 0;
        work.tactics.push_back(Tactic{wait, peg, back, thin, tight, pick(rng, 0, 1'000'000'000), lag});
    }
    const std::vector<Tactic> tactics = work.tactics;
    const bool instant = work.latency == 0;
    Execution sink(std::move(work), pick(rng, 0, 3) == 0 ? std::vector<std::string>{"S1"} : std::vector<std::string>{}, {"S1"});
    Handler<Execution> h(sink);
    read_in_pieces(h, feed, rng);
    sink.finish(h.stocks());
    for (std::size_t k = 0; k < h.stocks().size(); ++k) {
        const Bill& b = sink.bill(k);
        std::int64_t jobs = 0;
        for (const std::int64_t n : b.jobs) jobs += n;
        if (h.stocks()[k].listing.symbol == "S1") {
            require(static_cast<std::int64_t>(sink.done().size()) == jobs, "jobs got lost");
            require(sink.costs().size() == sink.done().size() * tactics.size() * kModels, "costs got lost");
        }
        for (std::size_t a = 0; truth != nullptr && !b.got.empty() && a < tactics.size(); ++a) {
            const double* const got = b.got.data() + a * kModels;
            const auto most = static_cast<double>(jobs) + 1e-6;
            require(got[0] <= most && got[1] >= -1e-6 && got[2] >= -1e-6, "a job was filled more than once");
            if (!tactics[a].peg) require(got[0] >= got[1] - 1e-6 && got[1] >= got[2] - 1e-6, "fills of a job do not nest");
            if (tactics[a].wait == 0) {  // on the way there the price may move in its favor
                require(got[0] == 0, "an order that crossed was filled at rest");
                require(!instant || b.cost[a * kModels] >= -1e-6, "crossing was free");
            }
        }
    }
    if (truth != nullptr) truth->agree(h.stocks());
}

void maker(const Bytes& feed, const Exchange* truth, Rng& rng) {
    Shift shift;
    shift.first = 34'000'000'000'000 + pick(rng, 0, 1'000'000'000);
    shift.last = shift.first + pick(rng, 0, 400'000'000'000);
    shift.shares = pick(rng, 1, 400);
    shift.horizons = {pick(rng, 0, 100'000'000), pick(rng, 100'000'000, 20'000'000'000)};
    for (auto n = pick(rng, 1, 4); n > 0; --n) {
        const std::int64_t delay = pick(rng, 0, 1) == 0 ? 0 : pick(rng, 0, 1'000'000'000);
        shift.policies.push_back(Policy{0.1 * static_cast<double>(pick(rng, 0, 10)), shift.shares * pick(rng, 1, 5), delay});
    }
    const std::vector<Policy> policies = shift.policies;
    Maker sink(std::move(shift), {}, {"S1"});
    Handler<Maker> h(sink);
    read_in_pieces(h, feed, rng);
    sink.finish(h.stocks());
    std::vector<std::int64_t> held(policies.size() * kModels), added(held);
    std::size_t s1 = 0;
    for (const Trade& t : sink.trades()) {
        s1 = t.locate;
        added[t.trader] += t.shares;
        held[t.trader] += t.side * t.shares;
        require(std::abs(held[t.trader]) <= policies[t.trader / kModels].limit, "the maker holds more than it may");
    }
    for (std::size_t j = 0; !sink.trades().empty() && j < held.size(); ++j) {
        const Account& a = sink.accounts(s1)[j];
        require(a.added == added[j] && a.taken == std::abs(held[j]), "the maker's books do not add up");
    }
    if (truth != nullptr) truth->agree(h.stocks());
}

// Every message keeps its length and its type; what it says may be nonsense.
Bytes distorted(Bytes feed, Rng& rng) {
    for (std::size_t at = 0; at < feed.size();) {
        const std::size_t length = be16(feed.data() + at);
        if (length > 1 && pick(rng, 0, 9) == 0)
            feed[at + 2 + static_cast<std::size_t>(pick(rng, 1, std::int64_t(length) - 1))] =
                static_cast<std::uint8_t>(pick(rng, 0, 255));
        at += 2 + length;
    }
    return feed;
}

Bytes damaged(Bytes feed, Rng& rng) {
    for (auto n = pick(rng, 1, 12); n > 0 && !feed.empty(); --n) {
        const auto at = static_cast<std::size_t>(pick(rng, 0, std::int64_t(feed.size()) - 1));
        const auto some = std::min(static_cast<std::size_t>(pick(rng, 1, 60)), feed.size() - at);
        const auto from = feed.begin() + std::ptrdiff_t(at);
        switch (pick(rng, 0, 4)) {
            case 0: feed.erase(from, from + std::ptrdiff_t(some)); break;
            case 1: {
                const Bytes again(from, from + std::ptrdiff_t(some));
                feed.insert(feed.begin() + pick(rng, 0, std::int64_t(feed.size())), again.begin(), again.end());
                break;
            }
            default: feed[at] = static_cast<std::uint8_t>(pick(rng, 0, 255));
        }
    }
    return feed;
}

// ------------------------------------------------------------------ the order table
void table(Rng& rng) {
    constexpr std::uint64_t kSpread = 0x9E3779B97F4A7C15ULL;  // the multiplier in OrderTable::home
    std::uint64_t undo = kSpread;                             // and its inverse modulo 2^64, by Newton's method
    for (int i = 0; i < 6; ++i) undo *= 2 - kSpread * undo;
    require(undo * kSpread == 1, "no inverse");
    OrderTable got;
    std::unordered_map<std::uint64_t, std::uint32_t> want;
    std::vector<std::uint64_t> live;
    for (std::uint32_t n = 1; n <= 3000; ++n) {
        const auto place = static_cast<std::uint64_t>(pick(rng, -5, 5)) << 48;  // around the end of the table
        const std::uint64_t ref = undo * (place | static_cast<std::uint64_t>(pick(rng, 0, 400)));
        if (Order* o = got.find(ref); (o != nullptr) != (want.count(ref) == 1) || (o && o->shares != want.at(ref)))
            require(false, "the table does not find the order it should");
        if (pick(rng, 0, 99) < 55) {
            Order* o = got.add(ref);
            require((o == nullptr) == (want.count(ref) == 1), "the table took an order twice, or refused a new one");
            if (o == nullptr) continue;
            *o = Order{ref, 0, n, n, 0, 1};
            want[ref] = n;
            live.push_back(ref);
        } else if (!live.empty()) {
            auto& any = live[static_cast<std::size_t>(pick(rng, 0, std::int64_t(live.size()) - 1))];
            Order* o = got.find(any);
            require(o != nullptr, "the table lost an order");
            got.remove(o);
            want.erase(any);
            any = live.back();
            live.pop_back();
        }
        require(got.size() == want.size(), "the table miscounts");
    }
    for (const auto& [ref, shares] : want) {
        const Order* o = got.find(ref);
        require(o != nullptr && o->shares == shares, "the table lost an order");
    }
}

// ------------------------------------------------------------------ the batch engine
// Streams that no exchange would send: sizes, prices, sides and books have nothing to do with each other.
int days(Rng& rng) {
    const auto n = static_cast<std::size_t>(pick(rng, 1, 400)), levels = static_cast<std::size_t>(pick(rng, 1, 5));
    const auto k = static_cast<std::size_t>(pick(rng, 0, 60));
    std::vector<double> time(n), wait(k);
    std::vector<std::int8_t> type(n), direction(n), side(k);
    std::vector<std::int64_t> id(n), size(n), price(n), place(k), order_price(k), order_size(k), own(k, -1);
    std::array<std::vector<std::int64_t>, 4> book;
    for (std::size_t i = 0; i < n; ++i) {
        time[i] = (i > 0 ? time[i - 1] : 34'200.0) + 0.001 * static_cast<double>(pick(rng, 0, 900));
        type[i] = static_cast<std::int8_t>(pick(rng, 1, 7));
        direction[i] = static_cast<std::int8_t>(pick(rng, 0, 1) == 0 ? 1 : -1);
        id[i] = pick(rng, 0, 40), size[i] = pick(rng, 0, 500), price[i] = 500'000 + 100 * pick(rng, -4, 4);
    }
    for (std::size_t c = 0; c < book.size(); ++c)  // two columns of prices, two of sizes
        for (std::size_t i = 0; i < n * levels; ++i)
            book[c].push_back(c < 2 ? 500'000 + 100 * pick(rng, -4, 4) : pick(rng, 0, 900));
    const std::int64_t beyond = pick(rng, 0, 9) == 0 ? 2 : 0;  // now and then an order placed after the last message
    for (std::size_t i = 0; i < k; ++i) {
        place[i] = pick(rng, 0, std::int64_t(n) - 1 + beyond);
        side[i] = static_cast<std::int8_t>(pick(rng, 0, 1) == 0 ? 1 : -1);
        order_price[i] = 500'000 + 100 * pick(rng, -4, 4), order_size[i] = pick(rng, 1, 700);
        wait[i] = 0.01 * static_cast<double>(pick(rng, 0, 3000));
        if (pick(rng, 0, 4) == 0) own[i] = pick(rng, 0, std::int64_t(n) - 1);
    }
    const markout::Messages m{time.data(), type.data(), id.data(), size.data(), price.data(), direction.data(), n};
    const markout::Book b{book[0].data(), book[2].data(), book[1].data(), book[3].data(), n, levels};
    const markout::Orders o{place.data(), side.data(), order_price.data(), order_size.data(),
                            wait.data(),  own.data(),  k};
    int refused = 0;
    std::vector<std::int64_t> matched;
    try {
        matched = markout::match_cancels(m, b, pick(rng, 0, 1) == 0 ? 0.0 : 0.5, rng());
        require(matched.size() == 2 * n, "the matcher returned another number of cancels");
    } catch (const std::invalid_argument&) {
        ++refused;
    }
    for (const auto model : {markout::Model::Touch, markout::Model::Fifo, markout::Model::Through, markout::Model::L2}) {
        try {
            const auto f = markout::simulate(m, b, o, model, 1.0 + static_cast<double>(pick(rng, 0, 2)),
                                             matched.empty() || pick(rng, 0, 1) == 0 ? nullptr : matched.data());
            for (std::size_t i = 0; i < k; ++i)
                require(f.filled_qty[i] >= 0 && f.filled_qty[i] <= order_size[i], "an order got more than it asked for");
        } catch (const std::invalid_argument&) {
            ++refused;
        }
    }
    return refused;
}

}  // namespace

int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 75;
    Rng rng(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1);
    std::size_t bytes = 0;
    int refused = 0, damaged_feeds = 0, refused_days = 0;
    for (int round = 0; round < rounds; ++round) {
        Exchange exchange(rng);
        for (auto n = pick(rng, 1, 1500); n > 0; --n) exchange.step();
        bytes += exchange.feed().size();
        for (const auto read : {rows, market, desk, maker}) {
            read(exchange.feed(), &exchange, rng);
            read(distorted(exchange.feed(), rng), nullptr, rng);
            const Bytes bad = damaged(exchange.feed(), rng);
            ++damaged_feeds;
            try {
                read(bad, nullptr, rng);
            } catch (const std::invalid_argument&) {
                ++refused;
            }
        }
        table(rng);
        for (int i = 0; i < 4; ++i) refused_days += days(rng);
    }
    std::printf("%d random feeds, %.1f MB: every book right, and as many with nonsense in them read to the end; %d of "
                "%d damaged feeds refused; %d batch runs, %d refused\n",
                rounds, static_cast<double>(bytes) / 1e6, refused, damaged_feeds, 20 * rounds, refused_days);
}
