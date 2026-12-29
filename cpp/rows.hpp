// A sink for itch::Handler that writes LOBSTER rows for chosen stocks: one row for every event of the
// session that changes the visible levels or prints a trade, with the visible book after it. The
// columns and their order are those of markout.lob.itch.TickerBook, and so must be every value.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "itch.hpp"

namespace markout::itch {

inline constexpr std::int64_t kNoAsk = 9'999'999'999, kNoBid = -9'999'999'999;  // LOBSTER's price of an empty level

struct Table {
    std::vector<std::int64_t> time, type, order_id, size, price, direction, improved;
    std::vector<std::int64_t> book;  // ask price, ask size, bid price, bid size, best level first
};

class Rows {
  public:
    // every: also write events deeper in the book than the visible levels, which LOBSTER leaves out.
    Rows(std::vector<std::string> symbols, std::size_t levels, std::int64_t open, std::int64_t close, bool every)
        : symbols_(std::move(symbols)), levels_(levels), open_(open), close_(close), every_(every),
          tables_(symbols_.size()), last_(symbols_.size()), written_(symbols_.size(), 0),
          who_(65536, kUnknown), now_(4 * levels) {}

    void clock(std::uint16_t, std::int64_t, std::uint32_t, const Stock&) noexcept {}

    void event(std::uint16_t locate, const Event& e, const Stock& s) {
        const int k = who_[locate] == kUnknown ? look_up(locate, s) : who_[locate];
        if (k < 0 || e.ts < open_ || e.ts >= close_) return;
        const auto w = static_cast<std::size_t>(k);
        snapshot(s);
        if (!is_trade(e) && !every_ && now_ == last_[w]) return;
        last_[w] = now_;
        Table& t = tables_[w];
        t.time.push_back(e.ts);
        t.type.push_back(e.type);
        t.order_id.push_back(static_cast<std::int64_t>(e.ref));
        t.size.push_back(e.shares);
        t.price.push_back(e.price);
        t.direction.push_back(e.side);
        t.improved.push_back(e.improved);
        t.book.insert(t.book.end(), now_.begin(), now_.end());
        ++written_[w];
    }

    std::size_t waiting(std::size_t w) const noexcept { return tables_[w].time.size(); }
    std::int64_t written(std::size_t w) const noexcept { return written_[w]; }
    Table take(std::size_t w) { return std::exchange(tables_[w], Table{}); }

  private:
    static constexpr int kUnknown = -2, kNotWanted = -1;

    int look_up(std::uint16_t locate, const Stock& s) {
        if (s.listing.symbol.empty()) return kNotWanted;  // not named yet: ask again next time
        const auto it = std::find(symbols_.begin(), symbols_.end(), s.listing.symbol);
        return who_[locate] = it == symbols_.end() ? kNotWanted : static_cast<int>(it - symbols_.begin());
    }

    void snapshot(const Stock& s) noexcept {
        for (std::size_t i = 0; i < levels_; ++i) {
            const bool ask = i < s.asks.size(), bid = i < s.bids.size();
            now_[4 * i] = ask ? -s.asks.level(i).key : kNoAsk;
            now_[4 * i + 1] = ask ? s.asks.level(i).shares : 0;
            now_[4 * i + 2] = bid ? s.bids.level(i).key : kNoBid;
            now_[4 * i + 3] = bid ? s.bids.level(i).shares : 0;
        }
    }

    std::vector<std::string> symbols_;
    std::size_t levels_;
    std::int64_t open_, close_;
    bool every_;
    std::vector<Table> tables_;
    std::vector<std::vector<std::int64_t>> last_;  // the last book written, per symbol
    std::vector<std::int64_t> written_;
    std::vector<int> who_;  // by stock locate: which symbol, or why none
    std::vector<std::int64_t> now_;
};

}  // namespace markout::itch
