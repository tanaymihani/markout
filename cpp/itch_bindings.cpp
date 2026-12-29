// pybind11 bindings: markout.lob._itch, the feed handler of itch.hpp with its two sinks.
//
//   Converter(symbols, levels, open, close, every)   LOBSTER rows of chosen stocks (rows.hpp)
//   Market(plan..., trace)                           hypothetical orders in every stock (market.hpp)
//
// Both take the feed piece by piece (`feed`, any bytes-like object, any boundaries) and release the GIL
// while they work, so a Python thread can decompress the next piece meanwhile.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "itch.hpp"
#include "market.hpp"
#include "rows.hpp"

namespace py = pybind11;
using namespace markout::itch;

namespace {

template <class Sink>
class Run {
  public:
    template <class... Args>
    explicit Run(Args&&... args) : sink(std::forward<Args>(args)...), handler(sink) {}
    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;

    void feed(const py::buffer& data) {
        const py::buffer_info info = data.request();
        if (info.ndim != 1 || info.itemsize != 1 || (info.size > 1 && info.strides[0] != 1))
            throw std::invalid_argument("feed: expected contiguous bytes");
        const auto* p = static_cast<const std::uint8_t*>(info.ptr);
        const auto n = static_cast<std::size_t>(info.size);
        py::gil_scoped_release release;
        const auto start = std::chrono::steady_clock::now();
        handler.feed(p, n);
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    Sink sink;
    Handler<Sink> handler;
    double seconds = 0;  // spent on the feed, without waiting for it
};

template <class T>
py::array_t<T> to_numpy(std::vector<T>&& v) {
    auto* owned = new std::vector<T>(std::move(v));
    py::capsule free_when_done(owned, [](void* p) { delete static_cast<std::vector<T>*>(p); });
    return py::array_t<T>(static_cast<py::ssize_t>(owned->size()), owned->data(), free_when_done);
}

// One value per item, as a NumPy array: a scalar, or a (nested) std::array that becomes further dimensions.
template <class T>
struct Shape {
    using Value = T;
    static void dims(std::vector<py::ssize_t>&) {}
    static void write(const T& x, T*& out) { *out++ = x; }
};
template <class T, std::size_t N>
struct Shape<std::array<T, N>> {
    using Value = typename Shape<T>::Value;
    static void dims(std::vector<py::ssize_t>& d) {
        d.push_back(static_cast<py::ssize_t>(N));
        Shape<T>::dims(d);
    }
    static void write(const std::array<T, N>& x, Value*& out) {
        for (const T& y : x) Shape<T>::write(y, out);
    }
};
template <class Items, class F>
py::array column(const Items& items, F&& of) {
    using T = std::decay_t<decltype(of(*items.begin()))>;
    std::vector<py::ssize_t> dims{static_cast<py::ssize_t>(items.size())};
    Shape<T>::dims(dims);
    py::array_t<typename Shape<T>::Value> out(dims);
    auto* p = out.mutable_data();
    for (const auto& item : items) Shape<T>::write(of(item), p);
    return out;
}

std::string text(char c) { return c == ' ' ? std::string() : std::string(1, c); }

// The stocks the directory named, with what the feed said about each.
template <class Sink>
std::vector<std::size_t> listed(const Run<Sink>& run) {
    std::vector<std::size_t> out;
    const auto& stocks = run.handler.stocks();
    for (std::size_t k = 0; k < stocks.size(); ++k)
        if (!stocks[k].listing.symbol.empty()) out.push_back(k);
    return out;
}

template <class Sink>
py::dict stocks(const Run<Sink>& run) {
    const auto who = listed(run);
    const auto& all = run.handler.stocks();
    py::list symbol, market, issue, etp;
    for (std::size_t k : who) {
        symbol.append(all[k].listing.symbol);
        market.append(text(all[k].listing.market));
        issue.append(text(all[k].listing.issue));
        etp.append(text(all[k].listing.etp));
    }
    py::dict out;
    out["symbol"] = symbol, out["market"] = market, out["issue"] = issue, out["etp"] = etp;
    out["locate"] = column(who, [](std::size_t k) { return static_cast<std::int64_t>(k); });
    out["test"] = column(who, [&](std::size_t k) { return all[k].listing.test; });
    out["round_lot"] = column(who, [&](std::size_t k) { return std::int64_t{all[k].listing.round_lot}; });
#define MARKOUT_STAT(name, field) out[name] = column(who, [&](std::size_t k) { return all[k].stats.field; })
    MARKOUT_STAT("messages", messages);
    MARKOUT_STAT("adds", adds);
    MARKOUT_STAT("executions", executions);
    MARKOUT_STAT("improved", improved);
    MARKOUT_STAT("cancels", cancels);
    MARKOUT_STAT("deletes", deletes);
    MARKOUT_STAT("replaces", replaces);
    MARKOUT_STAT("hidden", hidden);
    MARKOUT_STAT("crosses", crosses);
    MARKOUT_STAT("repeated", repeated);
    MARKOUT_STAT("unmatched", unmatched);  // E, C, X, D, U
#undef MARKOUT_STAT
    return out;
}

// What the handler itself has to say, about the whole feed.
template <class Sink>
py::dict totals(const Run<Sink>& run) {
    std::int64_t messages = 0, repeated = 0;
    py::dict by_type, unmatched, out;
    for (std::size_t t = 0; t < 256; ++t) {
        const std::int64_t n = run.handler.by_type()[t];
        messages += n;
        if (n > 0) by_type[py::str(std::string(1, static_cast<char>(t)))] = n;
    }
    std::array<std::int64_t, 5> lost{};
    for (const Stock& s : run.handler.stocks()) {
        repeated += s.stats.repeated;
        for (std::size_t i = 0; i < lost.size(); ++i) lost[i] += s.stats.unmatched[i];
    }
    for (std::size_t i = 0; i < lost.size(); ++i) unmatched[py::str(std::string(1, "ECXDU"[i]))] = lost[i];
    out["itch_messages"] = messages;
    out["by_type"] = by_type;
    out["unmatched"] = unmatched;
    out["repeated"] = repeated;
    out["orders_left_at_end"] = run.handler.orders().size();
    out["peak_live_orders"] = run.handler.orders().peak();
    out["order_table_bytes"] = run.handler.orders().bytes();
    out["seconds"] = run.seconds;
    return out;
}

template <class Sink, class Class>
void common(Class& c) {
    c.def("feed", &Run<Sink>::feed, py::arg("data"), "The next piece of the feed; it may end inside a message.")
        .def("totals", &totals<Sink>, "Counts over the whole feed, and the seconds spent on it.")
        .def("stocks", &stocks<Sink>, "Every stock the directory named: what it is and how much happened in it.");
}

py::dict take(Run<Rows>& run, std::size_t which) {
    Table t = run.sink.take(which);
    py::dict out;
    out["time"] = to_numpy(std::move(t.time));
    out["type"] = to_numpy(std::move(t.type));
    out["order_id"] = to_numpy(std::move(t.order_id));
    out["size"] = to_numpy(std::move(t.size));
    out["price"] = to_numpy(std::move(t.price));
    out["direction"] = to_numpy(std::move(t.direction));
    out["improved"] = to_numpy(std::move(t.improved));
    out["book"] = to_numpy(std::move(t.book));
    return out;
}

py::dict summaries(const Run<Market>& run) {
    const auto who = listed(run);
    py::dict out = stocks(run);
#define MARKOUT_SUM(field) out[#field] = column(who, [&](std::size_t k) { return run.sink.summary(k).field; })
    MARKOUT_SUM(decisions);
    MARKOUT_SUM(one_sided);
    MARKOUT_SUM(one_tick);
    MARKOUT_SUM(crossed);
    MARKOUT_SUM(mid);
    MARKOUT_SUM(inverse_mid);
    MARKOUT_SUM(spread);
    MARKOUT_SUM(relative_spread);
    MARKOUT_SUM(trades);
    MARKOUT_SUM(traded);
    MARKOUT_SUM(hidden_trades);
    MARKOUT_SUM(hidden_traded);
#undef MARKOUT_SUM
    // the orders themselves, by lean: the second dimension
#define MARKOUT_TALLY(name, field)                                                              \
    out[name] = column(who, [&](std::size_t k) {                                                \
        const auto& t = run.sink.summary(k).lean;                                               \
        return std::array<decltype(t[0].field), kLeans>{t[0].field, t[1].field, t[2].field};    \
    })
    MARKOUT_TALLY("orders", orders);
    MARKOUT_TALLY("queue", queue);
    MARKOUT_TALLY("log_queue", log_queue);
    MARKOUT_TALLY("orders_filled", orders_filled);
    MARKOUT_TALLY("shares_filled", shares_filled);
    MARKOUT_TALLY("marked", marked);
    MARKOUT_TALLY("gain", gain);
    MARKOUT_TALLY("relative_gain", relative_gain);
    MARKOUT_TALLY("touch_only", touch_only);
    MARKOUT_TALLY("touch_only_shares", touch_only_shares);
    MARKOUT_TALLY("touch_only_gain", touch_only_gain);
    MARKOUT_TALLY("touch_only_relative_gain", touch_only_relative_gain);
    MARKOUT_TALLY("in_part", in_part);
    MARKOUT_TALLY("l2_only", l2_only);
    MARKOUT_TALLY("fifo_only", fifo_only);
#undef MARKOUT_TALLY
    return out;
}

py::dict records(const Run<Market>& run) {
    const auto& all = run.sink.records();
    py::dict out;
    out["locate"] = column(all, [](const Record& r) { return std::int64_t{r.locate}; });
    out["side"] = column(all, [](const Record& r) { return std::int64_t{r.side}; });
    out["lean"] = column(all, [](const Record& r) { return std::int64_t{r.lean}; });
#define MARKOUT_FIELD(field) out[#field] = column(all, [](const Record& r) { return r.field; })
    MARKOUT_FIELD(decided);
    MARKOUT_FIELD(price);
    MARKOUT_FIELD(queue);
    MARKOUT_FIELD(mid);
    MARKOUT_FIELD(filled);
    MARKOUT_FIELD(last_fill);
    MARKOUT_FIELD(gain);
#undef MARKOUT_FIELD
    return out;
}

}  // namespace

PYBIND11_MODULE(_itch, m) {
    m.doc() = "NASDAQ TotalView-ITCH 5.0: order books for every stock of a feed (see cpp/itch.hpp).";

    py::class_<Run<Rows>> converter(m, "Converter", "LOBSTER rows of chosen stocks, equal to markout.lob.itch.parse.");
    converter.def(py::init([](std::vector<std::string> symbols, std::size_t levels, std::int64_t open,
                              std::int64_t close, bool every) {
                      if (levels == 0) throw std::invalid_argument("levels must be positive");
                      return std::make_unique<Run<Rows>>(std::move(symbols), levels, open, close, every);
                  }),
                  py::arg("symbols"), py::arg("levels"), py::arg("open"), py::arg("close"), py::arg("every") = false);
    common<Rows>(converter);
    converter.def("finish", [](const Run<Rows>& run) { run.handler.finish(); }, "Call after the last piece.")
        .def("waiting", [](const Run<Rows>& run, std::size_t k) { return run.sink.waiting(k); }, py::arg("which"),
             "Rows of the k-th symbol that nobody has taken yet.")
        .def("written", [](const Run<Rows>& run, std::size_t k) { return run.sink.written(k); }, py::arg("which"),
             "Rows of the k-th symbol so far.")
        .def("take", &take, py::arg("which"), "Those rows as NumPy columns; the book is flat, 4 values a level.");

    py::class_<Run<Market>> market(m, "Market", "Hypothetical resting orders in every stock at once.");
    market.def(py::init([](std::int64_t first, std::int64_t last, std::int64_t every, std::int64_t wait,
                           std::int64_t shares, const std::array<std::int64_t, kHorizons>& horizons,
                           std::size_t levels, std::vector<std::string> trace) {
                   const Plan plan{first, last, every, wait, shares, horizons, levels};
                   return std::make_unique<Run<Market>>(plan, std::move(trace));
               }),
               py::arg("first"), py::arg("last"), py::arg("every"), py::arg("wait"), py::arg("shares"),
               py::arg("horizons"), py::arg("levels"), py::arg("trace") = std::vector<std::string>{});
    common<Market>(market);
    market
        .def("finish",
             [](Run<Market>& run) {
                 run.handler.finish();
                 run.sink.finish(run.handler.stocks());
             },
             "Call after the last piece: settles what is still open.")
        .def("summaries", &summaries, "Sums over the orders of every stock, besides what `stocks` returns.")
        .def("records", &records, "The orders of the traced stocks, one by one, in the order they were settled.");
}
