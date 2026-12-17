// Checks the thread groups of src/parallel.h: two groups used from two threads at once each run every item of their
// own parallel_for once, report their own size as threads() on every thread they use, and run beside each other
// rather than one after the other.
//
//   parallel-check

#include <atomic>
#include <chrono>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

#include "parallel.h"

using namespace irodori;

namespace {

int failed = 0;

void check(bool ok, const char * what) {
    if (!ok) failed++;
    std::printf("%s %s\n", ok ? "ok    " : "FAILED", what);
}

}  // namespace

int main() {
    constexpr int kItems = 48;
    const int outside = threads();
    ThreadGroup a(2), b(3);
    std::atomic<int> active{0}, peak{0};
    std::vector<std::atomic<int>> done_a(kItems), done_b(kItems);
    std::atomic<bool> sizes_a{true}, sizes_b{true};
    const auto work = [&](ThreadGroup & group, std::vector<std::atomic<int>> & done, std::atomic<bool> & sizes) {
        ThreadGroup::Use use(group);
        if (threads() != group.size()) sizes = false;
        parallel_for(kItems, [&](int64_t i) {
            if (threads() != group.size()) sizes = false;
            const int now = ++active;
            for (int seen = peak.load(); now > seen && !peak.compare_exchange_weak(seen, now);) {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            --active;
            done[i]++;
        });
    };
    std::thread ta([&] { work(a, done_a, sizes_a); });
    std::thread tb([&] { work(b, done_b, sizes_b); });
    ta.join();
    tb.join();
    bool once = true;
    for (int i = 0; i < kItems; i++) once = once && done_a[i] == 1 && done_b[i] == 1;
    check(once, "each group runs every item of its own call once");
    check(sizes_a && sizes_b, "threads() is the group's size on every thread the group uses");
    // Alone, each group would keep at most its own size busy; together, more than the larger one.
    check(peak.load() > b.size(), "the groups run beside each other");
    check(threads() == outside, "threads() outside the groups is the process's");

    // Exceptions: a helper's or the caller's throw is rethrown on the caller after every helper has
    // finished with the context, in_parallel() is restored, and the pool works again after it.
    set_threads(2);
    std::atomic<int> touched{0};
    bool helper_caught = false;
    try {
        parallel_for(64, [&](int64_t i) {
            touched++;
            if (i == 63) throw std::bad_alloc();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        });
    } catch (const std::bad_alloc &) {
        helper_caught = true;
    }
    check(helper_caught, "a helper's exception reaches the caller");
    check(!in_parallel(), "in_parallel() is restored after a helper's exception");
    const int after_helper = touched.load();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    check(touched.load() == after_helper, "no helper still runs the context after the rethrow");
    bool caller_caught = false;
    try {
        parallel_for(64, [&](int64_t i) {
            if (i == 0) throw std::runtime_error("caller");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        });
    } catch (const std::runtime_error &) {
        caller_caught = true;
    }
    check(caller_caught && !in_parallel(), "the caller's exception is rethrown and in_parallel() restored");
    std::atomic<int> again{0};
    parallel_for(16, [&](int64_t) { again++; });
    check(again == 16, "the pool runs again after exceptions");
    bool each_caught = false;
    try {
        parallel_each([](int64_t i) {
            if (i > 0) throw std::bad_alloc();
        });
    } catch (const std::bad_alloc &) {
        each_caught = true;
    }
    check(each_caught && !in_parallel(), "parallel_each rethrows a helper's exception");
    std::printf(failed ? "%d checks failed\n" : "all checks passed\n", failed);
    return failed ? 1 : 0;
}
