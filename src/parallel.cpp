#include "parallel.h"

#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace irodori {

namespace {

thread_local bool t_in_parallel = false;
// The group the calling thread uses, and its size; none (the process's pool, threads()) outside one.
thread_local Pool * t_pool = nullptr;
thread_local int t_threads = 0;

/** Restores in_parallel() when a parallel call ends, however it ends. */
struct InParallel {
    bool was;
    InParallel() : was(t_in_parallel) { t_in_parallel = true; }
    ~InParallel() { t_in_parallel = was; }
};

}  // namespace

/**
 * Threads kept for every parallel_for: starting and joining them on each call, hundreds of times a sentence, took 3 to
 * 5% of a short sentence's time on the development machine (2026-12-13). The workers sleep on a condition variable
 * rather than spin, since a spinning thread spends the CPU quota of a container such as Muse's.
 *
 * A call that throws, on the caller's thread or a helper's, does not escape its thread: the first exception is kept,
 * the remaining items are left untaken, every helper is waited for (so nothing still reads the call's context when
 * the caller unwinds), in_parallel() is restored, and the exception is rethrown on the caller's thread. Without
 * this a helper's bad_alloc (a codec chunk buffer under memory pressure) terminated the worker, and a caller's
 * exception left in_parallel() set and the helpers running into freed context (GPT audit F2, 2026-12-17).
 */
class Pool {
public:
    /** `threads` is the group's size, which its threads report as threads(); 0 for the process's pool. */
    explicit Pool(int threads = 0) : group_(threads) {}

    ~Pool() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread & t : threads_) t.join();
    }

    void run_each(void (*call)(void *, int64_t), void * ctx) {
        std::lock_guard<std::mutex> job(job_);
        int helpers = 0;
        {
            std::lock_guard<std::mutex> lock(m_);
            helpers = (int) threads_.size();
            if (helpers > 0) {
                call_ = call;
                ctx_ = ctx;
                n_ = helpers + 1;
                helpers_ = helpers;
                each_ = true;
                error_ = nullptr;
                failed_.store(false, std::memory_order_relaxed);
                active_.store(helpers, std::memory_order_relaxed);
                generation_++;
            }
        }
        std::exception_ptr error;
        if (helpers > 0) wake_.notify_all();
        {
            InParallel in;
            try {
                call(ctx, 0);
            } catch (...) {
                error = std::current_exception();
                note_failure(error);
            }
        }
        if (helpers > 0) {
            std::unique_lock<std::mutex> lock(m_);
            done_.wait(lock, [this] { return active_.load(std::memory_order_acquire) == 0; });
            if (!error) error = error_;
        }
        if (error) std::rethrow_exception(error);
    }

    void run(int64_t n, int workers, void (*call)(void *, int64_t), void * ctx) {
        // One job at a time; another thread's job waits for it.
        std::lock_guard<std::mutex> job(job_);
        const int helpers = workers - 1;
        {
            std::lock_guard<std::mutex> lock(m_);
            while ((int) threads_.size() < helpers) threads_.emplace_back([this, id = (int) threads_.size()] { loop(id); });
            call_ = call;
            ctx_ = ctx;
            n_ = n;
            helpers_ = helpers;
            each_ = false;
            error_ = nullptr;
            failed_.store(false, std::memory_order_relaxed);
            next_.store(0, std::memory_order_relaxed);
            active_.store(helpers, std::memory_order_relaxed);
            generation_++;
        }
        wake_.notify_all();
        std::exception_ptr error;
        {
            InParallel in;
            try {
                for (int64_t i; !failed_.load(std::memory_order_relaxed) &&
                                (i = next_.fetch_add(1, std::memory_order_relaxed)) < n;)
                    call(ctx, i);
            } catch (...) {
                error = std::current_exception();
                note_failure(error);
            }
        }
        {
            std::unique_lock<std::mutex> lock(m_);
            done_.wait(lock, [this] { return active_.load(std::memory_order_acquire) == 0; });
            if (!error) error = error_;
        }
        if (error) std::rethrow_exception(error);
    }

private:
    /** Keeps the first exception of a job and stops its remaining items being taken. */
    void note_failure(const std::exception_ptr & error) {
        failed_.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(m_);
        if (!error_) error_ = error;
    }

    void loop(int id) {
        t_in_parallel = true;
        t_threads = group_;
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(m_);
        for (;;) {
            wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            if (id >= helpers_) continue;
            void (*call)(void *, int64_t) = call_;
            void * ctx = ctx_;
            const int64_t n = n_;
            const bool each = each_;
            lock.unlock();
            try {
                if (each) {
                    if (!failed_.load(std::memory_order_relaxed)) call(ctx, id + 1);
                } else {
                    for (int64_t i; !failed_.load(std::memory_order_relaxed) &&
                                    (i = next_.fetch_add(1, std::memory_order_relaxed)) < n;)
                        call(ctx, i);
                }
            } catch (...) {
                note_failure(std::current_exception());
            }
            lock.lock();
            if (active_.fetch_sub(1, std::memory_order_acq_rel) == 1) done_.notify_one();
        }
    }

    std::mutex job_, m_;
    std::condition_variable wake_, done_;
    std::vector<std::thread> threads_;
    void (*call_)(void *, int64_t) = nullptr;
    void * ctx_ = nullptr;
    int64_t n_ = 0;
    int helpers_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false, each_ = false;
    std::exception_ptr error_;
    std::atomic<bool> failed_{false};
    std::atomic<int64_t> next_{0};
    std::atomic<int> active_{0};
    const int group_;
};

namespace {

Pool & pool() {
    static Pool p;
    return p;
}

}  // namespace

bool in_parallel() { return t_in_parallel; }

void run_parallel(int64_t n, int workers, void (*call)(void * ctx, int64_t i), void * ctx) {
    (t_pool ? *t_pool : pool()).run(n, workers, call, ctx);
}

void run_each(void (*call)(void * ctx, int64_t i), void * ctx) { (t_pool ? *t_pool : pool()).run_each(call, ctx); }

ThreadGroup::ThreadGroup(int threads) : pool_(std::make_unique<Pool>(threads)), threads_(threads) {}

ThreadGroup::~ThreadGroup() = default;

ThreadGroup::Use::Use(ThreadGroup & group) : pool_(t_pool), threads_(t_threads) {
    t_pool = group.pool_.get();
    t_threads = group.threads_;
}

ThreadGroup::Use::~Use() {
    t_pool = pool_;
    t_threads = threads_;
}

int group_threads() { return t_threads; }

}  // namespace irodori
