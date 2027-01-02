// =============================================================================
// api.hpp — What the web page can ask for, independent of the HTTP transport.
//
// The server keeps runs: simulations with their results.  A run advances on a
// thread of its own, whether or not a page is watching, and its results stay
// when the simulation itself has left the memory.  With a folder, they are
// also on disk, and there again after a restart.
//
// All requests are JSON objects sent by POST; errors are {"error": "..."}:
//   /api/create   {settings, events, replaces, title}    → {id, sample, state}
//       replaces: the run that the page no longer shows.  It is paused and
//       kept, or dropped if it never advanced.
//   /api/run      {id, until, speed, release}            → status
//       Advance to generation `until` in the background, `speed` generations
//       per second or as fast as possible (0).  release: when it gets there,
//       the simulation leaves the memory and only the results stay, as for
//       the runs of a comparison.  Also changes the two for a run
//       that is advancing.  A run that is no longer in memory is first repeated
//       up to where it was.
//   /api/pause    {id}                                   → status
//   /api/poll     {id, after, analysis}                  → status + {samples [, analysis]}
//       The samples of generations later than `after`, and the analysis if it
//       is not version `analysis`.
//   /api/runs     {}                                     → {runs: [summary, ...]}
//       Those that have advanced, latest first.
//   /api/models   {}                                     → {models: [...]}
//       The models of models.hpp, as describe_models() has them.  To run one,
//       name it in the settings of /api/create: {"model": id, ...}.
//   /api/open     {id}                                   → status + {initial, samples, analysis}
//   /api/delete   {id}                                   → {}
//   /api/advance  {id, generations, every, budget_ms}    → status + {samples}
//       Advance now, within this request.  Pauses the run.
//   /api/event    {id, event, gen}                       → {state}
//       gen: the generation to plan it for, or null to carry it out now
//   /api/cancel   {id, index}                            → {state}
//       index: of the planned event in state.pending
//   /api/state    {id}                                   → {state}
//   /api/ld       {id}                                   → {ld, along}
//       linkage by distance and along the genome: Engine::ld_decay(), ld_along()
//   /api/analysis {id}                                   → {ld, along, pca}
//       what is worked out from the genotypes of the first replicate: the
//       above and Engine::pca()
//   /api/tree     {id, site, individuals}                → {tree}
//       Engine::family_tree() of that many random individuals (2 to 50) at a
//       site.  The first request after the simulation has moved on repeats the
//       run to record the ancestry; further ones for other sites are quick.
//   /api/export   {id, format, replicates, sample}       → a file, or several as .zip
//       format: see Engine::export_genotypes(); replicates: [1, 2, …] or null for
//       all that have not died out; sample: number of individuals, or null for all
//
//   status: {id, title, state, every, generation, target, speed, running,
//            replaying, live, error, analysis_version}
//       every: the samples are of generations divisible by it.  It doubles
//       whenever there are more than kMaxSamples.  live: the simulation is in
//       memory; otherwise only /api/run, poll, open, state and delete work.
//   Requests that return the state may give `until`, the generation up to which
//   state.outlook should foresee the population size.
//
//   In a sample, "alleles" lists the allele frequencies to add to the lines of
//   the chart: {k: line, f: frequency, site, s [, g: generation if not the
//   sample's]}.
// =============================================================================
#pragma once

#include "engine.hpp"
#include "json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

namespace gensim::app {

struct Response {
    int         status = 200;
    std::string type   = "application/json";
    std::string body;
    std::string filename = {};       // if it should be saved as a file
};

class Api {
public:
    static constexpr std::size_t kMaxLive    = 4;     // simulations in memory
    static constexpr std::size_t kMaxRuns    = 50;    // runs of which the results are kept
    static constexpr std::size_t kMaxSamples = 600;   // per run

    /// `folder`: where to keep the results of runs, or empty for in memory only.
    explicit Api(std::filesystem::path folder = {}) : folder_{std::move(folder)} { find_saved(); }
    ~Api() {
        for (auto& r : runs_) {
            halt(*r);
            save(*r);
        }
    }
    Api(const Api&) = delete;
    Api& operator=(const Api&) = delete;

    Response handle(const std::string& path, const std::string& body) {
        try {
            const Json request = Json::parse(body);
            if (path == "/api/create") return ok(create(request));
            if (path == "/api/runs")   return ok(Json::Object{{"runs", list()}});
            if (path == "/api/models") return ok(Json::Object{{"models", describe_models()}});
            static const std::set<std::string> known = {
                "/api/run", "/api/pause", "/api/poll", "/api/open", "/api/delete", "/api/advance", "/api/event",
                "/api/cancel", "/api/state", "/api/ld", "/api/analysis", "/api/tree", "/api/export"};
            if (!known.count(path)) return error(404, "No such address");

            Run* found = find(request["id"].string("id"));
            if (!found) return error(410, "This simulation is no longer kept. Restart it to continue.");
            Run& run = *found;
            if (path == "/api/poll")   return ok(poll(run, request));
            if (path == "/api/open")   return ok(open(run));
            if (path == "/api/delete") { remove(run); return ok(Json::Object{}); }
            if (path == "/api/run")    { start(run, request); return ok(status(run)); }
            if (path == "/api/pause")  { halt(run); save(run); return ok(status(run)); }

            // The rest needs the simulation itself.
            if (path == "/api/advance") halt(run);
            std::unique_lock working(run.working);
            if (!run.engine) {
                if (path == "/api/state") return ok(Json::Object{{"state", status(run)["state"]}});
                return error(409, "This run is no longer in memory. Press Run to continue it: "
                                  "gensim then repeats it up to here first.");
            }
            Engine& engine = *run.engine;
            const Generation ahead = request["until"].is_null() ? Generation(run.target) : Engine::generation_of(request["until"]);
            Json::Object reply;
            if (path == "/api/ld" || path == "/api/analysis") {
                if (path == "/api/ld") return ok(Json::Object{{"ld", engine.ld_decay()}, {"along", engine.ld_along()}});
                Json analysis = analyse(engine);
                std::lock_guard lock(run.results);
                run.analysis = analysis;
                ++run.analysis_version;
                return ok(std::move(analysis));
            }
            if (path == "/api/export") return export_files(engine, request);
            if (path == "/api/tree") {
                auto whole = [&](const char* key, double min, double max) {
                    const double x = request[key].number(key);
                    if (!(x >= min && x <= max && x == std::floor(x))) throw std::invalid_argument(std::string("Invalid ") + key);
                    return std::size_t(x);
                };
                const std::size_t individuals = whole("individuals", 2, 50);
                if (!run.ancestry || run.ancestry->generation != engine.generation() || run.ancestry_of != individuals) {
                    run.ancestry = engine.ancestry(individuals);
                    run.ancestry_of = individuals;
                }
                reply["tree"] = engine.family_tree(*run.ancestry, whole("site", 0, 1e9));
                return ok(std::move(reply));
            }
            Json::Array fresh;
            if (path == "/api/event") {
                if (request["gen"].is_null()) engine.apply(request["event"]);
                else engine.schedule(request["event"], Engine::generation_of(request["gen"]));
            } else if (path == "/api/cancel") {
                const double index = request["index"].number("index");
                if (!(index >= 0 && index == std::floor(index))) throw std::invalid_argument("Invalid index");
                engine.cancel(index < 1e9 ? std::size_t(index) : SIZE_MAX);
            } else if (path == "/api/advance") {
                auto count = [&](const char* key, double max) {
                    const double x = request[key].number(key);
                    if (!(x >= 1 && x <= max)) throw std::invalid_argument(std::string("Invalid ") + key);
                    return static_cast<std::size_t>(x);
                };
                fresh = engine.advance(count("generations", 1e6), count("every", 1e6), double(count("budget_ms", 1000)));
            }
            Json state = engine.state(ahead);
            const double before = double(run.generation);
            {
                // Still holding `working`: the thread of the run must not publish in between.
                std::lock_guard lock(run.results);
                publish(run, std::move(fresh), std::move(state));
            }
            working.unlock();
            if (path != "/api/advance") return ok(Json::Object{{"state", status(run)["state"]}});
            return ok(poll(run, Json(Json::Object{{"after", before}, {"analysis", run.analysis_version}})));
        } catch (const std::invalid_argument& e) {
            return error(400, e.what());
        } catch (const std::exception& e) {
            return error(500, e.what());
        }
    }

private:
    using Clock = std::chrono::steady_clock;

    struct Run {
        std::string id;

        // The simulation.  `working` is held while it advances.
        std::mutex working;
        std::unique_ptr<Engine> engine;              // null: only the results are left
        std::optional<Engine::Ancestry> ancestry;    // as last asked for, for /api/tree
        std::size_t ancestry_of = 0;                 // individuals
        std::atomic<bool> live{false};               // engine != null

        // The thread that advances it.
        std::thread worker;
        std::atomic<bool> stop{false};

        // The results.  Lock `results` after `working`, never the other way round.
        std::mutex results;
        std::string title;
        double created = 0, updated = 0;             // seconds since 1970
        Json initial;                                // settings at the start
        Json::Array samples;
        std::size_t every = 1;
        Json state, analysis;
        std::size_t analysis_version = 0;
        std::atomic<std::size_t> generation{0}, target{0};
        double speed = 0;                            // generations per second, 0: as fast as possible
        bool running = false, replaying = false;
        bool release = false;                        // free the simulation at the target
        std::string error;                           // why it stopped, if for an error
        bool loaded = true;                          // samples, state and analysis are in memory
        bool dirty = false;                          // and differ from those on disk

        // Lines of allele frequencies: see annotate().
        std::map<std::size_t, std::pair<double, double>> lines;   // site and s of those that go on
        std::size_t line_base = 0, next_line = 0;
        Json::Array carried;                         // moves for the next sample

        std::uint64_t used = 0;                      // when: larger is later
    };

    static double now() {
        return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    }

    // ── Runs ────────────────────────────────────────────────────────────────

    Json create(const Json& request) {
        auto engine = std::make_unique<Engine>(request);     // throws if invalid
        // The page names the run it showed until now.
        if (!request["replaces"].is_null())
            if (Run* old = find(request["replaces"].string("replaces"))) {
                if (old->generation == 0) remove(*old);
                else { halt(*old); save(*old); }
            }
        make_room();

        auto made = std::make_unique<Run>();
        Run& run = *made;
        do run.id = "r" + std::to_string(std::uint64_t(now())) + "-" + std::to_string(++created_);
        while (find(run.id));
        if (!request["title"].is_null()) run.title = request["title"].string("title").substr(0, 200);
        run.created = now();
        run.initial = engine->initial();
        run.target  = request["until"].is_null() ? 0 : Engine::generation_of(request["until"]);
        Json::Array first{engine->sample()};
        Json state = engine->state(Generation(run.target));
        run.engine = std::move(engine);
        run.live = true;
        publish(run, std::move(first), std::move(state));
        run.dirty = false;                               // nothing to keep yet
        Json::Object reply{{"id", run.id}, {"sample", run.samples.back()}, {"state", run.state}};
        run.used = ++clock_;
        runs_.push_front(std::move(made));

        // Not more than kMaxRuns: the ones not used for longest go.
        while (runs_.size() > kMaxRuns) {
            Run* oldest = nullptr;
            for (auto& r : runs_)
                if (!is_running(*r) && r.get() != &run && (!oldest || r->used < oldest->used)) oldest = r.get();
            if (!oldest) break;
            remove(*oldest);
        }
        return reply;
    }

    /// Free the memory of a simulation if there are kMaxLive: the one not used
    /// for longest, of those that are not advancing.  Its results stay.
    void make_room() {
        for (;;) {
            std::size_t live = 0;
            Run* idle = nullptr;
            for (auto& r : runs_) {
                const bool advancing = is_running(*r);       // perhaps still being repeated
                if (!r->live && !advancing) continue;
                ++live;
                if (!advancing && (!idle || r->used < idle->used)) idle = r.get();
            }
            if (live < kMaxLive) return;
            if (!idle) throw std::invalid_argument(std::to_string(kMaxLive) + " simulations are running. "
                                                   "Pause one to start another.");
            if (idle->generation == 0) { remove(*idle); continue; }
            halt(*idle);
            save(*idle);
            std::lock_guard working(idle->working);
            idle->engine.reset();
            idle->ancestry.reset();
            idle->live = false;
        }
    }

    Run* find(const std::string& id) {
        for (auto& r : runs_)
            if (r->id == id) {
                r->used = ++clock_;
                return r.get();
            }
        return nullptr;
    }

    void remove(Run& run) {
        halt(run);
        if (!folder_.empty()) {
            std::error_code ec;
            std::filesystem::remove(file_of(run), ec);
        }
        runs_.remove_if([&](const auto& r) { return r.get() == &run; });
    }

    static bool is_running(Run& run) {
        std::lock_guard lock(run.results);
        return run.running;
    }

    /// Those that have advanced, latest first.
    Json list() {
        std::vector<Run*> order;
        for (auto& r : runs_) if (r->generation > 0) order.push_back(r.get());
        std::sort(order.begin(), order.end(), [](Run* a, Run* b) { return a->updated > b->updated; });
        Json::Array out;
        for (Run* r : order) {
            std::lock_guard lock(r->results);
            out.emplace_back(summary(*r));
        }
        return out;
    }

    /// What the list of runs shows.  Hold `results`.
    static Json::Object summary(Run& run) {
        return {{"id", run.id}, {"title", run.title}, {"created", run.created}, {"updated", run.updated},
                {"generation", std::size_t(run.generation)}, {"target", std::size_t(run.target)},
                {"running", run.running}, {"live", bool(run.live)}, {"settings", run.initial}};
    }

    Json::Object status(Run& run) {
        load(run);
        std::lock_guard lock(run.results);
        return status_of(run);
    }
    static Json::Object status_of(Run& run) {             // hold `results`
        return {{"id", run.id}, {"title", run.title}, {"state", run.state}, {"every", run.every},
                {"generation", std::size_t(run.generation)}, {"target", std::size_t(run.target)},
                {"speed", run.speed}, {"running", run.running}, {"replaying", run.replaying},
                {"live", bool(run.live)}, {"error", run.error}, {"analysis_version", run.analysis_version}};
    }

    Json poll(Run& run, const Json& request) {
        load(run);
        const double after = request["after"].is_null() ? -1 : request["after"].number("after");
        std::lock_guard lock(run.results);
        Json::Object reply = status_of(run);
        // The samples are in order: find the first one wanted.
        const auto from = std::partition_point(run.samples.begin(), run.samples.end(), [&](const Json& s) {
            return s["g"].number("g") <= after;
        });
        reply["samples"] = Json::Array(from, run.samples.end());
        if (request["analysis"].is_null() || request["analysis"].number("analysis") != double(run.analysis_version))
            reply["analysis"] = run.analysis;
        return reply;
    }

    Json open(Run& run) {
        load(run);
        std::lock_guard lock(run.results);
        Json::Object reply = status_of(run);
        reply["initial"]  = run.initial;
        reply["samples"]  = run.samples;
        reply["analysis"] = run.analysis;
        return reply;
    }

    // ── Advancing in the background ─────────────────────────────────────────

    void start(Run& run, const Json& request) {
        const Generation target = Engine::generation_of(request["until"]);
        const double speed = request["speed"].is_null() ? 0 : request["speed"].number("speed");
        if (!(speed >= 0 && speed <= 1e6)) throw std::invalid_argument("Invalid speed");
        const bool release = !request["release"].is_null() && request["release"].boolean("release");
        load(run);
        {
            std::lock_guard lock(run.results);
            run.target  = target;
            run.speed   = speed;
            run.release = release;
            if (run.running) return;                     // its thread reads the two before it ends
        }
        if (run.worker.joinable()) run.worker.join();
        if (!run.live) make_room();
        {
            std::lock_guard lock(run.results);
            // No need to sample what would be dropped again.
            if (run.generation == 0 && speed == 0)
                while (target / run.every > kMaxSamples && run.every < 8) run.every *= 2;
            run.running   = true;
            run.replaying = !run.live;
            run.error.clear();
        }
        run.stop = false;
        run.worker = std::thread([this, &run] { work(run); });
    }

    /// Stop advancing, and wait until it has.
    static void halt(Run& run) {
        run.stop = true;
        if (run.worker.joinable()) run.worker.join();
        run.stop = false;
    }

    void work(Run& run) {
        try {
            if (!run.live) repeat(run);
            auto next_analysis = Clock::now(), saved = Clock::now();
            bool arrived = false;
            while (!run.stop) {
                const auto begun = Clock::now();
                Generation target;
                double speed;
                std::size_t every;
                {
                    std::lock_guard lock(run.results);
                    target = Generation(run.target);
                    speed  = run.speed;
                    every  = run.every;
                }
                Json::Array fresh;
                Json state, analysis;
                bool done;
                std::size_t advanced = 0;
                {
                    std::lock_guard working(run.working);
                    Engine& e = *run.engine;
                    done = e.generation() >= target || e.extinct();
                    if (!done) {
                        const Generation at = e.generation();
                        const auto most = speed > 0 ? std::max<std::size_t>(1, std::size_t(speed / 10)) : 100000;
                        fresh = e.advance(std::min<std::size_t>(std::size_t(target - at), most), every, 80);
                        advanced = std::size_t(e.generation() - at);
                        state = e.state(target);
                        done = e.generation() >= target || e.extinct();
                        // The analysis takes a tenth of the time at most.
                        if (done || Clock::now() >= next_analysis) {
                            const auto t = Clock::now();
                            analysis = analyse(e);
                            next_analysis = Clock::now() + std::max<Clock::duration>(std::chrono::seconds(1), 10 * (Clock::now() - t));
                        }
                    }
                }
                {
                    std::lock_guard lock(run.results);
                    if (!state.is_null()) publish(run, std::move(fresh), std::move(state));
                    if (!analysis.is_null()) {
                        run.analysis = std::move(analysis);
                        ++run.analysis_version;
                    }
                    if (done && run.target <= target) {          // unless it was asked to go further meanwhile
                        arrived = run.release;
                        break;
                    }
                }
                if (Clock::now() - saved > std::chrono::seconds(10)) {
                    save(run);
                    saved = Clock::now();
                }
                // At the speed asked for, but ready to stop.
                const auto until = speed > 0 ? begun + std::chrono::duration_cast<Clock::duration>(
                                                           std::chrono::duration<double>(double(advanced) / speed))
                                             : Clock::now() + std::chrono::milliseconds(1);
                while (!run.stop && Clock::now() < until)
                    std::this_thread::sleep_for(std::min<Clock::duration>(until - Clock::now(), std::chrono::milliseconds(20)));
            }
            if (arrived) {
                std::lock_guard working(run.working);
                run.engine.reset();
                run.ancestry.reset();
                run.live = false;
            }
        } catch (const std::exception& e) {
            std::lock_guard lock(run.results);
            run.error = e.what();
        }
        {
            std::lock_guard lock(run.results);
            run.running = run.replaying = false;
        }
        save(run);
    }

    /// Bring back a simulation of which only the results are left, by repeating
    /// it from its settings and events.
    void repeat(Run& run) {
        Json::Object setup;
        Generation reached;
        {
            std::lock_guard lock(run.results);
            Json::Array events = run.state["log"].array("log");
            for (const Json& e : run.state["pending"].array("pending")) events.push_back(e);
            setup = {{"settings", run.initial}, {"events", events}};
            reached = Generation(run.generation);
        }
        auto engine = std::make_unique<Engine>(Json(setup));
        while (engine->generation() < reached && !engine->extinct() && !run.stop)
            (void)engine->advance(std::min<std::size_t>(std::size_t(reached - engine->generation()), 50), 0);
        if (run.stop) return;
        engine->carry_out_due();                     // the events of the last generation reached
        const Json sample = engine->sample();        // its lines start again, under new numbers
        {
            std::lock_guard working(run.working);
            run.engine = std::move(engine);
            run.live = true;
        }
        std::lock_guard lock(run.results);
        run.line_base = run.next_line;
        run.lines.clear();
        for (const Json& move : sample["alleles"].array("alleles")) {
            Json::Object o = annotate(run, move, sample["g"].number("g")).object("move");
            o["g"] = sample["g"];
            run.carried.emplace_back(std::move(o));
        }
        run.replaying = false;
    }

    static Json analyse(const Engine& engine) {
        return Json::Object{{"ld", engine.ld_decay()}, {"along", engine.ld_along()}, {"pca", engine.pca()}};
    }

    // ── Results ─────────────────────────────────────────────────────────────

    /// Add samples and the state after them.  Hold `results`.
    void publish(Run& run, Json::Array fresh, Json state) {
        for (const Json& sample : fresh) {
            Json::Object o = sample.object("sample");
            Json::Array moves = std::move(run.carried);
            run.carried.clear();
            for (const Json& move : sample["alleles"].array("alleles"))
                moves.push_back(annotate(run, move, sample["g"].number("g")));
            o["alleles"] = std::move(moves);
            run.samples.emplace_back(std::move(o));
        }
        thin(run);
        run.generation = std::size_t(state["generation"].number("generation"));
        run.state      = std::move(state);
        run.updated    = now();
        run.dirty      = true;
    }

    /// A point of a line of allele frequencies, as the engine reports it: with
    /// the site and s only where the line starts.  Here every point gets them,
    /// so that the lines can be drawn from any part of the samples.  Where a
    /// line starts or ends, the point is marked to be kept when its sample is
    /// dropped.
    static Json annotate(Run& run, const Json& move, double generation) {
        Json::Object o = move.object("move");
        const std::size_t k = std::size_t(move["k"].number("k")) + run.line_base;
        const double f = move["f"].number("f");
        const bool starts = !move["site"].is_null(), ends = f == 0 || f == 1;
        o["k"] = k;
        run.next_line = std::max(run.next_line, k + 1);
        if (starts) {
            run.lines[k] = {move["site"].number("site"), move["s"].number("s")};
        } else if (const auto it = run.lines.find(k); it != run.lines.end()) {
            o["site"] = it->second.first;
            o["s"]    = it->second.second;
        }
        if (ends) run.lines.erase(k);
        if (starts || ends) {
            o["g"]    = generation;
            o["keep"] = true;
        }
        return o;
    }

    /// Not more than kMaxSamples: drop every other one when needed.
    static void thin(Run& run) {
        while (run.samples.size() > kMaxSamples) {
            run.every *= 2;
            Json::Array kept, carried;
            for (Json& sample : run.samples) {
                const auto& moves = sample["alleles"].array("alleles");
                if (std::fmod(sample["g"].number("g"), double(run.every)) == 0) {
                    if (!carried.empty()) {
                        Json::Object o = sample.object("sample");
                        carried.insert(carried.end(), moves.begin(), moves.end());
                        o["alleles"] = std::move(carried);
                        carried.clear();
                        sample = std::move(o);
                    }
                    kept.push_back(std::move(sample));
                } else {
                    for (const Json& move : moves) if (!move["keep"].is_null()) carried.push_back(move);
                }
            }
            run.carried.insert(run.carried.begin(), carried.begin(), carried.end());
            run.samples = std::move(kept);
        }
    }

    // ── On disk ─────────────────────────────────────────────────────────────
    // A file for each run: a line with its summary, and a line with the rest.

    [[nodiscard]] std::filesystem::path file_of(const Run& run) const { return folder_ / (run.id + ".json"); }

    void save(Run& run) {
        if (folder_.empty()) return;
        std::string text;
        {
            std::lock_guard lock(run.results);
            if (!run.dirty || !run.loaded || run.generation == 0) return;
            text = Json(summary(run)).dump() + "\n" +
                   Json(Json::Object{{"every", run.every}, {"samples", run.samples}, {"state", run.state},
                                     {"analysis", run.analysis}, {"carried", run.carried}}).dump() + "\n";
            run.dirty = false;
        }
        std::error_code ec;
        std::filesystem::create_directories(folder_, ec);
        const auto file = file_of(run), draft = folder_ / (run.id + ".tmp");
        std::ofstream os(draft, std::ios::binary);
        os.write(text.data(), std::streamsize(text.size()));
        os.close();
        if (os) std::filesystem::rename(draft, file, ec);
        if (!os || ec) {
            std::lock_guard lock(run.results);
            run.dirty = true;
            if (!complained_.exchange(true))
                std::cerr << "gensim: cannot save runs in " << folder_.string() << "\n";
        }
    }

    /// The runs in the folder: their summaries now, the rest when needed.
    void find_saved() {
        if (folder_.empty()) return;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(folder_, ec)) {
            if (entry.path().extension() != ".json") continue;
            try {
                std::ifstream is(entry.path(), std::ios::binary);
                std::string line;
                if (!std::getline(is, line)) continue;
                const Json about = Json::parse(line);
                auto run = std::make_unique<Run>();
                run->id = about["id"].string("id");
                if (run->id != entry.path().stem().string() || find(run->id)) continue;
                run->title      = about["title"].string("title");
                run->created    = about["created"].number("created");
                run->updated    = about["updated"].number("updated");
                run->generation = std::size_t(about["generation"].number("generation"));
                run->target     = std::size_t(about["target"].number("target"));
                run->initial    = about["settings"];
                (void)run->initial.object("settings");
                run->loaded     = false;
                runs_.push_back(std::move(run));
            } catch (const std::exception&) {}           // not one of ours
        }
    }

    /// Read the results of a run that find_saved() found.
    void load(Run& run) {
        std::lock_guard lock(run.results);
        if (run.loaded) return;
        try {
            std::ifstream is(file_of(run), std::ios::binary);
            std::string line;
            if (!std::getline(is, line) || !std::getline(is, line)) throw std::runtime_error("short");
            const Json rest = Json::parse(line);
            run.every    = std::size_t(rest["every"].number("every"));
            run.samples  = rest["samples"].array("samples");
            run.state    = rest["state"];
            run.analysis = rest["analysis"];
            run.carried  = rest["carried"].array("carried");
            (void)run.state["log"].array("log");
            for (const Json& sample : run.samples)
                for (const Json& move : sample["alleles"].array("alleles"))
                    run.next_line = std::max(run.next_line, std::size_t(move["k"].number("k")) + 1);
            run.loaded = true;
        } catch (const std::exception&) {
            throw std::invalid_argument("The results of this run cannot be read from " + file_of(run).string());
        }
    }

    // ── Files for the page ──────────────────────────────────────────────────

    static Response export_files(Engine& engine, const Json& request) {
        const std::string& format = request["format"].string("format");
        const auto R = std::size_t(engine.settings().replicates);
        auto whole = [](const Json& x, const char* what, double max) {
            const double v = x.number(what);
            if (!(v >= 1 && v <= max && v == std::floor(v))) throw std::invalid_argument(std::string("Invalid ") + what);
            return std::size_t(v);
        };
        std::set<std::size_t> replicates;
        if (request["replicates"].is_null()) {
            for (std::size_t r = 0; r < R; ++r) if (!engine.extinct(r)) replicates.insert(r);
        } else {
            for (const Json& r : request["replicates"].array("replicates")) replicates.insert(whole(r, "replicate", double(R)) - 1);
        }
        if (replicates.empty()) throw std::invalid_argument("There is no replicate to export");
        const std::size_t sample = request["sample"].is_null() ? 0 : whole(request["sample"], "number of individuals", 1e9);

        std::unique_ptr<Engine> recorded;
        if (format == "trees" && !engine.records_trees()) recorded = engine.replay_with_trees();
        std::vector<File> files;
        for (const std::size_t r : replicates) {
            const std::string name = R > 1 ? "gensim-" + std::to_string(r + 1) : "gensim";
            for (File& f : (recorded ? *recorded : engine).export_genotypes(format, name, r, sample)) files.push_back(std::move(f));
        }
        if (files.size() == 1) return {200, "application/octet-stream", std::move(files[0].bytes), files[0].name};
        return {200, "application/zip", zip(files), "gensim-" + format + ".zip"};
    }

    static Response ok(Json j) { return {200, "application/json", j.dump()}; }
    static Response error(int status, const std::string& message) {
        Json::Object o;
        o["error"] = message;
        return {status, "application/json", Json(std::move(o)).dump()};
    }

    std::filesystem::path folder_;
    std::list<std::unique_ptr<Run>> runs_;
    std::size_t created_ = 0;
    std::uint64_t clock_ = 0;
    std::atomic<bool> complained_{false};
};

}  // namespace gensim::app
