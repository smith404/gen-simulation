// =============================================================================
// api.hpp — What the web page can ask for, independent of the HTTP transport.
//
// All requests are JSON objects sent by POST; errors are {"error": "..."}:
//   /api/create   {settings, events, replaces}           → {id, sample, state}
//   /api/advance  {id, generations, every, budget_ms}    → {samples, state}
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
//   Requests that return the state may give `until`, the generation up to which
//   state.outlook should foresee the population size.
//
// The page drives the simulation: nothing runs between its requests.
// =============================================================================
#pragma once

#include "engine.hpp"
#include "json.hpp"

#include <cmath>
#include <cstdint>
#include <list>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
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
    static constexpr std::size_t kMaxSessions = 4;   // one per open page

    Response handle(const std::string& path, const std::string& body) {
        try {
            const Json request = Json::parse(body);
            if (path == "/api/create") return ok(create(request));
            if (path != "/api/advance" && path != "/api/event" && path != "/api/cancel" &&
                path != "/api/state" && path != "/api/ld" && path != "/api/export" &&
                path != "/api/analysis" && path != "/api/tree")
                return error(404, "No such address");

            Session* session = find(request["id"].string("id"));
            if (!session) return error(410, "This simulation is no longer in memory. Restart it to continue.");
            Engine* engine = session->engine.get();
            Json::Object reply;
            if (path == "/api/ld" || path == "/api/analysis") {
                reply["ld"]    = engine->ld_decay();
                reply["along"] = engine->ld_along();
                if (path == "/api/analysis") reply["pca"] = engine->pca();
                return ok(std::move(reply));
            }
            if (path == "/api/tree") {
                auto whole = [&](const char* key, double min, double max) {
                    const double x = request[key].number(key);
                    if (!(x >= min && x <= max && x == std::floor(x))) throw std::invalid_argument(std::string("Invalid ") + key);
                    return std::size_t(x);
                };
                const std::size_t individuals = whole("individuals", 2, 50);
                auto& known = session->ancestry;
                if (!known || known->generation != engine->generation() || session->ancestry_of != individuals) {
                    known = engine->ancestry(individuals);
                    session->ancestry_of = individuals;
                }
                reply["tree"] = engine->family_tree(*known, whole("site", 0, 1e9));
                return ok(std::move(reply));
            }
            if (path == "/api/export") return export_files(*engine, request);
            if (path == "/api/event") {
                if (request["gen"].is_null()) engine->apply(request["event"]);
                else engine->schedule(request["event"], Engine::generation_of(request["gen"]));
            } else if (path == "/api/cancel") {
                const double index = request["index"].number("index");
                if (!(index >= 0 && index == std::floor(index))) throw std::invalid_argument("Invalid index");
                engine->cancel(index < 1e9 ? std::size_t(index) : SIZE_MAX);
            } else if (path == "/api/advance") {
                auto count = [&](const char* key, double max) {
                    const double x = request[key].number(key);
                    if (!(x >= 1 && x <= max)) throw std::invalid_argument(std::string("Invalid ") + key);
                    return static_cast<std::size_t>(x);
                };
                reply["samples"] = engine->advance(count("generations", 1e6), count("every", 1e6),
                                                   double(count("budget_ms", 1000)));
            }
            reply["state"] = engine->state(until(request));
            return ok(std::move(reply));
        } catch (const std::invalid_argument& e) {
            return error(400, e.what());
        } catch (const std::exception& e) {
            return error(500, e.what());
        }
    }

private:
    struct Session {
        std::string id;
        std::unique_ptr<Engine> engine;
        std::optional<Engine::Ancestry> ancestry = {};   // as last asked for, for /api/tree
        std::size_t ancestry_of = 0;                     // individuals
    };

    static Generation until(const Json& request) {
        return request["until"].is_null() ? 0 : Engine::generation_of(request["until"]);
    }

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

    Json create(const Json& request) {
        auto engine = std::make_unique<Engine>(request);     // throws if invalid
        // The page names the simulation this one replaces, so it can be freed.
        if (!request["replaces"].is_null()) {
            const auto& old = request["replaces"].string("replaces");
            sessions_.remove_if([&](const Session& s) { return s.id == old; });
        }
        while (sessions_.size() >= kMaxSessions) sessions_.pop_back();

        Session s{std::to_string(std::random_device{}()) + "-" + std::to_string(++created_), std::move(engine)};
        Json::Object reply;
        reply["id"]     = s.id;
        reply["sample"] = s.engine->sample();
        reply["state"]  = s.engine->state(until(request));
        sessions_.push_front(std::move(s));
        return reply;
    }

    Session* find(const std::string& id) {          // most recently used first
        for (auto it = sessions_.begin(); it != sessions_.end(); ++it)
            if (it->id == id) {
                sessions_.splice(sessions_.begin(), sessions_, it);
                return &sessions_.front();
            }
        return nullptr;
    }

    static Response ok(Json j) { return {200, "application/json", j.dump()}; }
    static Response error(int status, const std::string& message) {
        Json::Object o;
        o["error"] = message;
        return {status, "application/json", Json(std::move(o)).dump()};
    }

    std::list<Session> sessions_;
    std::size_t created_ = 0;
};

}  // namespace gensim::app
