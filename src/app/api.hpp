// =============================================================================
// api.hpp — What the web page can ask for, independent of the HTTP transport.
//
// All requests are JSON objects sent by POST; errors are {"error": "..."}:
//   /api/create   {settings, events, replaces}                  → {id, sample, state}
//   /api/advance  {id, generations, every, budget_ms}    → {samples, state}
//   /api/event    {id, event}                            → {state}
//   /api/ld       {id}                                   → {ld}
//
// The page drives the simulation: nothing runs between its requests.
// =============================================================================
#pragma once

#include "engine.hpp"
#include "json.hpp"

#include <cstdint>
#include <list>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <utility>

namespace gensim::app {

struct Response {
    int         status = 200;
    std::string type   = "application/json";
    std::string body;
};

class Api {
public:
    static constexpr std::size_t kMaxSessions = 4;   // one per open page

    Response handle(const std::string& path, const std::string& body) {
        try {
            const Json request = Json::parse(body);
            if (path == "/api/create") return ok(create(request));
            if (path != "/api/advance" && path != "/api/event" && path != "/api/ld" &&
                path != "/api/genotypes")
                return error(404, "No such address");

            Engine* engine = find(request["id"].string("id"));
            if (!engine) return error(410, "This simulation is no longer in memory. Restart it to continue.");
            Json::Object reply;
            if (path == "/api/ld") {
                reply["ld"] = engine->ld_decay();
                return ok(std::move(reply));
            }
            if (path == "/api/genotypes") {        // of the first replicate
                std::ostringstream text;
                engine->write_genotypes(text, request["format"].string("format"), 0);
                reply["text"] = text.str();
                return ok(std::move(reply));
            }
            if (path == "/api/event") {
                engine->apply(request["event"]);
            } else {
                auto count = [&](const char* key, double max) {
                    const double x = request[key].number(key);
                    if (!(x >= 1 && x <= max)) throw std::invalid_argument(std::string("Invalid ") + key);
                    return static_cast<std::size_t>(x);
                };
                reply["samples"] = engine->advance(count("generations", 1e6), count("every", 1e6),
                                                   double(count("budget_ms", 1000)));
            }
            reply["state"] = engine->state();
            return ok(std::move(reply));
        } catch (const std::invalid_argument& e) {
            return error(400, e.what());
        } catch (const std::exception& e) {
            return error(500, e.what());
        }
    }

private:
    struct Session { std::string id; std::unique_ptr<Engine> engine; };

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
        reply["state"]  = s.engine->state();
        sessions_.push_front(std::move(s));
        return reply;
    }

    Engine* find(const std::string& id) {           // most recently used first
        for (auto it = sessions_.begin(); it != sessions_.end(); ++it)
            if (it->id == id) {
                sessions_.splice(sessions_.begin(), sessions_, it);
                return sessions_.front().engine.get();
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
