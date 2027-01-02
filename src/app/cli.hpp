// =============================================================================
// cli.hpp — The commands `gensim serve`, `gensim run` and `gensim help`.
// =============================================================================
#pragma once

#include "engine.hpp"
#include "json.hpp"
#include "server.hpp"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <ostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace gensim::app {

inline constexpr const char* kUsage =
    "Usage:\n"
    "  gensim serve [--port 8080] [--web FILE] [--runs FOLDER | --no-history]\n"
    "      Start the interactive web page on this computer.  Simulations go on\n"
    "      when the page is closed, and their results are kept in FOLDER, by\n"
    "      default gensim/runs in your data folder (~/.local/share), to be\n"
    "      opened again later.  With --no-history they are kept only until\n"
    "      gensim ends.\n"
    "  gensim run SETTINGS.json [--generations G] [--every K] [--genotypes FILE]\n"
    "             [--sample N] [--set NAME=VALUE,VALUE,...]...\n"
    "      Run settings saved from the web page and print the results as CSV.\n"
    "      --genotypes saves the final genotypes.  The format follows from the\n"
    "      name: .vcf, .ms, .ped (PLINK), .geno (EIGENSTRAT) or .trees (tskit,\n"
    "      with the genealogy and all mutations).  With several\n"
    "      replicates there is a file for each: out.vcf becomes out-1.vcf, ...\n"
    "      --sample N takes only N random individuals, equally from all\n"
    "      subpopulations.\n"
    "      --set changes a setting, such as N, mu or mating.  With several values\n"
    "      every one is run; with several --set, every combination.  The values\n"
    "      are added to the results as columns.\n"
    "  gensim [N L G mu seed]\n"
    "      Run the demo of the library.\n"
    "  gensim help\n";

/// index.html, next to this header or in the source tree around the program.
inline std::filesystem::path find_page(const char* program) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path in_repo = "src/app/web/index.html";
    fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    if (ec) exe = fs::absolute(program, ec);
    for (const auto& p : {fs::path(__FILE__).parent_path() / "web" / "index.html",
                          exe.parent_path() / in_repo, in_repo})
        if (fs::exists(p, ec)) return fs::absolute(p);
    throw std::runtime_error("Cannot find " + in_repo.string() +
                             "; run gensim from the repository or give its path with --web");
}

/// A setting and the values to run it with.
using Variation = std::pair<std::string, std::vector<Json>>;

/// "N=100,200" or "mating=random,selfing".
inline Variation parse_variation(const std::string& text) {
    const auto eq = text.find('=');
    Variation v{text.substr(0, eq), {}};
    for (std::size_t begin = eq; begin != text.npos;) {
        const auto end = text.find(',', begin + 1);
        const auto word = text.substr(begin + 1, end == text.npos ? end : end - begin - 1);
        if (word.empty()) { v.second.clear(); break; }
        try { v.second.push_back(Json::parse(word)); }
        catch (const std::invalid_argument&) { v.second.emplace_back(word); }   // not a number
        begin = end;
    }
    if (v.first.empty() || v.second.empty())
        throw std::invalid_argument("Write --set as NAME=VALUE or NAME=VALUE,VALUE, not " + text);
    return v;
}

/// One row per replicate and sampled generation, each starting with `prefix`.
inline void write_csv(std::ostream& os, const Json& sample, const std::string& prefix = {}) {
    auto cell = [&](const Json& x) { os << ',' << (x.is_null() ? std::string{} : x.dump()); };
    const auto& pi = sample["pi"].array("pi");
    for (std::size_t r = 0; r < pi.size(); ++r) {
        os << prefix << sample["g"].dump() << ',' << r + 1;
        cell(sample["n"]);
        for (const char* key : {"pi", "seg", "w", "fis", "fst", "track", "trait_mean", "trait_var",
                                "tajd", "h2", "pi_auto", "pi_x", "pi_y", "load_x", "load_y", "males"})
            cell(sample[key].is_null() ? Json{} : sample[key].array(key)[r]);
        os << '\n';
    }
}

inline int run_settings(const std::string& file, double generations, double every,
                        const std::filesystem::path& genotypes = {},
                        const std::vector<Variation>& variations = {}, std::size_t sample = 0) {
    if (!genotypes.empty()) (void)Engine::genotype_format(genotypes);   // before the long part
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + file);
    const Json setup = Json::parse(std::string{std::istreambuf_iterator<char>(in), {}});
    auto choose = [&](double given, const char* key, double fallback) {
        const double x = given > 0 ? given : setup[key].is_null() ? fallback : setup[key].number(key);
        if (!(x >= 1 && x <= 1e9)) throw std::invalid_argument(std::string("Invalid ") + key);
        return static_cast<std::size_t>(x);
    };
    const std::size_t G = choose(generations, "generations", 1000), K = choose(every, "every", 10);

    // All combinations; the last variation changes fastest.
    struct Case { Json setup; std::string prefix, name; };
    std::vector<Case> cases{{setup, "", ""}};
    std::string header;
    for (std::size_t v = 0; v < variations.size(); ++v) {
        const auto& [key, values] = variations[v];
        for (std::size_t u = 0; u < v; ++u)
            if (variations[u].first == key) throw std::invalid_argument("--set " + key + " is given twice");
        header += key + ",";
        if (cases.size() * values.size() > 10000)
            throw std::invalid_argument("More than 10,000 combinations of settings");
        std::vector<Case> next;
        for (const Case& c : cases)
            for (const Json& x : values) {
                Json::Object changed = c.setup.object("settings file"), settings;
                if (!c.setup["settings"].is_null()) settings = c.setup["settings"].object("settings");
                settings[key] = x;
                changed["settings"] = std::move(settings);
                const std::string text = x.is_string() ? x.string(key) : x.dump();
                next.push_back({std::move(changed), c.prefix + text + ",",
                                c.name + (c.name.empty() ? "" : ", ") + key + "=" + text});
            }
        cases = std::move(next);
    }
    auto explain = [](const Case& c, const std::exception& e) {
        return std::string(e.what()) + (c.name.empty() ? "" : " (with " + c.name + ")");
    };
    if (cases.size() > 1 && !genotypes.empty())
        throw std::invalid_argument("--genotypes needs a single combination of settings");
    for (const Case& c : cases) {                      // find mistakes before the long part
        try {
            Settings s;
            if (!c.setup["settings"].is_null()) s.assign(c.setup["settings"], false);
            if (!c.setup["events"].is_null()) Engine{c.setup};
        } catch (const std::invalid_argument& e) { throw std::invalid_argument(explain(c, e)); }
    }

    std::cout << header
              << "generation,replicate,individuals,pi,segregating_sites,mean_fitness,fis,fst,tracked_frequency,trait_mean,trait_variance,"
                 "tajimas_d,heritability,pi_autosomes,pi_x,pi_y,harmful_x,harmful_y,males\n";
    std::unique_ptr<Engine> last;
    for (std::size_t k = 0; k < cases.size(); ++k) {
        const Case& c = cases[k];
        if (cases.size() > 1) std::cerr << "[" << k + 1 << "/" << cases.size() << "] " << c.name << "\n";
        try {
            last = std::make_unique<Engine>(c.setup, genotypes.extension() == ".trees");
            write_csv(std::cout, last->sample(), c.prefix);
            while (last->generation() < G && !last->extinct())
                for (const Json& s : last->advance(std::min<std::size_t>(K, G - last->generation()), K))
                    write_csv(std::cout, s, c.prefix);
        } catch (const std::invalid_argument& e) { throw std::invalid_argument(explain(c, e)); }
        if (last->extinct())
            std::cerr << "All replicates were extinct by generation " << last->generation() << "\n";
    }
    Engine& engine = *last;
    if (!genotypes.empty()) {
        const auto R = std::size_t(engine.settings().replicates);
        for (std::size_t r = 0; r < R; ++r) {
            auto name = genotypes;
            if (R > 1) name.replace_filename(genotypes.stem().string() + "-" + std::to_string(r + 1) +
                                             genotypes.extension().string());
            if (engine.extinct(r)) std::cerr << "Replicate " << r + 1 << " died out: no genotypes\n";
            else                   engine.save_genotypes(name, r, sample);
        }
    }
    return 0;
}

/// Where the results of runs are kept unless the user says otherwise:
/// gensim/runs in the data folder of the XDG convention.  Empty if unknown.
inline std::filesystem::path default_runs_folder() {
    const char* data = std::getenv("XDG_DATA_HOME");
    const char* home = std::getenv("HOME");
    if (data && *data) return std::filesystem::path(data) / "gensim" / "runs";
    if (home && *home) return std::filesystem::path(home) / ".local" / "share" / "gensim" / "runs";
    return {};
}

/// `runs`: see Server.
inline int serve(std::uint16_t port, const std::filesystem::path& page, const std::filesystem::path& runs = {}) {
#ifdef GENSIM_HAS_SERVER
    Server server(port, page, runs);
    std::cout << "gensim is running at  http://localhost:" << server.port() << "\n"
              << "Open this address in a browser on this computer.  Press Ctrl+C to stop.\n"
              << (runs.empty() ? std::string("Runs are kept until gensim ends.")
                               : "Runs are kept in " + runs.string()) << std::endl;
    server.run();
    return 0;
#else
    (void)port; (void)page; (void)runs;
    throw std::runtime_error("`gensim serve` is not supported on this system");
#endif
}

inline int command_line(int argc, char* argv[]) {
    try {
        const std::vector<std::string> args(argv + 1, argv + argc);
        const std::string& command = args[0];
        std::string file, web, genotypes;
        std::filesystem::path runs = default_runs_folder();
        std::vector<Variation> variations;
        double port = 8080, generations = 0, every = 0, sample = 0;
        auto bad = [](const std::string& why) { throw std::invalid_argument(why + "\n\n" + kUsage); };

        if (command == "help" || command == "--help" || command == "-h") {
            std::cout << kUsage;
            return 0;
        }
        if (command != "serve" && command != "run") bad("Unknown command: " + command);
        for (std::size_t k = 1; k < args.size(); ++k) {
            const std::string& a = args[k];
            auto value = [&]() -> const std::string& {
                if (k + 1 >= args.size()) bad(a + " needs a value");
                return args[++k];
            };
            auto number = [&](double min, double max) {
                const std::string& text = value();
                if (text.empty() || text.size() > 9 || text.find_first_not_of("0123456789") != text.npos ||
                    std::stod(text) < min || std::stod(text) > max)
                    bad("Invalid value for " + a + ": " + text);
                return std::stod(text);
            };
            if      (command == "serve" && a == "--port")      port = number(0, 65535);
            else if (command == "serve" && a == "--web")       web = value();
            else if (command == "serve" && a == "--runs")      runs = value();
            else if (command == "serve" && a == "--no-history") runs.clear();
            else if (command == "run" && a == "--generations") generations = number(1, 1e9);
            else if (command == "run" && a == "--every")       every = number(1, 1e9);
            else if (command == "run" && a == "--sample")      sample = number(1, 1e9);
            else if (command == "run" && a == "--set")         variations.push_back(parse_variation(value()));
            else if (command == "run" && a == "--genotypes")   genotypes = value();
            else if (command == "run" && file.empty() && a[0] != '-') file = a;
            else bad("Unexpected argument: " + a);
        }
        if (command == "serve")
            return serve(static_cast<std::uint16_t>(port), web.empty() ? find_page(argv[0]) : std::filesystem::path(web), runs);
        if (file.empty()) bad("Which settings file?");
        if (sample > 0 && genotypes.empty()) bad("--sample needs --genotypes");
        return run_settings(file, generations, every, genotypes, variations, std::size_t(sample));
    } catch (const std::exception& e) {
        std::cerr << "gensim: " << e.what() << "\n";
        return 1;
    }
}

}  // namespace gensim::app
