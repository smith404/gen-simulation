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
    "  gensim serve [--port 8080] [--web FILE]\n"
    "      Start the interactive web page on this computer.\n"
    "  gensim run SETTINGS.json [--generations G] [--every K] [--genotypes FILE]\n"
    "      Run settings saved from the web page and print the results as CSV.\n"
    "      --genotypes saves the final genotypes.  The format follows from the\n"
    "      name: .vcf, .ms, .ped (PLINK) or .geno (EIGENSTRAT).  With several\n"
    "      replicates there is a file for each: out.vcf becomes out-1.vcf, ...\n"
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

/// One row per replicate and sampled generation.
inline void write_csv(std::ostream& os, const Json& sample) {
    auto cell = [&](const Json& x) { os << ',' << (x.is_null() ? std::string{} : x.dump()); };
    const auto& pi = sample["pi"].array("pi");
    for (std::size_t r = 0; r < pi.size(); ++r) {
        os << sample["g"].dump() << ',' << r + 1;
        cell(sample["n"]);
        for (const char* key : {"pi", "seg", "w", "fis", "fst", "track"})
            cell(sample[key].is_null() ? Json{} : sample[key].array(key)[r]);
        os << '\n';
    }
}

inline int run_settings(const std::string& file, double generations, double every,
                        const std::filesystem::path& genotypes = {}) {
    if (!genotypes.empty()) Engine::check_genotype_file(genotypes);     // before the long part
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + file);
    const Json setup = Json::parse(std::string{std::istreambuf_iterator<char>(in), {}});
    auto choose = [&](double given, const char* key, double fallback) {
        const double x = given > 0 ? given : setup[key].is_null() ? fallback : setup[key].number(key);
        if (!(x >= 1 && x <= 1e9)) throw std::invalid_argument(std::string("Invalid ") + key);
        return static_cast<std::size_t>(x);
    };
    const std::size_t G = choose(generations, "generations", 1000), K = choose(every, "every", 10);

    Engine engine(setup);
    std::cout << "generation,replicate,individuals,pi,segregating_sites,mean_fitness,fis,fst,tracked_frequency\n";
    write_csv(std::cout, engine.sample());
    while (engine.generation() < G && !engine.extinct()) {
        for (const Json& s : engine.advance(std::min<std::size_t>(K, G - engine.generation()), K))
            write_csv(std::cout, s);
    }
    if (engine.extinct())
        std::cerr << "All replicates were extinct by generation " << engine.generation() << "\n";
    if (!genotypes.empty()) {
        const auto R = std::size_t(engine.settings().replicates);
        for (std::size_t r = 0; r < R; ++r) {
            auto name = genotypes;
            if (R > 1) name.replace_filename(genotypes.stem().string() + "-" + std::to_string(r + 1) +
                                             genotypes.extension().string());
            if (engine.extinct(r)) std::cerr << "Replicate " << r + 1 << " died out: no genotypes\n";
            else                   engine.save_genotypes(name, r);
        }
    }
    return 0;
}

inline int serve(std::uint16_t port, const std::filesystem::path& page) {
#ifdef GENSIM_HAS_SERVER
    Server server(port, page);
    std::cout << "gensim is running at  http://localhost:" << server.port() << "\n"
              << "Open this address in a browser on this computer.  Press Ctrl+C to stop." << std::endl;
    server.run();
#else
    (void)port; (void)page;
    throw std::runtime_error("`gensim serve` is not supported on this system");
#endif
}

inline int command_line(int argc, char* argv[]) {
    try {
        const std::vector<std::string> args(argv + 1, argv + argc);
        const std::string& command = args[0];
        std::string file, web, genotypes;
        double port = 8080, generations = 0, every = 0;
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
            else if (command == "run" && a == "--generations") generations = number(1, 1e9);
            else if (command == "run" && a == "--every")       every = number(1, 1e9);
            else if (command == "run" && a == "--genotypes")   genotypes = value();
            else if (command == "run" && file.empty() && a[0] != '-') file = a;
            else bad("Unexpected argument: " + a);
        }
        if (command == "serve")
            return serve(static_cast<std::uint16_t>(port), web.empty() ? find_page(argv[0]) : std::filesystem::path(web));
        if (file.empty()) bad("Which settings file?");
        return run_settings(file, generations, every, genotypes);
    } catch (const std::exception& e) {
        std::cerr << "gensim: " << e.what() << "\n";
        return 1;
    }
}

}  // namespace gensim::app
